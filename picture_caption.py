#!/usr/bin/env python3
# coding=utf-8
"""
Batch-caption images with Qwen3-VL (Alibaba DashScope OpenAI-compatible API),
and emit a HuggingFace `imagefolder`-style dataset (images + metadata.csv).

Training with train_dreambooth_oft_flux2.py (after patch for imagefolder):

  accelerate launch train_dreambooth_oft_flux2.py \\
    --dataset_name imagefolder \\
    --dataset_data_dir /path/to/output_dataset \\
    --caption_column text \\
    --instance_prompt "fallback if caption empty" \\
    ...

Resume:
  If metadata.csv already exists, pass --resume (or --continue) to skip images that already have captions.
  Each successful caption is written immediately (atomic replace), so interrupts only lose in-flight requests.

Environment:
  export DASHSCOPE_API_KEY=sk-...

Dependencies:
  pip install openai pillow tqdm

Parallelism:
  asyncio + AsyncOpenAI; use --concurrency N (default 4). PIL encode runs in a thread pool.

API reference: https://www.alibabacloud.com/help/en/model-studio/developer-reference/qwen-vl-compatible-with-openai
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import json
import os
import random
import shutil
import sys
from pathlib import Path

try:
    from openai import AsyncOpenAI
except ImportError as e:
    raise SystemExit("Please install: pip install openai") from e

try:
    from PIL import Image
except ImportError as e:
    raise SystemExit("Please install: pip install pillow") from e

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore[misc, assignment]

# DashScope rejects JSON fields longer than ~20M chars; base64 inflates ~4/3.
_MAX_SAFE_DATA_URL_LEN = 15_000_000

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}

DEFAULT_SYSTEM_PROMPT = (
    "You write captions for text-to-image model training. "
    "Output exactly one English sentence, moderately detailed: main subject and action, environment, lighting, "
    "important props, and salient colors or materials. "
    "Always address how the picture is shot when relevant: shot scale (wide / medium / close-up), camera angle "
    "(e.g. eye level, low angle, overhead), framing and subject placement, foreground/background relationship. "
    "If lens or optics are clearly suggested (e.g. shallow depth of field, wide-angle perspective), mention briefly. "
    "Do not start with 'An image' or 'A photo'. Do not name artists or copyrighted characters. "
    "Do not label medium or illustration style (e.g. oil painting, anime)—only describe the visible scene and its photographic/compositional qualities."
)


def _strip_trailing_sentence_periods(text: str) -> str:
    """Remove trailing '.' or '。' so a following ', illustration…' suffix is not glued as '…., '."""
    s = text.rstrip()
    while s and s[-1] in (".", "。"):
        s = s[:-1].rstrip()
    return s


class CaptionProgress:
    """
    sent: times we entered chat.completions.create (request issued).
    recv: times that call returned (response received, success or exception).
    out = sent - recv → requests currently in flight on the wire.
    Bar: images successfully captioned (one increment per file).
    """

    def __init__(self, total_images: int, use_tqdm_bar: bool) -> None:
        self._lock = asyncio.Lock()
        self._total = total_images
        self._api_sent = 0
        self._api_recv = 0
        self._img_ok = 0
        self._pbar = None
        if use_tqdm_bar and tqdm is not None:
            self._pbar = tqdm(
                total=total_images,
                desc="Caption",
                unit="img",
                dynamic_ncols=True,
                file=sys.stderr,
                smoothing=0,
            )

    async def api_send(self) -> None:
        async with self._lock:
            self._api_sent += 1
            self._refresh()

    async def api_recv(self) -> None:
        async with self._lock:
            self._api_recv += 1
            self._refresh()

    async def image_ok(self) -> None:
        async with self._lock:
            self._img_ok += 1
            if self._pbar is not None:
                self._pbar.update(1)
            self._refresh()

    def _refresh(self) -> None:
        out = self._api_sent - self._api_recv
        if self._pbar is not None:
            self._pbar.set_postfix(sent=self._api_sent, recv=self._api_recv, out=out, refresh=False)
            self._pbar.refresh()
        else:
            print(
                f"\rCaption: ok={self._img_ok}/{self._total}  "
                f"api_sent={self._api_sent}  api_recv={self._api_recv}  in_flight={out}   ",
                end="",
                file=sys.stderr,
                flush=True,
            )

    def close(self) -> None:
        if self._pbar is not None:
            self._pbar.close()
        elif self._total > 0:
            print(file=sys.stderr)


def image_to_data_url_for_api(
    path: Path,
    max_edge: int,
    jpeg_quality: int,
    max_data_url_len: int = _MAX_SAFE_DATA_URL_LEN,
) -> str:
    """
    Resize and re-encode as JPEG so the data URL stays under API string limits.
    High-res originals (e.g. phone photos) easily exceed 20MB when base64'd raw.
    """
    from io import BytesIO

    im = Image.open(path)
    im.load()
    im = im.convert("RGB")
    orig_w, orig_h = im.size
    edge = max_edge
    q = jpeg_quality

    while edge >= 256:
        if max(orig_w, orig_h) > edge:
            scale = edge / max(orig_w, orig_h)
            nw, nh = max(1, int(orig_w * scale)), max(1, int(orig_h * scale))
            resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        else:
            resized = im

        buf = BytesIO()
        resized.save(buf, format="JPEG", quality=q, optimize=True)
        raw = buf.getvalue()
        b64 = base64.standard_b64encode(raw).decode("ascii")
        url = f"data:image/jpeg;base64,{b64}"
        if len(url) <= max_data_url_len:
            return url

        edge = int(edge * 0.72)
        q = max(55, q - 10)

    raise RuntimeError(
        f"Image still too large for API after downscaling ({path.name}). "
        "Try lowering --max-edge or use smaller source files."
    )


def collect_images(root: Path) -> list[Path]:
    files = []
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(p)
    return files


class IncrementalCaptionStore:
    """Keeps captions in memory, loads/saves metadata.csv (+ optional jsonl) atomically after each new caption."""

    def __init__(
        self,
        csv_path: Path,
        jsonl_path: Path,
        row_order: list[str],
        also_jsonl: bool,
    ) -> None:
        self.csv_path = csv_path
        self.jsonl_path = jsonl_path
        self.row_order = row_order
        self.also_jsonl = also_jsonl
        self.captions: dict[str, str] = {}
        self._lock = asyncio.Lock()

    def load_from_csv(self) -> int:
        if not self.csv_path.is_file():
            return 0
        n = 0
        with self.csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "file_name" not in reader.fieldnames:
                return 0
            text_key = "text" if "text" in reader.fieldnames else reader.fieldnames[-1]
            for row in reader:
                fn = (row.get("file_name") or "").strip()
                tx = (row.get(text_key) or "").strip()
                if fn and tx:
                    self.captions[fn] = tx
                    n += 1
        return n

    def _write_sync(self) -> None:
        rows = [(n, self.captions[n]) for n in self.row_order if n in self.captions]
        tmp_csv = self.csv_path.with_suffix(".csv.tmp")
        with tmp_csv.open("w", encoding="utf-8", newline="") as cf:
            w = csv.writer(cf)
            w.writerow(["file_name", "text"])
            w.writerows(rows)
        os.replace(tmp_csv, self.csv_path)

        if self.also_jsonl:
            tmp_j = self.jsonl_path.parent / (self.jsonl_path.name + ".tmp")
            with tmp_j.open("w", encoding="utf-8") as jf:
                for name, text in rows:
                    jf.write(json.dumps({"file_name": name, "text": text}, ensure_ascii=False) + "\n")
            os.replace(tmp_j, self.jsonl_path)

    async def record(self, file_name: str, text: str) -> None:
        async with self._lock:
            self.captions[file_name] = text
            await asyncio.to_thread(self._write_sync)


async def caption_one_async(
    client: AsyncOpenAI,
    model: str,
    image_path: Path,
    user_text: str,
    max_tokens: int,
    max_edge: int,
    jpeg_quality: int,
    max_retries: int,
    sleep_after: float,
    prog: CaptionProgress | None,
) -> str:
    last_err: BaseException | None = None
    for attempt in range(max_retries):
        try:
            data_url = await asyncio.to_thread(
                image_to_data_url_for_api,
                image_path,
                max_edge,
                jpeg_quality,
            )
            if prog is not None:
                await prog.api_send()
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_text},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": data_url},
                                },
                            ],
                        }
                    ],
                    max_tokens=max_tokens,
                    temperature=0.2,
                )
            finally:
                if prog is not None:
                    await prog.api_recv()
            choice = resp.choices[0]
            content = (choice.message.content or "").strip()
            if not content:
                raise RuntimeError(f"Empty caption from API for {image_path.name}")
            if sleep_after > 0:
                await asyncio.sleep(sleep_after)
            return " ".join(content.split())
        except Exception as e:
            last_err = e
            wait = min(30.0, 2.0**attempt) + random.random() * 0.3
            print(f"[warn] {image_path.name}: {e} (retry in {wait:.1f}s)", file=sys.stderr, flush=True)
            await asyncio.sleep(wait)
    assert last_err is not None
    raise last_err


async def caption_with_slot(
    sem: asyncio.Semaphore,
    client: AsyncOpenAI,
    model: str,
    image_path: Path,
    user_text: str,
    max_tokens: int,
    max_edge: int,
    jpeg_quality: int,
    max_retries: int,
    sleep_after: float,
    append_suffix: str,
    idx: int,
    total: int,
    dst_name: str,
    prog: CaptionProgress | None,
    store: IncrementalCaptionStore,
) -> tuple[int, str, str]:
    async with sem:
        caption = await caption_one_async(
            client,
            model,
            image_path,
            user_text,
            max_tokens,
            max_edge,
            jpeg_quality,
            max_retries,
            sleep_after,
            prog,
        )
        if append_suffix:
            caption = (_strip_trailing_sentence_periods(caption) + append_suffix).strip()
        if prog is not None:
            await prog.image_ok()
        await store.record(dst_name, caption)
    print(f"[{idx + 1}/{total}] {dst_name}\n  -> {caption}", flush=True)
    return idx, dst_name, caption


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Caption a folder of images with Qwen3-VL (DashScope API).")
    p.add_argument("input_dir", type=Path, help="Folder containing source images.")
    p.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Folder to write copied images + metadata.csv (omit with --in-place).",
    )
    p.add_argument(
        "--in-place",
        action="store_true",
        help="Write metadata.csv (and optional jsonl) into input_dir; do not copy images.",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("DASHSCOPE_API_KEY"),
        help="DashScope API key (default: env DASHSCOPE_API_KEY).",
    )
    p.add_argument(
        "--base-url",
        default=os.environ.get(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
        help="OpenAI-compatible base URL (default: Beijing; override for intl/us).",
    )
    p.add_argument("--model", default="qwen3-vl-plus", help="Qwen3-VL model id on DashScope.")
    p.add_argument(
        "--prompt",
        default=None,
        help="Override the default instruction text (merged with built-in caption rules if --append-default-prompt).",
    )
    p.add_argument(
        "--append-default-prompt",
        action="store_true",
        help="If --prompt is set, append DEFAULT_SYSTEM_PROMPT after your custom text.",
    )
    p.add_argument(
        "--append-suffix",
        default=", illustration in buchi style",
        help='Append to every caption, e.g. ", illustration in wxy style" (for DreamBooth style token).',
    )
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument(
        "--max-edge",
        type=int,
        default=2048,
        help="Longest side in pixels before API upload (JPEG re-encode). Lower if you still hit 20MB limit.",
    )
    p.add_argument(
        "--jpeg-quality",
        type=int,
        default=85,
        help="JPEG quality for API payload (1-95). Lower = smaller request.",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Max concurrent API requests (semaphore). Raise if your quota allows; lower on rate limits.",
    )
    p.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Seconds to asyncio.sleep after each successful caption (per task; use 0 with --concurrency > 1).",
    )
    p.add_argument("--max-retries", type=int, default=4)
    p.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
        help="Per-request HTTP timeout in seconds (connect+read). Prevents hung calls from blocking gather forever.",
    )
    p.add_argument("--seed", type=int, default=None, help="Shuffle image order (for noisy progress). optional.")
    p.add_argument(
        "--jsonl",
        action="store_true",
        help="Also write metadata.jsonl (file_name + text) alongside metadata.csv.",
    )
    p.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Disable progress display (no sent/recv counters).",
    )
    p.add_argument(
        "--resume",
        "--continue",
        action="store_true",
        dest="resume",
        help="Load existing metadata.csv and skip images that already have a non-empty caption.",
    )
    p.add_argument(
        "--force-full",
        action="store_true",
        help="Ignore existing metadata.csv and re-caption all images (overwrites). Implies not loading prior rows.",
    )
    args = p.parse_args()
    if not args.api_key:
        p.error("Missing API key: set DASHSCOPE_API_KEY or pass --api-key")
    if args.in_place:
        args.output_dir = args.input_dir
    elif args.output_dir is None:
        p.error("Provide output_dir or use --in-place")
    if args.concurrency < 1:
        p.error("--concurrency must be >= 1")
    if args.resume and args.force_full:
        print(
            "[warn] Both --resume and --force-full: starting fresh (--force-full wins, no rows loaded).",
            file=sys.stderr,
            flush=True,
        )
    return args


async def async_main(args: argparse.Namespace) -> None:
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.is_dir():
        print(f"input_dir is not a directory: {input_dir}", file=sys.stderr)
        raise SystemExit(1)

    images = collect_images(input_dir)
    if not images:
        print(f"No images found in {input_dir}", file=sys.stderr)
        raise SystemExit(1)

    if args.seed is not None:
        random.seed(args.seed)
        random.shuffle(images)

    if not args.in_place:
        output_dir.mkdir(parents=True, exist_ok=True)

    if args.prompt:
        base_instruction = args.prompt
        if args.append_default_prompt:
            base_instruction = base_instruction.rstrip() + "\n\n" + DEFAULT_SYSTEM_PROMPT
    else:
        base_instruction = DEFAULT_SYSTEM_PROMPT

    jsonl_path = output_dir / "metadata.jsonl"
    csv_path = output_dir / "metadata.csv"

    jobs: list[tuple[int, Path, str, Path]] = []
    for idx, src in enumerate(images):
        dst_name = src.name
        if not args.in_place:
            dst = output_dir / dst_name
            if dst.resolve() != src.resolve():
                if not dst.exists():
                    shutil.copy2(src, dst)
            api_path = dst
        else:
            api_path = src
        jobs.append((idx, src, dst_name, api_path))

    row_order = [j[2] for j in jobs]
    store = IncrementalCaptionStore(csv_path, jsonl_path, row_order, also_jsonl=args.jsonl)

    if csv_path.is_file():
        if args.force_full:
            pass
        elif args.resume:
            n_loaded = store.load_from_csv()
            print(f"Resume: loaded {n_loaded} caption(s) from {csv_path}", flush=True)
        else:
            print(
                f"Error: {csv_path} already exists.\n"
                "  Use --resume (or --continue) to skip images that are already captioned,\n"
                "  or --force-full to re-caption everything (overwrites).",
                file=sys.stderr,
                flush=True,
            )
            raise SystemExit(1)

    pending = [j for j in jobs if j[2] not in store.captions]
    print(
        f"Dataset: {len(jobs)} image(s); already saved: {len(store.captions)}; "
        f"to caption this run: {len(pending)}.",
        flush=True,
    )

    sem = asyncio.Semaphore(args.concurrency)
    append_suffix = (args.append_suffix or "").strip()

    prog: CaptionProgress | None = None
    if not args.no_tqdm and len(pending) > 0:
        prog = CaptionProgress(len(pending), use_tqdm_bar=(tqdm is not None))

    if not pending:
        print("Nothing to call: all images already have captions in metadata.csv.", flush=True)
    else:
        # max_retries=0: avoid SDK-level retries stacking with our caption_one_async retries (can look like a hang).
        client = AsyncOpenAI(
            api_key=args.api_key,
            base_url=args.base_url,
            timeout=args.request_timeout,
            max_retries=0,
        )
        try:
            tasks = [
                caption_with_slot(
                    sem,
                    client,
                    args.model,
                    api_path,
                    base_instruction,
                    args.max_tokens,
                    args.max_edge,
                    args.jpeg_quality,
                    args.max_retries,
                    args.sleep,
                    append_suffix,
                    j,
                    len(pending),
                    dst_name,
                    prog,
                    store,
                )
                for j, (_i0, _src, dst_name, api_path) in enumerate(pending)
            ]
            print(
                f"Captioning {len(tasks)} images (concurrency={args.concurrency}, timeout={args.request_timeout}s); "
                "each success is saved immediately to metadata.csv.",
                flush=True,
            )
            if prog is not None:
                print(
                    "Progress (stderr): bar=images done this run; sent/recv/out = API calls.",
                    flush=True,
                )
            results = await asyncio.gather(*tasks, return_exceptions=True)
            errors = [r for r in results if isinstance(r, BaseException)]
            if errors:
                for e in errors:
                    print(f"[fail] {e}", file=sys.stderr)
                print(
                    f"\nPartial save: {len(store.captions)}/{len(jobs)} rows in {csv_path}. "
                    "Re-run with --resume to finish the rest.",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(1)
        finally:
            if prog is not None:
                prog.close()
            print("Closing HTTP client...", flush=True)
            try:
                await asyncio.wait_for(client.close(), timeout=30.0)
            except TimeoutError:
                print("[warn] client.close() timed out; exiting anyway.", file=sys.stderr, flush=True)

    n_done = len(store.captions)
    print(f"\nmetadata.csv: {n_done} row(s) ({csv_path}).", flush=True)
    if args.jsonl and n_done > 0:
        print(f"metadata.jsonl kept in sync ({jsonl_path}).", flush=True)

    readme = output_dir / "README_CAPTIONS.txt"
    readme.write_text(
        "DreamBooth (train_dreambooth_oft_flux2.py) example:\n\n"
        "  --dataset_name imagefolder\n"
        "  --dataset_data_dir \""
        + str(output_dir)
        + "\"\n"
        "  --caption_column text\n"
        "  --instance_prompt \"a drawing\"   # fallback only\n\n"
        "Requires training script support for --dataset_data_dir (see project patch).\n",
        encoding="utf-8",
    )
    print(f"Wrote {readme}")


def main() -> None:
    args = parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
