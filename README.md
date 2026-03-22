# AIST-5030 Mini Project: FLUX.2 DreamBooth with BOFT

This repository contains tooling to **fine-tune [FLUX.2](https://huggingface.co/black-forest-labs/FLUX.2-dev)** with **DreamBooth-style** subject/style adaptation using **BOFT** (Block Orthogonal Fine-Tuning) from [PEFT](https://github.com/huggingface/peft), on top of the Diffusers transformer.

The main training entry point is `train_dreambooth_oft_flux2.py`. Optional helpers include `picture_caption.py` for building captioned datasets and example `train.sh` launcher.

---

## Features

- **PEFT BOFT** on `Flux2Transformer2DModel` (default attention layers; optional FFN via flags).
- **Local image-folder dataset** with `metadata.csv` (`file_name`, `text`) compatible with caption tooling.
- **Accelerate**-based single- and multi-GPU training (bf16/fp16), gradient checkpointing, latent caching, validation sampling, checkpointing.
- **Distributed safeguards**: configurable process-group timeout (long rank-0 validation vs other ranks at barriers), optional staggered model load to reduce CPU RAM spikes.

---

## Requirements

Install Python dependencies (Python 3.10+ recommended):

```bash
pip install -r requirements.txt
```

`requirements.txt` lists core libraries; the training script header also documents optional pins (e.g. Diffusers from Git, `bitsandbytes`, `prodigyopt`) for advanced setups. You need a **CUDA-capable GPU** with enough VRAM for FLUX.2 DiT training (often **80–140+ GB** per device, depending on batch size and checkpointing).

Configure **Accelerate** once per machine:

```bash
accelerate config
```

---

## Repository layout

| Path | Role |
|------|------|
| `train_dreambooth_oft_flux2.py` | Main DreamBooth + BOFT training script |
| `picture_caption.py` | Batch captioning → `metadata.csv` for `imagefolder` mode |
| `train.sh` | Example Bash wrapper around `accelerate launch` |
| `requirements.txt` | Pip dependencies (training core; see below for captioning extras) |

---

## Dataset format (`--dataset_name imagefolder`)

Point `--dataset_data_dir` to a directory containing:

1. **Images** (e.g. `.png`, `.jpg`).
2. **`metadata.csv`** with at least:

   - `file_name` — path relative to the dataset root (often just the filename).
   - `text` — caption (or another column if you set `--caption_column`).

This matches the typical output of `picture_caption.py`. Empty captions are not allowed for every row unless you rely on `--instance_prompt` as a fallback where the training script supports it.

---

## Captioning (`picture_caption.py`)

Use this script to generate captions and a `metadata.csv` aligned with your images. Refer to its CLI (`python picture_caption.py --help`) for model paths, batch size, and column names. Keep the same caption column name in training (`--caption_column`, default `text`).

Captioning uses the DashScope API and needs extra packages not listed in `requirements.txt`:

```bash
pip install openai pillow tqdm
```

---

## Training

### Minimal example (after editing paths inside the script)

```bash
chmod +x train.sh
./train.sh
```

Or invoke Python directly:

```bash
accelerate launch train_dreambooth_oft_flux2.py \
  --pretrained_model_name_or_path /path/to/flux2 \
  --dataset_name=imagefolder \
  --dataset_data_dir /path/to/dataset \
  --instance_prompt "your trigger phrase" \
  --output_dir ./output/run1 \
  --resolution 1024 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --max_train_steps 2000 \
  --boft_block_size 8 \
  --boft_block_num 0 \
  --mixed_precision bf16 \
  --gradient_checkpointing
```

### BOFT configuration

- **`--boft_block_size` / `--boft_block_num`**: PEFT allows **exactly one** of these to be non-zero; the other is inferred so that `in_features` is partitioned correctly. **Larger `boft_block_size` generally yields more adapter parameters per layer** (for fixed `in_features`), so checkpoint files grow with block size—not shrink.
- **`--boft_train_ffn`**: When using default layer targets (no custom `--boft_layers`), also attach BOFT to feed-forward `linear_in` / `linear_out`. **Much higher VRAM**; off by default.
- **`--boft_layers`**: Comma-separated submodule name suffixes for PEFT matching. Default targets Flux2 joint + parallel attention and text cross-projections. If you include `to_out`, joint-block **`nn.ModuleList` wrappers are excluded** automatically so only `Linear` modules receive BOFT (PEFT BOFT does not support `ModuleList`).

### Useful training flags

| Flag | Purpose |
|------|---------|
| `--cache_latents` | Pre-encode images with VAE; saves compute, uses more disk/RAM for caches |
| `--checkpointing_steps N` | Save training state every N steps |
| `--validation_prompt "..."` | Enable validation sampling (see multi-GPU note below) |
| `--distributed_timeout_minutes M` | Extends NCCL/process-group timeout (default in Accelerate for CUDA is 10 minutes; long validation on rank 0 can exceed it) |
| `--stagger_model_load_seconds S` | Per-rank delay when loading large sharded checkpoints (reduces CPU RAM spikes) |
| `--gradient_checkpointing` | Trade speed for lower activation memory |

Full argument list: `python train_dreambooth_oft_flux2.py --help`.

---

## Multi-GPU notes

- Use `accelerate launch` (or `torchrun` with a matching Accelerate config).
- **Validation**: baseline / periodic validation often runs only on the main process while other ranks wait at `accelerator.wait_for_everyone()`. Slow Flux2 sampling can exceed the **default 10-minute** collective timeout; raise **`--distributed_timeout_minutes`** (e.g. 120) if you see NCCL `ALLREDUCE` watchdog timeouts.
- **`--ddp_broadcast_buffers`**: Optional; default is usually off large buffer broadcast for performance.

---

## Outputs

- **Checkpoints** under `--output_dir` (subfolders `checkpoint-*` when `--checkpointing_steps` is set).
- BOFT adapter weights are saved in a Diffusers/PEFT-compatible form (e.g. for use with `Flux2Pipeline` and adapter loading APIs—see upstream Diffusers docs for the exact `load_lora_weights` / PEFT integration for your version).
- Optional **`training.log`** when `--training_log_file` is set.
- Validation images may be written under `output_dir/validation/...` when configured.

## Example shell script

`train.sh` is a **template**: edit `DATASET_DIR`, `OUTPUT_DIR`, `MODEL_NAME`, prompts, and hyperparameters at the top, then run it (Git Bash / WSL on Windows).

---

## Troubleshooting

| Symptom | Things to try |
|---------|----------------|
| CUDA OOM | Smaller `--train_batch_size`, higher `--gradient_accumulation_steps`, `--gradient_checkpointing`, `--cache_latents`, avoid `--boft_train_ffn`, smaller `boft_block_size` (fewer adapter params) |
| CPU RAM OOM loading shards | Increase `--stagger_model_load_seconds` |
| NCCL timeout during validation | Increase `--distributed_timeout_minutes`; reduce `--num_validation_images` or use `--skip_baseline_validation` |
| Adapter smaller than expected | Check `boft_block_size`, whether you use custom `--boft_layers` omitting parallel blocks, and that training finished / you compare the same step |

---

## License and third-party models

This repository includes a `LICENSE` file (Apache License 2.0) consistent with the header in `train_dreambooth_oft_flux2.py`. `picture_caption.py` is separate helper code; if you redistribute it, ensure compatibility with your chosen license.

Respect the **FLUX.2**, **Diffusers**, **PEFT**, and any captioning / API provider terms. Using Hugging Face Hub datasets may require `pip install datasets` (see training script error message when that path is used).

---

## Citation

If you use BOFT in publications, cite the original paper (*Parameter-Efficient Orthogonal Finetuning via Butterfly Factorization*, ICLR 2024) and the PEFT / Diffusers libraries as appropriate.
