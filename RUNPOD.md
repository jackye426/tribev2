# RunPod / cloud GPU setup (SSH workflow)

This repo is a Python package (`tribev2`) that can run inference on **video / audio / text** and produce predicted fMRI responses.

These notes assume a typical RunPod GPU template (Ubuntu + CUDA drivers) where you SSH into the pod.

## 0) Recommended folder layout on the pod

- Put the repo somewhere like: `/workspace/tribev2`
- Use persistent storage for caches + checkpoints, e.g.:
  - `/workspace/cache` (HF + feature cache)
  - `/workspace/checkpoints/tribev2` (contains `config.yaml` + `best.ckpt`)

## 1) One-time machine bootstrap (system packages + Python venv)

From the repo root (`/workspace/tribev2`):

```bash
bash scripts/runpod_bootstrap.sh
```

What it does:
- Installs `ffmpeg` (needed for audio extraction and `ffprobe` metadata).
- Creates a local venv at `.venv/`
- Installs this package editable (`pip install -e .`)
- Installs `uv` (needed because WhisperX is invoked via `uvx whisperx` for transcription)

## 2) Put weights on the pod

You need a **checkpoint folder** containing:
- `config.yaml`
- `best.ckpt` (or another checkpoint file name you pass via `--checkpoint-name`)

Common options:
- Download the checkpoint artifacts from Hugging Face on the pod.
- Or `scp`/`rsync` your local checkpoint folder to `/workspace/checkpoints/tribev2`.

## 3) Run inference (CLI)

### Single file

```bash
source .venv/bin/activate

python scripts/run_local_tribev2.py \
  --checkpoint-dir /workspace/checkpoints/tribev2 \
  --cache-folder /workspace/cache/tribev2-features \
  --device cuda \
  --video /workspace/videos/example.mp4
```

### Batch a folder of videos

```bash
source .venv/bin/activate

python scripts/run_batch_videos.py \
  --checkpoint-dir /workspace/checkpoints/tribev2 \
  --cache-folder /workspace/cache/tribev2-features \
  --device cuda \
  --videos-dir /workspace/videos \
  --out-dir /workspace/outputs/tribev2
```

### If you want to skip transcription (fewer deps, faster)

Add `--no-transcribe` (this avoids invoking WhisperX via `uvx`):

```bash
python scripts/run_batch_videos.py \
  --checkpoint-dir /workspace/checkpoints/tribev2 \
  --cache-folder /workspace/cache/tribev2-features \
  --device cuda \
  --no-transcribe \
  --videos-dir /workspace/videos \
  --out-dir /workspace/outputs/tribev2
```

## 4) Notes / troubleshooting

- **ffmpeg missing**: if you see errors about audio extraction or `ffprobe`, re-run `scripts/runpod_bootstrap.sh` or install `ffmpeg`.
- **WhisperX**:
  - This repo runs WhisperX via `uvx whisperx ...` (see `tribev2/eventstransforms.py`).
  - If you don’t need word-level timing, use `--no-transcribe`.
- **Caching**:
  - Feature extraction is cached under `--cache-folder`.
  - Hugging Face downloads can be pointed at persistent storage by exporting `HF_HOME=/workspace/cache/hf`.

