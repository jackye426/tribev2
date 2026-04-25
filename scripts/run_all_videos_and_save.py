import argparse
import json
import time
from pathlib import Path

import numpy as np

from tribev2 import TribeModel


def main() -> None:
    p = argparse.ArgumentParser(description="Run TRIBE v2 on all .mp4 in a folder.")
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--checkpoint-name", default="best.ckpt")
    p.add_argument("--videos-dir", required=True)
    p.add_argument("--cache-folder", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--transcribe", action="store_true", help="Enable WhisperX transcription.")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--video-num-frames", type=int, default=8, help="Override video encoder frames (lower saves VRAM).")
    p.add_argument("--video-max-imsize", type=int, default=256, help="Override max image size for video frames (lower saves VRAM).")
    p.add_argument("--video-frequency", type=float, default=0.2, help="Video feature sampling frequency (Hz). Lower is faster.")
    p.add_argument("--audio-frequency", type=float, default=0.2, help="Audio feature sampling frequency (Hz). Lower is faster.")
    args = p.parse_args()

    videos_dir = Path(args.videos_dir)
    vids = sorted(videos_dir.glob("*.mp4"))
    if not vids:
        raise SystemExit(f"No .mp4 files found in {videos_dir}")

    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / f"videos_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = TribeModel.from_pretrained(
        checkpoint_dir=Path(args.checkpoint_dir),
        checkpoint_name=args.checkpoint_name,
        cache_folder=args.cache_folder,
        device=args.device,
        config_update={
            # Defaults in the released config are tuned for large GPUs.
            # These overrides make inference feasible on 6GB GPUs.
            "data.image_feature.num_frames": args.video_num_frames,
            "data.image_feature.max_imsize": args.video_max_imsize,
            "data.image_feature.frequency": args.video_frequency,
            "data.audio_feature.frequency": args.audio_frequency,
            # Disable exca caching on Windows (inflight uses os.kill, not supported).
            "data.text_feature.infra.folder": None,
            "data.text_feature.infra.cluster": None,
            "data.audio_feature.infra.folder": None,
            "data.audio_feature.infra.cluster": None,
            "data.image_feature.infra.folder": None,
            "data.image_feature.infra.cluster": None,
        },
    )

    summary = []
    for v in vids:
        print(f"=== {v.name}")
        events = model.get_events_dataframe(video_path=str(v), transcribe=args.transcribe)
        preds, segments = model.predict(events)
        preds_path = out_dir / f"{v.stem}.preds.npy"
        np.save(preds_path, preds)
        meta = {
            "video": str(v.resolve()),
            "preds_shape": list(preds.shape),
            "n_segments": len(segments),
            "preds_npy": str(preds_path.resolve()),
        }
        (out_dir / f"{v.stem}.meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        summary.append(meta)
        print(f"preds={preds.shape}  segments={len(segments)}")

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"WROTE {out_dir.resolve()}")


if __name__ == "__main__":
    main()

