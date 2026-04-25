import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from tribev2 import TribeModel


def main() -> None:
    p = argparse.ArgumentParser(description="Run TRIBE v2 inference on a folder of videos.")
    p.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Folder containing config.yaml and best.ckpt (downloaded from HF).",
    )
    p.add_argument("--checkpoint-name", default="best.ckpt")
    p.add_argument(
        "--videos-dir",
        required=True,
        help="Folder containing video files.",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output folder. Default: <repo>/runs/<timestamp>.",
    )
    p.add_argument("--cache-folder", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--no-transcribe",
        action="store_true",
        help="Skip WhisperX transcription (faster, fewer dependencies).",
    )
    args = p.parse_args()

    videos_dir = Path(args.videos_dir)
    if not videos_dir.exists():
        raise SystemExit(f"videos-dir does not exist: {videos_dir}")

    if args.out_dir is None:
        out_dir = Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    else:
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_paths = []
    for ext in (".mp4", ".mkv", ".avi", ".mov", ".webm"):
        video_paths.extend(sorted(videos_dir.rglob(f"*{ext}")))
        video_paths.extend(sorted(videos_dir.rglob(f"*{ext.upper()}")))
    video_paths = sorted({p.resolve() for p in video_paths})

    if not video_paths:
        raise SystemExit(f"No videos found under: {videos_dir}")

    model = TribeModel.from_pretrained(
        checkpoint_dir=Path(args.checkpoint_dir),
        checkpoint_name=args.checkpoint_name,
        cache_folder=args.cache_folder,
        device=args.device,
    )

    summary = {
        "checkpoint_dir": str(Path(args.checkpoint_dir).resolve()),
        "checkpoint_name": args.checkpoint_name,
        "videos_dir": str(videos_dir.resolve()),
        "device": args.device,
        "n_videos": len(video_paths),
        "videos": [],
    }

    for vp in video_paths:
        stem = vp.stem.replace(" ", "_")
        preds_path = out_dir / f"{stem}.preds.npy"
        meta_path = out_dir / f"{stem}.meta.json"

        events = model.get_events_dataframe(
            video_path=str(vp), transcribe=not args.no_transcribe
        )
        preds, segments = model.predict(events)
        np.save(preds_path, preds)

        meta = {
            "video_path": str(vp),
            "preds_shape": list(preds.shape),
            "n_segments": len(segments),
            "preds_npy": str(preds_path),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary["videos"].append(meta)

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

