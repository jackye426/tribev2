import argparse
from pathlib import Path

from tribev2 import TribeModel


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run TRIBE v2 inference from a local checkpoint folder."
    )
    p.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Folder containing config.yaml and best.ckpt (or other checkpoint name).",
    )
    p.add_argument(
        "--checkpoint-name",
        default="best.ckpt",
        help="Checkpoint filename inside checkpoint-dir (default: best.ckpt).",
    )
    p.add_argument(
        "--cache-folder",
        default=None,
        help="Feature cache folder (optional). If omitted, uses the library default.",
    )
    p.add_argument(
        "--device",
        default="auto",
        help='Torch device: "auto", "cpu", or "cuda" (default: auto).',
    )
    p.add_argument(
        "--no-transcribe",
        action="store_true",
        help="Skip WhisperX transcription (faster, fewer dependencies).",
    )

    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--video", help="Path to a video file (e.g. .mp4).")
    g.add_argument("--audio", help="Path to an audio file (e.g. .wav/.mp3).")
    g.add_argument("--text", help="Path to a .txt file.")

    args = p.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        raise SystemExit(f"checkpoint-dir does not exist: {checkpoint_dir}")

    model = TribeModel.from_pretrained(
        checkpoint_dir=checkpoint_dir,
        checkpoint_name=args.checkpoint_name,
        cache_folder=args.cache_folder,
        device=args.device,
    )

    if args.video:
        events = model.get_events_dataframe(video_path=args.video, transcribe=not args.no_transcribe)
    elif args.audio:
        events = model.get_events_dataframe(audio_path=args.audio, transcribe=not args.no_transcribe)
    else:
        events = model.get_events_dataframe(text_path=args.text)

    preds, segments = model.predict(events)
    print(f"preds.shape={preds.shape}  n_segments={len(segments)}")


if __name__ == "__main__":
    main()

