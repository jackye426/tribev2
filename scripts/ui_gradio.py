import argparse
import tempfile
from pathlib import Path

import numpy as np


def build_app(checkpoint_dir: Path, checkpoint_name: str, cache_folder: str | None, device: str):
    import gradio as gr

    from tribev2 import TribeModel

    model = TribeModel.from_pretrained(
        checkpoint_dir=checkpoint_dir,
        checkpoint_name=checkpoint_name,
        cache_folder=cache_folder,
        device=device,
    )

    def run(file_obj, input_type: str):
        if file_obj is None:
            return "No file provided.", None

        path = Path(file_obj)
        if input_type == "video":
            events = model.get_events_dataframe(video_path=str(path))
        elif input_type == "audio":
            events = model.get_events_dataframe(audio_path=str(path))
        else:
            events = model.get_events_dataframe(text_path=str(path))

        preds, segments = model.predict(events)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".npy") as tmp:
            np.save(tmp.name, preds)
            out_path = tmp.name

        info = (
            f"preds.shape={preds.shape}\n"
            f"n_segments={len(segments)}\n"
            f"saved={out_path}"
        )
        return info, out_path

    with gr.Blocks(title="TRIBE v2 (local)") as demo:
        gr.Markdown(
            "## TRIBE v2 (local)\n"
            "Upload a video/audio/text file and run inference using a local checkpoint folder."
        )
        with gr.Row():
            input_type = gr.Radio(
                choices=["video", "audio", "text"],
                value="video",
                label="Input type",
            )
        file_in = gr.File(label="Input file", type="filepath")
        run_btn = gr.Button("Run")
        info = gr.Textbox(label="Output", lines=6)
        preds_file = gr.File(label="Predictions (.npy)", interactive=False)

        run_btn.click(fn=run, inputs=[file_in, input_type], outputs=[info, preds_file])

    return demo


def main() -> None:
    p = argparse.ArgumentParser(description="Local interactive UI for TRIBE v2 (Gradio).")
    p.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Folder containing config.yaml and best.ckpt (downloaded from HF).",
    )
    p.add_argument("--checkpoint-name", default="best.ckpt")
    p.add_argument("--cache-folder", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    app = build_app(
        checkpoint_dir=Path(args.checkpoint_dir),
        checkpoint_name=args.checkpoint_name,
        cache_folder=args.cache_folder,
        device=args.device,
    )
    app.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()

