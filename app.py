"""Gradio app: upload an aerial image, get the predicted UC Merced land-use class.

Run:  python app.py            (reads models.json)
      python app.py --share    (public link for demos)
"""

import argparse
from pathlib import Path

import gradio as gr

from landuse.model import Classifier, load_specs

ROOT = Path(__file__).parent


def build_app(config_path: Path) -> gr.Blocks:
    specs = [s for s in load_specs(config_path) if Path(s.path).exists()]
    if not specs:
        raise SystemExit(
            f"No weight files found. Put the .pth files where {config_path.name} "
            "points (see weights/README.md)."
        )
    classifiers = {s.name: Classifier(s) for s in specs}
    names = list(classifiers)

    def classify(image, model_name):
        if image is None:
            return None
        return classifiers[model_name].predict(image, top_k=3)

    with gr.Blocks(title="LotSignal – Land Use Classifier") as demo:
        gr.Markdown(
            "# LotSignal – Land Use Classifier\n"
            "Upload an overhead/aerial image (works best with ~1 ft/pixel imagery "
            "like UC Merced). The model predicts one of 21 land-use classes."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Aerial image")
                model_name = gr.Dropdown(names, value=names[0], label="Model")
                button = gr.Button("Classify", variant="primary")
            with gr.Column():
                result = gr.Label(num_top_classes=3, label="Top-3 predictions")
        button.click(classify, [image, model_name], result)
        image.change(classify, [image, model_name], result)
        model_name.change(classify, [image, model_name], result)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "models.json", type=Path)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    build_app(args.config).launch(share=args.share)
