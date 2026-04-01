import itertools
import json

import cv2
import gradio as gr
import numpy as np
from openai import OpenAI

from core.config import VLM_BASE_URLS, VLM_MODEL, VLM_TIMEOUT
from core.qrcode import detect_qrcode
from core.vlm import build_system_prompt, encode_image_array, parse_vlm_response


def load_vlm_prompt() -> str:
    with open("cosmetic_attribute_extraction_schema.json") as f:
        schema = json.load(f)
    with open("cosmetic_attribute_extraction_example.json") as f:
        examples = json.load(f)["examples"]
    return build_system_prompt(schema, examples)


_vlm_clients = [OpenAI(base_url=url, api_key="not-needed") for url in VLM_BASE_URLS]
_vlm_client_cycle = itertools.cycle(_vlm_clients)


def call_vlm(img: np.ndarray, system_prompt: str) -> dict | None:
    data_url = encode_image_array(img)
    client = next(_vlm_client_cycle)

    with open("cosmetic_attribute_extraction_schema.json") as f:
        schema = json.load(f)

    completion = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": "Analyze this cosmetic product image and extract attributes."},
            ]},
        ],
        max_tokens=8096,
        temperature=0.1,
        timeout=VLM_TIMEOUT,
        extra_body={"guided_json": schema},
    )

    raw_text = completion.choices[0].message.content or ""
    return parse_vlm_response(raw_text)


# Pre-load VLM system prompt
SYSTEM_PROMPT = load_vlm_prompt()


def analyze_image(img: np.ndarray | None):
    if img is None:
        return "No image provided.", "{}"

    # Convert RGB (Gradio) to BGR (OpenCV)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # QR code detection
    qr_texts = detect_qrcode(img_bgr)
    if qr_texts:
        qr_result = "\n".join(f"- {t}" for t in qr_texts)
    else:
        qr_result = "No QR code detected."

    # VLM extraction
    vlm_result = call_vlm(img_bgr, SYSTEM_PROMPT)
    if vlm_result:
        vlm_json = json.dumps(vlm_result, indent=2, ensure_ascii=False)
    else:
        vlm_json = '{"error": "VLM failed to return valid JSON"}'

    return qr_result, vlm_json


with gr.Blocks(title="Cosmetic Image Analyzer", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Cosmetic Image Analyzer")
    gr.Markdown("Upload a cosmetic product image to detect QR codes and extract product attributes via VLM.")

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(label="Input Image", type="numpy")
            analyze_btn = gr.Button("Analyze", variant="primary", size="lg")

        with gr.Column(scale=1):
            qr_output = gr.Textbox(label="QR Code Result", lines=3)
            vlm_output = gr.Code(label="VLM Attribute Extraction", language="json", lines=25)

    analyze_btn.click(
        fn=analyze_image,
        inputs=[image_input],
        outputs=[qr_output, vlm_output],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
