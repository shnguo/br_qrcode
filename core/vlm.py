import base64
import json
import re

import cv2
import numpy as np


MAX_IMAGE_DIM = 1536


def _resize_if_needed(img_data: bytes, max_dim: int = MAX_IMAGE_DIM) -> bytes:
    """Resize image bytes so the longest side does not exceed max_dim."""
    img_array = np.frombuffer(img_data, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return img_data
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img_data
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


def encode_image_bytes(img_data: bytes, img_path: str = "") -> str:
    """Encode raw image bytes to a base64 data URL, resizing if larger than MAX_IMAGE_DIM."""
    img_data = _resize_if_needed(img_data)
    b64 = base64.b64encode(img_data).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def encode_image_array(img: np.ndarray) -> str:
    """Encode a BGR numpy array to a base64 JPEG data URL, resizing if needed."""
    h, w = img.shape[:2]
    if max(h, w) > MAX_IMAGE_DIM:
        scale = MAX_IMAGE_DIM / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", img)
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_system_prompt(schema: dict, examples: list[dict]) -> str:
    examples_text = "\n\n".join(json.dumps(ex, indent=2, ensure_ascii=False) for ex in examples)
    return f"""\
You are an expert cosmetic product image analyst. Your task is to analyze a given cosmetic product image and extract structured attribute information.

Extract the following categories:
1. **outer_packaging**: Material and surface finish of the retail packaging (box, gift box, shrink wrap, etc.), NOT the product container itself. If no outer packaging is visible, use "not_present" or "not_visible" accordingly.
2. **product_container**: Container type, material, and surface finish of the vessel that directly holds the product (bottle, tube, compact, jar, etc.).
3. **product_content**: Texture/form of the product contents and whether its color is visible.
4. **extraction_meta**: Overall quality assessment — whether the image is usable, confidence level, and which fields could not be determined.

Rules:
- If the image contains multiple products, select the one that is closest to the camera or has the highest clarity, and extract attributes for that product only.
- Output ONLY valid JSON conforming to the schema below. No extra text.
- Use the exact enum values defined in the schema.
- When an attribute cannot be determined from the image, use "not_visible". Do NOT guess.
- For composite materials, specify the secondary_material field.
- Set image_usable to false if the image is too blurry, occluded, or irrelevant for extraction.
- List all fields with "not_visible" values in information_gaps.

## JSON Schema

{json.dumps(schema, indent=2, ensure_ascii=False)}

## Output Examples

{examples_text}"""


def parse_vlm_response(raw_text: str) -> dict | None:
    """Strip thinking tags and extract JSON from VLM output."""
    # Handle thinking model output: strip everything up to and including </think>
    think_end = raw_text.rfind("</think>")
    if think_end != -1:
        cleaned = raw_text[think_end + len("</think>"):].strip()
    else:
        cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    # Try direct parse
    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        pass

    # Fenced JSON block
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except (json.JSONDecodeError, ValueError):
            pass

    # Bare braces
    json_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except (json.JSONDecodeError, ValueError):
            pass

    return None
