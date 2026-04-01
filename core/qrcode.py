import threading

import cv2
import numpy as np

from core.config import DETECTOR_PROTOS, MAX_DIM

_thread_local = threading.local()


def get_detector():
    if not hasattr(_thread_local, "detector"):
        _thread_local.detector = cv2.wechat_qrcode_WeChatQRCode(*DETECTOR_PROTOS)
    return _thread_local.detector


def detect_qrcode(img: np.ndarray) -> list[str]:
    detector = get_detector()
    h, w = img.shape[:2]
    if max(h, w) > MAX_DIM:
        scale = MAX_DIM / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    decoded_texts, _ = detector.detectAndDecode(img)
    return list(decoded_texts) if decoded_texts else []
