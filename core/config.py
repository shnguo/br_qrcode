import logging
import os

from dotenv import load_dotenv
from rich.logging import RichHandler

load_dotenv()

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(show_path=False)],
)
logger = logging.getLogger("br_qrcode")

# MinIO
MINIO_ADDRESS = os.getenv("MINIO_ADDRESS", "").replace("http://", "").replace("https://", "")
MINIO_ACCESSKEY = os.getenv("MINIO_ACCESSKEY")
MINIO_SECRETKEY = os.getenv("MINIO_SECRETKEY")
BUCKET = "cosmetics-data"

# Concurrency
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "16"))
MAX_VLM_WORKERS = int(os.getenv("MAX_VLM_WORKERS", "4"))
DB_BATCH_SIZE = 50
FETCH_TIMEOUT = 3
DETECT_TIMEOUT = 10

# VLM
# Comma-separated list of VLM endpoints for load balancing
VLM_BASE_URLS = [
    url.strip()
    for url in os.getenv("VLM_BASE_URLS", os.getenv("VLM_BASE_URL", "http://localhost:8000/v1")).split(",")
    if url.strip()
]
VLM_MODEL = os.getenv("VLM_MODEL", "Qwen/Qwen3-VL-30B-A3B-Thinking")
VLM_TIMEOUT = int(os.getenv("VLM_TIMEOUT", "120"))

# QR detector model paths
DETECTOR_PROTOS = (
    "models/detect.prototxt", "models/detect.caffemodel",
    "models/sr.prototxt", "models/sr.caffemodel",
)
MAX_DIM = 1536
