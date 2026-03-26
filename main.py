import asyncio
import logging
import os
import threading
from datetime import datetime, timezone

import cv2
import duckdb
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from miniopy_async import Minio
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(show_path=False)],
)
logger = logging.getLogger(__name__)

MINIO_ADDRESS = os.getenv("MINIO_ADDRESS", "").replace("http://", "").replace("https://", "")
MINIO_ACCESSKEY = os.getenv("MINIO_ACCESSKEY")
MINIO_SECRETKEY = os.getenv("MINIO_SECRETKEY")
BUCKET = "cosmetics-data"
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "16"))
DB_BATCH_SIZE = 500
FETCH_TIMEOUT = 3
DETECT_TIMEOUT = 10

DETECTOR_PROTOS = (
    "models/detect.prototxt", "models/detect.caffemodel",
    "models/sr.prototxt", "models/sr.caffemodel",
)

# Per-thread detectors for asyncio.to_thread's default executor
_thread_local = threading.local()

MAX_DIM = 1536

def detect_qrcode(img):
    """CPU-bound QR detection — runs in executor thread."""
    if not hasattr(_thread_local, "detector"):
        _thread_local.detector = cv2.wechat_qrcode_WeChatQRCode(*DETECTOR_PROTOS)
    h, w = img.shape[:2]
    if max(h, w) > MAX_DIM:
        scale = MAX_DIM / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    decoded_texts, _ = _thread_local.detector.detectAndDecode(img)
    return decoded_texts


con = duckdb.connect("qrcode_results.db")
con.execute("""
    CREATE TABLE IF NOT EXISTS qrcode_results (
        obj_id BIGINT,
        img_path VARCHAR,
        qrcode_result VARCHAR,
        inserted_at TIMESTAMP,
        PRIMARY KEY (obj_id, img_path)
    )
""")

processed = set(
    row[0] for row in con.execute("SELECT img_path FROM qrcode_results").fetchall()
)
logger.info("Already processed: %d images", len(processed))


def flush_batch(rows: list[tuple]):
    if not rows:
        return
    con.executemany(
        "INSERT OR IGNORE INTO qrcode_results VALUES (?, ?, ?, ?)", rows
    )


async def process_image(
    client: Minio, semaphore: asyncio.Semaphore, obj_id: int, img_path: str
) -> tuple | None:
    async with semaphore:
        try:
            response = await asyncio.wait_for(
                client.get_object(BUCKET, img_path), timeout=FETCH_TIMEOUT
            )
            try:
                img_data = await asyncio.wait_for(response.read(), timeout=FETCH_TIMEOUT)
            finally:
                response.close()
        except TimeoutError:
            logger.warning("SKIP fetch timeout  obj_id=%s path=%s", obj_id, img_path)
            return None
        except Exception as e:
            logger.warning("SKIP fetch error  obj_id=%s path=%s error=%s", obj_id, img_path, e)
            return None

        img_array = np.frombuffer(img_data, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            logger.warning("SKIP decode obj_id=%s path=%s", obj_id, img_path)
            return None

        try:
            decoded_texts = await asyncio.wait_for(
                asyncio.to_thread(detect_qrcode, img), timeout=DETECT_TIMEOUT
            )
        except TimeoutError:
            logger.warning("SKIP detect timeout  obj_id=%s path=%s", obj_id, img_path)
            return None

        if decoded_texts:
            qrcode_result = ";".join(decoded_texts)
            logger.info("QR found  obj_id=%s path=%s result=%s", obj_id, img_path, qrcode_result)
        else:
            qrcode_result = None

        return (obj_id, img_path, qrcode_result, datetime.now(timezone.utc))


async def main():
    client = Minio(
        MINIO_ADDRESS,
        access_key=MINIO_ACCESSKEY,
        secret_key=MINIO_SECRETKEY,
        secure=False,
    )

    csv_files = [os.path.join("data_source", f) for f in os.listdir("data_source") if f.endswith(".csv")]
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    logger.info("Loaded %d rows from %d CSV files", len(df), len(csv_files))

    work_items = []
    for _, row in df.iterrows():
        obj_id = row["obj_id"]
        for img_path in str(row["img_path_list"]).split(";"):
            img_path = img_path.strip()
            if img_path and img_path not in processed:
                work_items.append((obj_id, img_path))

    logger.info("Images to process: %d", len(work_items))

    semaphore = asyncio.Semaphore(MAX_WORKERS)
    batch: list[tuple] = []

    with Progress(SpinnerColumn(), *Progress.get_default_columns(), TimeElapsedColumn()) as progress:
        ptask = progress.add_task("Processing", total=len(work_items))

        tasks = [process_image(client, semaphore, oid, path) for oid, path in work_items]

        for coro in asyncio.as_completed(tasks):
            try:
                result = await asyncio.wait_for(coro, timeout=10)
            except TimeoutError:
                logger.warning("SKIP timeout")
                progress.advance(ptask)
                continue
            except Exception as e:
                logger.warning("SKIP error: %s", e)
                progress.advance(ptask)
                continue
            if result is not None:
                batch.append(result)
                if len(batch) >= DB_BATCH_SIZE:
                    flush_batch(batch)
                    batch.clear()
            progress.advance(ptask)

    flush_batch(batch)
    await client.close_session()
    con.close()
    logger.info("Done.")


asyncio.run(main())
