import os

import pandas as pd
from miniopy_async import Minio

from core.config import MINIO_ADDRESS, MINIO_ACCESSKEY, MINIO_SECRETKEY


def create_minio_client() -> Minio:
    return Minio(
        MINIO_ADDRESS,
        access_key=MINIO_ACCESSKEY,
        secret_key=MINIO_SECRETKEY,
        secure=False,
    )


def load_csv_work_items(processed: set[str]) -> list[tuple[int, str]]:
    """Load image work items from all CSVs in data_source/, excluding already-processed paths."""
    csv_files = [os.path.join("data_source", f) for f in os.listdir("data_source") if f.endswith(".csv")]
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

    from core.config import logger
    logger.info("Loaded %d rows from %d CSV files", len(df), len(csv_files))

    work_items = []
    for _, row in df.iterrows():
        obj_id = row["obj_id"]
        for img_path in str(row["img_path_list"]).split(";"):
            img_path = img_path.strip()
            if img_path and img_path not in processed:
                work_items.append((obj_id, img_path))

    return work_items
