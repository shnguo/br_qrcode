import asyncio
import json
import logging
from datetime import datetime, timezone

import cv2
import duckdb
import numpy as np
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

from core.config import (
    BUCKET, DB_BATCH_SIZE, DETECT_TIMEOUT, FETCH_TIMEOUT,
    MAX_VLM_WORKERS, MAX_WORKERS, VLM_BASE_URLS, VLM_MODEL, VLM_TIMEOUT,
)
from core.data import create_minio_client, load_csv_work_items
from core.qrcode import detect_qrcode
from core.vlm import build_system_prompt, encode_image_bytes, parse_vlm_response

from miniopy_async import Minio
from openai import AsyncOpenAI

logger = logging.getLogger("br_qrcode")


async def process_image(
    client: Minio, semaphore: asyncio.Semaphore, obj_id: int, img_path: str,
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

    client = create_minio_client()
    work_items = load_csv_work_items(processed)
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


## ── VLM cosmetic attribute extraction ────────────────────────────────


class VLMLoadBalancer:
    """Least-connections load balancer for VLM endpoints."""

    def __init__(self, base_urls: list[str]):
        self._clients = [
            AsyncOpenAI(base_url=url, api_key="not-needed") for url in base_urls
        ]
        self._inflight = [0] * len(self._clients)
        self._lock = asyncio.Lock()

    async def acquire(self) -> tuple[int, AsyncOpenAI]:
        async with self._lock:
            idx = min(range(len(self._inflight)), key=lambda i: self._inflight[i])
            self._inflight[idx] += 1
            return idx, self._clients[idx]

    async def release(self, idx: int):
        async with self._lock:
            self._inflight[idx] -= 1

    def stats(self) -> list[int]:
        return list(self._inflight)


async def fetch_and_encode(
    minio_client: Minio, fetch_semaphore: asyncio.Semaphore,
    obj_id: int, img_path: str,
) -> tuple[int, str, str] | None:
    """Fetch image from MinIO and encode to data URL (no VLM semaphore needed)."""
    async with fetch_semaphore:
        try:
            response = await asyncio.wait_for(
                minio_client.get_object(BUCKET, img_path), timeout=FETCH_TIMEOUT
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

        data_url = await asyncio.to_thread(encode_image_bytes, img_data, img_path)
        return obj_id, img_path, data_url


async def call_vlm(
    lb: VLMLoadBalancer,
    semaphore: asyncio.Semaphore,
    system_prompt: str,
    schema: dict,
    obj_id: int,
    img_path: str,
    data_url: str,
) -> tuple | None:
    """Send a prepared image to VLM using least-connections routing."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": f"Analyze this cosmetic product image and extract attributes. image_id: {img_path}"},
        ]},
    ]

    async with semaphore:
        idx, client = await lb.acquire()
        try:
            completion = await asyncio.wait_for(
                client.chat.completions.create(
                    model=VLM_MODEL,
                    messages=messages,
                    max_tokens=8096,
                    temperature=0.1,
                    extra_body={"guided_json": schema},
                ),
                timeout=VLM_TIMEOUT,
            )
        except TimeoutError:
            logger.warning("SKIP vlm timeout  obj_id=%s path=%s", obj_id, img_path)
            return None
        except Exception as e:
            logger.warning("SKIP vlm error  obj_id=%s path=%s error=%s", obj_id, img_path, e)
            return None
        finally:
            await lb.release(idx)

    raw_text = completion.choices[0].message.content or ""
    result = parse_vlm_response(raw_text)

    if result is None:
        logger.warning("SKIP no valid json  obj_id=%s path=%s raw=%s", obj_id, img_path, raw_text[:200])
        with open("vlm_failed_responses.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "obj_id": obj_id, "img_path": img_path,
                "raw_text": raw_text,
            }, ensure_ascii=False) + "\n")
        return None

    meta = result.get("extraction_meta", {})
    container = result.get("product_container", {})

    logger.info(
        "VLM done  obj_id=%s path=%s confidence=%s",
        obj_id, img_path, meta.get("overall_confidence"),
    )

    return (
        obj_id,
        img_path,
        json.dumps(result, ensure_ascii=False),
        meta.get("image_usable"),
        meta.get("overall_confidence"),
        container.get("container_type"),
        container.get("primary_material"),
        datetime.now(timezone.utc),
    )


async def process_image_vlm(
    minio_client: Minio,
    fetch_semaphore: asyncio.Semaphore,
    lb: VLMLoadBalancer,
    vlm_semaphore: asyncio.Semaphore,
    system_prompt: str,
    schema: dict,
    obj_id: int,
    img_path: str,
) -> tuple | None:
    """Fetch, encode, then call VLM — fetch/encode runs outside the VLM semaphore."""
    fetched = await fetch_and_encode(minio_client, fetch_semaphore, obj_id, img_path)
    if fetched is None:
        return None
    _, _, data_url = fetched
    return await call_vlm(lb, vlm_semaphore, system_prompt, schema, obj_id, img_path, data_url)


async def main_vlm():
    # Load schema and examples
    with open("cosmetic_attribute_extraction_schema.json") as f:
        schema = json.load(f)
    with open("cosmetic_attribute_extraction_example.json") as f:
        examples = json.load(f)["examples"]

    system_prompt = build_system_prompt(schema, examples)

    # Clients
    minio_client = create_minio_client()
    lb = VLMLoadBalancer(VLM_BASE_URLS)
    logger.info("VLM endpoints: %s", VLM_BASE_URLS)

    # Database
    vlm_con = duckdb.connect("vlm_results.db")
    vlm_con.execute("""
        CREATE TABLE IF NOT EXISTS vlm_extraction_results (
            obj_id              BIGINT,
            img_path            VARCHAR,
            result_json         VARCHAR,
            image_usable        BOOLEAN,
            overall_confidence  VARCHAR,
            container_type      VARCHAR,
            primary_material    VARCHAR,
            inserted_at         TIMESTAMP,
            PRIMARY KEY (obj_id, img_path)
        )
    """)

    processed = set(
        row[0] for row in vlm_con.execute("SELECT img_path FROM vlm_extraction_results").fetchall()
    )
    logger.info("Already processed (VLM): %d images", len(processed))

    def flush_vlm_batch(rows: list[tuple]):
        if not rows:
            return
        vlm_con.executemany(
            "INSERT OR IGNORE INTO vlm_extraction_results VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows
        )

    work_items = load_csv_work_items(processed)
    logger.info("Images to process (VLM): %d", len(work_items))

    fetch_semaphore = asyncio.Semaphore(MAX_WORKERS)
    vlm_semaphore = asyncio.Semaphore(MAX_VLM_WORKERS)
    batch: list[tuple] = []

    with Progress(SpinnerColumn(), *Progress.get_default_columns(), TimeElapsedColumn()) as progress:
        ptask = progress.add_task("VLM Extraction", total=len(work_items))

        tasks = [
            process_image_vlm(minio_client, fetch_semaphore, lb, vlm_semaphore, system_prompt, schema, oid, path)
            for oid, path in work_items
        ]

        for coro in asyncio.as_completed(tasks):
            try:
                result = await asyncio.wait_for(coro, timeout=VLM_TIMEOUT + 30)
            except TimeoutError:
                logger.warning("SKIP outer timeout")
                progress.advance(ptask)
                continue
            except Exception as e:
                logger.warning("SKIP error: %s", e)
                progress.advance(ptask)
                continue
            if result is not None:
                batch.append(result)
                if len(batch) >= DB_BATCH_SIZE:
                    flush_vlm_batch(batch)
                    batch.clear()
            progress.advance(ptask)

    flush_vlm_batch(batch)
    await minio_client.close_session()
    vlm_con.close()
    logger.info("VLM extraction done.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "vlm":
        asyncio.run(main_vlm())
    else:
        asyncio.run(main())
