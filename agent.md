# br-qrcode

Batch QR code detection pipeline for product images stored in MinIO.

## What it does

Reads a CSV of Taobao product IDs and image paths, downloads each image from MinIO, runs QR code detection (WeChat QRCode detector via OpenCV), and stores results in a local DuckDB database. Supports resume — already-processed images are skipped on restart.

## Architecture

Single-file async pipeline (`main.py`):

1. **Input**: `taobao_objid_images.csv` — columns: `obj_id`, `detail_url`, `img_path_list` (semicolon-separated image paths)
2. **Storage**: MinIO (`cosmetics-data` bucket) for images, DuckDB (`qrcode_results.db`) for results
3. **Concurrency**: `asyncio` event loop with `asyncio.Semaphore(MAX_WORKERS)` for concurrency control
4. **I/O**: `miniopy-async` (async MinIO client over aiohttp)
5. **CPU-bound detection**: Offloaded to threads via `asyncio.to_thread()` with per-thread `WeChatQRCode` detectors (`threading.local()`)
6. **Timeouts**: Fetch timeout (3s), detect timeout (10s), outer safety-net timeout (10s)
7. **Image preprocessing**: Large images resized to max 1536px before detection to prevent hangs
8. **Batch writes**: Results flushed to DuckDB every 500 rows

## Key files

```
main.py                    # Entire pipeline
models/                    # WeChatQRCode model files (prototxt + caffemodel)
  detect.prototxt
  detect.caffemodel
  sr.prototxt
  sr.caffemodel
taobao_objid_images.csv    # Input data
qrcode_results.db          # DuckDB output (auto-created)
.env                       # MinIO credentials (MINIO_ADDRESS, MINIO_ACCESSKEY, MINIO_SECRETKEY)
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `MINIO_ADDRESS` | (required) | MinIO endpoint (http:// prefix stripped automatically) |
| `MINIO_ACCESSKEY` | (required) | MinIO access key |
| `MINIO_SECRETKEY` | (required) | MinIO secret key |
| `MAX_WORKERS` | `16` | Max concurrent image downloads/detections |

## Running

```bash
uv run main.py
```

## DB schema

```sql
CREATE TABLE qrcode_results (
    obj_id BIGINT,
    img_path VARCHAR,
    qrcode_result VARCHAR,   -- semicolon-joined QR texts, or NULL if none found
    inserted_at TIMESTAMP,
    PRIMARY KEY (obj_id, img_path)
)
```

## Known behaviors

- Images that cause `detectAndDecode` to exceed `DETECT_TIMEOUT` (10s) are skipped and logged as `SKIP detect timeout`
- Large/complex images with grid-like textures are the main cause of slow detection
- The WeChatQRCode super-resolution model adds overhead; `MAX_DIM=1536` resize cap mitigates this
- DuckDB uses `INSERT OR IGNORE` so re-runs are safe (idempotent)
