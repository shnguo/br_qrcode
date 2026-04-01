# br-qrcode

Batch QR code detection and VLM cosmetic attribute extraction pipeline for product images stored in MinIO.

## What it does

1. **QR Code Detection**: Reads CSVs of product IDs and image paths, downloads each image from MinIO, runs QR code detection (WeChat QRCode detector via OpenCV), and stores results in DuckDB.
2. **VLM Attribute Extraction**: Sends product images to VLM endpoints (Qwen3-VL via vLLM) for structured cosmetic attribute extraction (packaging, container, content analysis) with guided JSON output.
3. **Gradio Web UI** (`app.py`): Interactive single-image analysis combining QR detection and VLM extraction.

All pipelines support resume — already-processed images are skipped on restart.

## Architecture

### QR Code Pipeline (`main.py` default mode)

Async pipeline: CSV → MinIO fetch → QR detection (threaded) → DuckDB

### VLM Pipeline (`main.py vlm`)

Two-stage async pipeline with decoupled I/O and inference:

1. **Fetch stage**: Images fetched from MinIO and base64-encoded (with resize to max 1536px), throttled by `fetch_semaphore` (`MAX_WORKERS=16`)
2. **VLM stage**: Prepared images sent to VLM endpoints, throttled by `vlm_semaphore` (`MAX_VLM_WORKERS=8`)
3. **Load balancing**: `VLMLoadBalancer` routes requests to the least-busy VLM endpoint (least-connections, not round-robin)
4. **Output**: Structured JSON results stored in DuckDB (`vlm_results.db`)

### Gradio App (`app.py`)

Single-image web UI. Round-robin across VLM endpoints. Uses synchronous OpenAI client.

## Key files

```
main.py                                     # Batch pipelines (QR + VLM)
app.py                                      # Gradio web UI
core/
  config.py                                 # All configuration (env vars, constants)
  data.py                                   # MinIO client, CSV loading
  qrcode.py                                 # WeChat QR detector (thread-safe)
  vlm.py                                    # Image encoding (with resize), prompt building, response parsing
models/                                     # WeChatQRCode model files
  detect.prototxt / detect.caffemodel
  sr.prototxt / sr.caffemodel
data_source/                                # Input CSVs (multiple files supported)
cosmetic_attribute_extraction_schema.json   # VLM output JSON schema
cosmetic_attribute_extraction_example.json  # VLM few-shot examples
qrcode_results.db                           # QR detection output (auto-created)
vlm_results.db                              # VLM extraction output (auto-created)
.env                                        # Credentials and config
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `MINIO_ADDRESS` | (required) | MinIO endpoint (http:// prefix stripped automatically) |
| `MINIO_ACCESSKEY` | (required) | MinIO access key |
| `MINIO_SECRETKEY` | (required) | MinIO secret key |
| `VLM_BASE_URLS` | `http://localhost:8000/v1` | Comma-separated VLM endpoints for load balancing |
| `VLM_MODEL` | `Qwen/Qwen3-VL-30B-A3B-Thinking` | VLM model name/path |
| `VLM_TIMEOUT` | `120` | VLM request timeout (seconds) |
| `MAX_WORKERS` | `16` | Max concurrent MinIO fetches |
| `MAX_VLM_WORKERS` | `8` | Max concurrent VLM inference requests |

## Running

```bash
# QR code detection
uv run main.py

# VLM attribute extraction
uv run main.py vlm

# Gradio web UI
uv run app.py
```

## DB schemas

```sql
-- QR detection results
CREATE TABLE qrcode_results (
    obj_id BIGINT,
    img_path VARCHAR,
    qrcode_result VARCHAR,   -- semicolon-joined QR texts, or NULL if none found
    inserted_at TIMESTAMP,
    PRIMARY KEY (obj_id, img_path)
);

-- VLM extraction results
CREATE TABLE vlm_extraction_results (
    obj_id              BIGINT,
    img_path            VARCHAR,
    result_json         VARCHAR,    -- full structured JSON from VLM
    image_usable        BOOLEAN,
    overall_confidence  VARCHAR,
    container_type      VARCHAR,
    primary_material    VARCHAR,
    inserted_at         TIMESTAMP,
    PRIMARY KEY (obj_id, img_path)
);
```

## Performance notes

- Images resized to max 1536px before VLM encoding (fewer tokens, faster inference)
- Fetch and VLM stages use separate semaphores — fetching doesn't block VLM slots
- VLM load balancer tracks in-flight requests per endpoint, routes to least-busy
- DuckDB batch writes every 50 rows; uses `INSERT OR IGNORE` for idempotent re-runs
- Failed VLM responses logged to `vlm_failed_responses.jsonl` for debugging
