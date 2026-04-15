# Casino Forensics Video Analysis System — Project Plan

## Overview

A web-based forensic tool for casino staff to upload multiple security camera videos plus a reference (bounding box drawn on a video frame, or a text description), then automatically find all appearances of that target across every uploaded video.

**Outputs:** Interactive web dashboard · Extracted MP4 clips · PDF forensic report · JSON/CSV sighting log

**Infrastructure:** Standalone Docker Compose stack on the same machine as `family-assistant` (RTX 4070 Ti Super, 16GB VRAM). No shared containers — independent deployment. Code patterns and Dockerfiles freely ported from `family-assistant`.

---

## Technology Stack

| Component | Technology | Notes |
|---|---|---|
| Person/object detection | YOLO-World via Triton | Port from family-assistant; PyTorch fallback in V1, TRT export in V2 |
| Image + text embeddings | OpenCLIP ViT-L/14-336 | New dedicated microservice; unified embedding space for cross-modal comparison |
| Vector similarity search | FAISS IndexFlatIP | Cosine similarity after L2 normalization |
| **VLM scene analysis** | **Qwen2-VL 7B via Ollama** | **New — analyses sighting frames to describe what the subject is doing** |
| Report narrative | Qwen2-VL 7B (text mode) | Same model as VLM — no separate text LLM needed; ~5GB VRAM vs 10GB for 14B |
| Frame extraction + clip cutting | PyAV (av>=12.0) | Port pattern |
| PDF generation | WeasyPrint (HTML→PDF) | New |
| Backend | FastAPI + Jinja2 + Bootstrap 5 | Port pattern |
| Job state | SQLite + JSON files | Lightweight, no external DB |

**Why Qwen2-VL 7B instead of Qwen2.5:14b text-only**: For forensic reports, vision capability matters more than model size. The VLM can describe what the person is *doing* in each frame (handling chips, talking to staff, loitering) rather than just listing timestamps. Same Ollama runtime, 5GB VRAM vs 10GB — extra headroom for other services.

---

## VRAM Budget (16GB RTX 4070 Ti Super) — V1

| Phase | Active services | VRAM used |
|---|---|---|
| Indexing | YOLO-World + CLIP | ~1.8 GB |
| VLM scene analysis | CLIP + Qwen2-VL 7B | ~6.5 GB |
| Report narrative | Qwen2-VL 7B (text only) | ~5 GB |

**No hard eviction needed in V1**: CLIP (1.5GB) + Qwen2-VL (5GB) = 6.5GB peak — well within 16GB. CLIP stays loaded through both VLM analysis and report generation phases.

---

## Docker Compose Services

| Service | Port | Role |
|---|---|---|
| `casino-app` | 8000 | FastAPI web UI + API (CPU) |
| `casino-worker` | — | Background job processor (CPU; calls GPU services via HTTP) |
| `casino-clip` | 8010 | OpenCLIP ViT-L/14-336 embedding service (GPU ~1.5GB) |
| `casino-triton` | 8001-8004 | YOLO-World inference server (GPU ~0.3GB) |
| `casino-ollama` | 11434 | Qwen2-VL 7B — VLM scene analysis + report generation (GPU ~5GB) |

**Volumes:** `jobs-data`, `uploads-data`, `outputs-data`, `ollama-models`, bind-mount `~/.cache/huggingface`

---

## Project Structure

```
casino-forensics/
├── docker-compose.yml
├── Dockerfile.app / .worker / .clip / .triton
├── .env
│
├── app/
│   ├── main.py                   FastAPI app, lifespan, static serving
│   ├── config.py                 pydantic-settings
│   ├── models/schemas.py         Pydantic: Job, Sighting, ReferenceRequest
│   ├── routers/
│   │   ├── jobs.py               POST /jobs, GET /jobs/{id}, POST /jobs/{id}/submit
│   │   ├── videos.py             POST /jobs/{id}/videos, GET /jobs/{id}/frame
│   │   ├── results.py            GET sightings, clips, report, CSV, ZIP
│   │   └── admin.py              GET /health, service status
│   ├── services/
│   │   ├── job_store.py          SQLite CRUD (jobs, job_videos, sightings tables)
│   │   ├── clip_client.py        HTTP client → CLIP service
│   │   └── qwen.py               Adapted from family-assistant
│   └── templates/
│       ├── index.html            Job list + New Job button
│       ├── job_upload.html       Upload form + bbox canvas + text tab
│       ├── job_progress.html     Progress polling (setInterval 3s)
│       └── job_results.html      Timeline + sightings grid + downloads
│
├── worker/
│   ├── main.py                   Asyncio loop, polls SQLite for queued jobs
│   ├── job_runner.py             Orchestrates all pipeline stages, updates progress
│   └── pipeline/
│       ├── frame_extractor.py    PyAV uniform sampling (default 1 FPS)
│       ├── detector.py           Triton HTTP client → YOLO-World bboxes
│       ├── embedder.py           CLIP service client → L2-normalized embeddings
│       ├── indexer.py            FAISS build + streaming write + search
│       ├── clusterer.py          Merge adjacent detections into sighting scenes
│       ├── clip_extractor.py     PyAV: cut ±10s clips + thumbnail JPEGs
│       ├── reporter.py           Qwen narrative + WeasyPrint PDF
│       └── exporter.py           JSON + CSV sighting logs
│
├── scripts/
│   ├── clip_server.py            OpenCLIP FastAPI microservice (runs in clip container)
│   └── ollama-entrypoint.sh      Port from family-assistant
│
└── triton_models/                Port from family-assistant
    └── yoloworld/
        ├── config.pbtxt
        └── 1/model.py
```

---

## Processing Pipeline

### Stage 0 — Job Submission
1. `POST /jobs` → create job row in SQLite (`status=created`), make data directories
2. `POST /jobs/{id}/videos` → stream-write files to `uploads/{id}/`, probe duration with PyAV
3. `POST /jobs/{id}/reference`:
   - **bbox path**: user draws box on a video frame in browser → crop from original-res frame (NOT 640px inference frame), add 10% padding, call `POST /clip/embed/image` → store `reference.npy`
   - **text path**: text description → call `POST /clip/embed/text` → store `reference.npy`
4. `POST /jobs/{id}/submit` → set `status=queued`; worker picks up within 2s

### Stage 1 — Frame Extraction
```python
# Linear decode with interval skipping — faster than random seek for dense uniform sampling
for frame in container.decode(stream):
    pts_s = float(frame.pts * stream.time_base)
    if pts_s >= next_target:
        next_target += 1.0 / fps   # default 1 FPS
        yield (frame.index, pts_s, frame.to_ndarray(format="bgr24"))
```

### Stage 2 — Detection
- Send frame as JPEG to Triton (`POST triton:8002/v2/models/yoloworld/infer`)
- Classes: `["person"]` for bbox-reference jobs; the text description as a class for text-reference jobs (YOLO-World is open-vocabulary)
- Bboxes returned in **original frame resolution** (Triton model.py maps back from 640px inference space)

### Stage 3 — CLIP Embedding
- Crop each detection from original-res frame, add 10% padding, RGB convert
- `POST clip:8010/embed/image` → 768-dim **L2-normalized** float32 vector
- Both `encode_image` and `encode_text` normalize: `feat / feat.norm(dim=-1, keepdim=True)`
- This shared normalization is what makes text↔image cross-modal comparison valid

### Stage 4 — FAISS Indexing
- `faiss.IndexFlatIP(768)` — inner product = cosine similarity (after L2 norm)
- Streaming build: batches of 1000 embeddings appended incrementally
- Parallel `index_meta.json` list, indexed by FAISS insertion order:
  ```json
  [{"video_filename": "cam01.mp4", "frame_number": 1800, "timestamp_s": 60.0,
    "bbox_xyxy": [423, 195, 567, 612], "detection_confidence": 0.82}, ...]
  ```
- FAISS row ID == list index in meta JSON — never delete from index (use IndexIDMap in v2 if needed)

### Stage 5 — Similarity Search + Clustering
- Load `reference.npy`, call `index.search(query, top_k=500)`, filter below threshold (default 0.25)
- Sort results by `(video_filename, timestamp_s)`, merge consecutive hits in same video where gap < 15s
- Each cluster → one `Sighting` record: `start/end/peak_time_s`, `peak_score`, canonical frame + bbox

### Stage 6 — Clip Extraction
- PyAV re-encode: seek to `peak_time_s - 10s`, decode until `peak_time_s + 10s`, output H.264 MP4
- Extract JPEG thumbnail at `peak_time_s`
- Output: `outputs/{job_id}/clips/sighting_{id}.mp4` + `_thumb.jpg`

### Stage 7a — VLM Scene Analysis (`scene_analyst.py`) ← NEW
For each confirmed sighting cluster, extract 3–5 representative frames (start, peak, end). Send each frame + bounding box crop to Qwen2-VL with a structured prompt:

> *"You are analyzing casino security footage. The bounding box marks the target subject. Describe in 2-3 sentences: (1) What is the subject doing? (sitting, walking, handling chips, talking to staff, etc.) (2) What area of the casino are they in? (3) Anything notable about their behavior or interactions? Be precise and factual."*

- Response stored as `scene_description` on the sighting record (also saved to DB)
- Sent via Ollama multimodal API: `{"model": "qwen2-vl:7b", "images": ["<base64>"], "prompt": "..."}`
- ~2–4s per sighting. CLIP stays loaded (6.5GB total — no eviction needed).

### Stage 7b — Narrative Report + PDF (`reporter.py`)
- Qwen2-VL switches to text-only mode (no images)
- Prompt provides all sightings as JSON **including their `scene_description` fields**
- Produces a cohesive narrative: *"At 14:02 on Camera 3 (East Entrance), the subject entered the casino floor and proceeded directly to Table 7. At 14:09 (Camera 5), they were observed handling chips and speaking with the dealer for approximately 4 minutes..."*
- Sections: Executive Summary, Subject Movement Narrative, Notable Behaviors, Conclusions
- WeasyPrint renders `worker/templates/forensic_report.html` → `report.pdf`

### Stage 8 — Export
- `sightings.json` — full sighting objects with clip + thumb paths
- `sightings.csv` — flat, one row per sighting

---

## Browser UI Screens

**Screen 1 — Job List** (`/`)
Table of all jobs: status badges, video count, reference type, created at, links to upload/progress/results.

**Screen 2 — Upload + Reference** (`/jobs/{id}/upload`)
- Drag-and-drop multi-file video upload with per-file progress bars
- Two tabs:
  - **"Draw on Video"**: frame scrubber slider → debounced frame fetch → `<canvas>` bbox drawing overlay (mousedown/mousemove/mouseup) → "Use This Frame" submit
  - **"Text Description"**: `<textarea>` + "Set Reference" submit
- "Start Analysis" button unlocks after reference is confirmed

**Screen 3 — Progress** (`/jobs/{id}/progress`)
- Polls `GET /jobs/{id}/status` every 3s
- Progress bar, current stage label (e.g., "Extracting frames from video 3/8..."), rolling log
- Redirects to results on completion

**Screen 4 — Results** (`/jobs/{id}/results`)
- Summary stats + Chart.js timeline (videos on Y-axis, time on X-axis, sighting dots)
- Download buttons: PDF, JSON, CSV, ZIP all clips
- Sightings card grid: thumbnail, video name, timestamp range, similarity score (color-coded ≥0.4 green / 0.3-0.4 yellow / <0.3 red), inline `<video>` player

---

## SQLite Schema

```sql
CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'created',  -- created|queued|processing|done|failed
    reference_type TEXT,                     -- 'bbox' | 'text'
    reference_description TEXT,
    reference_embedding_path TEXT,
    similarity_threshold REAL DEFAULT 0.25,
    fps_extraction REAL DEFAULT 1.0,
    created_at TEXT NOT NULL,
    submitted_at TEXT, started_at TEXT, completed_at TEXT,
    error_message TEXT,
    stage TEXT DEFAULT '', stage_index INTEGER DEFAULT 0, total_stages INTEGER DEFAULT 8,
    frames_total INTEGER DEFAULT 0, frames_processed INTEGER DEFAULT 0,
    progress_log TEXT DEFAULT '[]'           -- JSON array, last 50 log lines
);

CREATE TABLE job_videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    filename TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    size_bytes INTEGER, duration_s REAL, frame_count INTEGER,
    status TEXT DEFAULT 'uploaded',
    UNIQUE(job_id, filename)
);

CREATE TABLE sightings (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    video_filename TEXT NOT NULL,
    start_time_s REAL NOT NULL, end_time_s REAL NOT NULL, peak_time_s REAL NOT NULL,
    peak_score REAL NOT NULL,
    peak_frame_number INTEGER,
    peak_bbox_x1 REAL, peak_bbox_y1 REAL, peak_bbox_x2 REAL, peak_bbox_y2 REAL,
    detection_count INTEGER DEFAULT 1,
    clip_path TEXT, thumb_path TEXT
);
```

---

## Critical Non-Obvious Details

1. **CLIP L2 normalization contract**: Both `encode_image` and `encode_text` in the CLIP service must apply `feat / feat.norm(dim=-1, keepdim=True)` before returning. Skipping this on either side silently breaks cosine similarity with no error.

2. **FAISS metadata alignment**: FAISS row ID == insertion order. Never delete from the index. The parallel `index_meta.json` list must be written in exact insertion order.

3. **Bbox coordinate space**: YOLO-World runs on 640px-resized frames. `model.py` must map bboxes back to original frame resolution. Crops for CLIP must come from the full-resolution frame.

4. **PyAV PTS conversion**: `pts_seconds = float(frame.pts * stream.time_base)` — `time_base` is a `Fraction`, not a float. Use linear decode with interval skipping, not repeated `container.seek()` calls, for uniform sampling.

5. **VRAM handoff sequence**: Worker owns the CLIP↔Qwen VRAM handoff. Both services expose `/health` returning `{"device": "cuda"|"cpu"}` for verification.

---

## Implementation Phases

| Phase | Goal | Key deliverables |
|---|---|---|
| 1 | Infrastructure | docker-compose, CLIP service working, Triton ported, SQLite schema, health endpoints |
| 2 | Upload + Reference UI | Video upload, frame scrubber, bbox canvas JS, text tab, `reference.npy` stored |
| 3 | Frame → FAISS | Worker stages 1–4: extraction, detection, embedding, FAISS index built |
| 4 | Search + Clips | Similarity search, clustering, sightings in DB, MP4 clips extracted |
| 5 | Report + Export | Qwen narrative, WeasyPrint PDF, JSON/CSV, VRAM handoff working |
| 6 | Results UI | Progress polling, results dashboard, timeline, downloads |
| 7 | Hardening | Error isolation, job cancellation, threshold tuning, Docker restart policies |

---

## Full Production Roadmap

### V1 — Working Foundation *(current plan above)*
Single-machine, single-GPU. Text description or bounding-box reference. YOLO-World detection + CLIP embeddings + FAISS search + Qwen reports. Web UI, PDF, JSON/CSV, video clips. SQLite job state, asyncio background worker.

**Exit criteria**: Upload 4 × 1-hour videos, draw bbox around a person, receive a complete PDF report with sightings, clips, and timestamps within 30 minutes.

---

### V2 — Richer Reference Inputs + Better Identity Matching

**New reference input types:**
- **Mugshot / face photo**: InsightFace `buffalo_l` face detection + ArcFace 512-dim embedding. New `casino-face:8020` container. Score fusion: `0.6 × face_score + 0.4 × clip_score`.
- **Object photo**: Upload reference image of an object (blue duffel bag, chip tray). Same CLIP pipeline, new UI tab.
- **Video frame snapshot**: Select frame from Camera A, draw bbox → finds same person across Cameras B/C/D.

**Person Re-ID model (OSNet-x1.0)**:
- Three-way fusion: `α×face + β×reid + γ×clip` (weights configurable per job)
- Runs in `casino-clip` container alongside CLIP (0.2GB extra VRAM)

**TRT export for YOLO-World**: 90s export at job start → 8ms/frame vs 15ms. Identical to `family-assistant/triton_models/management.py` mechanism.

**Schema additions**: `sightings` gains `face_score`, `reid_score`, `clip_score`, `fused_score`, `face_match_confirmed`.

---

### V3 — Scale + Performance

**Job queue: Celery + Redis**
- Replace asyncio in-process task. New `casino-redis:6379` container. Enables concurrent jobs, priority queue, retry on failure.

**Database: PostgreSQL**
- Replace SQLite. SQLAlchemy async engine + Alembic migrations. Concurrent writes, full-text search.

**FAISS scale: IVF index**
- Switch to `IndexIVFFlat` for >500K vectors (≈140 hours of footage). `IndexIVFPQ` for >10M vectors (8× memory reduction via product quantization).

**Frame extraction parallelism**
- Per-video extraction runs in parallel via `asyncio.gather` + `asyncio.to_thread`. GPU concurrency capped by semaphore (max 4 concurrent CLIP requests).

**Video preprocessing cache**
- SHA-256 hash per video. If previously indexed, reuse FAISS sub-index — skip re-extraction entirely.

---

### V4 — Multi-User + Case Management

**Authentication**: FastAPI-Users + JWT. Roles: `investigator` (own jobs), `supervisor` (all jobs), `admin` (user management).

**Case management**: Jobs grouped into cases. Case dashboard shows combined sighting timeline. Case notes (annotations on sightings). Full case ZIP export.

**Audit logging**: Every action logged to append-only `audit_log` table with user, action, resource, IP, timestamp. Required for legal chain-of-custody.

**Multi-tenant storage**: Upload/output directories namespaced by `user_id`. Configurable storage quotas per user.

---

### V5 — Advanced Analytics + Live Mode

**Cross-camera trajectory reconstruction**
- Casino floor map upload. Admin maps camera names to floor plan coordinates.
- Given sightings across cameras, compute movement path: `Camera A @ 14:02 → Camera C @ 14:05 → Camera F @ 14:09`.
- Results UI: floor plan with arrows + timeline scrubber. Filters physically impossible transitions.

**Multi-target tracking**: Submit multiple references in one job (find Person A + Person B + blue bag). Color-coded sightings per target.

**Anomaly detection**: Flag loitering (same area >5 min), crowd formation, restricted area entry. Per-track time-in-area counter using `_SimpleTracker` pattern from `family-assistant`.

**Live RTSP mode**
- Port DeepStream pipeline from `family-assistant`. Continuous background search against pre-loaded reference embedding.
- Alert on match → WebSocket push to browser + optional WhatsApp/SMS via Twilio.
- VRAM: live mode uses ~2.5GB (CLIP + YOLO + DeepStream); Qwen must be evicted.

---

### V6 — Enterprise + Integrations

**Storage: MinIO (self-hosted S3)**
- New `casino-minio:9000` container. Presigned URLs for direct browser→MinIO upload. Lifecycle policies for auto-deletion.

**Evidence integrity**
- SHA-256 hash of each report/clip stored in DB and printed in PDF.
- PDF signing with PyHanko (local certificate). Tamper-evident chain of custody.
- `audit_log` is append-only at DB permission level.

**REST API**: OpenAPI-documented `/api/v1/`. API key auth for VMS integrations. Webhooks on job completion / live alert (exponential backoff retry).

**ONVIF / VMS integration**: Camera discovery via ONVIF. Adapters for Milestone XProtect and Genetec Security Center to pull footage from VMS archives.

**Compliance**
- Configurable data retention + automated purge. GDPR right-to-erasure endpoint.
- Optional face blurring on non-target persons in extracted clips (InsightFace detect + OpenCV inpaint).

**Horizontal scaling**: Multiple `casino-worker` replicas behind Celery. Multi-GPU nodes each running own CLIP + Triton + face services. FAISS index partitioned by video batch, merged at search.

---

### GPU Performance Track

GPU efficiency is a first-class concern across all versions:

| Version | Optimization | Speedup |
|---|---|---|
| V1 | Baseline: sequential inference, PyTorch YOLO, single CLIP request | ~15 min / 4h footage |
| V2 | TRT for YOLO (15ms→8ms), batch CLIP (16 crops/call = 10× throughput), async extract↔detect pipeline | ~5 min / 4h footage |
| V3 | CUDA streams for CLIP preprocessing, Triton dynamic batching across concurrent jobs, frame-level parallelism (4 videos simultaneously) | ~4 min / 4h footage |
| V5+ | Multi-GPU (GPU0=indexing, GPU1=VLM), TensorRT-LLM for Qwen2-VL (3–5× VLM throughput), INT8 CLIP | <60s / 4h footage |

**V2 batch CLIP call** — new endpoint on the CLIP service:
```
POST /embed/image/batch  {"images_b64": ["...", ...]}  # up to 32 crops
→ {"embeddings": [[768 floats], ...]}
```
GPU utilization jumps from ~15% (single-image calls) to >80% (batched).

**V2 async pipeline** — producer-consumer queue in `job_runner.py`:
```
[PyAV extract thread] → asyncio.Queue(maxsize=8) → [Triton detect task] → [CLIP embed task]
```
While Triton processes frame N, PyAV already decoded frame N+1. Eliminates GPU idle time between frames.

---

### Roadmap Summary

| Version | Theme | Key additions | GPU target |
|---|---|---|---|
| **V1** | Working foundation | CLIP + FAISS + YOLO + text/bbox reference + **Qwen2-VL scene descriptions** + reports + web UI | ~15 min / 4h |
| **V2** | Better identity + GPU | Face recognition, Re-ID, TRT YOLO, batch CLIP, async pipeline | ~5 min / 4h |
| **V3** | Scale + parallel GPU | Celery + Redis, PostgreSQL, IVF index, CUDA streams, Triton dynamic batching | ~4 min / 4h |
| **V4** | Multi-user & cases | Auth, roles, case management, audit logging, multi-tenant storage | same as V3 |
| **V5** | Analytics + live + multi-GPU | Trajectory, multi-target, anomaly, live RTSP, TRT-LLM, INT8 CLIP | <60s / 4h (dual GPU) |
| **V6** | Enterprise | MinIO, evidence signing, REST API, ONVIF/VMS, compliance, K8s | horizontally scalable |

---

## Verification Checklist

- [ ] CLIP cross-modal: `np.dot(embed_image(crop), embed_text("red jacket"))` → 0.2–0.5; both norms ≈ 1.0
- [ ] FAISS round-trip: query with stored vector → top-1 score ≈ 1.0
- [ ] PyAV timestamps: spot-check frame N against expected wall-clock seconds
- [ ] Cluster logic: unit tests for same-video merge, cross-video no-merge, far-apart no-merge
- [ ] End-to-end smoke: 1-min test video + text reference "person" → sighting found + clip playable + PDF opens within 5 min
- [ ] Cross-modal smoke: same target via bbox reference and text reference → sightings substantially overlap
- [ ] VRAM: `nvidia-smi` during indexing shows CLIP on GPU, Qwen evicted; inverse during report gen
