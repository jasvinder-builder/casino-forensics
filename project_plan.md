# Casino Forensics Video Analysis System — Project Plan

## Overview

A web-based forensic tool for casino staff to upload multiple security camera videos plus a reference (bounding box drawn on a video frame, or a text description), then automatically find all appearances of that target across every uploaded video.

**Outputs:** Interactive web dashboard · Extracted MP4 clips · PDF forensic report · JSON/CSV sighting log

**Infrastructure:** Standalone Docker Compose stack on the same machine as `family-assistant` (RTX 4070 Ti Super, 16GB VRAM). No shared containers — independent deployment. Code patterns and Dockerfiles freely ported from `family-assistant`.

---

## Technology Stack

| Component | Technology | Notes |
|---|---|---|
| Person/object detection | YOLO-World via Triton | Port from family-assistant; PyTorch fallback (no TRT re-export per job in v1) |
| Image + text embeddings | OpenCLIP ViT-L/14-336 | New dedicated microservice; unified embedding space for cross-modal comparison |
| Vector similarity search | FAISS IndexFlatIP | Cosine similarity after L2 normalization |
| Report narrative | Qwen 2.5:14b via Ollama | Port from family-assistant |
| Frame extraction + clip cutting | PyAV (av>=12.0) | Port pattern |
| PDF generation | WeasyPrint (HTML→PDF) | New |
| Backend | FastAPI + Jinja2 + Bootstrap 5 | Port pattern |
| Job state | SQLite + JSON files | Lightweight, no external DB |

---

## VRAM Budget (16GB RTX 4070 Ti Super)

| Phase | Active services | VRAM used |
|---|---|---|
| Indexing | YOLO-World + CLIP | ~1.8 GB |
| Report generation | Qwen 2.5:14b | ~10 GB |

**VRAM handoff**: Worker calls `POST /clip/unload` before report generation (frees ~1.5GB for Qwen), then `POST /clip/reload` afterward.

---

## Docker Compose Services

| Service | Port | Role |
|---|---|---|
| `casino-app` | 8000 | FastAPI web UI + API (CPU) |
| `casino-worker` | — | Background job processor (CPU; calls GPU services via HTTP) |
| `casino-clip` | 8010 | OpenCLIP ViT-L/14-336 embedding service (GPU ~1.5GB) |
| `casino-triton` | 8001-8004 | YOLO-World inference server (GPU ~0.3GB) |
| `casino-ollama` | 11434 | Qwen 2.5:14b report generator (GPU ~10GB) |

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

### Stage 7 — Report Generation
- **Before**: `POST clip:8010/unload` to free VRAM for Qwen
- Qwen prompt: sighting list as JSON → formal forensic narrative (Executive Summary, Methodology, Chronological Log, Conclusions)
- WeasyPrint renders `worker/templates/forensic_report.html` (Bootstrap 5, embedded thumbnails) → `report.pdf`
- **After**: `POST clip:8010/reload`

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

## Future Extensions (Post-v1)

- **Face recognition** input type (InsightFace/DeepFace for mugshot matching)
- **Full-body Re-ID** models (OSNet) for higher accuracy when face isn't visible
- **Object reference** input (upload a photo of an object, e.g., blue duffel bag)
- **TRT re-export** for YOLO-World per job (8ms vs 15ms inference)
- **Large scale**: Celery + Redis job queue, FAISS IVF index for >1M vectors
- **Multi-GPU**: distribute indexing across multiple cards

---

## Verification Checklist

- [ ] CLIP cross-modal: `np.dot(embed_image(crop), embed_text("red jacket"))` → 0.2–0.5; both norms ≈ 1.0
- [ ] FAISS round-trip: query with stored vector → top-1 score ≈ 1.0
- [ ] PyAV timestamps: spot-check frame N against expected wall-clock seconds
- [ ] Cluster logic: unit tests for same-video merge, cross-video no-merge, far-apart no-merge
- [ ] End-to-end smoke: 1-min test video + text reference "person" → sighting found + clip playable + PDF opens within 5 min
- [ ] Cross-modal smoke: same target via bbox reference and text reference → sightings substantially overlap
- [ ] VRAM: `nvidia-smi` during indexing shows CLIP on GPU, Qwen evicted; inverse during report gen
