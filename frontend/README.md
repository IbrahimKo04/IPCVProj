# captionit — IPCV Video Caption Generator

Gen Z caption generator for short-form video. Full 8-stage IPCV pipeline (YOLOv8 → MobileNetV2 → K-Means → Optical Flow → Template NLG → Ranking) exposed via a FastAPI backend and a React frontend.

---

## Project structure

```
caption-app/
├── backend/
│   ├── main.py            ← FastAPI app (full pipeline)
│   └── requirements.txt
└── frontend/
    ├── index.html
    ├── vite.config.js
    ├── package.json
    └── src/
        ├── main.jsx
        ├── App.jsx / App.css
        ├── index.css
        └── components/
            ├── UploadZone.jsx / .css
            ├── ConfigPanel.jsx / .css
            ├── ProcessingView.jsx / .css
            └── ResultsView.jsx / .css
```

---

## Quick start

### 1 — Backend

```bash
cd caption-app/backend

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the server
python main.py
# → http://localhost:8000
# → Swagger docs: http://localhost:8000/docs
```

YOLOv8 (`yolov8n.pt`) downloads automatically on first run (~6 MB).

### 2 — Frontend

```bash
cd caption-app/frontend

npm install
npm run dev
# → http://localhost:5173
```

The Vite dev server proxies `/api/*` to `http://localhost:8000` automatically.

---

## API

### `POST /api/generate`

| Field    | Type        | Description                                          |
|----------|-------------|------------------------------------------------------|
| `video`  | File        | Video file (mp4, mov, webm, etc.)                   |
| `tones`  | string      | Comma-separated: descriptive,poetic,action,minimalist,hook |
| `platform` | string    | `instagram` \| `tiktok` \| `youtube`                |

**Response**
```json
{
  "success": true,
  "meta": { "fps": 30, "width": 1920, "height": 1080, "duration_s": 15.0, "total_frames": 450 },
  "thumbnail": "<base64 jpeg>",
  "analysis": {
    "objects": ["person", "dog", "ball"],
    "object_details": [{ "name": "person", "score": 4.2, "freq": 12, "mean_conf": 0.78 }],
    "scene": "beach",
    "scene_prob": 0.34,
    "scene_rank": [{ "label": "beach", "prob": 0.34 }, ...],
    "mood": "warm/golden",
    "palette": [{ "hex": "#f5d08e", "pct": 0.42 }, ...],
    "pacing": "Medium Energy",
    "camera_motion": "Pan Right",
    "avg_magnitude": 2341.5,
    "motion_signal": [1200, 1800, 2400, ...]
  },
  "captions": [
    {
      "tone": "hook",
      "caption": "Wait til you see what happens in this warm golden beach with person 👀",
      "score": 0.72,
      "kw_score": 0.67,
      "len_score": 0.89,
      "eng_score": 0.55,
      "n_words": 16
    }
  ],
  "hashtags": ["#person", "#beach", "#warm", "#goodvibes", "#reels", "#fyp", "#aesthetic", "#vibes"]
}
```

### `GET /api/health`
Returns `{ "status": "ok", "device": "cpu" }`.

---

## Pipeline stages

| Stage | Component | Implementation |
|-------|-----------|----------------|
| 1 | Frame extraction | `cv2.VideoCapture` — uniform sampling + histogram keyframes |
| 2 | Object detection | YOLOv8n — confidence-weighted frequency ranking |
| 3 | Scene classification | MobileNetV2 backbone → cosine similarity to label prototypes |
| 4 | Colour / mood | K-Means on HSV pixels → dominant hue → mood label |
| 5 | Motion analysis | Farneback optical flow → avg magnitude → pacing + camera direction |
| 6 | Caption generation | Gen Z tone templates (5 tones) with slot filling |
| 7 | Ranking | Keyword coverage + length score (Gaussian) + engagement score |

---

## Improving caption quality

The current NLG is template-based. To upgrade:

1. **LLM-augmented**: POST the `analysis` JSON to Claude/GPT-4o with a Gen Z prompt — see the Artifact version of this project.
2. **Fine-tuned GPT-2**: train on Instagram reel captions dataset.
3. **CLIP score ranking**: replace heuristic ranker with CLIP cosine similarity between caption and keyframes.

---

## Requirements

- Python ≥ 3.10
- Node.js ≥ 18
- ~2 GB disk for torch + torchvision + ultralytics
- GPU optional (CPU works fine for short videos)
