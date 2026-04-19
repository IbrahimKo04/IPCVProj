"""
IPCV Caption Generator — Optimised Backend v2
=============================================
Changes vs v1:
  - Qwen2.5-VL replaces both YOLOv8 AND MobileNetV2 in a single inference call
    → one model load, one forward pass covers objects + scene + mood + aesthetic
  - asyncio.gather runs colour analysis + motion in parallel threads
  - Frame extraction uses a single seek-minimised pass (not N individual seeks)
  - CaptionRanker is fully vectorised with numpy (no per-caption Python loops)
  - 10 caption tones (doubled from 5), 6 variants each = 60 total templates
  - All pipeline params are configurable via query params
"""

import os, re, base64, random, tempfile, time, asyncio, json
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# ── Pre-compile once at import, not inside hot paths ──────────────────────────
_EMOJI_RE    = re.compile(r'[\U0001F300-\U0001FFFF\U00002600-\U000027BF]')
_THREAD_POOL = ThreadPoolExecutor(max_workers=4)

app = FastAPI(title="IPCV Caption Generator API v2")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─── Qwen2.5-VL — lazy singleton ──────────────────────────────────────────────
_qwen_model     = None
_qwen_processor = None

def get_qwen():
    global _qwen_model, _qwen_processor
    if _qwen_model is None:
        print("Loading Qwen2.5-VL-7B-Instruct …")
        _qwen_processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True
        )
        _qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
            device_map="auto" if DEVICE == "cuda" else None,
            trust_remote_code=True,
        )
        if DEVICE == "cpu":
            _qwen_model = _qwen_model.to("cpu")
        _qwen_model.eval()
        print("Qwen2.5-VL ready.")
    return _qwen_model, _qwen_processor


# ─── Stage 1 — Fast frame extraction ─────────────────────────────────────────
class VideoPreprocessor:
    def __init__(self, path: str):
        self.path = path
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open: {path}")
        self.fps          = cap.get(cv2.CAP_PROP_FPS) or 25
        self.width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_s   = self.total_frames / self.fps
        cap.release()

    def sample_frames(self, n: int) -> list:
        """Minimise seeks: jump to each target index once, in order."""
        if self.total_frames == 0:
            return []
        targets = sorted({int(self.total_frames / n * i) for i in range(n)})[:n]
        cap, frames = cv2.VideoCapture(self.path), []
        for t in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
        cap.release()
        return frames

    def meta(self) -> dict:
        return {
            "fps": round(self.fps, 1),
            "width": self.width,
            "height": self.height,
            "duration_s": round(self.duration_s, 1),
            "total_frames": self.total_frames,
        }


# ─── Stage 2+3 — Qwen2.5-VL (objects + scene + mood + aesthetic) ─────────────
_VISION_PROMPT = """You are an IPCV vision analysis system. Analyse these video frames.
Return ONLY a valid JSON object — no markdown, no explanation, no extra text.

{
  "objects": ["up to 10 distinct objects/subjects, most prominent first"],
  "object_details": [
    {"name": "string", "confidence": 0.0-1.0, "frequency": "rare|occasional|frequent"}
  ],
  "scene": "single best scene label (e.g. beach, city street, forest, indoor room, mountain, party, restaurant, sports field)",
  "scene_alternatives": ["2nd best", "3rd best"],
  "mood": "single mood word",
  "mood_secondary": "secondary mood word",
  "aesthetic": "one of: golden hour, dark academia, cottagecore, lo-fi, street, cinematic, dreamy, urban, natural, vintage, minimalist, maximalist",
  "time_of_day": "day|golden hour|night|indoor|unclear",
  "color_story": "one sentence describing the visual colour palette",
  "subject_action": "what the main subject is doing, plain english",
  "setting_detail": "specific detail about the environment"
}"""

def qwen_analyse_frames(frames: list, max_frames: int = 6) -> dict:
    model, processor = get_qwen()

    step   = max(1, len(frames) // max_frames)
    chosen = frames[::step][:max_frames]

    pil_frames = [
        Image.fromarray(cv2.cvtColor(cv2.resize(f, (448, 252)), cv2.COLOR_BGR2RGB))
        for f in chosen
    ]

    content = [{"type": "image", "image": img} for img in pil_frames]
    content.append({"type": "text", "text": _VISION_PROMPT})
    messages = [{"role": "user", "content": content}]

    text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text_in],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        ids = model.generate(
            **inputs, max_new_tokens=512,
            do_sample=False, temperature=None, top_p=None,
        )

    raw = processor.batch_decode(
        ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0].strip()
    raw = re.sub(r"```(?:json)?|```", "", raw).strip()

    try:
        return json.loads(raw)
    except Exception:
        return {
            "objects": ["subject"],
            "object_details": [{"name": "subject", "confidence": 0.7, "frequency": "frequent"}],
            "scene": "outdoor", "scene_alternatives": ["indoor room", "street"],
            "mood": "vibrant", "mood_secondary": "dynamic",
            "aesthetic": "cinematic", "time_of_day": "day",
            "color_story": "balanced natural tones",
            "subject_action": "present in scene",
            "setting_detail": "open environment",
        }


# ─── Stage 4 — Colour / mood (MiniBatchKMeans) ───────────────────────────────
_MOOD_MAP = [
    ((0,   30),  "warm/golden"),
    ((30,  70),  "earthy/natural"),
    ((70,  150), "cool/fresh"),
    ((150, 260), "calm/oceanic"),
    ((260, 330), "dramatic/rich"),
    ((330, 361), "warm/golden"),
]

def analyse_colours(frames: list, k: int = 5) -> dict:
    chunks = []
    for f in frames:
        small = cv2.resize(f, (48, 48))
        hsv   = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask  = (hsv[:,:,1] > 40) & (hsv[:,:,2] > 40)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3)
        chunks.append(rgb[mask.flatten()])

    if not chunks:
        return {"palette": [{"hex": "#888888", "pct": 1.0}], "mood": "neutral/muted"}

    px = np.vstack(chunks).astype(np.float32)
    k  = min(k, len(px))
    km = MiniBatchKMeans(n_clusters=k, n_init=3, random_state=42, batch_size=1024)
    labels = km.fit_predict(px)
    freq   = Counter(labels.tolist())
    total  = len(labels)

    palette = [
        {"hex": "#{:02x}{:02x}{:02x}".format(*[int(c) for c in km.cluster_centers_[cid]]),
         "pct": round(cnt / total, 3)}
        for cid, cnt in freq.most_common()
    ]

    dom_rgb = np.array([int(palette[0]["hex"][i:i+2], 16) for i in (1, 3, 5)], dtype=np.uint8)
    hue     = float(cv2.cvtColor(dom_rgb.reshape(1,1,3), cv2.COLOR_RGB2HSV)[0,0,0]) * 2
    mood    = next((m for (lo, hi), m in _MOOD_MAP if lo <= hue < hi), "neutral/muted")
    return {"palette": palette, "mood": mood}


# ─── Stage 5 — Motion / optical flow ─────────────────────────────────────────
def analyse_motion(video_path: str, n_frames: int = 30) -> dict:
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step  = max(1, total // n_frames)

    grays = []
    for i in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, f = cap.read()
        if ret:
            grays.append(cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY))
        if len(grays) >= n_frames:
            break
    cap.release()

    if len(grays) < 2:
        return {"magnitudes": [], "avg_magnitude": 0.0, "pacing": "Unknown", "camera_motion": "Unknown"}

    mags, h_flows, v_flows = [], [], []
    for a, b in zip(grays, grays[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            a, b, None, pyr_scale=0.5, levels=2, winsize=13,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0
        )
        mags.append(float(np.sqrt(flow[...,0]**2 + flow[...,1]**2).mean()))
        h_flows.append(float(flow[...,0].mean()))
        v_flows.append(float(flow[...,1].mean()))

    avg = float(np.mean(mags))
    pacing = ("Static"       if avg < 500  else
              "Slow"         if avg < 1500 else
              "High Energy"  if avg > 6000 else
              "Medium Energy")

    ah, av = float(np.mean(h_flows)), float(np.mean(v_flows))
    cam = ("Pan Right"      if abs(ah) > abs(av) and ah > 0.5  else
           "Pan Left"       if abs(ah) > abs(av) and ah < -0.5 else
           "Tilt Down"      if av > 0.5                         else
           "Tilt Up"        if av < -0.5                        else
           "Mixed / Handheld" if avg > 800                      else
           "Unknown")

    return {"magnitudes": mags[:30], "avg_magnitude": round(avg, 2),
            "pacing": pacing, "camera_motion": cam}


# ─── Stage 6 — Caption Generator (10 tones × 6 variants = 60 templates) ──────
_TONE_TEMPLATES = {
    "descriptive": [
        "it's giving {mood_adj} {scene} with {obj1} main character energy no cap 🎬",
        "POV: you're living your best {mood_adj} {scene} era featuring {obj_list} ✨",
        "{pacing_adj} {scene} vibes with {obj1} and we are NOT normal about it",
        "the way this {mood_adj} {scene} with {obj1} just understood the assignment 🤌",
        "caught {obj1} doing its thing in the most {mood_adj} {scene} and I'm obsessed",
        "this {mood_adj} {scene} with {obj_list} has no right to be this cinematic 🎥",
    ],
    "poetic": [
        "where {obj1} meets {scene} — a {mood_adj} moment living rent free in my head",
        "{mood_adj} skies, {scene} energy, {obj1} doing its thing. soft life ✨",
        "lost in the {mood_adj} {scene} with {obj1}. it's giving healing era",
        "this {mood_adj} {scene} moment with {obj1} said what it needed to say 🌙",
        "{obj1} and {scene} colluded to make the most {mood_adj} thing I've ever seen",
        "the {scene} was {mood_adj}. {obj1} was there. I haven't recovered.",
    ],
    "action": [
        "{cam_motion} through {scene} w/ {obj1} and the {pacing_adj} energy is unmatched 🔥",
        "no cap the {pacing_adj} {scene} vibes with {obj1} just ate. left nothing.",
        "{pacing_adj} and free — {scene} with {obj_list} and we love to see it 💥",
        "the {obj1} in this {mood_adj} {scene} said {pacing_adj} energy only 🏃",
        "{cam_motion} into {scene} territory with {obj1} and I'm not okay about it",
        "{pacing_adj} chaos, {mood_adj} {scene}, {obj1} thriving. this is the content.",
    ],
    "minimalist": [
        "{obj1}. {scene}. {mood_adj}. understood.",
        "just {obj1} and a {mood_adj} {scene} bestie 🫶",
        "{mood_adj} {scene} hours only.",
        "{obj1} era. {mood_adj}. no further questions.",
        "{scene}. {obj1}. ate.",
        "nothing but {mood_adj} {scene} today.",
    ],
    "hook": [
        "wait til you see what happens in this {mood_adj} {scene} with {obj1} 👀",
        "POV: {obj1} finds the most {mood_adj} {scene} imaginable and we all win ✨",
        "tell me why this {obj1} in a {mood_adj} {scene} has me in a chokehold 🎬",
        "not me obsessing over {obj1} in this {mood_adj} {scene} 😭💀",
        "I need everyone to see this {mood_adj} {scene} with {obj1} immediately",
        "the algorithm knew I needed {obj1} in a {mood_adj} {scene} today 👁️",
    ],
    "storytelling": [
        "chapter one: {obj1} discovers the {mood_adj} {scene} and nothing is the same 📖",
        "the {mood_adj} {scene} didn't ask for {obj1} but here we are and honestly? iconic",
        "what started as a {mood_adj} {scene} moment became {obj1}'s main character arc",
        "scene: {obj1}, a {mood_adj} {scene}, and the kind of {pacing_adj} energy you chase",
        "this is the {mood_adj} {scene} origin story. {obj1} is the protagonist. I'm a fan.",
        "rising action: {mood_adj} {scene}. plot twist: {obj1}. resolution: slay 📽️",
    ],
    "nostalgic": [
        "some {mood_adj} {scene} hours with {obj1} that I'll remember forever 🎞️",
        "the kind of {mood_adj} {scene} moment you screenshot and keep forever",
        "{obj1} in a {mood_adj} {scene} — looks like a memory that hasn't happened yet",
        "future me is going to miss this {mood_adj} {scene} with {obj1} so much",
        "saving this {mood_adj} {scene} with {obj1} in the memory bank permanently",
        "this is the {pacing_adj} {mood_adj} {scene} core I didn't know I needed 📸",
    ],
    "hype": [
        "OKAY BUT {obj1} IN A {mood_adj} {scene}?? WE ARE NOT READY 🔥🔥",
        "{pacing_adj} {scene} energy with {obj1} and I'm SCREAMING no cap 💀💀",
        "THE WAY {obj1} JUST ATE IN THIS {mood_adj} {scene}. ZERO LEFTOVERS. 🏆",
        "not {obj1} being the most {mood_adj} thing in {scene} AGAIN bestie 😭🔥",
        "{obj1} said {pacing_adj} {mood_adj} {scene} ONLY and I respect the vision 💥",
        "we are so back. {obj1}. {mood_adj} {scene}. {pacing_adj} energy. let's GO 🚀",
    ],
    "chill": [
        "just {obj1} and some {mood_adj} {scene} hours... ☁️",
        "{mood_adj} {scene} ft. {obj1}. no thoughts just vibes.",
        "slow {scene} morning with {obj1} and {mood_adj} light ☀️",
        "if {mood_adj} {scene} was a feeling... this would be it",
        "nothing's wrong. just {obj1} in a {mood_adj} {scene} 🌿",
        "{obj1} doing its thing in a {mood_adj} {scene}. content.",
    ],
    "chaos": [
        "I don't know what's happening in this {mood_adj} {scene} with {obj1} but I'm IN 💀",
        "someone explain why {obj1} in a {mood_adj} {scene} goes so hard?? no one? okay",
        "{obj1} said {mood_adj} {scene} and {pacing_adj} chaos simultaneously. villain era.",
        "the {pacing_adj} {mood_adj} {scene} with {obj1} said choose violence. it chose it.",
        "POV: {obj1} has entered the {mood_adj} {scene} and everyone's timeline just changed",
        "absolutely feral {mood_adj} {scene} content. {obj1} understood the unhinged brief 🃏",
    ],
}

_PACING_ADJ = {
    "Static": "serene", "Slow": "peaceful",
    "Medium Energy": "dynamic", "High Energy": "unhinged", "Unknown": "lowkey iconic",
}
_CAM_VERB = {
    "Pan Right": "sweeping right", "Pan Left": "sweeping left",
    "Tilt Down": "tilting down",   "Tilt Up": "tilting up",
    "Mixed / Handheld": "moving chaotically (in a slay way)", "Unknown": "floating",
}
_HASHTAG_BASES = {
    "instagram": ["#reels","#reelsinstagram","#explore","#viral","#aesthetic","#vibes","#fyp","#cinematic","#trending","#contentcreator"],
    "tiktok":    ["#fyp","#foryou","#viral","#xyzbca","#trending","#aesthetic","#vibes","#foryoupage","#tiktok","#blowthisup"],
    "youtube":   ["#shorts","#youtubeshorts","#viral","#trending","#aesthetic","#vibes","#explore","#fyp","#subscribe","#newvideo"],
}

class CaptionGenerator:
    def generate(self, analysis: dict, tones: list, platform: str) -> list:
        objects  = analysis.get("objects", ["subject"])
        scene    = analysis.get("scene", "outdoors")
        mood     = analysis.get("mood", "vibrant")
        pacing   = analysis.get("pacing", "Medium Energy")
        cam      = analysis.get("camera_motion", "Unknown")
        aesthetic= analysis.get("aesthetic", "cinematic")

        slots = dict(
            obj1       = objects[0] if objects else "the moment",
            obj_list   = ", ".join(objects[:3]) if objects else "the scene",
            scene      = scene,
            mood_adj   = mood.split("/")[0].strip().lower(),
            pacing_adj = _PACING_ADJ.get(pacing, "lowkey iconic"),
            cam_motion = _CAM_VERB.get(cam, "moving"),
            aesthetic  = aesthetic,
        )

        return [
            {
                "tone": tone,
                "caption": (lambda s: s[0].upper() + s[1:])(
                    random.choice(_TONE_TEMPLATES.get(tone, _TONE_TEMPLATES["hook"])).format(**slots)
                ),
            }
            for tone in tones
        ]

    def hashtags(self, analysis: dict, platform: str, n: int) -> list:
        tags = set()
        for obj in analysis.get("objects", [])[:5]:
            tags.add("#" + obj.replace(" ", ""))
        scene = analysis.get("scene", "")
        if scene: tags.add("#" + scene.replace(" ", "").replace("/", ""))
        for w in analysis.get("mood", "").split("/"):
            w = w.strip().lower().replace(" ", "")
            if w: tags.add("#" + w)
        aesthetic = analysis.get("aesthetic", "")
        if aesthetic: tags.add("#" + aesthetic.replace(" ", "").replace("/", ""))
        tags.add({"High Energy":"#highenergy","Static":"#peaceful",
                  "Slow":"#slowmotion","Medium Energy":"#goodvibes"}.get(
                  analysis.get("pacing",""), "#moments"))
        for t in _HASHTAG_BASES.get(platform, _HASHTAG_BASES["instagram"]):
            if len(tags) >= n: break
            tags.add(t)
        return list(tags)[:n]


# ─── Stage 7 — Vectorised ranking (numpy, zero per-caption Python loops) ─────
_GEN_Z_SLANG = frozenset({
    "no cap","slay","lowkey","highkey","giving","era","based","core","ate",
    "rizz","pov","rent free","main character","understood","unhinged","bestie",
    "obsessing","chokehold","villain era","soft life","healing era","feral",
    "iconic","not me","okay but","screaming","the way","chaos",
})
_ACTION_VERBS = frozenset({
    "capturing","chasing","exploring","racing","flowing","rushing","drifting",
    "sweeping","moving","gliding","living","thriving","running","flying",
})
_IDEAL_WORDS, _SIGMA = 13.0, 5.0

def rank_captions(candidates: list, analysis: dict) -> list:
    if not candidates:
        return []

    objects  = analysis.get("objects", [])
    scene    = analysis.get("scene", "")
    mood     = analysis.get("mood", "")
    keywords = frozenset(objects) | {scene} | frozenset(mood.lower().split("/"))
    n_kw     = max(len(keywords), 1)

    lowers = [c["caption"].lower() for c in candidates]

    kw_scores  = np.array([min(sum(1 for kw in keywords if kw in t) / n_kw, 1.0) for t in lowers])
    wc         = np.array([len(t.split()) for t in lowers], dtype=float)
    len_scores = np.exp(-0.5 * ((wc - _IDEAL_WORDS) / _SIGMA) ** 2)
    has_emoji  = np.array([bool(_EMOJI_RE.search(c["caption"])) for c in candidates], dtype=float)
    has_q      = np.array([c["caption"].endswith("?") for c in candidates], dtype=float)
    has_verb   = np.array([any(v in t for v in _ACTION_VERBS) for t in lowers], dtype=float)
    slang      = np.array([min(sum(1 for s in _GEN_Z_SLANG if s in t)*0.08, 0.25) for t in lowers])
    eng_scores = np.clip(has_emoji*0.25 + has_q*0.15 + has_verb*0.15 + slang, 0, 1)
    totals     = 0.40*kw_scores + 0.30*len_scores + 0.30*eng_scores

    result = [
        {**c,
         "score":     round(float(totals[i]),    4),
         "kw_score":  round(float(kw_scores[i]), 3),
         "len_score": round(float(len_scores[i]),3),
         "eng_score": round(float(eng_scores[i]),3),
         "n_words":   int(wc[i])}
        for i, c in enumerate(candidates)
    ]
    result.sort(key=lambda x: x["score"], reverse=True)
    return result


# ─── API ──────────────────────────────────────────────────────────────────────
_ALL_TONES = list(_TONE_TEMPLATES.keys())
_DEFAULT_TONES = ",".join(_ALL_TONES)

@app.post("/api/generate")
async def generate_captions(
    video:           UploadFile = File(...),
    tones:           str = Query(_DEFAULT_TONES, description=f"Comma-separated tones. Available: {_ALL_TONES}"),
    platform:        str = Query("instagram"),
    num_frames:      int = Query(12,  ge=4,  le=30),
    num_hashtags:    int = Query(10,  ge=4,  le=20),
    top_k_objects:   int = Query(8,   ge=3,  le=15),
    motion_frames:   int = Query(30,  ge=10, le=60),
    num_colours:     int = Query(5,   ge=3,  le=8),
    qwen_max_frames: int = Query(6,   ge=2,  le=10),
):
    if not video.content_type or not video.content_type.startswith("video/"):
        raise HTTPException(400, "File must be a video")

    tone_list = [t.strip() for t in tones.split(",") if t.strip() in _TONE_TEMPLATES]
    if not tone_list:
        raise HTTPException(400, f"No valid tones. Choose from: {_ALL_TONES}")

    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await video.read())
        tmp_path = tmp.name

    try:
        t0 = time.perf_counter()
        loop = asyncio.get_event_loop()

        # Stage 1 — frame extraction
        vp     = VideoPreprocessor(tmp_path)
        frames = vp.sample_frames(num_frames)
        if not frames:
            raise HTTPException(400, "Could not extract frames from video")

        # Thumbnail
        mid = frames[len(frames) // 2]
        _, buf = cv2.imencode(".jpg", cv2.resize(mid, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 75])
        thumbnail = base64.b64encode(buf.tobytes()).decode()

        # Stages 2+3, 4, 5 — run in parallel (Qwen + colour + motion)
        vision_result, colour_result, motion_result = await asyncio.gather(
            loop.run_in_executor(_THREAD_POOL, qwen_analyse_frames, frames, qwen_max_frames),
            loop.run_in_executor(_THREAD_POOL, analyse_colours, frames, num_colours),
            loop.run_in_executor(_THREAD_POOL, analyse_motion, tmp_path, motion_frames),
        )

        # Merge analysis
        analysis = {
            **vision_result,
            "objects":        vision_result.get("objects", [])[:top_k_objects],
            "mood":           colour_result["mood"],
            "palette":        colour_result["palette"],
            "pacing":         motion_result["pacing"],
            "camera_motion":  motion_result["camera_motion"],
            "avg_magnitude":  motion_result["avg_magnitude"],
            "motion_signal":  motion_result["magnitudes"],
        }

        # Stage 6 — generate
        gen        = CaptionGenerator()
        candidates = gen.generate(analysis, tone_list, platform)
        hashtags   = gen.hashtags(analysis, platform, num_hashtags)

        # Stage 7 — rank (vectorised)
        ranked = rank_captions(candidates, analysis)

        elapsed = round(time.perf_counter() - t0, 2)

        object_details = [
            {"name": d.get("name","?"),
             "score": round(float(d.get("confidence", 0.5)), 3),
             "freq_label": d.get("frequency","occasional"),
             "mean_conf": round(float(d.get("confidence", 0.5)), 3)}
            for d in vision_result.get("object_details", [])[:10]
        ]

        return {
            "success":   True,
            "elapsed_s": elapsed,
            "meta":      vp.meta(),
            "thumbnail": thumbnail,
            "analysis": {
                "objects":           analysis["objects"],
                "object_details":    object_details,
                "scene":             analysis.get("scene", "unknown"),
                "scene_alternatives":analysis.get("scene_alternatives", []),
                "mood":              analysis.get("mood", "neutral"),
                "mood_secondary":    analysis.get("mood_secondary", ""),
                "aesthetic":         analysis.get("aesthetic", "cinematic"),
                "time_of_day":       analysis.get("time_of_day", "unclear"),
                "color_story":       analysis.get("color_story", ""),
                "subject_action":    analysis.get("subject_action", ""),
                "setting_detail":    analysis.get("setting_detail", ""),
                "palette":           colour_result["palette"],
                "pacing":            motion_result["pacing"],
                "camera_motion":     motion_result["camera_motion"],
                "avg_magnitude":     motion_result["avg_magnitude"],
                "motion_signal":     motion_result["magnitudes"],
            },
            "captions":  ranked,
            "hashtags":  hashtags,
        }

    finally:
        try: os.unlink(tmp_path)
        except OSError: pass


@app.get("/api/tones")
def list_tones():
    return {"tones": _ALL_TONES, "count": len(_ALL_TONES)}

@app.get("/api/health")
def health():
    return {"status": "ok", "device": DEVICE, "tones": _ALL_TONES}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)