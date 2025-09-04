import os, time, logging, base64, tempfile, subprocess, glob
from typing import Optional, List, Dict, Any
import cv2
import numpy as np
import insightface
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# -------- logging setup --------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("infer")

app = FastAPI()

# lazy model
_face_app = None
def ensure_model():
    global _face_app
    if _face_app is None:
        t0 = time.time()
        log.info("model:loading name=buffalo_l providers=CPU")
        try:
            fa = insightface.app.FaceAnalysis(name="buffalo_l")
            fa.prepare(ctx_id=-1, det_size=(640, 640))
            _face_app = fa
            log.info(f"model:ready det_size=(640,640) load_ms={(time.time()-t0)*1000:.0f}")
        except Exception as e:
            log.exception("model:load_failed")
            raise HTTPException(status_code=503, detail=f"model_not_ready:{type(e).__name__}")
    return _face_app

class InferVideoRequest(BaseModel):
    video_path: str
    fps_sample: Optional[int] = 5

class UploadVideoRequest(BaseModel):
    data_b64: str
    fps_sample: Optional[int] = 5

@app.get("/healthz")
async def healthz():
    return {"ok": True, "model_loaded": _face_app is not None}

# -------- helpers --------
LOG_EVERY_N_FRAMES = int(os.getenv("LOG_EVERY_N_FRAMES", "50"))

def extract_embedding(fa, face, frame=None):
    emb = getattr(face, "embedding", None)
    if emb is None:
        emb = getattr(face, "normed_embedding", None)
    if emb is None and frame is not None and hasattr(face, "calc_embedding"):
        try:
            rec = fa.models.get("recognition")
            if rec is not None:
                emb = face.calc_embedding(rec, frame)
        except Exception:
            emb = None
    if isinstance(emb, np.ndarray):
        emb = emb.astype(float).tolist()
    elif emb is not None:
        emb = [float(x) for x in emb]
    return emb

def run_faces_on_frames(fa, frames: List[np.ndarray], fps: float, stride: int, frames_total: int) -> Dict[str, Any]:
    dets: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, frame in enumerate(frames):
        if LOG_EVERY_N_FRAMES and i % LOG_EVERY_N_FRAMES == 0:
            log.debug(f"infer:frame i={i}/{len(frames)}")
        h, w = frame.shape[:2]
        faces = fa.get(frame)
        if LOG_EVERY_N_FRAMES and i % LOG_EVERY_N_FRAMES == 0:
            log.debug(f"infer:faces i={i} count={len(faces)}")
        t_ms = int((i / max(fps, 1.0)) * 1000.0)
        for f in faces:
            x1, y1, x2, y2 = [int(v) for v in f.bbox]
            bbox_norm = [x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h]
            emb = extract_embedding(fa, f, frame)
            dets.append({"t_ms": t_ms, "bbox": bbox_norm, "embedding": emb})
    log.info(f"infer:frames_processed={len(frames)} detections={len(dets)} dur_ms={(time.time()-t0)*1000:.0f}")
    return {
        "fps": fps,
        "frames_total": frames_total,
        "frames_processed": len(frames),
        "stride": stride,
        "detections": dets,
    }

async def infer_video_ffmpeg(video_path: str, fps_sample: Optional[int], fa=None) -> Dict[str, Any]:
    if not os.path.exists(video_path):
        log.warning(f"ffmpeg:path_not_found path={video_path}")
        raise HTTPException(status_code=400, detail=f"Cannot open video: {video_path}")
    if fa is None:
        fa = ensure_model()
    with tempfile.TemporaryDirectory() as td:
        outdir = os.path.join(td, "frames")
        os.makedirs(outdir, exist_ok=True)
        fps = fps_sample or 5
        log.info(f"ffmpeg:extract start path={video_path} fps={fps}")
        t0 = time.time()
        cmd = [
            "ffmpeg","-hide_banner","-loglevel","error","-y",
            "-i", video_path, "-vf", f"fps={fps}", os.path.join(outdir, "%06d.jpg")
        ]
        subprocess.run(cmd, check=True)
        frames = []
        for fp in sorted(glob.glob(os.path.join(outdir, "*.jpg"))):
            img = cv2.imread(fp)
            if img is not None:
                frames.append(img)
        log.info(f"ffmpeg:extract done frames={len(frames)} dur_ms={(time.time()-t0)*1000:.0f}")
        return run_faces_on_frames(fa, frames, fps=fps, stride=1, frames_total=len(frames))

# -------- endpoints --------
@app.post("/infer/video")
async def infer_video(req: InferVideoRequest) -> Dict[str, Any]:
    t0 = time.time()
    log.info(f"/infer/video start path={req.video_path} fps_sample={req.fps_sample}")
    try:
        if not os.path.exists(req.video_path):
            raise HTTPException(status_code=400, detail=f"Cannot open video: {req.video_path}")

        cap = cv2.VideoCapture(req.video_path)
        if not cap.isOpened():
            log.warning("opencv:cannot_open falling_back=ffmpeg")
            return await infer_video_ffmpeg(req.video_path, req.fps_sample)

        fa = ensure_model()
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        stride = max(1, int(round((fps or 25.0) / float(req.fps_sample or 5))))
        frames, idx = [], 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % stride == 0:
                frames.append(frame)
            idx += 1
        cap.release()
        resp = run_faces_on_frames(fa, frames, fps=fps, stride=stride, frames_total=idx)
        log.info(f"/infer/video ok dur_ms={(time.time()-t0)*1000:.0f}")
        return resp
    except HTTPException:
        log.info(f"/infer/video http_error dur_ms={(time.time()-t0)*1000:.0f}")
        raise
    except Exception:
        log.exception("/infer/video failed")
        raise HTTPException(status_code=500, detail="infer_error")

@app.post("/infer/upload")
async def infer_upload(req: UploadVideoRequest) -> Dict[str, Any]:
    t0 = time.time()
    log.info(f"/infer/upload start fps_sample={req.fps_sample}")
    try:
        fa = ensure_model()
        raw = base64.b64decode(req.data_b64)
        with tempfile.TemporaryDirectory() as td:
            vpath = os.path.join(td, "in.mp4")
            with open(vpath, "wb") as f:
                f.write(raw)
            resp = await infer_video_ffmpeg(vpath, req.fps_sample, fa)
            log.info(f"/infer/upload ok dur_ms={(time.time()-t0)*1000:.0f}")
            return resp
    except HTTPException:
        log.info(f"/infer/upload http_error dur_ms={(time.time()-t0)*1000:.0f}")
        raise
    except Exception:
        log.exception("/infer/upload failed")
        raise HTTPException(status_code=500, detail="infer_error")
