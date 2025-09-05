# infer/app.py
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field
from typing import List, Optional, Tuple, Iterator
import os
import cv2
import numpy as np
import uuid

# --------- InsightFace ----------
from insightface.app import FaceAnalysis

app = FastAPI(title="Infer Service")

# ---- Pydantic models ----
class InferRequest(BaseModel):
    video_path: str
    fps_sample: float = Field(5, ge=0, description="Скільки кадрів на секунду семплити (0 = кожен кадр).")
    det_size: int = Field(640, description="Розмір детектора InsightFace (детектор ресайзниться у квадрат det_size).")
    provider: str = Field("auto", description="auto | cpu | cuda")
    return_embeddings: bool = Field(True, description="Чи повертати ембедінги (512).")

class DetectionOut(BaseModel):
    t_ms: int
    bbox: List[float]            # [x, y, w, h] у [0..1]
    embedding: Optional[List[float]] = None
    det_score: Optional[float] = None

class InferResponse(BaseModel):
    fps_real: float
    frames_processed: int
    last_t_ms: int
    detections: List[DetectionOut]

class ImageInferRequest(BaseModel):
    image_path: str
    provider: str = "auto"
    det_size: int = 640
    return_embeddings: bool = True

class ImageFaceOut(BaseModel):
    bbox: List[float]           # [x,y,w,h] в [0..1]
    det_score: float
    embedding: Optional[List[float]] = None

class ImageInferResponse(BaseModel):
    faces: List[ImageFaceOut]
    
# ---- InsightFace singleton ----
_face_app: Optional[FaceAnalysis] = None
_ctx_id: int = -2               # маркер «ще не ініціалізовано»
_det_size_cached: Tuple[int,int] = (0, 0)

def _ctx_from_provider(provider: str) -> int:
    provider = (provider or "auto").lower()
    if provider == "cpu":
        return -1
    if provider == "cuda":
        return 0
    # auto
    env = os.getenv("INFER_DEVICE", "").lower()
    if env == "cuda":
        return 0
    return -1

def init_insightface(ctx_id: int, det_size: Tuple[int,int]) -> FaceAnalysis:
    global _face_app, _ctx_id, _det_size_cached
    if _face_app is None or _ctx_id != ctx_id or _det_size_cached != det_size:
        fa = FaceAnalysis(name="buffalo_l")   # має детектор + ембедер
        fa.prepare(ctx_id=ctx_id, det_size=det_size)
        _face_app = fa
        _ctx_id = ctx_id
        _det_size_cached = det_size
    return _face_app

# ---- утиліти ----
def iter_sampled_frames(cap: cv2.VideoCapture, fps_sample: float) -> Iterator[Tuple[int, int, np.ndarray]]:
    """
    Yield (abs_frame_idx, t_ms, frame) з правильним абсолютним часом кадру.
    Використовує POS_MSEC якщо доступний (VFR-safe), інакшеfallback через abs_idx/fps.
    """
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps_sample and fps_sample > 0:
        step = max(1, int(round(fps / fps_sample)))
    else:
        step = 1

    while True:
        # пропускаємо step-1 кадрів якнайдешевше
        for _ in range(step - 1):
            if not cap.grab():
                return

        # читаємо потрібний кадр
        if not cap.grab():
            return
        abs_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        ok, frame = cap.retrieve()
        if not ok:
            return

        pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        if pos_msec and pos_msec > 0:
            t_ms = int(round(pos_msec))
        else:
            fps_val = fps if fps > 1e-6 else 25.0
            t_ms = int(round(abs_idx * 1000.0 / fps_val))

        yield abs_idx, t_ms, frame

def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

# ---- основна ф-я детекції ----
def detect_faces_and_embed(frame: np.ndarray, fa: FaceAnalysis, return_embeddings: bool) -> List[Tuple[Tuple[int,int,int,int], Optional[np.ndarray], float]]:
    """
    Повертає список ((x1,y1,x2,y2), embedding|None, det_score)
    bbox у пікселях, embedding — 512 float32 (нормалізований у InsightFace).
    """
    faces = fa.get(frame)  # BGR очікується — OpenCV якраз BGR
    out = []
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int).tolist()
        emb = None
        if return_embeddings:
            # у FaceAnalysis є .normed_embedding (краще) або .embedding
            if hasattr(f, "normed_embedding") and f.normed_embedding is not None:
                emb = f.normed_embedding.astype(np.float32)
            else:
                emb = f.embedding.astype(np.float32) if getattr(f, "embedding", None) is not None else None
        score = float(getattr(f, "det_score", 0.0))
        out.append(((x1, y1, x2, y2), emb, score))
    return out

# ---- ендпоїнти ----
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/infer/video", response_model=InferResponse)
def infer_video(req: InferRequest):
    if not os.path.exists(req.video_path):
        raise HTTPException(status_code=400, detail=f"Video not found: {req.video_path}")

    cap = cv2.VideoCapture(req.video_path)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Cannot open video")

    ctx_id = _ctx_from_provider(req.provider)
    fa = init_insightface(ctx_id=ctx_id, det_size=(req.det_size, req.det_size))

    detections: List[DetectionOut] = []
    frames_processed = 0
    last_t_ms = 0
    fps_real = cap.get(cv2.CAP_PROP_FPS) or 25.0

    try:
        for _, t_ms, frame in iter_sampled_frames(cap, req.fps_sample):
            h, w = frame.shape[:2]
            for (x1, y1, x2, y2), emb, det_score in detect_faces_and_embed(frame, fa, req.return_embeddings):
                # нормалізація bbox -> [x, y, w, h] у 0..1
                nx = _clip01(x1 / w)
                ny = _clip01(y1 / h)
                nw = _clip01(max(1, x2 - x1) / w)
                nh = _clip01(max(1, y2 - y1) / h)

                detections.append(
                    DetectionOut(
                        t_ms=int(t_ms),
                        bbox=[float(nx), float(ny), float(nw), float(nh)],
                        embedding=(emb.tolist() if emb is not None else None),
                        det_score=det_score,
                    )
                )
            frames_processed += 1
            last_t_ms = t_ms
    finally:
        cap.release()

    return InferResponse(
        fps_real=float(fps_real),
        frames_processed=frames_processed,
        last_t_ms=int(last_t_ms),
        detections=detections,
    )

@app.post("/infer/image", response_model=ImageInferResponse)
def infer_image(req: ImageInferRequest):
    if not os.path.exists(req.image_path):
        raise HTTPException(400, f"Image not found: {req.image_path}")

    img = cv2.imread(req.image_path)
    if img is None:
        raise HTTPException(400, "Cannot read image")

    fa = init_insightface(_ctx_from_provider(req.provider), (req.det_size, req.det_size))
    h, w = img.shape[:2]
    outs = []
    for (x1,y1,x2,y2), emb, det_score in detect_faces_and_embed(img, fa, req.return_embeddings):
        nx = _clip01(x1 / w); ny = _clip01(y1 / h)
        nw = _clip01(max(1, x2 - x1) / w); nh = _clip01(max(1, y2 - y1) / h)
        outs.append(ImageFaceOut(
            bbox=[float(nx), float(ny), float(nw), float(nh)],
            det_score=float(det_score),
            embedding=(emb.tolist() if emb is not None else None)
        ))
    return ImageInferResponse(faces=outs)