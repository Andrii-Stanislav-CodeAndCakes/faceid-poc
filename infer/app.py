# infer/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Tuple, Iterator, Literal
import os
import cv2
import numpy as np
from collections import deque
import logging


# --------- InsightFace ----------
from insightface.app import FaceAnalysis

log = logging.getLogger("infer")

DEBUG = os.getenv("DEBUG", "0") == "1"

# --------- ACTIONS ----------

EMOTION_ENABLE = os.getenv("EMOTION_ENABLE", "1") == "1"
EMOTION_MODEL = os.getenv("EMOTION_MODEL", "enet_b0_8_best_afew")

app = FastAPI(title="Infer Service")

# ---- Pydantic models (єдине джерело правди для цього сервісу) ----
EmotionLabel = Literal[
    "neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt"
]

class ActionOut(BaseModel):
    label: str
    confidence: float


class EmotionOut(BaseModel):
    label: EmotionLabel
    confidence: float

class DetectionOut(BaseModel):
    t_ms: int
    bbox: List[float]                       # [x, y, w, h] у [0..1]
    embedding: Optional[List[float]] = None # 512 floats
    det_score: Optional[float] = None
    emotion: Optional[EmotionOut] = None
    action: Optional[ActionOut] = None

class InferResponse(BaseModel):
    fps_real: float
    frames_processed: int
    last_t_ms: int
    detections: List[DetectionOut]

class InferRequest(BaseModel):
    video_path: str
    fps_sample: float = Field(5, ge=0, description="Скільки кадрів/с семплити (0 = кожен кадр).")
    det_size: int = Field(640, description="Сайд детектора InsightFace (квадрат).")
    provider: str = Field("auto", description="auto | cpu | cuda")
    return_embeddings: bool = Field(True, description="Чи повертати ембедінги (512).")
    return_emotions: bool = Field(False, description="Чи обчислювати емоції.")
    return_actions: bool = Field(False, description="Чи обчислювати дію (action).") 

class ImageInferRequest(BaseModel):
    image_path: str
    provider: str = "auto"
    det_size: int = 640
    return_embeddings: bool = True
    return_emotions: bool = False

class ImageFaceOut(BaseModel):
    bbox: List[float]            # [x,y,w,h] в [0..1]
    det_score: float
    embedding: Optional[List[float]] = None
    emotion: Optional[EmotionOut] = None

class ImageInferResponse(BaseModel):
    faces: List[ImageFaceOut]

# ---- InsightFace singleton ----
_face_app: Optional[FaceAnalysis] = None
_ctx_id: int = -2
_det_size_cached: Tuple[int,int] = (0, 0)

def _ctx_from_provider(provider: str) -> int:
    provider = (provider or "auto").lower()
    if provider == "cpu":
        return -1
    if provider == "cuda":
        return 0
    env = os.getenv("INFER_DEVICE", "").lower()
    return 0 if env == "cuda" else -1

def init_insightface(ctx_id: int, det_size: Tuple[int,int]) -> FaceAnalysis:
    global _face_app, _ctx_id, _det_size_cached
    if _face_app is None or _ctx_id != ctx_id or _det_size_cached != det_size:
        fa = FaceAnalysis(name="buffalo_l")
        fa.prepare(ctx_id=ctx_id, det_size=det_size)
        _face_app = fa
        _ctx_id = ctx_id
        _det_size_cached = det_size
    return _face_app

# ---- утиліти ----
def iter_sampled_frames(cap: cv2.VideoCapture, fps_sample: float) -> Iterator[Tuple[int, int, np.ndarray]]:
    """
    Yield (abs_frame_idx, t_ms, frame) з коректним абсолютним t_ms.
    """
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps_sample and fps_sample > 0:
        step = max(1, int(round(fps / fps_sample)))
    else:
        step = 1

    while True:
        for _ in range(step - 1):
            if not cap.grab():
                return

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

# ---- HSEmotion (правильний імпорт) ----
EMOTION_MIN_CONF = float(os.getenv("EMOTION_MIN_CONF", "0.0"))

# порядок класів у HSEmotion: Anger, Contempt, Disgust, Fear, Happiness, Neutral, Sadness, Surprise
_HSE_LABELS = ["anger","contempt","disgust","fear","happiness","neutral","sadness","surprise"]

# наш канонічний набір:
_CANON_LABELS = ["neutral","happy","sad","surprise","fear","disgust","anger","contempt"]
# мапа з HSE -> наш лейбл
_MAP_HSE_TO_CANON = {
    "anger":"anger","contempt":"contempt","disgust":"disgust","fear":"fear",
    "happiness":"happy","neutral":"neutral","sadness":"sad","surprise":"surprise",
}

_EMO = None

def _get_emotion_model():
    """
    Ледаче створення моделі емоцій з патчем для PyTorch 2.6:
    - torch.load за замовчуванням weights_only=True → примусово вимикаємо (False),
      бо чекпойнт HSEmotion зберігає цілий об'єкт моделі.
    - додаємо у whitelist клас timm EfficientNet для безпечного вантаження.
    """
    global _EMO
    if _EMO is not None:
        return _EMO

    # --- PyTorch 2.6 compatibility patch for old checkpoints ---
    try:
        import torch, inspect

        # 1) примусово вимикаємо weights_only
        if 'weights_only' in inspect.signature(torch.load).parameters:
            _orig_load = torch.load

            def _patched_load(*args, **kwargs):
                kwargs.setdefault('weights_only', False)  # ми довіряємо офіційному чекпойнту HSEmotion
                return _orig_load(*args, **kwargs)

            torch.load = _patched_load  # глобальний патч (лише в межах цього процесу)

        # 2) дозволяємо клас EfficientNet з timm
        try:
            from timm.models.efficientnet import EfficientNet  # noqa: F401
            import torch.serialization as ts
            if hasattr(ts, "add_safe_globals"):
                ts.add_safe_globals([EfficientNet])
        except Exception:
            pass
    except Exception:
        # якщо torch/inspect раптом не імпортуються — пропускаємо, хай впаде нижче з явною помилкою
        pass
    # --- /patch ---

    # Імпорт самого розпізнавача емоцій
    try:
        from hsemotion.facial_emotions import HSEmotionRecognizer
    except Exception as e:
        raise RuntimeError("hsemotion не встановлено або змінився API пакета") from e

    model_name = os.getenv("EMOTION_MODEL", "enet_b0_8_best_afew")
    _EMO = HSEmotionRecognizer(model_name=model_name, device='cpu')
    return _EMO


def _predict_emotion_bgr(face_bgr: np.ndarray):
    """Повертає (label, confidence) у нашій нотації або None, якщо conf нижче порога."""
    if face_bgr is None or face_bgr.size == 0:
        return None
    emo = _get_emotion_model()
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    # Повертає (pred_label_str, scores); scores — логіти за замовч., попросимо ймовірності
    pred_label, probs = emo.predict_emotions(rgb, logits=False)
    label_hse = pred_label.strip().lower()
    label_canon = _MAP_HSE_TO_CANON.get(label_hse)
    if label_canon is None:
        return None
    # впевненість — беремо max(probabilities) або індекс за таблицею
    try:
        idx = _HSE_LABELS.index(label_hse)
        conf = float(probs[idx])
    except Exception:
        conf = float(np.max(probs))
    if conf < EMOTION_MIN_CONF:
        return None
    return label_canon, conf

# ---- основна ф-я детекції ----
def detect_faces_and_embed(
    frame: np.ndarray,
    fa: FaceAnalysis,
    return_embeddings: bool,
    return_emotion: bool = False,
):
    """
    Повертає список: ((x1,y1,x2,y2), embedding|None, det_score, emotion|(label,confidence)|None)
    bbox — у ПІКСЕЛЯХ.
    """
    faces = fa.get(frame)
    out = []
    H, W = frame.shape[:2]

    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int).tolist()

        # clamp у межі кадру
        x1c = max(0, min(W - 1, x1))
        y1c = max(0, min(H - 1, y1))
        x2c = max(x1c + 1, min(W, x2))
        y2c = max(y1c + 1, min(H, y2))

        emb = None
        if return_embeddings:
            if getattr(f, "normed_embedding", None) is not None:
                emb = f.normed_embedding.astype(np.float32)
            elif getattr(f, "embedding", None) is not None:
                emb = f.embedding.astype(np.float32)

        score = float(getattr(f, "det_score", 0.0))

        emo = None
        if return_emotion and EMOTION_ENABLE:
            crop = frame[y1c:y2c, x1c:x2c]
            emo = _predict_emotion_bgr(crop)  # (label, conf) | None

        out.append(((x1, y1, x2, y2), emb, score, emo))

    return out

# ---- ACTIONS (Kinetics-400 via torchvision r2plus1d_18) ----
ACTION_ENABLE = os.getenv("ACTION_ENABLE", "1") == "1"
ACTION_MODEL = os.getenv("ACTION_MODEL", "r2plus1d_18")  # поки не перемикаємо, але залишимо для майбутнього
ACTION_MIN_CONF = float(os.getenv("ACTION_MIN_CONF", "0.40")) # збільшити пізніше щоб пропускати менш впевнені дії
ACTION_CLIP_LEN = int(os.getenv("ACTION_CLIP_LEN", "16"))
ACTION_INPUT_SIZE = int(os.getenv("ACTION_INPUT_SIZE", "112"))
ACTION_STRIDE = int(os.getenv("ACTION_STRIDE", "2"))  # рахувати кожен 2-й семпл

_action_model = None
_action_labels = None
_action_frames = deque(maxlen=ACTION_CLIP_LEN)
_action_frame_i = 0

def _ensure_action_model_loaded():
    """Завантажити r2plus1d_18 і зробити короткий warmup, щоб ловити помилки одразу."""
    try:
        import torch
        model, labels = _get_action_model()
        with torch.no_grad():
            d = ACTION_INPUT_SIZE
            t = ACTION_CLIP_LEN
            dummy = torch.zeros(1, 3, t, d, d)
            _ = model(dummy)  # warmup
        if DEBUG:
            n = len(labels) if labels else "?"
            log.info(f"[action] model ready: r2plus1d_18, classes={n}")
    except Exception as e:
        log.exception("action:model_load_failed")
        raise


_action_weights = None

def _get_action_model():
    """
    Завантажуємо torchvision r2plus1d_18 (Kinetics-400) та категорії з weights.meta["categories"].
    Працює на CPU.
    """
    global _action_model, _action_labels
    if _action_model is not None:
        return _action_model, _action_labels

    import torch
    from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

    weights = R2Plus1D_18_Weights.KINETICS400_V1
    model = r2plus1d_18(weights=weights)
    model.eval()
    _action_model = model
    # meta може бути порожнім або без ключів mean/std у деяких версіях torchvision
    meta = getattr(weights, "meta", {}) or {}
    _action_labels = meta.get("categories") or meta.get("classes") or None
    # збережемо weights для подальшого використання у препроцесі
    global _action_weights
    _action_weights = weights
    return _action_model, _action_labels


def _action_push_frame(frame_bgr: np.ndarray):
    """Покласти фрейм у буфер (RGB, 112x112)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, (ACTION_INPUT_SIZE, ACTION_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    _action_frames.append(img)

def _action_predict_if_ready() -> Optional[Tuple[str, float]]:
    """Якщо у буфері є ACTION_CLIP_LEN кадрів — повернути (label, conf), інакше None."""
    if not ACTION_ENABLE or len(_action_frames) < ACTION_CLIP_LEN:
        return None

    import torch
    from torchvision.models.video import R2Plus1D_18_Weights

    model, labels = _get_action_model()
    # використовуй вже завантажені weights, або падни на дефолтні
    weights = _action_weights or R2Plus1D_18_Weights.KINETICS400_V1
    meta = getattr(weights, "meta", {}) or {}

    clip = np.stack(list(_action_frames), axis=0)  # [T,H,W,C], RGB uint8
    x = torch.from_numpy(clip).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0  # [1,3,T,H,W]

    # Надійний fallback: якщо в meta немає mean/std — беремо стандарт Kinetics-400
    mean_list = meta.get("mean", [0.43216, 0.394666, 0.37645])
    std_list  = meta.get("std",  [0.22803, 0.22145, 0.216989])
    mean = torch.tensor(mean_list, dtype=x.dtype).view(1, 3, 1, 1, 1)
    std  = torch.tensor(std_list,  dtype=x.dtype).view(1, 3, 1, 1, 1)
    x = (x - mean) / std


    with torch.no_grad():
        logits = model(x)
        probs = logits.softmax(dim=1)[0].cpu().numpy()

    idx = int(probs.argmax())
    conf = float(probs[idx])
    if conf < ACTION_MIN_CONF:
        return None

    label = labels[idx] if labels and 0 <= idx < len(labels) else f"class_{idx}"
    return label, conf

# ---- ендпоїнти ----
# --- health ---
@app.get("/health")
@app.get("/healthz")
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

    action_current: Optional[Tuple[str, float]] = None
    if req.return_actions and ACTION_ENABLE:
        global _action_frame_i
        _action_frames.clear()
        _action_frame_i = 0
        
        try:
            _ensure_action_model_loaded()
        except Exception:
            # Якщо модель не завантажилась — працюємо без дій, але не падаємо всім сервісом
            pass

    try:
        for _, t_ms, frame in iter_sampled_frames(cap, req.fps_sample):
            h, w = frame.shape[:2]

            if req.return_actions and ACTION_ENABLE:
                _action_push_frame(frame)
                if (_action_frame_i % max(1, ACTION_STRIDE)) == 0:
                    try:
                        maybe = _action_predict_if_ready()
                        if maybe is not None:
                            action_current = maybe   # ← лише оновлюємо
                            if DEBUG:
                                log.info(f"[action] t={t_ms} label={maybe[0]} conf={maybe[1]:.3f}")
                    except Exception:
                        if DEBUG:
                            log.exception("action:predict_failed")
                        pass
                _action_frame_i += 1
    
            for (x1, y1, x2, y2), emb, det_score, emo in detect_faces_and_embed(
                frame, fa, req.return_embeddings, return_emotion=req.return_emotions
            ):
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
                        emotion=None if emo is None else EmotionOut(label=emo[0], confidence=emo[1]),
                        action=None if action_current is None else ActionOut(label=action_current[0], confidence=action_current[1]),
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
        raise HTTPException(status_code=400, detail=f"Image not found: {req.image_path}")

    img = cv2.imread(req.image_path)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot read image")

    fa = init_insightface(_ctx_from_provider(req.provider), (req.det_size, req.det_size))
    h, w = img.shape[:2]
    outs: List[ImageFaceOut] = []
    for (x1,y1,x2,y2), emb, det_score, emo in detect_faces_and_embed(
        img, fa, req.return_embeddings, return_emotion=req.return_emotions
    ):
        nx = _clip01(x1 / w); ny = _clip01(y1 / h)
        nw = _clip01(max(1, x2 - x1) / w); nh = _clip01(max(1, y2 - y1) / h)
        outs.append(ImageFaceOut(
            bbox=[float(nx), float(ny), float(nw), float(nh)],
            det_score=float(det_score),
            embedding=(emb.tolist() if emb is not None else None),
            emotion=None if emo is None else EmotionOut(label=emo[0], confidence=emo[1]),
        ))
    return ImageInferResponse(faces=outs)
