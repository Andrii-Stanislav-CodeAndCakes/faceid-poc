# infer/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Tuple, Iterator, Literal, Dict
import os
from dataclasses import dataclass, field
import cv2
import numpy as np
from collections import deque
import logging
import re, json

# ---- Person detector (YOLO) + fallback ----
try:
    from ultralytics import YOLO  # буде None, якщо пакет не встановлено
except Exception:
    YOLO = None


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
ACTION_MIN_CONF = float(os.getenv("ACTION_MIN_CONF", "0.00")) # increase later to allow less confident actions
ACTION_CLIP_LEN = int(os.getenv("ACTION_CLIP_LEN", "16"))
ACTION_INPUT_SIZE = int(os.getenv("ACTION_INPUT_SIZE", "112"))
ACTION_STRIDE = int(os.getenv("ACTION_STRIDE", "2"))  # рахувати кожен 2-й семпл

# ---- tracking & smoothing (ENV) ----
TRACK_IOU_MATCH  = float(os.getenv("TRACK_IOU_MATCH",  "0.30"))  # IoU для матчінгу треків
TRACK_MAX_MISSES = int(os.getenv(  "TRACK_MAX_MISSES", "15"))    # скільки кадрів можна «промахнутись»
ACTION_SMOOTH_WIN = int(os.getenv("ACTION_SMOOTH_WIN", "8"))     # вікно для згладжування предиктів


_action_model = None
_action_labels = None
_action_frames = deque(maxlen=ACTION_CLIP_LEN)
_action_frame_i = 0

# ====== ACTION label mapping & whitelist ======

def _canon_label(s: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", s.strip().lower().replace(" ", "_")).strip("_")

# читаємо вайтлист із ENV
def _parse_action_whitelist() -> set:
    raw = os.getenv("ACTION_WHITELIST", "")
    toks = re.split(r"[,\s]+", raw)
    return { _canon_label(t) for t in toks if t.strip() }

ACTION_WL = _parse_action_whitelist()
ACTION_OTHER_LABEL = (_canon_label(os.getenv("ACTION_OTHER_LABEL", "")) or None)

# дефолтні аліаси Kinetics400 -> домен готелю
_DEFAULT_ALIASES = {
    # базові прямо
    "walking": "walking",
    "running": "running",
    "jogging": "running",
    "standing": "standing",
    "sitting": "sitting",
    "sitting_down": "sitting",
    "lying": "lying_down",
    "lying_down": "lying_down",
    "sleeping": "sleeping",
    "hugging": "hugging",
    "handshaking": "handshaking",
    "shake_hands": "handshaking",
    "fighting": "fighting",
    "wrestling": "fighting",
    "punching_person": "fighting",
    "arguing": "arguing",
    "carrying": "carrying",
    "carrying_bag": "carrying",
    "carrying_box": "carrying",
    "drinking": "drinking",
    "drinking_water": "drinking",
    "drinking_beer": "drinking",
    "eating": "eating",
    "eating_chips": "eating",
    "eating_hotdog": "eating",
    "eating_doughnuts": "eating",

    # телефон/комп’ютер
    "phoning": "using_phone",
    "talking_on_phone": "using_phone",
    "answering_phone": "using_phone",
    "texting": "using_phone",
    "using_cell_phone": "using_phone",

    "using_computer": "working_on_computer",
    "typing": "working_on_computer",
    "typing_on_computer": "working_on_computer",
    "working_on_laptop": "working_on_computer",
    "operating_computer": "working_on_computer",

    # двері ~ вхід/вихід (грубо)
    "opening_door": "entering",
    "open_door": "entering",
    "closing_door": "exiting",
    "leaving": "exiting",
}

# дозволяємо розширити аліаси через ENV (JSON-об’єкт {"raw":"mapped"})
_env_alias = os.getenv("ACTION_LABEL_ALIASES", "").strip()
if _env_alias:
    try:
        _DEFAULT_ALIASES.update({
            _canon_label(k): _canon_label(v)
            for k, v in json.loads(_env_alias).items()
        })
    except Exception:
        if DEBUG:
            log.exception("[action] bad ACTION_LABEL_ALIASES JSON")

# один-раз лог щоб не засмічувати
_seen_filtered = set()

def _map_action_label(raw_label: str, conf: float) -> Optional[Tuple[str, float]]:
    """
    Повертає (mapped_label, conf) якщо лейбл проходить через аліаси/вайтлист.
    Якщо лейбл не у вайтлисті і ACTION_OTHER_LABEL=None — повертає None (дроп).
    """
    lbl = _canon_label(raw_label)
    lbl = _DEFAULT_ALIASES.get(lbl, lbl)   # застосовуємо аліаси
    lbl = _canon_label(lbl)

    # якщо вайтлист порожній — нічого не фільтруємо
    if not ACTION_WL:
        return (lbl, conf)

    if lbl in ACTION_WL:
        return (lbl, conf)

    # не у WL → або 'other', або дроп
    if ACTION_OTHER_LABEL:
        return (ACTION_OTHER_LABEL, conf)

    if DEBUG:
        key = (raw_label, lbl)
        if key not in _seen_filtered:
            _seen_filtered.add(key)
            log.info(f"[action] filtered out '{raw_label}' → '{lbl}' (not in whitelist)")
    return None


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

def _init_person_detector():
    """Ледаче створення YOLO для класу 'person' (id=0). 
       Якщо немає ultralytics або PERSON_MODE != 'yolo' — повертає None (fallback)."""
    from inspect import isclass
    mode = os.getenv("PERSON_MODE", "yolo").strip().lower()
    if mode != "yolo":
        log.info("[person] detector=disabled (mode != yolo); fallback expand_face")
        return None

    if YOLO is None or not callable(YOLO) and not isclass(YOLO):
        log.warning("[person] ultralytics not available; fallback expand_face")
        return None

    model_name = os.getenv("PERSON_YOLO_MODEL", "yolov8n.pt")
    try:
        det = YOLO(model_name)
        log.info(f"[person] detector=YOLO model={model_name}")
        return det
    except Exception as e:
        log.warning(f"[person] YOLO init failed: {e}; fallback expand_face")
        return None

_PERSON_DET = _init_person_detector()

def _iou(a, b):
    """IoU для нормалізованих боксів [x,y,w,h] у [0..1]."""
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    inter_x1 = max(ax, bx); inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2); inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1); ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0: 
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1e-6, union)

def _detect_persons(frame_bgr: np.ndarray):
    """Повертає список person-боксів у нормалізованих координатах [x,y,w,h]."""
    if _PERSON_DET is None:
        return []
    try:
        conf = float(os.getenv("PERSON_CONF", "0.25"))
    except Exception:
        conf = 0.25

    res = _PERSON_DET(frame_bgr, classes=[0], conf=conf, verbose=False)[0]  # 0 = person
    h, w = frame_bgr.shape[:2]
    out = []
    boxes = getattr(res, "boxes", None)
    if boxes is None:
        return out
    xyxy = boxes.xyxy.detach().cpu().numpy()
    for x1, y1, x2, y2 in xyxy:
        x = float(x1 / w); y = float(y1 / h)
        bw = float((x2 - x1) / w); bh = float((y2 - y1) / h)
        # Відсікаємо дуже дрібні "люди"
        if bw > 0.02 and bh > 0.05:
            out.append([max(0.0, x), max(0.0, y),
                        min(1.0, bw), min(1.0, bh)])
    return out

def _expand_face_to_person(face_box):
    """Fallback: розширюємо face-бокс до приблизного person-бокса."""
    try:
        sx = float(os.getenv("PERSON_EXPAND_W", "2.2"))
        sy = float(os.getenv("PERSON_EXPAND_H", "3.0"))
    except Exception:
        sx, sy = 2.2, 3.0

    x, y, w, h = face_box
    cx, cy = x + w/2.0, y + h/2.0
    new_w = min(1.0, w * sx)
    new_h = min(1.0, h * sy)
    nx = cx - new_w/2.0
    ny = cy - new_h*0.35  # трохи вище щоб захопити тулуб
    nx2 = nx + new_w
    ny2 = ny + new_h
    nx  = max(0.0, nx); ny  = max(0.0, ny)
    nx2 = min(1.0, nx2); ny2 = min(1.0, ny2)
    return [nx, ny, max(1e-6, nx2 - nx), max(1e-6, ny2 - ny)]

def _assign_face_to_person(face_box, person_boxes):
    """Підбираємо person-бокс під face-бокс (спочатку за IoU, потім за вміщенням центру обличчя)."""
    if not person_boxes:
        return None
    best, best_iou = None, 0.0
    for pb in person_boxes:
        iou = _iou(face_box, pb)
        if iou > best_iou:
            best_iou, best = iou, pb
    if best and best_iou >= 0.05:
        return best

    fx, fy, fw, fh = face_box
    cx, cy = fx + fw/2.0, fy + fh/2.0
    for pb in person_boxes:
        px, py, pw, ph = pb
        if (px <= cx <= px+pw) and (py <= cy <= py+ph):
            return pb
    return None

def _crop_from_box(frame_bgr: np.ndarray, box_norm):
    """Кроп за нормалізованим боксом у пікселі (із clamp’ом до меж кадру)."""
    h, w = frame_bgr.shape[:2]
    x, y, bw, bh = box_norm
    x1 = int(np.clip(x * w, 0, w-1))
    y1 = int(np.clip(y * h, 0, h-1))
    x2 = int(np.clip((x + bw) * w, x1 + 1, w))
    y2 = int(np.clip((y + bh) * h, y1 + 1, h))
    return frame_bgr[y2 if y2 < y1 else y1 : y2, x2 if x2 < x1 else x1 : x2]

# ---------- Lightweight трекер по person-боксах ----------
@dataclass
class _Track:
    id: int
    box: List[float]                 # нормалізований [x,y,w,h]
    hits: int = 0
    misses: int = 0
    last_t_ms: int = 0
    frame_i: int = 0                 # лічильник кадрів у треку (для stride)
    hist: deque = field(default_factory=lambda: deque(maxlen=ACTION_SMOOTH_WIN))
    action_raw: Optional[Tuple[str, float]] = None          # останній сирий предикт
    action_smooth: Optional[Tuple[str, float]] = None       # згладжений предикт

_tracks: List[_Track] = []
_trk_next_id: int = 1

# Пер-трекові буфери для екшенів: track_id -> deque[T,H,W,C] (RGB)
_action_buffers: Dict[int, deque] = {}

def _trk_iou(a, b) -> float:
    return _iou(a, b)

def _tracker_reset():
    global _tracks, _trk_next_id, _action_buffers
    _tracks = []
    _trk_next_id = 1
    _action_buffers = {}

def _tracker_update(observed_boxes: List[List[float]], t_ms: int):
    """
    Оновити треки списком person-боксів (нормалізовані [x,y,w,h]).
    Грідний (greedy) матч за IoU.
    """
    global _tracks
    updated_ids = set()
    # матчуємо кожний спостережений бокс до найкращого треку
    for pb in observed_boxes:
        best_iou, best_idx = 0.0, -1
        for i, tr in enumerate(_tracks):
            iou = _trk_iou(pb, tr.box)
            if iou > best_iou:
                best_iou, best_idx = iou, i
        if best_iou >= TRACK_IOU_MATCH and best_idx >= 0:
            tr = _tracks[best_idx]
            tr.box = pb
            tr.hits += 1
            tr.misses = 0
            tr.last_t_ms = t_ms
            updated_ids.add(tr.id)
        else:
            # створюємо новий трек
            global _trk_next_id
            tr = _Track(id=_trk_next_id, box=pb, hits=1, misses=0, last_t_ms=t_ms)
            _trk_next_id += 1
            _tracks.append(tr)
            updated_ids.add(tr.id)

    # інкрементуємо промахи на треках, які не оновились
    alive = []
    for tr in _tracks:
        if tr.id not in updated_ids:
            tr.misses += 1
        if tr.misses <= TRACK_MAX_MISSES:
            alive.append(tr)
        else:
            # видаляємо буфер екшенів для цього треку
            _action_buffers.pop(tr.id, None)
    _tracks = alive

def _tracker_get_or_create_for_box(box: List[float], t_ms: int) -> _Track:
    """Знайти існуючий трек по IoU або створити новий на основі box."""
    best_iou, best = 0.0, None
    for tr in _tracks:
        iou = _trk_iou(box, tr.box)
        if iou > best_iou:
            best_iou, best = iou, tr
    if best is not None and best_iou >= TRACK_IOU_MATCH:
        best.box = box
        best.hits += 1
        best.misses = 0
        best.last_t_ms = t_ms
        return best
    # create
    global _trk_next_id
    tr = _Track(id=_trk_next_id, box=box, hits=1, misses=0, last_t_ms=t_ms)
    _trk_next_id += 1
    _tracks.append(tr)
    return tr

# ======== Per-track ACTION engine (буфери, інференс, згладжування) ========

def _ensure_track_buf(track_id: int) -> deque:
    """Повертає або створює буфер кадрів для треку (RGB 112x112), довжини ACTION_CLIP_LEN."""
    buf = _action_buffers.get(track_id)
    if buf is None:
        buf = deque(maxlen=ACTION_CLIP_LEN)
        _action_buffers[track_id] = buf
    return buf

def _preprocess_action_frame(crop_bgr: np.ndarray) -> np.ndarray:
    """BGR -> RGB, resize до ACTION_INPUT_SIZE."""
    if crop_bgr is None or crop_bgr.size == 0:
        # підсунемо чорний кадр, щоб не роняти пайплайн
        return np.zeros((ACTION_INPUT_SIZE, ACTION_INPUT_SIZE, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, (ACTION_INPUT_SIZE, ACTION_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    return img

def _predict_action_from_clip(frames_rgb: List[np.ndarray]) -> Optional[Tuple[str, float]]:
    """
    Інференс R2+1D на кліпі frames_rgb (список RGB uint8, розмір ACTION_INPUT_SIZE).
    Повертає (label, conf) або None, якщо conf < ACTION_MIN_CONF.
    """
    if len(frames_rgb) < ACTION_CLIP_LEN:
        return None

    import torch
    from torchvision.models.video import R2Plus1D_18_Weights

    model, labels = _get_action_model()
    weights = _action_weights or R2Plus1D_18_Weights.KINETICS400_V1
    meta = getattr(weights, "meta", {}) or {}

    clip = np.stack(frames_rgb, axis=0)  # [T,H,W,C], RGB uint8
    x = torch.from_numpy(clip).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0  # [1,3,T,H,W]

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
    return (label, conf)

def _smooth_action_update(tr: _Track, new_pred: Optional[Tuple[str, float]]):
    """
    Оновлює tr.action_raw та tr.action_smooth.
    Згладжування: majority-vote по label у вікні tr.hist + середня впевненість для цього label.
    """
    if new_pred is None:
        return
    tr.action_raw = new_pred
    tr.hist.append(new_pred)

    # підрахунок по лейблах у вікні
    counts: Dict[str, int] = {}
    conf_sums: Dict[str, float] = {}
    for lab, cf in tr.hist:
        counts[lab] = counts.get(lab, 0) + 1
        conf_sums[lab] = conf_sums.get(lab, 0.0) + cf

    # обираємо label з найбільшим count (у разі рівності — з більшою середньою впевненістю)
    best_label = max(counts.keys(), key=lambda k: (counts[k], conf_sums[k] / max(1, counts[k])))
    avg_conf = conf_sums[best_label] / max(1, counts[best_label])

    # невеликий бонус за “покриття” у вікні (менше миготіння)
    coverage = min(1.0, counts[best_label] / max(1, len(tr.hist)))
    smoothed_conf = float(0.5 * avg_conf + 0.5 * coverage)

    tr.action_smooth = (best_label, smoothed_conf)
    if DEBUG:
        log.info(f"[action][track#{tr.id}] raw={new_pred[0]}@{new_pred[1]:.2f} "
                 f"→ smooth={best_label}@{smoothed_conf:.2f} (win={len(tr.hist)})")

def _action_push_for_track(tr: _Track, crop_bgr: np.ndarray):
    """
    Кладе кадр у буфер треку й, якщо буфер готовий і виконано stride, рахує дію та оновлює згладження.
    """
    buf = _ensure_track_buf(tr.id)
    buf.append(_preprocess_action_frame(crop_bgr))
    tr.frame_i += 1

    # перевіряємо, чи час робити інференс
    if len(buf) >= ACTION_CLIP_LEN and (tr.frame_i % max(1, ACTION_STRIDE)) == 0:
        try:
            pred = _predict_action_from_clip(list(buf))
            mapped = None
            if pred is not None:
                mapped = _map_action_label(pred[0], pred[1])

            if mapped is not None:
                _smooth_action_update(tr, mapped)
        except Exception:
            if DEBUG:
                log.exception(f"[action][track#{tr.id}] predict failed")
            pred = None
        _smooth_action_update(tr, pred)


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

    # --- init actions/tracker ---
    action_enabled = bool(req.return_actions and ACTION_ENABLE)
    if action_enabled:
        try:
            _ensure_action_model_loaded()
        except Exception:
            # Модель не піднялась — працюємо без дій (але сервіс живий)
            if DEBUG:
                log.exception("action:model_not_ready")
            action_enabled = False
        # скидаємо треки/буфери
        _tracker_reset()

    try:
        for _, t_ms, frame in iter_sampled_frames(cap, req.fps_sample):
            h, w = frame.shape[:2]

            # 1) детектимо людей і оновлюємо трекер (якщо екшени увімкнені)
            person_boxes: List[List[float]] = []
            if action_enabled:
                try:
                    person_boxes = _detect_persons(frame) or []
                    _tracker_update(person_boxes, t_ms)
                except Exception:
                    # не зриваємо пайплайн, просто без people-boxes
                    if DEBUG:
                        log.exception("person/tracking:update_failed")
                    person_boxes = []

            # 2) обробляємо обличчя (bbox у відповіді лишається FACE — сумісно з БД)
            for (x1, y1, x2, y2), emb, det_score, emo in detect_faces_and_embed(
                frame, fa, req.return_embeddings, return_emotion=req.return_emotions
            ):
                # нормалізація FACE -> [x,y,w,h] у [0..1]
                nx = _clip01(x1 / w)
                ny = _clip01(y1 / h)
                nw = _clip01(max(1, x2 - x1) / w)
                nh = _clip01(max(1, y2 - y1) / h)
                face_box = [float(nx), float(ny), float(nw), float(nh)]

                action_out = None

                if action_enabled and (_action_model is not None):
                    # 2.1) знаходимо person-бокс для цього обличчя (YOLO або fallback)
                    try:
                        pb = _assign_face_to_person(face_box, person_boxes) if person_boxes else None
                        if pb is None:
                            pb = _expand_face_to_person(face_box)
                    except Exception:
                        if DEBUG:
                            log.exception("person:assign_fallback_failed")
                        pb = _expand_face_to_person(face_box)

                    # 2.2) знаходимо/створюємо трек за person-боксом
                    try:
                        tr = _tracker_get_or_create_for_box(pb, t_ms)
                    except Exception:
                        tr = None
                        if DEBUG:
                            log.exception("tracking:get_or_create_failed")

                    # 2.3) кладемо person-кроп у пер-трековий буфер і оновлюємо smoothed action
                    if tr is not None:
                        try:
                            person_crop = _crop_from_box(frame, pb)
                            _action_push_for_track(tr, person_crop)
                            act = tr.action_smooth or tr.action_raw
                            if act is not None:
                                action_out = ActionOut(label=act[0], confidence=act[1])
                        except Exception:
                            if DEBUG:
                                log.exception("action:per_track_failed")

                # 2.4) формуємо вихід по FACE (emotion по фейс-кропу вже порахована вище)
                detections.append(
                    DetectionOut(
                        t_ms=int(t_ms),
                        bbox=face_box,
                        embedding=(emb.tolist() if emb is not None else None),
                        det_score=det_score,
                        emotion=None if emo is None else EmotionOut(label=emo[0], confidence=emo[1]),
                        action=action_out,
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
