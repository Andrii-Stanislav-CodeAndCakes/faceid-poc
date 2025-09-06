FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# Системні залежності (OpenCV/ffmpeg, OpenMP для onnxruntime)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ffmpeg libglib2.0-0 libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

# -------- Constraints: фіксуємо версії, щоб уникнути підняття numpy до 2.x --------
# Усі наступні pip install будуть під цими обмеженнями.
RUN printf "numpy==1.26.4\n" > /tmp/constraints.txt && \
    printf "onnxruntime==1.17.3\n" >> /tmp/constraints.txt
ENV PIP_CONSTRAINT=/tmp/constraints.txt

# Базові інструменти
RUN pip install --upgrade pip setuptools wheel

# FastAPI + Uvicorn + OpenCV
RUN pip install \
    fastapi==0.111.0 \
    "uvicorn[standard]==0.30.0" \
    opencv-python-headless==4.9.0.80

# ONNX Runtime та InsightFace (узгоджені з numpy 1.26)
RUN pip install \
    onnxruntime==1.17.3 \
    insightface==0.7.3

# PyTorch CPU (офіційні колеса)
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1

# Емоції + timm + pillow
RUN pip install \
    hsemotion==0.3.0 \
    timm==0.9.16 \
    pillow==10.3.0

# Ultralytics YOLO (детектор людей) + тиха конфіг директорія
RUN pip install ultralytics==8.3.34 && \
    mkdir -p "${YOLO_CONFIG_DIR}" && chmod -R 777 "${YOLO_CONFIG_DIR}"

# Невеликий smoke-test: перевіряємо, що numpy<2 та onnxruntime імпортується
RUN python - <<'PY'
import sys, numpy
assert tuple(map(int, numpy.__version__.split('.')[0:1])) < (2,), f"NumPy is {numpy.__version__}, expected <2"
import onnxruntime as ort
print("OK: numpy", numpy.__version__, "onnxruntime", ort.__version__)
PY

# Код сервісу (файли .py лежать поруч із Dockerfile)
COPY ./*.py ./

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
