FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ffmpeg libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# ① Базові пакети + ЖОРСТКО фіксуємо NumPy < 2 (сумісність з onnxruntime 1.18/insightface)
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
 && pip install --no-cache-dir \
    "numpy<2" \
    fastapi==0.111.0 \
    uvicorn[standard]==0.30.0 \
    opencv-python-headless==4.10.0.84 \
    onnxruntime==1.18.0 \
    insightface==0.7.3

# ② PyTorch CPU
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision torchaudio

# ③ Після torch ще раз притискаємо NumPy<2 (щоб torch не підняв до 2.x)
RUN pip install --no-cache-dir "numpy<2"

# ④ Емоції + timm (ДОДАНО timm)
RUN pip install --no-cache-dir hsemotion==0.3.0 timm==0.9.16

RUN pip install --no-cache-dir ultralytics>=8.2.0

# Код
COPY ./*.py ./

ENV PORT=8000
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
