FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    FLASK_HOST=0.0.0.0 \
    FLASK_DEBUG=false \
    MODEL_PATH=artifacts/checkpoints/efficientnet_b0_best.pth \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

# Install minimal system dependencies for OpenCV/Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY . .

# Hugging Face Spaces runs containers as non-root UID 1000
RUN mkdir -p /app/instance /app/uploads /app/static/images/gradcam \
    && chmod -R 777 /app/instance /app/uploads /app/static/images/gradcam

EXPOSE 7860

CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120"]
