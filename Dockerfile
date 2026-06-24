FROM python:3.12-slim

WORKDIR /app

# System deps:
#  - gdal-bin/libgdal-dev/g++ : osmnx/geopandas
#  - libgl1/libglib2.0-0/libsm6/libxext6/libxrender1/libxcb1 : OpenCV runtime
#    shared libs (libGL.so.1, libxcb.so.1, ...). Required so `import cv2`
#    succeeds for ultralytics/easyocr. Kept even though we use the headless
#    OpenCV build, as a safety net against any transitive full-OpenCV pull.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin libgdal-dev g++ \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libxcb1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install deps, then force the headless OpenCV build: ultralytics declares a
# dependency on the GUI opencv-python, which would shadow our headless build and
# fail at runtime with "libxcb.so.1: cannot open shared object file".
RUN pip install --no-cache-dir -r requirements.txt && \
    (pip uninstall -y opencv-python opencv-contrib-python || true) && \
    pip install --no-cache-dir --no-deps --force-reinstall opencv-python-headless

# Optional geo deps
RUN pip install --no-cache-dir osmnx geopandas shapely 2>/dev/null || true

# Pre-download vision model weights at build time so first run is fast and works
# even if runtime outbound network is restricted (YOLO -> /app/yolo11n.pt,
# EasyOCR -> /root/.EasyOCR). On-demand first-run download still works as a
# fallback if these are ever missing.
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')" && \
    python -c "import easyocr; easyocr.Reader(['en'], gpu=False)"

COPY . .

# Streamlit dashboard port. Render injects its own $PORT at runtime; this is the
# local/default fallback. Shell-form CMD so $PORT expands.
ENV PORT=6901
EXPOSE 6901

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:'+os.environ.get('PORT','6901')+'/_stcore/health')" || exit 1

CMD streamlit run app.py \
    --server.port=$PORT \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false
