FROM python:3.12-slim

WORKDIR /app

# System deps for osmnx/geopandas
RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin libgdal-dev g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional geo deps
RUN pip install --no-cache-dir osmnx geopandas shapely 2>/dev/null || true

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
