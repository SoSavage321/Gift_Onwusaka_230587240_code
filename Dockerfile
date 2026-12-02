# Constrained measurement environment (Section 3.9.1).
# Build once:  docker build -t nbaiot-xai .
# The 1-core / 512 MB limits are applied per run by 06_run_constrained.py.
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Code and data are mounted at /app at run time, so the image only holds libraries.
