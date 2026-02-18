#!/bin/bash
set -e

# Start two FastAPI workers, one per GPU
CUDA_DEVICE=0 gunicorn -k uvicorn.workers.UvicornWorker app.main:app -w 2 -b 0.0.0.0:8000 --daemon
CUDA_DEVICE=1 gunicorn -k uvicorn.workers.UvicornWorker app.main:app -w 2 -b 0.0.0.0:8000 --daemon

# Start Nginx
nginx -g "daemon off;"
