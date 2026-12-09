# CPU image (default, enough for test.sh):
#   docker build -t adamob .
# GPU image (CUDA 12.8; run with --gpus all):
#   docker build --build-arg TORCH_VARIANT=cu128 -t adamob-gpu .
# ScaleTUL's mamba-ssm needs the CUDA compiler (nvcc), which this image does not have;
# run ScaleTUL in a Python environment with the CUDA toolkit (requirements-gpu.txt).
FROM python:3.13-slim

ARG TORCH_VARIANT=cpu
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/${TORCH_VARIANT} \
 && pip install -r requirements.txt

# Code only; Data/ is mounted at runtime: docker run -v "$PWD/Data:/app/Data" ...
COPY . .
