# eai-train-kit: the GPU training kit's /opt/train (docs/gpu_training_kit.md), one build for every sport's Engineer seat
# image (both resource tiers: the toolkit is the same, the tiers restrict resources). A Python 3.12 venv on the seat
# images' own base (the same python:3.12.14-slim digest, so /opt/train/bin/python's interpreter is the seat's), every
# package pinned (requirements.txt). tools/generate.py copies /opt/train into a seat image (`COPY --from`) when the
# sport's sport.toml says [seat.<level>] train_kit = true. Build:
#   tools/build_images.sh train-kit   (= docker build -t ghcr.io/mll-lab-nu/eai-train-kit:$(cat VERSION))
FROM docker.io/library/python:3.12.14-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 GIT_PYTHON_REFRESH=quiet
COPY requirements.txt kitcheck.py /opt/train-src/
RUN python -m venv /opt/train \
    && /opt/train/bin/pip install --no-cache-dir -r /opt/train-src/requirements.txt \
    && /opt/train/bin/pip check \
    && mkdir -p /opt/train/warp-cache && chmod a+rwX /opt/train/warp-cache \
    && cp /opt/train-src/requirements.txt /opt/train-src/kitcheck.py /opt/train/ \
    && /opt/train/bin/python /opt/train/kitcheck.py --licenses > /opt/train/LICENSES.md \
    && /opt/train/bin/python /opt/train/kitcheck.py \
    && find /opt/train -name __pycache__ -prune -exec rm -rf {} + \
    && rm -rf /opt/train-src
