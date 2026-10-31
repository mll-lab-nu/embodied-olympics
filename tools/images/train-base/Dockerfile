# eai-train-base: the seat images' own base (the pinned python:3.12.14-slim) with the GPU training kit's /opt/train
# (docs/gpu_training_kit.md) as one layer. tools/generate.py starts the seat image of every task whose sport says
# [seat.<level>] train_kit from this image (`FROM`), so all those seat images share the ~8 GB /opt/train layer instead
# of each build copying it again. Same VERSION as tools/images/train-kit; build after it:
#   tools/build_images.sh train-kit train-base
FROM ghcr.io/mll-lab-nu/eai-train-kit:0.2.0 AS kit
FROM docker.io/library/python:3.12.14-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f
COPY --from=kit /opt/train /opt/train
