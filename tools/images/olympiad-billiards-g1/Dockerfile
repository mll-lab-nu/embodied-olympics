# eai-olympiad-billiards-g1: the billiards_g1 sport's simulator stack: the eai-olympiad-billiards stack (pooltool 0.6.0,
# event-based billiards physics, numba JIT on CPU; a PIL renderer's fonts; ffmpeg) plus the eai-olympiad stack (MuJoCo
# 3.3.7 on CPU with OSMesa rendering, no GPU) for the Unitree G1 that strokes the cue. Same pinned Python base as both.
# The task mounts its code at /srv (docker-compose: ./sim:/srv:ro). Build locally: tools/build_images.sh olympiad-billiards-g1
FROM docker.io/library/python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
COPY requirements.txt /opt/eai-olympiad-billiards-g1/requirements.txt
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends fonts-dejavu-core libosmesa6 libgl1 \
    && pip install --extra-index-url https://archive.panda3d.org/ -r /opt/eai-olympiad-billiards-g1/requirements.txt && pip check \
    && rm -rf /var/lib/apt/lists/*
# compile pooltool's numba kernels into its on-disk cache once, at build time (a shot with spin, continuized)
RUN PYTHONDONTWRITEBYTECODE= python -c "import pooltool as pt; \
s = pt.System(cue=pt.Cue(cue_ball_id='cue'), table=pt.Table.default(), \
              balls={'cue': pt.Ball.create('cue', xy=(0.3, 0.3)), '1': pt.Ball.create('1', xy=(0.5, 0.9))}); \
s.cue.set_state(V0=2.0, phi=80.0, theta=0.0, a=0.1, b=-0.2); pt.simulate(s, inplace=True, max_events=5000); \
pt.continuize(s, dt=1/30, inplace=True); print('pooltool', pt.__version__ if hasattr(pt, '__version__') else '0.6.0')"
RUN python -c "import pooltool, mujoco, numpy, imageio, OpenGL, PIL; print('mujoco', mujoco.__version__, 'numpy', numpy.__version__)"
WORKDIR /srv
