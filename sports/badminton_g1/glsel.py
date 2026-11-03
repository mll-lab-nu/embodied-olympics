"""The world's camera renderer backend (RO_WORLD_GL = auto | egl | osmesa; auto by default): MuJoCo on the GPU (EGL)
when the world's container has one it can draw on, else on the CPU (osmesa, llvmpipe) with LP_NUM_THREADS set
explicitly (the llvmpipe default is one thread per host core: 66 threads on a 32-thread host, more than a container's
pids limit). EGL draws a 4-frame observation (8 tiles) in 60-80 ms, osmesa with 2 threads in ~240 ms (renderbench,
10-29). Chosen once, before any GL context, in the world process; the render workers inherit the environment.
The renderer only draws: the match's state never depends on it."""
import os
import subprocess
import sys

PROBE = ("import os; os.environ['MUJOCO_GL'] = 'egl'; os.environ['PYOPENGL_PLATFORM'] = 'egl'; import mujoco; "
         "c = mujoco.GLContext(16, 16); c.make_current(); print('egl-ok')")
LP_THREADS = "2"                    # sport.toml [observation] render_threads


def egl_works(timeout=60) -> bool:
    """Can this process's environment draw with EGL? (in a child: a failed EGL load must not touch this process)"""
    try:
        r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=timeout,
                           env={**os.environ})
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "egl-ok" in r.stdout


def select() -> str:
    """Set MUJOCO_GL / PYOPENGL_PLATFORM (and LP_NUM_THREADS for osmesa) once; returns the backend chosen."""
    if os.environ.get("RO_WORLD_GL_CHOSEN"):
        return os.environ["RO_WORLD_GL_CHOSEN"]
    want = os.environ.get("RO_WORLD_GL", "auto").strip().lower()
    use = "egl" if want == "egl" or (want == "auto" and egl_works()) else "osmesa"
    os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = use
    if use == "osmesa":
        os.environ.setdefault("LP_NUM_THREADS", LP_THREADS)
    os.environ["RO_WORLD_GL_CHOSEN"] = use
    return use
