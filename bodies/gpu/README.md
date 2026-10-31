# bodies/gpu: the GPU training kit

Optional tools for the Engineer track: train controllers on thousands of copies of your match robot at once. Nothing
here is required; use any of it, change it, or ignore it. Full guide: `docs/gpu_training_kit.md` in the repository.

## What you have

- `/opt/train/bin/python`: PyTorch 2.14.1 (CUDA 13.0 build; NVIDIA driver ≥ 580), NVIDIA Warp 1.17.0, MuJoCo
  3.11.0, MuJoCo Warp 3.11.0, mjlab 1.6.0, rsl_rl 5.4.2 (the full pinned list: `/opt/train/requirements.txt`,
  licenses: `/opt/train/LICENSES.md`). The system `python3` is the match's (MuJoCo 3.3.7, no CUDA).
- Without a GPU the same kit runs on the CPU: torch on the CPU, MuJoCo Warp on Warp's CPU device (much slower).
- This package (`/opt/robot/lib/bodies/gpu`; put `/opt/robot/lib` on `sys.path`):
  - `twin.py`: `GpuTwin(model, chain, num_envs)`, the official twin: your match robot batched on the GPU, rows executed
    exactly as the match executes them (the chain JSON next to the model: row limiter, action latency, PD at the
    body's rate with its damping integrated implicitly as in the match (chain `damping`), the vendor's torque-speed
    curves and torque limits, the simulator's gain stability bound on kp (bodies/gainbound.py; no sourced gain caps),
    feed-forward and sensing where the body has them);
  - `rl.py`: rsl_rl on the twin (`TwinEnv`, the `WalkTask` example, `runner`, `export`);
  - `mjlab_compat.py`: the same robot and chain for mjlab (`entity_cfg`, `sim_cfg`, `floor_spec_fn`,
    `ChainActuatorCfg`), to build your own mjlab environment (with an implicit-damping chain, call `env.sim.expand_model_fields(("actuator_biasprm",))` after building the env:
    the damping is per world);
  - `parity.py`: the twin against the CPU simulator of the match (open loop, closed loop);
  - `chain.py`: the chain as data, and `CpuChain`, the same chain on MuJoCo C for one robot.

## Import order (important)

Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`. Another order can kill the process with a
segmentation fault. The modules here do it for you when you import them first:

```python
import sys; sys.path.insert(0, "/opt/robot/lib")
from bodies.gpu import twin as T          # torch, torch._dynamo, then warp, mujoco, mujoco_warp
```

## Quick start

```python
import sys; sys.path.insert(0, "/opt/robot/lib")
from bodies.gpu import twin as T
tw = T.GpuTwin("/opt/robot/<robot>_robot_only.xml", "/opt/robot/<robot>_chain.json", num_envs=4096)
st = tw.reset()                    # every robot at the rest pose, standing
st = tw.step(rows)                 # rows: (num_envs, n_joints) joint targets, one control step
print(T.throughput(tw))            # robot steps per second on your GPU
```

A short PPO run on the twin (the `WalkTask` example; logs and `policy.npz` in `--out`):

```
cd /opt/robot/lib && /opt/train/bin/python -m bodies.gpu.rl --model /opt/robot/<robot>_robot_only.xml \
    --chain /opt/robot/<robot>_chain.json --envs 4096 --iters 300 --out /app/output/ppo
```

## Know the gaps

- The twin is your robot alone (plus what the sport put in the model): no ball, opponents or referee. Check what you
  train in the practice world, which runs the match's own simulator.
- float32 MuJoCo Warp and a newer MuJoCo than the match's: single trajectories drift apart after impacts; statistics
  agree. The parity numbers of your robot are in your task's instructions.
- Sensing noise in the twin has the match's distribution, not its numbers.
