# renderers/

Renderer plugins: they draw a sport's **scene** from its **camera definitions** for one **world state**. Design and
rules: [docs/framework_zh.md](../docs/framework_zh.md) §3.1 and §9 (renderer rules).

```python
from renderers import load, available, Scene, CameraDef
R = load("mujoco")(Scene.from_file("scene.xml"))                  # or Scene(xml=MJCF_TEXT, assets={path: bytes})
cams = [CameraDef("behind", pos=(0, -3, 1.2), lookat=(0, 0, 0.2), fovy_deg=45, width=320, height=240)]
images = R.render({"qpos": qpos}, cams)                            # one H x W x 3 uint8 array per camera
cams[0].project(world_point)                                       # the pixel every renderer draws that point at
```

| name | module | real time (player images) | GPU | what it is |
|---|---|---|---|---|
| `mujoco` (default) | `renderers/mujoco` | yes | no (osmesa) / optional (egl) | MuJoCo's rasterizer; the competition picture |
| `mujoco-showcase` | `renderers/mujoco_showcase` | yes (slower: shadows, MSAA, `ssaa`) | no | same scene, better lights and materials; `Scene.look = {"preset": "tabletennis"}` uses a sport look of `scripts/olympiad/showcase/looks.py` |
| `cycles` | `renderers/cycles` | no (re-render only) | yes (`device="CPU"`: no, slow) | Blender 4.2 Cycles in `rcb-showcase-blender` (Docker) |
| `isaac` | `renderers/isaac` | no (re-render only) | yes (RTX) | Isaac Sim 4.5 RTX in `nvcr.io/nvidia/isaac-sim:4.5.0` (Docker) |

The interface (`renderers/base.py`): `CameraDef(name, pos, lookat, up=(0,0,1), fovy_deg=45, width=320, height=240)`
with `intrinsics()`, `basis()`, `project(p)`, `to_dict()/from_dict()`; `Scene(engine="mujoco", xml, assets, look)`;
`Renderer(scene, **opts)` with `render(state, cameras) -> [images]`, `close()`, class attributes `name`, `realtime`,
`needs_gpu`, `label`; `RendererUnavailable(name, why, requirements)`. `renderers/budget.py`: `frame_ms(...)` (median
ms per observation, all cameras) and `check_budget(..., budget_ms) -> (ok, ms)`.

Never put `renderers/` itself on `sys.path` (the `mujoco` backend package would shadow the `mujoco` library); import
the package `renderers` from its parent directory.

## Adding a renderer

1. A package `renderers/<name>/` whose `__init__.py` defines a `Renderer` subclass and `RENDERER = <class>`; one row in
   `REGISTRY` (`renderers/__init__.py`).
2. The rules (docs/framework_zh.md §9):
   - it never changes physics or match state: draw on your own model copy, from the given state only;
   - same scene: geometry, kinematics, cameras and the colours a viewer sees equal the default renderer's
     (`renderers/scene_check.same_scene`); refuse to draw otherwise;
   - it follows `CameraDef.project` (the pinhole model) to within a pixel;
   - for player images it must meet the task's `frame_budget_ms` (`budget.check_budget`; tools/check measures it) and
     set `realtime`; a GPU requirement is declared in `needs_gpu`, with `RendererUnavailable(requirements)` when missing;
   - results record the player-image renderer; every re-rendered frame carries `label` ("re-rendered: <engine>",
     `renderers/label.stamp`).
3. Tests in `renderers/test_renderers.py` (stdlib runner, in the sim image):
   `docker run --rm -v $PWD:/w -w /w -e MUJOCO_GL=osmesa ghcr.io/embodied-agent-interface-v2-internal/eai-olympiad:0.1.0 python3 renderers/test_renderers.py`

The path tracers export the scene with `renderers/export.py` (the format of
`scripts/olympiad/showcase/blender/export_scene.py`) and run the existing showcase scripts in their images; they need
Docker, the image and (except Cycles on CPU) an NVIDIA GPU on the calling host, and mujoco in the calling process.
`scripts/olympiad/showcase/rerender.py` (whole-match re-renders of legacy tasks) is unchanged.
