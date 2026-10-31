`ball_texture.png`: the ball's cube texture (`make_ball_texture.py`), the repository's own.

World soccer-rc-9 removed the sai-mujoco Booster T1 lower body (`t1/`, MIT, ArenaX Labs) and the released walking
policy (`robot/lower_t1_control.pt`, `config/lower_t1.yaml`, Hugging Face SaiResearch/booster_soccer_models, MIT): the
robots are now the robot library's full Booster entries (bodies/booster_t1_23dof, bodies/booster_t2) and the skills
are our own (`../rl/skills/`, `../skills.py`). They remain in the git history (sport revision soccer-rc-8).

`camera_lod/`: camera-only copies of 23 of the Booster T1 visual meshes (bodies/booster_t1_23dof/meshes, same names and
licence as those), decimated to 20 % of their faces (at least 64) with quadric error metrics (trimesh 5.1.1 +
fast-simplification 0.2.0, the tools of renderers/presentation/lod.py; review doc camspeed, 2026-10-30). Trunk.stl and
Logo.stl are not decimated (the chest logo breaks up below 30 %). Only the players' head-camera images use them
(sport.toml [observation.camera_lod]); the physics, the collision geometry and the spectators' video use the full meshes.
