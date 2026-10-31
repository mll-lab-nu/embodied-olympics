`ball_texture.png`: the ball's cube texture (`make_ball_texture.py`), the repository's own.

World soccer-rc-9 removed the sai-mujoco Booster T1 lower body (`t1/`, MIT, ArenaX Labs) and the released walking
policy (`robot/lower_t1_control.pt`, `config/lower_t1.yaml`, Hugging Face SaiResearch/booster_soccer_models, MIT): the
robots are now the robot library's full Booster entries (bodies/booster_t1_23dof, bodies/booster_t2) and the skills
are our own (`../rl/skills/`, `../skills.py`). They remain in the git history (sport revision soccer-rc-8).
