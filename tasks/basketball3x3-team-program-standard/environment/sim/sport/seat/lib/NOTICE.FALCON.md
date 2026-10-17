`falcon_g1_29dof.npz`: the weights of FALCON's released Unitree G1 (29 DOF) policy, unchanged, for
`falcon_policy.py` (and the simulator's falcon.py). Not trained in this repository.

Source: FALCON: Learning Force-Adaptive Humanoid Loco-Manipulation (Yuanhang Zhang, Yifu Yuan, Prajwal Gurunath, Ishita
Gupta, Shayegan Omidshafiei, Ali-akbar Agha-mohammadi, Marcell Vazquez-Chanlatte, Liam Pedersen, Tairan He, Guanya Shi;
arXiv 2505.06776, L4DC 2026), code https://github.com/LeCAR-Lab/FALCON at commit
a967a6d8494f57777cf8d266a644ac8e45833301, file `sim2real/models/falcon/g1_29dof.onnx`
(sha256 recorded in the npz as `meta_onnx_sha256`). MIT License, Copyright (c) 2025 Yuanhang Zhang: `LICENSE.FALCON`
beside this file.

Conversion: the ONNX graph is two MLPs on one input (`actor_obs`, 575 = 5 frames x 115): `actors.lower_body` (575 ->
512 -> 256 -> 128 -> 15) and `actors.upper_body` (575 -> 512 -> 256 -> 128 -> 14), Gemm (transB = 1) + ELU (alpha 1),
outputs concatenated (29). The npz stores each Gemm's weight transposed to (in, out) as `lo_w0..3` / `up_w0..3` and
the biases `lo_b0..3` / `up_b0..3`, float32. numpy vs onnxruntime 1.23 on 256 random inputs: max difference 7.2e-6
(the test pins two outputs).

The deployment conventions (observation terms sorted by name, history 5 oldest first, scales, default pose, action
scale 0.25, residual arms, PD gains) are those of FALCON's `sim2real/config/g1/g1_29dof_falcon.yaml` and
`sim2real/rl_policy/loco_manip/loco_manip.py`; `falcon_policy.py` (and the simulator's falcon.py) documents them and what it adds.
