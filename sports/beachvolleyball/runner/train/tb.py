"""Print a run's latest training scalars (tensorboard events): python tb.py <run_dir> [tag substrings ...]"""
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

KEYS = ("Train/mean_reward", "Train/mean_episode_length", "Episode_Reward/track_lin_vel", "Episode_Reward/track_yaw",
        "Episode_Reward/stand_still", "Metrics/twist/error_vel_xy", "Metrics/twist/cmd_speed",
        "Curriculum/command_vel/vx_max", "Curriculum/disturbance/amplitude", "Episode_Termination/fell_over",
        "Episode_Termination/low_pelvis", "Episode_Reward/leg_crossing", "Metrics/slip_velocity_mean",
        "Policy/mean_noise_std", "Loss/learning_rate")
ea = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0})
ea.Reload()
want = sys.argv[2:] or KEYS
for tag in ea.Tags()["scalars"]:
    if any(k in tag for k in want):
        s = ea.Scalars(tag)
        print(f"{tag:45s} it {s[-1].step:6d}  {s[-1].value:9.4f}   (it {s[len(s) // 2].step}: {s[len(s) // 2].value:.4f})")
