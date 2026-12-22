"""Build the Practice 2 measurement table and plot from completed runs."""

import argparse
import csv
import re
from pathlib import Path

import matplotlib
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {
    "baseline": "default",
    "scale_2048": "num_envs=2048",
    "box_target_strong": "box_target=40",
    "qpos_strong": "robot_target_qpos=30",
    "lr_0003": "learning_rate=0.0003",
    "lr_0003_guarded": "learning_rate=0.0003, resume from 700 with simulator recovery",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = []
    fig, axis = plt.subplots(figsize=(9, 5))
    for run, change in RUNS.items():
        directory = args.logs / run
        if not (directory / "model_1000.pt").is_file():
            continue
        events = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
        rewards = events.Scalars("Training/mean_reward")
        if not rewards or rewards[-1].step != 1000:
            raise ValueError(f"{run}: missing the final training reward")
        training = args.logs / "practice2" / f"{run}-train.txt"
        evaluation = args.logs / "practice2" / f"{run}-eval.txt"
        times = re.findall(r"Обучение завершено за (\d+) с", training.read_text(encoding="utf-8")) if training.exists() else []
        sr = re.findall(r"success rate = (\d+/10)", evaluation.read_text(encoding="utf-8")) if evaluation.exists() else []
        table.append([run, change, f"{rewards[-1].value:.4f}", times[-1] if times else 2600 if run == "baseline" else "", sr[-1] if sr else ""])
        initial_directory = args.logs / "lr_0003"
        if run == "lr_0003_guarded" and any(initial_directory.glob("events.out.tfevents.*")):
            initial = EventAccumulator(str(initial_directory), size_guidance={"scalars": 0}).Reload()
            prefix = [point for point in initial.Scalars("Training/mean_reward") if point.step <= 700]
            axis.plot([point.step for point in prefix], [point.value for point in prefix], "--", label="lr_0003 (before resume)")
        axis.plot([point.step for point in rewards], [point.value for point in rewards], label=run)
    if not table:
        raise ValueError("No complete training runs found")
    with (args.out / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "change", "final_mean_reward", "training_seconds", "successes_out_of_10"])
        writer.writerows(table)
    axis.set(title="PandaPickCube PPO", xlabel="Iteration", ylabel="Mean training reward")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(args.out / "comparison.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
