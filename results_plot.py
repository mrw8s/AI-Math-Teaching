import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

#load results from JSON file
def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)

#Generate evaluation comparison plot
def plot_evaluation(base, sft, rl, output_dir):
    metrics = [
        ("Greedy strict", "greedy", "strict_acc"),
        ("Greedy lenient", "greedy", "lenient_acc"),
        ("Sampled pass@1 strict", "sampled", "pass@1_strict"),
        ("Sampled pass@1 lenient", "sampled", "pass@1_lenient"),
        ("Sampled pass@8 strict", "sampled", "pass@8_strict"),
        ("Sampled pass@8 lenient", "sampled", "pass@8_lenient"),
        ("Greedy format rate", "greedy", "format_rate"),
        ("Sampled format rate", "sampled", "format_rate"),
    ]

    labels = [label for label, _, _ in metrics]
    base_values = [base[group][key] * 100 for _, group, key in metrics]
    sft_values = [sft[group][key] * 100 for _, group, key in metrics]
    rl_values = [rl[group][key] * 100 for _, group, key in metrics]

    x = range(len(labels))
    width = 0.22
    gap = 0.03
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar([i - width - gap for i in x], base_values, width, label="Base")
    ax.bar(list(x), sft_values, width, label="SFT")
    ax.bar([i + width + gap for i in x], rl_values, width, label="RL")

    ax.set_ylabel("Rate (%)")
    ax.set_title("Evaluation: Base vs SFT vs RL")
    ax.set_xticks(list(x), labels, rotation=25, ha="right")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "evaluation_comparison.png", dpi=160)
    plt.close(fig)

#Generate training plots
def plot_training(history, output_dir):
    # The final history entry may contain run-level summary data instead of a step.
    rows = [row for row in history if isinstance(row.get("step"), (int, float))]
    if not rows:
        raise ValueError("No training-history entries with a numeric 'step' were found.")

    steps = [row["step"] for row in rows]

    fig, (reward_ax, loss_ax) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for key, label in [
        ("reward", "Overall reward"),
        ("rewards/reward_correct/mean", "Correctness reward"),
        ("rewards/reward_format/mean", "Format reward"),
    ]:
        values = [row.get(key) for row in rows]
        if any(value is not None for value in values):
            reward_ax.plot(steps, values, marker="o", markersize=3, label=label)

    reward_ax.set_ylabel("Reward")
    reward_ax.set_ylim(0, 1.05)
    reward_ax.set_title("Training rewards")
    reward_ax.legend()
    reward_ax.grid(alpha=0.25)

    loss_values = [row.get("loss") for row in rows]
    if any(value is not None for value in loss_values):
        loss_ax.plot(steps, loss_values, marker="o", markersize=3, color="tab:red")
    loss_ax.set_xlabel("Training step")
    loss_ax.set_ylabel("Loss")
    loss_ax.set_title("Training loss")
    loss_ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_dir / "training_rewards_and_loss.png", dpi=160)
    plt.close(fig)

    panels = [
        ("kl", "KL divergence"),
        ("entropy", "Entropy"),
        ("completions/mean_length", "Mean completion length (tokens)"),
        ("grad_norm", "Gradient norm"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (key, title) in zip(axes.flat, panels):
        values = [row.get(key) for row in rows]
        points = [(step, value) for step, value in zip(steps, values) if value is not None]
        if points:
            x_values, y_values = zip(*points)
            ax.plot(x_values, y_values, marker="o", markersize=3)
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_dir / "training_diagnostics.png", dpi=160)
    plt.close(fig)


def main():
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "results"  
    parser = argparse.ArgumentParser(description="Plot base/RL evaluation and training results.")
    parser.add_argument("--base", type=Path, default=data_dir / "base_summary.json")
    parser.add_argument("--sft", type=Path, default=data_dir / "sft_summary.json")
    parser.add_argument("--rl", type=Path, default=data_dir / "rl_summary.json")
    parser.add_argument("--history", type=Path, default=data_dir / "rl_log_history.json")
    parser.add_argument("--output-dir", type=Path, default=script_dir / "graphs")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_evaluation(load_json(args.base), load_json(args.sft), load_json(args.rl), output_dir)
    plot_training(load_json(args.history), output_dir)
    print(f"Graphs saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
