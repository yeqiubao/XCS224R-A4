"""Plot reward/test from RL2 TensorBoard logs (for written submission screenshots)."""
import os

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing import event_accumulator

BASE = os.path.dirname(os.path.abspath(__file__))
TB = os.path.join(BASE, "tensorboard")
OUT = os.path.join(BASE, "reward_test_plot.png")


def load_reward_test(logdir):
    ea = event_accumulator.EventAccumulator(
        logdir,
        size_guidance={event_accumulator.SCALARS: 0},
    )
    ea.Reload()
    tag = "reward/test"
    if tag not in ea.Tags().get("scalars", []):
        raise SystemExit(f"No {tag} in {logdir}; tags: {ea.Tags().get('scalars', [])}")
    ev = ea.Scalars(tag)
    return [e.step for e in ev], [e.value for e in ev]


def main():
    logdir = os.path.join(TB, "episode")
    steps, vals = load_reward_test(logdir)

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(steps, vals, color="tab:blue", linewidth=1.5)

    vals_arr = np.asarray(vals, dtype=np.float64)
    i_max = int(np.argmax(vals_arr))
    step_max, val_max = steps[i_max], float(vals_arr[i_max])
    ax.scatter(
        [step_max], [val_max], color="tab:red", s=80, zorder=5, edgecolors="black", linewidths=1
    )
    ax.annotate(
        f"max = {val_max:.3f}",
        xy=(step_max, val_max),
        xytext=(8, -22),
        textcoords="offset points",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
    )

    ax.set_xlabel("Meta-training trial (tensorboard/episode)")
    ax.set_ylabel("reward / test")
    ax.set_title("RL2 — reward/test (meta-testing exploitation)")
    ax.grid(True, alpha=0.3)

    fig.savefig(OUT, dpi=150)
    print(f"Wrote {OUT}")
    print(f"Last reward/test ≈ {vals[-1]:.3f}")
    print(f"Max reward/test ≈ {val_max:.3f} at trial {step_max}")


if __name__ == "__main__":
    main()
