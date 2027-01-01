from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path("media/milestones")
WEATHER = ["calm", "mild", "moderate", "severe", "unseen"]
WIND = [0, 5, 10, 15, 20]
NAMES = {"calm": "Calm", "wind": "Random wind", "shaped": "Shaped"}

# One chart for GitHub's light theme and one for its dark theme.
THEMES = {
    "05-weather-scores.png": {
        "background": "#ffffff",
        "text": "#1f2328",
        "quiet": "#59636e",
        "grid": "#e6e8eb",
        "calm": "#257de0",
        "wind": "#f47230",
        "shaped": "#00b894",
    },
    "05-weather-scores-dark.png": {
        "background": "#0d1117",
        "text": "#f0f6fc",
        "quiet": "#9198a1",
        "grid": "#262c36",
        "calm": "#338ced",
        "wind": "#e76624",
        "shaped": "#00a888",
    },
}


def read_scores() -> dict:
    """Returns scores[condition][weather], a list with one average per seed."""
    rows = Path("results/scores.csv").read_text(encoding="utf-8-sig").strip().splitlines()[1:]
    scores = {c: {w: [] for w in WEATHER} for c in NAMES}
    for line in rows:
        condition, _seed, name, score = line.split(",")
        scores[condition][name].append(float(score))
    return scores


def draw(scores: dict, theme: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=theme["background"])
    ax.set_facecolor(theme["background"])

    ax.plot([-0.15, 4.35], [200, 200], color=theme["quiet"], linestyle=(0, (4, 4)), linewidth=1)
    ax.text(4.3, 205, "200 = solved", color=theme["quiet"], ha="right", fontsize=11)

    # Nudge each setup sideways a little so its seed dots do not hide the others.
    for nudge, condition in zip((-0.07, 0, 0.07), NAMES):
        color = theme[condition]
        spots = [i + nudge for i in range(len(WEATHER))]
        means = [sum(scores[condition][w]) / len(scores[condition][w]) for w in WEATHER]
        for spot, name in zip(spots, WEATHER):
            seeds = scores[condition][name]
            ax.scatter([spot] * len(seeds), seeds, s=26, color=color, alpha=0.6, linewidths=0)
        ax.plot(
            spots, means, color=color, linewidth=2.5, marker="o", markersize=9,
            markeredgecolor=theme["background"], markeredgewidth=1.5,
        )
        ax.text(
            -0.2, means[0], NAMES[condition], color=theme["text"],
            ha="right", va="center", fontsize=13, fontweight="bold",
        )

    ax.set_xlim(-1.4, 4.35)
    ax.set_xticks(range(len(WEATHER)))
    ax.set_xticklabels([f"{w.capitalize()}\nwind {p}" for w, p in zip(WEATHER, WIND)])
    ax.set_title(
        "Average game score by weather", color=theme["text"],
        loc="left", fontsize=15, fontweight="bold", pad=28,
    )
    ax.text(
        0, 1.03, "Big dots: average of three networks. Small dots: each network.",
        transform=ax.transAxes, color=theme["quiet"], fontsize=11.5,
    )
    ax.tick_params(colors=theme["quiet"], length=0, labelsize=12)
    ax.grid(axis="y", color=theme["grid"], linewidth=1)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=theme["background"])
    plt.close(fig)
    print(f"Saved {path.resolve()}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scores = read_scores()
    for file_name, theme in THEMES.items():
        draw(scores, theme, OUT / file_name)


if __name__ == "__main__":
    main()
