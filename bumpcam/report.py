"""Combine evaluation CSVs into results/summary.md and results/robustness.png."""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent.parent / "results"
ORDER = ["fixed", "warp", "multi", "multiwarp", "state"]
NAMES = {"fixed": "Fixed camera", "warp": "Fixed + image warp", "multi": "New pose per demo", "multiwarp": "New pose + warp",
         "state": "Control: true cube position"}
COLORS = {"fixed": "#257de0", "warp": "#f47230", "multi": "#00b894", "multiwarp": "#f2a600", "state": "#898781"}
MARKS = {"fixed": "o", "warp": "s", "multi": "^", "multiwarp": "D", "state": None}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def main():
    runs = defaultdict(dict)
    for f in sorted(RESULTS.glob("*.csv")):
        for r in csv.DictReader(open(f)):
            runs[r["method"], r["kind"], int(r["size"])][r["seed"], r["demos"], r["episode"]] = int(r["success"])
    conds = [("none", 0)] + sorted({(k, s) for _, k, s in runs if k != "none"}, key=lambda c: (c[0] != "turn_deg", c[1]))
    label = lambda k, s: "No bump" if k == "none" else f"Turned {s}°" if k == "turn_deg" else f"Moved {s} cm"
    methods = [m for m in ORDER if any(key[0] == m for key in runs)]
    lines = ["| Camera bump | " + " | ".join(NAMES[m] for m in methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for c in conds:
        cells = []
        for m in methods:
            v = list(runs[(m, *c)].values())
            lo, hi = wilson(sum(v), len(v)) if v else (0, 0)
            cells.append(f"{sum(v)}/{len(v)} ({lo:.0%} to {hi:.0%})" if v else "not run")
        lines.append(f"| {label(*c)} | " + " | ".join(cells) + " |")
    seeds = {m: len({k[0] for key, v in runs.items() if key[0] == m for k in v}) for m in methods}
    lines += ["", f"Successes over episodes, with 95% Wilson intervals. Training seeds: " + ", ".join(f"{NAMES[m]} {n}" for m, n in seeds.items()) + "."]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": "#0b0b0b"})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8), sharey=True, facecolor="#ffffff")
    for ax, kind, xl in zip(axes, ("turn_deg", "move_cm"), ("Camera turned in place (degrees)", "Camera moved (cm)")):
        ax.set_facecolor("#ffffff")
        sizes = [0] + [s for k, s in conds if k == kind]
        for m in methods:
            pts = [list(runs[m, "none" if s == 0 else kind, s].values()) for s in sizes]
            if not all(pts):
                continue
            y = [100 * sum(p) / len(p) for p in pts]
            ax.plot(sizes, y, color=COLORS[m], marker=MARKS[m], ms=8, lw=2, mec="#ffffff", mew=1.5,
                    ls="--" if m == "state" else "-", label=NAMES[m], clip_on=False, zorder=2 if m == "state" else 3)
            if m != "state":
                ci = [wilson(sum(p), len(p)) for p in pts]
                ax.fill_between(sizes, [100 * c[0] for c in ci], [100 * c[1] for c in ci], color=COLORS[m], alpha=0.10, lw=0)
        ax.set_xlabel(xl, color="#52514e")
        ax.set_xticks(sizes)
        ax.set_ylim(0, 102)
        ax.grid(axis="y", color="#e1e0d9", lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        ax.tick_params(colors="#898781", length=0)
    axes[0].set_ylabel("Cube lifted (% of episodes)", color="#52514e")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(RESULTS / "robustness.png", dpi=180)


if __name__ == "__main__":
    main()
