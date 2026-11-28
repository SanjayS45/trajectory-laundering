"""Figures for the presentation and website, from results/ablation_trials.json.

    .venv/bin/python make_figures.py   ->  media/ablation_outcomes.png
                                           media/ablation_by_fault.png

Colour carries outcome *state*, so it uses the reserved status palette (good /
warning / critical) plus a neutral gray for "rejected", which is deliberately
not a hue: rejection is neither good nor bad on its own. Two of these sit below
3:1 contrast on white by design, so every segment is direct-labelled and the
legend is always present -- colour never carries meaning alone.
"""

import json
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTCOMES = [("success", "Success", "#0aac23"),
            ("safe_fail", "Safe fail", "#fbb315"),
            ("rejected", "Rejected", "#9a9a9a"),
            ("collapse", "Collapse", "#dc3c3d")]
LABELS = {"A_raw": "A  Raw replay",
          "A2_raw_abort": "A2 Raw + online abort",
          "B_filtered": "B  Filtered (gate + repair)",
          "C_full": "C  Full pipeline",
          "D_full_abort": "D  Full + online abort"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def outcomes_chart(trials, path):
    conds = [c for c in LABELS if any(t["condition"] == c for t in trials)]
    n = sum(t["condition"] == conds[0] for t in trials)
    fig, ax = plt.subplots(figsize=(9.5, 3.9), dpi=200)
    fig.patch.set_facecolor("white")
    _style(ax)
    for row, c in enumerate(reversed(conds)):
        left = 0.0
        for key, _, colour in OUTCOMES:
            k = sum(t["condition"] == c and t["outcome"] == key for t in trials)
            if k == 0:
                continue
            w = 100.0 * k / n
            # 2px-equivalent surface gap between segments.
            ax.barh(row, w - 0.35, left=left + 0.175, height=0.62,
                    color=colour, linewidth=0)
            if w >= 4.5:
                ink = "white" if key in ("success", "collapse") else TEXT
                ax.text(left + w / 2, row, str(k), ha="center", va="center",
                        fontsize=9, color=ink, fontweight="bold")
            left += w
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([LABELS[c] for c in reversed(conds)], color=TEXT,
                       fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% of {n} demonstrations", color=TEXT2, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in OUTCOMES]
    ax.legend(handles, [lab for _, lab, _ in OUTCOMES], ncol=4, frameon=False,
              loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9,
              labelcolor=TEXT, handlelength=1.2)
    ax.set_title("Outcome of replaying each demonstration on a simulated Jenga "
                 "tower", loc="left", color=TEXT, fontsize=12, pad=30)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def by_fault_chart(trials, path):
    """Collapse count per fault type: raw vs raw+abort vs full pipeline.

    Only fault types that collapse the tower under *some* condition get a row;
    the rest are named in a footnote. Zeros are labelled explicitly, because
    the punchline -- the full pipeline never collapses -- is otherwise drawn
    as nothing at all.
    """
    show = ["A_raw", "A2_raw_abort", "C_full"]
    names = {"A_raw": "Raw replay", "A2_raw_abort": "Raw + online abort",
             "C_full": "Full pipeline"}
    # Identity, not state: one categorical hue per pipeline, fixed order.
    colours = {"A_raw": "#257de0", "A2_raw_abort": "#f47230",
               "C_full": "#00b894"}
    faults = []
    for t in trials:
        if t["fault"] not in faults:
            faults.append(t["fault"])
    k = sum(t["fault"] == "clean" and t["condition"] == "A_raw" for t in trials)

    def cnt(f, c):
        return sum(t["fault"] == f and t["condition"] == c and
                   t["outcome"] == "collapse" for t in trials)

    rows = [f for f in faults if any(cnt(f, c) for c in show)]
    quiet = [f for f in faults if f not in rows]
    rows = list(reversed(rows))

    fig, ax = plt.subplots(figsize=(9.5, 1.2 + 0.78 * len(rows)), dpi=200)
    _style(ax)
    h = 0.27
    for j, c in enumerate(show):
        for i, f in enumerate(rows):
            v = cnt(f, c)
            y = i + (1 - j) * h
            # A zero still gets a short stub in its colour, so the reader can
            # tell which condition the "0" belongs to without counting rows.
            ax.barh(y, max(v, 0.045), height=h - 0.05, color=colours[c],
                    linewidth=0)
            ax.text(max(v, 0.045) + 0.06, y, str(v), va="center",
                    fontsize=8.5, color=TEXT if v == 0 else TEXT2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.replace("_", " ") for r in rows], color=TEXT,
                       fontsize=10)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, k + 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel(f"tower collapses, out of {k} demonstrations per fault type",
                  color=TEXT2, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[c]) for c in show]
    ax.legend(handles, [names[c] for c in show], ncol=3, frameon=False,
              loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9,
              labelcolor=TEXT)
    ax.set_title("Which faults knock the tower over, and what stops them",
                 loc="left", color=TEXT, fontsize=12, pad=30)
    if quiet:
        fig.text(0.01, 0.01, "No collapses under any condition: "
                 + ", ".join(q.replace("_", " ") for q in quiet),
                 fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    trials = json.load(open("results/ablation_trials.json"))
    os.makedirs("media", exist_ok=True)
    outcomes_chart(trials, "media/ablation_outcomes.png")
    by_fault_chart(trials, "media/ablation_by_fault.png")
    print("wrote media/ablation_outcomes.png, media/ablation_by_fault.png")
