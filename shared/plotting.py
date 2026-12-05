"""One look for every figure in the poster and the report.

Colors mean the same thing in every figure: blue is train, orange is test,
light gray is the no-weight-decay control drawn behind a run.
"""

from pathlib import Path

import matplotlib.pyplot as plt

TRAIN_COLOR = "#257de0"
TEST_COLOR = "#f47230"
CONTROL_COLOR = "#b0b0b0"
NEUTRAL_COLOR = "#444444"       # for a quantity that is neither train nor test, e.g. weight norm
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"
PLATEAU_COLOR = "#f3f3f3"
BEHIND = 1.5                    # zorder that puts the control line behind a run's own curves


def use_style():
    """Call once at the top of a notebook."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "text.color": TEXT_COLOR,
        "axes.labelcolor": MUTED_COLOR,
        "xtick.color": MUTED_COLOR,
        "ytick.color": MUTED_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def draw_accuracy(ax, metrics, control):
    ax.plot(metrics.epoch, metrics.train_acc, color=TRAIN_COLOR, label="train")
    ax.plot(metrics.epoch, metrics.test_acc, color=TEST_COLOR, label="test")
    if control is not None:
        ax.plot(control.epoch, control.test_acc, color=CONTROL_COLOR, zorder=BEHIND, label="no weight decay (control)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(-0.03, 1.03)


def draw_loss(ax, metrics, control):
    ax.plot(metrics.epoch, metrics.train_loss, color=TRAIN_COLOR)
    ax.plot(metrics.epoch, metrics.test_loss, color=TEST_COLOR)
    if control is not None:
        ax.plot(control.epoch, control.test_loss, color=CONTROL_COLOR, zorder=BEHIND)
    ax.set_ylabel("loss")
    ax.set_yscale("log")


def draw_weight_norm(ax, metrics, control):
    ax.plot(metrics.epoch, metrics.weight_norm, color=NEUTRAL_COLOR)
    if control is not None:
        ax.plot(control.epoch, control.weight_norm, color=CONTROL_COLOR, zorder=BEHIND)
    ax.set_ylabel("total weight norm")


DRAW_PANEL = {"accuracy": draw_accuracy, "loss": draw_loss, "weight_norm": draw_weight_norm}


def mark_phases(ax, summary, with_labels):
    """Shade the plateau between t_mem and t_gen, and draw a thin line at each."""
    t_mem = summary.get("t_mem")
    t_gen = summary.get("t_gen")

    if t_mem is not None and t_gen is not None:
        ax.axvspan(t_mem, t_gen, color=PLATEAU_COLOR, zorder=0)

    for label, epoch in [("$t_{mem}$", t_mem), ("$t_{gen}$", t_gen)]:
        if epoch is None:
            continue
        ax.axvline(epoch, color=MUTED_COLOR, linewidth=0.8, zorder=1)
        if with_labels:
            # x is in epochs, y is in axes units (1.0 = top of the panel)
            ax.text(epoch, 1.02, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9, color=MUTED_COLOR)


def plot_runs(runs, panels=("accuracy", "loss", "weight_norm"), controls=None):
    """A grid of training curves: one column per run, one row per panel.

    runs:     {run name: (metrics, summary)}, as returned by shared.results.load_run
    controls: optional {run name: metrics of that run's no-weight-decay control}. A control is
              drawn in gray behind its run (its test accuracy, its test loss and its weight norm)
    """
    controls = controls or {}
    n_rows, n_columns = len(panels), len(runs)
    fig, axes = plt.subplots(
        n_rows, n_columns,
        figsize=(1.0 + 3.1 * n_columns, 0.9 + 2.2 * n_rows),
        sharex=True, sharey="row", squeeze=False,
    )

    for column, (run_name, (metrics, summary)) in enumerate(runs.items()):
        metrics = metrics[metrics.epoch >= 1]       # a log axis cannot show epoch 0
        control = controls.get(run_name)
        if control is not None:
            control = control[control.epoch >= 1]
        for row, panel in enumerate(panels):
            ax = axes[row, column]
            DRAW_PANEL[panel](ax, metrics, control)
            mark_phases(ax, summary, with_labels=(row == 0))
            ax.set_xscale("log")
            ax.label_outer()                        # axis labels only on the outer edge of the grid
        axes[0, column].set_title(run_name, pad=18)
        axes[-1, column].set_xlabel("epoch")

    # One legend for the whole figure; every column uses the same colors.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=len(labels), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def save_figure(fig, figures_dir, name):
    """Save as PNG (slides, quick viewing) and PDF (poster, LaTeX)."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / f"{name}.png")
    fig.savefig(figures_dir / f"{name}.pdf")
