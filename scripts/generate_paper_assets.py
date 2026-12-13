"""Generate IEEE-styled vector PDF figures, LaTeX booktabs tables, and verified summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOLVER_ORDER: list[str] = [
    "exact_milp",
    "exact_cpsat",
    "interval_greedy",
    "mrv_greedy",
    "cat_sa",
    "oh_sa",
    "dw_sa",
    "oh_sqa",
    "dw_sqa",
]

SOLVER_LABELS: dict[str, str] = {
    "exact_milp": "HiGHS MILP",
    "exact_cpsat": "OR-Tools CP-SAT",
    "interval_greedy": "Interval Greedy",
    "mrv_greedy": "MRV Greedy",
    "cat_sa": "Cat-SA",
    "oh_sa": "OH-SA",
    "dw_sa": "DW-SA",
    "oh_sqa": "OH-SQA",
    "dw_sqa": "DW-SQA",
}

SOLVER_STYLES: dict[str, dict[str, Any]] = {
    "exact_milp": {"color": "#111827", "marker": "s", "linestyle": "-", "linewidth": 1.8},
    "exact_cpsat": {"color": "#4b5563", "marker": "D", "linestyle": "--", "linewidth": 1.6},
    "interval_greedy": {"color": "#0284c7", "marker": "^", "linestyle": "-.", "linewidth": 1.6},
    "mrv_greedy": {"color": "#38bdf8", "marker": "v", "linestyle": ":", "linewidth": 1.6},
    "cat_sa": {"color": "#059669", "marker": "o", "linestyle": "-", "linewidth": 2.0},
    "oh_sa": {"color": "#d97706", "marker": "P", "linestyle": "-", "linewidth": 1.6},
    "dw_sa": {"color": "#f59e0b", "marker": "X", "linestyle": "--", "linewidth": 1.6},
    "oh_sqa": {"color": "#dc2626", "marker": "*", "linestyle": "-", "linewidth": 1.8, "markersize": 7},
    "dw_sqa": {"color": "#7c3aed", "marker": "h", "linestyle": "--", "linewidth": 1.8},
}


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.3,
            "lines.markersize": 5.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _fmt_num(val: Any, decimals: int = 1) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "--"
    return f"{float(val):.{decimals}f}"


def _fmt_rt(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "--"
    v = float(val)
    if v < 0.1:
        return f"{v:.3f}"
    if v < 10.0:
        return f"{v:.2f}"
    return f"{v:.1f}"


def _build_fig1_main_scaling(df1: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    agg = (
        df1.groupby(["n_trains", "solver"], sort=False)
        .agg(
            feas_pct=("raw_feasibility_pct", "mean"),
            med_rt=("runtime_s", "median"),
            mean_rel_gap=("rel_gap_pct", "mean"),
            med_rel_gap=("rel_gap_pct", "median"),
        )
        .reset_index()
    )
    ns = sorted(agg["n_trains"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    handles = []
    labels = []
    for solver in SOLVER_ORDER:
        sub = agg[agg["solver"] == solver].sort_values("n_trains")
        if sub.empty:
            continue
        style = SOLVER_STYLES[solver]
        lbl = SOLVER_LABELS[solver]
        (line1,) = ax1.plot(sub["n_trains"], sub["feas_pct"], label=lbl, **style)
        ax2.plot(sub["n_trains"], sub["med_rt"], **style)
        handles.append(line1)
        labels.append(lbl)

    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("Number of Trains ($N$)")
        ax.grid(True, which="major")

    ax1.set_ylim(-4, 106)
    ax1.set_ylabel("Raw Feasibility (%)")
    ax1.set_title("(a) Raw Feasibility vs. Problem Size")

    ax2.set_yscale("log")
    ax2.axhline(15.0, color="#6b7280", linestyle=":", linewidth=0.9)
    ax2.text(ns[0] * 1.05, 17.5, "CP-SAT cap (15 s)", fontsize=7.0, color="#4b5563")
    ax2.set_ylabel("Median Runtime (s, log scale)")
    ax2.set_title("(b) Single-Thread Median Runtime vs. Problem Size")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=5,
        frameon=False,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return agg


def _build_fig2_optimality_gaps(agg1: pd.DataFrame, out_path: Path) -> None:
    gap_solvers = [
        "interval_greedy",
        "mrv_greedy",
        "cat_sa",
        "oh_sa",
        "dw_sa",
        "oh_sqa",
        "dw_sqa",
    ]
    ns = sorted(agg1["n_trains"].unique())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    zero_ann_positions = {
        "mrv_greedy": (450, 18, "left"),
        "dw_sa": (1950, 285, "right"),
        "dw_sqa": (1950, 200, "right"),
    }

    handles = []
    labels = []
    for solver in gap_solvers:
        sub = agg1[agg1["solver"] == solver].sort_values("n_trains")
        if sub.empty:
            continue
        style = SOLVER_STYLES[solver]
        lbl = SOLVER_LABELS[solver]

        valid_mean = sub.dropna(subset=["mean_rel_gap"])
        valid_med = sub.dropna(subset=["med_rel_gap"])
        (line1,) = ax1.plot(
            valid_mean["n_trains"], valid_mean["mean_rel_gap"], label=lbl, **style
        )
        ax2.plot(valid_med["n_trains"], valid_med["med_rel_gap"], **style)
        handles.append(line1)
        labels.append(lbl)

        # Mark last feasible point when larger N drops to 0% feasibility
        zero_feas = sub[sub["feas_pct"] == 0.0]
        if not zero_feas.empty and not valid_mean.empty:
            last_v = valid_mean.iloc[-1]
            ann = zero_ann_positions.get(solver)
            if ann is not None:
                tx, ty, ha_align = ann
                ax1.annotate(
                    f"{lbl}: 0% feas (N≥{int(zero_feas.iloc[0]['n_trains'])})",
                    xy=(last_v["n_trains"], last_v["mean_rel_gap"]),
                    xytext=(tx, ty),
                    textcoords="data",
                    fontsize=6.5,
                    color=style["color"],
                    ha=ha_align,
                    va="center",
                    arrowprops=dict(
                        arrowstyle="->",
                        color=style["color"],
                        lw=0.8,
                        alpha=0.85,
                        shrinkA=2,
                        shrinkB=3,
                    ),
                )

    for ax, title in (
        (ax1, "(a) Mean Relative Gap vs. HiGHS Optimum"),
        (ax2, "(b) Median Relative Gap vs. HiGHS Optimum"),
    ):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("Number of Trains ($N$)")
        ax.set_ylabel("Relative Optimality Gap (%)")
        ax.set_title(title)
        ax.grid(True, which="major")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        ncol=4,
        frameon=False,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _build_fig3_diagnostics(
    df2a: pd.DataFrame,
    df2b_oh: pd.DataFrame,
    df2b_dw: pd.DataFrame,
    df2c: pd.DataFrame,
    out_path: Path,
) -> dict[str, pd.DataFrame]:
    fig = plt.figure(figsize=(13.2, 4.6))
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.15, 1.0], wspace=0.30)

    # Panel (a): Calibration trap (N=64, 256; fixed vs auto)
    ax_a = fig.add_subplot(outer[0, 0])
    agg2a = (
        df2a.groupby(["n_trains", "beta_mode", "solver"], sort=False)
        .agg(
            feas_pct=("raw_feasibility_pct", "mean"),
            mean_cost=("mean_feasible_cost", "mean"),
        )
        .reset_index()
    )
    cal_solvers = ["oh_sa", "dw_sa", "oh_sqa", "dw_sqa"]
    x_pos = np.arange(len(cal_solvers))
    width = 0.20
    configs_a = [
        (64, "fixed", -1.5 * width, "#fca5a5", "//", "N=64 Fixed"),
        (64, "auto", -0.5 * width, "#dc2626", None, "N=64 Auto"),
        (256, "fixed", 0.5 * width, "#93c5fd", "//", "N=256 Fixed"),
        (256, "auto", 1.5 * width, "#1d4ed8", None, "N=256 Auto"),
    ]
    for n_val, b_mode, offset, col, hatch, lbl in configs_a:
        vals = []
        for s in cal_solvers:
            row = agg2a[
                (agg2a["n_trains"] == n_val)
                & (agg2a["beta_mode"] == b_mode)
                & (agg2a["solver"] == s)
            ]
            vals.append(float(row["feas_pct"].iloc[0]) if not row.empty else 0.0)
        ax_a.bar(
            x_pos + offset,
            vals,
            width=width,
            color=col,
            hatch=hatch,
            edgecolor="#1f2937",
            linewidth=0.5,
            label=lbl,
        )
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([SOLVER_LABELS[s] for s in cal_solvers], rotation=18, ha="right")
    ax_a.set_ylim(0, 122)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel("Raw Feasibility (%)")
    ax_a.set_title("(a) Schedule Calibration Trap")
    ax_a.grid(True, axis="y")
    ax_a.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.6,
        columnspacing=0.9,
        handlelength=1.4,
    )

    # Panel (b): Stacked subpanels (b1) OH penalty scale & (b2) DW ratio phase transition
    inner_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], hspace=0.42)
    ax_b1 = fig.add_subplot(inner_b[0, 0])
    ax_b2 = fig.add_subplot(inner_b[1, 0])

    agg2b_oh = (
        df2b_oh.groupby(["n_trains", "solver", "penalty_scale"], sort=False)
        .agg(
            feas_pct=("raw_feasibility_pct", "mean"),
            mean_cost=("mean_feasible_cost", "mean"),
            best_cost=("best_feasible_cost", "min"),
        )
        .reset_index()
    )
    oh_n64 = agg2b_oh[agg2b_oh["n_trains"] == 64]
    ax_b1_twin = ax_b1.twinx()
    for s, col_f, col_c in (("oh_sa", "#d97706", "#92400e"), ("oh_sqa", "#dc2626", "#7f1d1d")):
        sub = oh_n64[oh_n64["solver"] == s].sort_values("penalty_scale")
        ax_b1.plot(
            sub["penalty_scale"],
            sub["feas_pct"],
            color=col_f,
            marker="o",
            linewidth=1.5,
            label=f"{SOLVER_LABELS[s]} Feas%",
        )
        ax_b1_twin.plot(
            sub["penalty_scale"],
            sub["mean_cost"],
            color=col_c,
            marker="s",
            linestyle="--",
            linewidth=1.3,
            label=f"{SOLVER_LABELS[s]} Cost",
        )
    ax_b1.set_xscale("log")
    ax_b1.set_xticks([0.1, 0.25, 0.5, 1.0, 2.0])
    ax_b1.set_xticklabels(["0.1", "0.25", "0.5", "1.0", "2.0"])
    ax_b1.set_ylim(45, 105)
    ax_b1.set_ylabel("Feas. (%)")
    ax_b1_twin.set_ylabel("Mean Cost")
    ax_b1.set_title("(b) OH Penalty Scale & DW Ratio (N=64)")
    ax_b1.grid(True, which="major")
    h1, l1 = ax_b1.get_legend_handles_labels()
    h2, l2 = ax_b1_twin.get_legend_handles_labels()
    ax_b1.legend(h1 + h2, l1 + l2, loc="lower right", ncol=2, fontsize=6.2, frameon=True)

    agg2b_dw = (
        df2b_dw.groupby(["n_trains", "solver", "wall_to_conflict_ratio"], sort=False)
        .agg(
            feas_pct=("raw_feasibility_pct", "mean"),
            wall_v=("mean_card_or_wall_violations", "mean"),
            conflict_v=("mean_conflict_violations", "mean"),
            mean_cost=("mean_feasible_cost", "mean"),
        )
        .reset_index()
    )
    ratio_order = ["1.5", "3.0", "5.0", "theoretical"]
    ratio_labels = ["1.5", "3.0", "5.0", "Theor."]
    rx = np.arange(len(ratio_order))
    dw_n64 = agg2b_dw[agg2b_dw["n_trains"] == 64]
    ax_b2_twin = ax_b2.twinx()
    for s, col, mk in (("dw_sa", "#f59e0b", "X"), ("dw_sqa", "#7c3aed", "h")):
        sub = dw_n64[dw_n64["solver"] == s].set_index("wall_to_conflict_ratio")
        feas_vals = [float(sub.loc[r, "feas_pct"]) for r in ratio_order]
        wall_vals = [float(sub.loc[r, "wall_v"]) for r in ratio_order]
        ax_b2.plot(rx, feas_vals, color=col, marker=mk, linewidth=1.6, label=f"{SOLVER_LABELS[s]} Feas%")
        ax_b2_twin.plot(
            rx, wall_vals, color=col, marker="o", linestyle=":", linewidth=1.3, label=f"{SOLVER_LABELS[s]} WallViol"
        )
    ax_b2.set_xticks(rx)
    ax_b2.set_xticklabels(ratio_labels)
    ax_b2.set_xlabel("Domain-Wall $\\lambda_W / \\lambda_C$ Ratio")
    ax_b2.set_ylim(-5, 108)
    ax_b2.set_ylabel("Feas. (%)")
    ax_b2_twin.set_ylabel("Wall Viol.")
    ax_b2.grid(True, axis="y")
    h3, l3 = ax_b2.get_legend_handles_labels()
    h4, l4 = ax_b2_twin.get_legend_handles_labels()
    ax_b2.legend(h3 + h4, l3 + l4, loc="center right", ncol=1, fontsize=6.0, frameon=True)

    # Panel (c): Sweep budget scaling at N=256
    ax_c = fig.add_subplot(outer[0, 2])
    agg2c = (
        df2c.groupby(["n_trains", "solver", "num_sweeps"], sort=False)
        .agg(
            feas_pct=("raw_feasibility_pct", "mean"),
            mean_cost=("mean_feasible_cost", "mean"),
            med_rt=("runtime_s", "median"),
        )
        .reset_index()
    )
    sub256 = agg2c[agg2c["n_trains"] == 256]
    sweeps_vals = [300, 1000, 3000]
    for s in ("oh_sa", "dw_sa", "oh_sqa", "dw_sqa"):
        sub = sub256[sub256["solver"] == s].sort_values("num_sweeps")
        ax_c.plot(
            sub["num_sweeps"],
            sub["feas_pct"],
            label=SOLVER_LABELS[s],
            **SOLVER_STYLES[s],
        )
    ax_c.set_xscale("log")
    ax_c.set_xticks(sweeps_vals)
    ax_c.set_xticklabels([str(sw) for sw in sweeps_vals])
    ax_c.set_ylim(-4, 106)
    ax_c.set_xlabel("Number of Sweeps ($N=256$)")
    ax_c.set_ylabel("Raw Feasibility (%)")
    ax_c.set_title("(c) Sweep Budget Recovery ($N=256$)")
    ax_c.grid(True, which="major")
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.0)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "exp2a": agg2a,
        "exp2b_oh": agg2b_oh,
        "exp2b_dw": agg2b_dw,
        "exp2c": agg2c,
    }


def _build_fig4_congestion_scaling(df3: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    agg3 = (
        df3.groupby(["target_utilization", "solver"], sort=False)
        .agg(
            mean_deg=("mean_conflict_degree", "mean"),
            feas_pct=("raw_feasibility_pct", "mean"),
            mean_rel_gap=("rel_gap_pct", "mean"),
            med_rt=("runtime_s", "median"),
        )
        .reset_index()
    )
    utils = sorted(agg3["target_utilization"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    handles = []
    labels = []
    for solver in SOLVER_ORDER:
        sub = agg3[agg3["solver"] == solver].sort_values("target_utilization")
        if sub.empty:
            continue
        style = SOLVER_STYLES[solver]
        lbl = SOLVER_LABELS[solver]
        (l1,) = ax1.plot(sub["target_utilization"], sub["feas_pct"], label=lbl, **style)
        handles.append(l1)
        labels.append(lbl)
        if solver not in ("exact_milp", "exact_cpsat"):
            valid = sub.dropna(subset=["mean_rel_gap"])
            ax2.plot(valid["target_utilization"], valid["mean_rel_gap"], **style)

    ax1.set_xticks(utils)
    ax1.set_xticklabels([f"{u:.2f}" for u in utils])
    ax1.set_ylim(-4, 106)
    ax1.set_xlabel("Target Platform Utilization ($u$)")
    ax1.set_ylabel("Raw Feasibility (%)")
    ax1.set_title("(a) Feasibility Under Increasing Congestion ($N=128$)")
    ax1.grid(True)

    ax2.set_xticks(utils)
    ax2.set_xticklabels([f"{u:.2f}" for u in utils])
    ax2.set_xlabel("Target Platform Utilization ($u$)")
    ax2.set_ylabel("Mean Relative Gap vs. HiGHS (%)")
    ax2.set_title("(b) Optimality Gap vs. Congestion ($N=128$)")
    ax2.grid(True)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=5,
        frameon=False,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return agg3


def _write_tab_exp1(agg1: pd.DataFrame, out_path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Main scaling benchmark (Exp~1, $N \in \{16, 64, 256, 1024, 2048\}$, low/medium/high difficulties, auto temperature).}",
        r"\label{tab:exp1_main}",
        r"\small",
        r"\begin{tabular}{rlrrrr}",
        r"\toprule",
        r"$N$ & Solver & Raw Feas.\ (\%) & Mean Gap (\%) & Med.\ Gap (\%) & Med.\ Time (s) \\",
        r"\midrule",
    ]
    ns = sorted(agg1["n_trains"].unique())
    for idx_n, n_val in enumerate(ns):
        sub_n = agg1[agg1["n_trains"] == n_val]
        first = True
        for solver in SOLVER_ORDER:
            row = sub_n[sub_n["solver"] == solver]
            if row.empty:
                continue
            r = row.iloc[0]
            n_col = str(int(n_val)) if first else ""
            first = False
            lines.append(
                f"{n_col} & {SOLVER_LABELS[solver]} & {_fmt_num(r['feas_pct'], 1)} & "
                f"{_fmt_num(r['mean_rel_gap'], 1)} & {_fmt_num(r['med_rel_gap'], 1)} & "
                f"{_fmt_rt(r['med_rt'])} \\\\"
            )
        if idx_n < len(ns) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_tab_exp2(agg2: dict[str, pd.DataFrame], out_path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Diagnostic ablations (Exp~2a--2c, medium difficulty, 5 seeds): schedule calibration, penalty/ratio scaling, and sweep budgets.}",
        r"\label{tab:exp2_diagnostics}",
        r"\small",
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"Experiment & Configuration & Solver & Feas.\ $N=64$ (\%) & Feas.\ $N=256$ (\%) & Mean Cost ($N=64$ / $256$) \\",
        r"\midrule",
    ]
    # 2a
    df2a = agg2["exp2a"]
    for b_mode in ("fixed", "auto"):
        for s in ("oh_sa", "dw_sa", "oh_sqa", "dw_sqa"):
            r64 = df2a[(df2a["n_trains"] == 64) & (df2a["beta_mode"] == b_mode) & (df2a["solver"] == s)].iloc[0]
            r256 = df2a[(df2a["n_trains"] == 256) & (df2a["beta_mode"] == b_mode) & (df2a["solver"] == s)].iloc[0]
            lines.append(
                f"2a (Calib.) & $\\beta$-mode={b_mode} & {SOLVER_LABELS[s]} & "
                f"{_fmt_num(r64['feas_pct'], 1)} & {_fmt_num(r256['feas_pct'], 1)} & "
                f"{_fmt_num(r64['mean_cost'], 1)} / {_fmt_num(r256['mean_cost'], 1)} \\\\"
            )
    lines.append(r"\midrule")
    # 2b OH
    df2b_oh = agg2["exp2b_oh"]
    for p_scale in (0.1, 0.25, 0.5, 1.0, 2.0):
        for s in ("oh_sa", "oh_sqa"):
            r64 = df2b_oh[(df2b_oh["n_trains"] == 64) & (df2b_oh["penalty_scale"] == p_scale) & (df2b_oh["solver"] == s)].iloc[0]
            r256 = df2b_oh[(df2b_oh["n_trains"] == 256) & (df2b_oh["penalty_scale"] == p_scale) & (df2b_oh["solver"] == s)].iloc[0]
            lines.append(
                f"2b (OH Scale) & scale={p_scale:.2f} & {SOLVER_LABELS[s]} & "
                f"{_fmt_num(r64['feas_pct'], 1)} & {_fmt_num(r256['feas_pct'], 1)} & "
                f"{_fmt_num(r64['mean_cost'], 1)} / {_fmt_num(r256['mean_cost'], 1)} \\\\"
            )
    lines.append(r"\midrule")
    # 2b DW
    df2b_dw = agg2["exp2b_dw"]
    for ratio in ("1.5", "3.0", "5.0", "theoretical"):
        for s in ("dw_sa", "dw_sqa"):
            r64 = df2b_dw[(df2b_dw["n_trains"] == 64) & (df2b_dw["wall_to_conflict_ratio"] == ratio) & (df2b_dw["solver"] == s)].iloc[0]
            r256 = df2b_dw[(df2b_dw["n_trains"] == 256) & (df2b_dw["wall_to_conflict_ratio"] == ratio) & (df2b_dw["solver"] == s)].iloc[0]
            lines.append(
                f"2b (DW Ratio) & $\\lambda_W/\\lambda_C$={ratio} & {SOLVER_LABELS[s]} & "
                f"{_fmt_num(r64['feas_pct'], 1)} & {_fmt_num(r256['feas_pct'], 1)} & "
                f"{_fmt_num(r64['mean_cost'], 1)} / {_fmt_num(r256['mean_cost'], 1)} \\\\"
            )
    lines.append(r"\midrule")
    # 2c Sweeps
    df2c = agg2["exp2c"]
    for sw in (300, 1000, 3000):
        for s in ("oh_sa", "dw_sa", "oh_sqa", "dw_sqa"):
            r64 = df2c[(df2c["n_trains"] == 64) & (df2c["num_sweeps"] == sw) & (df2c["solver"] == s)].iloc[0]
            r256 = df2c[(df2c["n_trains"] == 256) & (df2c["num_sweeps"] == sw) & (df2c["solver"] == s)].iloc[0]
            lines.append(
                f"2c (Sweeps) & sweeps={sw} & {SOLVER_LABELS[s]} & "
                f"{_fmt_num(r64['feas_pct'], 1)} & {_fmt_num(r256['feas_pct'], 1)} & "
                f"{_fmt_num(r64['mean_cost'], 1)} / {_fmt_num(r256['mean_cost'], 1)} \\\\"
            )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_tab_exp3(agg3: pd.DataFrame, out_path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Congestion scaling at fixed $N=128$ (Exp~3, 10 seeds per target utilization $u$).}",
        r"\label{tab:exp3_congestion}",
        r"\small",
        r"\begin{tabular}{rrlrrr}",
        r"\toprule",
        r"$u$ & Mean $\bar{d}$ & Solver & Raw Feas.\ (\%) & Mean Gap (\%) & Med.\ Time (s) \\",
        r"\midrule",
    ]
    utils = sorted(agg3["target_utilization"].unique())
    for idx_u, u_val in enumerate(utils):
        sub_u = agg3[agg3["target_utilization"] == u_val]
        first = True
        for solver in SOLVER_ORDER:
            row = sub_u[sub_u["solver"] == solver]
            if row.empty:
                continue
            r = row.iloc[0]
            u_col = f"{u_val:.2f}" if first else ""
            deg_col = f"{float(r['mean_deg']):.2f}" if first else ""
            first = False
            lines.append(
                f"{u_col} & {deg_col} & {SOLVER_LABELS[solver]} & "
                f"{_fmt_num(r['feas_pct'], 1)} & {_fmt_num(r['mean_rel_gap'], 1)} & "
                f"{_fmt_rt(r['med_rt'])} \\\\"
            )
        if idx_u < len(utils) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False):
        cells = []
        for val in row:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                cells.append("--")
            elif isinstance(val, float):
                cells.append(f"{val:.4g}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_summary_md(
    agg1: pd.DataFrame,
    agg2: dict[str, pd.DataFrame],
    agg3: pd.DataFrame,
    out_path: Path,
) -> None:
    sections = [
        "# Verified Paper Summary Numbers\n",
        "## Exp 1: Main Scaling\n",
        _df_to_markdown(agg1),
        "\n\n## Exp 2a: Calibration\n",
        _df_to_markdown(agg2["exp2a"]),
        "\n\n## Exp 2b: One-Hot Penalties\n",
        _df_to_markdown(agg2["exp2b_oh"]),
        "\n\n## Exp 2b: Domain-Wall Ratios\n",
        _df_to_markdown(agg2["exp2b_dw"]),
        "\n\n## Exp 2c: Sweep Budgets\n",
        _df_to_markdown(agg2["exp2c"]),
        "\n\n## Exp 3: Congestion Scaling (N=128)\n",
        _df_to_markdown(agg3),
        "",
    ]
    out_path.write_text("\n".join(sections), encoding="utf-8")


def generate_all(results_dir: Path, out_dir: Path) -> None:
    _configure_ieee_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df1 = pd.read_csv(results_dir / "exp1_main_scaling" / "runs.csv")
    df2a = pd.read_csv(results_dir / "exp2a_calibration" / "runs.csv")
    df2b_oh = pd.read_csv(results_dir / "exp2b_oh_penalties" / "runs.csv")
    df2b_dw = pd.read_csv(results_dir / "exp2b_dw_ratios" / "runs.csv")
    df2c = pd.read_csv(results_dir / "exp2c_sweeps" / "runs.csv")
    df3 = pd.read_csv(results_dir / "exp3_congestion_scaling" / "runs.csv")

    agg1 = _build_fig1_main_scaling(df1, out_dir / "fig1_main_scaling.pdf")
    _build_fig2_optimality_gaps(agg1, out_dir / "fig2_optimality_gaps.pdf")
    agg2 = _build_fig3_diagnostics(
        df2a, df2b_oh, df2b_dw, df2c, out_dir / "fig3_diagnostics.pdf"
    )
    agg3 = _build_fig4_congestion_scaling(df3, out_dir / "fig4_congestion_scaling.pdf")

    _write_tab_exp1(agg1, tables_dir / "tab_exp1_main.tex")
    _write_tab_exp2(agg2, tables_dir / "tab_exp2_diagnostics.tex")
    _write_tab_exp3(agg3, tables_dir / "tab_exp3_congestion.tex")
    _write_summary_md(agg1, agg2, agg3, out_dir / "summary_numbers.md")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    generate_all(repo_root / "results", repo_root / "paper_assets")
    print("Generated all figures and LaTeX tables in paper_assets/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

