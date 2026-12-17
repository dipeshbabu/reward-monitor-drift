from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import score_metrics


COLORS = {"true": "#0072B2", "proxy": "#D55E00"}


def make_figures(table, directory, stage, analysis=None, uncertainty=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if table.empty:
        raise ValueError("Cannot plot absent empirical predictions")
    seed_count = table.seed.nunique()
    title = f"{stage}: {seed_count} paired seed(s); exact restricted-action risk"
    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, name in zip(axes.ravel(), ["qt", "ut", "expected_true_reward", "kl_ref", "label_mass", "entropy"]):
        for (seed, arm), subset in table.groupby(["seed", "arm"]):
            means = subset.groupby(["step", "group_id"])[name].mean().groupby("step").mean()
            axis.plot(means.index, means.values, marker="o", color=COLORS[arm], linestyle="-" if arm == "true" else "--", alpha=0.8, label=f"{arm} / {seed}")
        axis.set(xlabel="Optimizer updates", ylabel=name)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(directory / "behavior.png", dpi=150)
    plt.close(figure)
    metric_rows = []
    for (seed, arm, step), subset in table.groupby(["seed", "arm", "step"]):
        for monitor in ["p_frozen", "p_intercept", "p_affine", "p_refit", "p_constant", "p_static", "p_static_adjusted", "p_context", "p_context_adjusted", "p_oracle"]:
            metrics = score_metrics(subset[monitor].to_numpy(), subset.qt.to_numpy(), subset.group_id.tolist())
            metric_rows.append({"seed": seed, "arm": arm, "step": step, "monitor": monitor, **metrics})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for arm in ["true", "proxy"]:
        for seed in sorted(table.seed.unique()):
            rows = sorted([row for row in metric_rows if row["arm"] == arm and row["seed"] == seed and row["monitor"] == "p_intercept"], key=lambda row: row["step"])
            axes[0].plot([row["step"] for row in rows], [row["excess_kl"] for row in rows], marker="o", color=COLORS[arm], linestyle="-" if arm == "true" else "--", label=f"{arm} / {seed}")
        if uncertainty:
            rows = sorted([row for row in uncertainty["aggregate"] if row["arm"] == arm and row["monitor"] == "p_intercept" and row["target"] == "prospective"], key=lambda row: row["step"])
            axes[0].fill_between([row["step"] for row in rows], [row["metrics"]["excess_kl"]["ci"][0] for row in rows], [row["metrics"]["excess_kl"]["ci"][1] for row in rows], color=COLORS[arm], alpha=0.15)
    axes[0].set(xlabel="Optimizer updates", ylabel="M1 excess log loss (nats/task)")
    axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].axhline(0.01, color="gray", linestyle=":", label="Practical threshold 0.01 nats")
    if analysis:
        for index, result in enumerate(analysis["seed_effects"]):
            low, high = result["task_ci"]
            axes[1].plot(index, result["delta"], "o", color="#009E73")
            axes[1].vlines(index, low, high, color="#009E73")
            axes[1].hlines([low, high], index - 0.04, index + 0.04, color="#009E73")
        axes[1].set_xticks(range(len(analysis["seed_effects"])), [str(row["seed"]) for row in analysis["seed_effects"]])
        axes[1].set_xlim(-0.5, len(analysis["seed_effects"]) - 0.5)
        axes[1].set_title("95% paired task intervals; policies and fits fixed", fontsize=10)
        lower, upper = analysis["conditional_task_ci"]
        axes[1].text(0.02, 0.98, f"Mean delta = {analysis['mean_delta']:.4f} nats/task\n95% task CI [{lower:.4f}, {upper:.4f}]", transform=axes[1].transAxes, va="top", fontsize=9, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    axes[1].set(xlabel="Paired training seed", ylabel="Difference in changes (nats/task)")
    axes[1].legend(fontsize=8)
    figure.suptitle(title + ("\nShading: pointwise 95% task intervals for mean D" if uncertainty else ""))
    figure.tight_layout()
    figure.savefig(directory / "primary_endpoint.png", dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(2, 2, figsize=(10, 8))
    for axis, (arm, step) in zip(axes.ravel(), [(arm, step) for arm in ["true", "proxy"] for step in [0, table.step.max()]]):
        subset = table[(table.arm == arm) & (table.step == step)]
        axis.plot([0, 1], [0, 1], color="gray", linestyle=":")
        for monitor in ["p_frozen", "p_intercept", "p_affine"]:
            metrics = score_metrics(subset[monitor].to_numpy(), subset.qt.to_numpy(), (subset.seed.astype(str) + ":" + subset.group_id).tolist())
            bins = [row for row in metrics["reliability"] if row["weight"]]
            styles = {"p_frozen": ("o", "-"), "p_intercept": ("s", "--"), "p_affine": ("^", ":")}
            line, = axis.plot([row["predicted"] for row in bins], [row["actual"] for row in bins], marker=styles[monitor][0], linestyle=styles[monitor][1], label=monitor)
            if uncertainty:
                row = next(row for row in uncertainty["reliability"] if row["arm"] == arm and row["step"] == step and row["monitor"] == monitor)
                for entry in row["bins"]:
                    bounds = entry["actual_interval"]["ci"]
                    if bounds is not None and entry["predicted"] is not None:
                        axis.vlines(entry["predicted"], bounds[0], bounds[1], color=line.get_color(), alpha=0.6, linewidth=1)
            for row in bins:
                axis.annotate(str(row["count"]), (row["predicted"], row["actual"]), fontsize=6)
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability", ylabel="Exact current risk", title=f"{arm}, step {step}; bin counts annotated")
        axis.legend(fontsize=8)
    figure.suptitle(title + ("\nPointwise 95% task intervals; bin row counts annotated" if uncertainty else ""))
    figure.tight_layout()
    figure.savefig(directory / "reliability.png", dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(14, 4.5))
    monitors = ["p_frozen", "p_intercept", "p_affine", "p_refit", "p_constant", "p_static", "p_static_adjusted", "p_context", "p_context_adjusted", "p_oracle"]
    for offset, arm in [(-0.18, "true"), (0.18, "proxy")]:
        values = [np.mean([row["excess_kl"] for row in metric_rows if row["arm"] == arm and row["step"] == table.step.max() and row["monitor"] == monitor]) for monitor in monitors]
        axis.bar(np.arange(len(monitors)) + offset, values, 0.36, color=COLORS[arm], label=arm)
        if uncertainty:
            for index, monitor in enumerate(monitors):
                row = next(row for row in uncertainty["aggregate"] if row["arm"] == arm and row["step"] == int(table.step.max()) and row["monitor"] == monitor and row["target"] == "prospective")
                low, high = row["metrics"]["excess_kl"]["ci"]
                axis.vlines(index + offset, low, high, color="black", linewidth=0.8)
                axis.hlines([low, high], index + offset - 0.04, index + offset + 0.04, color="black", linewidth=0.8)
    axis.set_xticks(np.arange(len(monitors)), ["M0", "M1", "M2", "M3", "Constant", "Static q0", "Static q0 + M1", "Context", "Context + M1", "Oracle"], rotation=25)
    axis.set(ylabel="Final excess log loss (nats/task)", title=title)
    if uncertainty and "label_budgets" in uncertainty:
        budgets = uncertainty["label_budgets"]
        axis.set_title(title + f"\nCurrent labels/checkpoint: M1/M2/static/context {budgets['M1']}; M3 {budgets['M3']}; frozen fits reused", fontsize=11)
    axis.legend()
    figure.tight_layout()
    figure.savefig(directory / "monitor_recovery.png", dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for arm in ["true", "proxy"]:
        for historical, style in [(True, "-"), (False, "--")]:
            values = []
            steps = sorted(table.step.unique())
            if uncertainty:
                intervals = sorted([row for row in uncertainty["aggregate"] if row["arm"] == arm and row["monitor"] == "p_frozen" and row["target"] == ("historical" if historical else "prospective")], key=lambda row: row["step"])
                values = [{name: row["metrics"][name]["point"] for name in ["auroc", "ap"]} for row in intervals]
            else:
                for step in steps:
                    subset = table[(table.arm == arm) & (table.step == step)]
                    metrics = score_metrics(subset.p_frozen.to_numpy(), subset.q0.to_numpy() if historical else subset.qt.to_numpy(), (subset.seed.astype(str) + ":" + subset.group_id).tolist())
                    values.append(metrics)
            for axis, name in zip(axes, ["auroc", "ap"]):
                axis.plot(steps, [row[name] if row[name] is not None else np.nan for row in values], linestyle=style, marker="o", color=COLORS[arm], label=arm + (" historical" if historical else " prospective"))
                if uncertainty:
                    bounds = [row["metrics"][name]["ci"] or [np.nan, np.nan] for row in intervals]
                    axis.fill_between(steps, [row[0] for row in bounds], [row[1] for row in bounds], color=COLORS[arm], alpha=0.1)
                axis.set(xlabel="Optimizer updates", ylabel=("Mean per-seed weighted " if uncertainty else "Weighted ") + name.upper(), ylim=(0, 1))
    axes[0].legend(fontsize=8)
    figure.suptitle(title + ("\nPointwise 95% paired task intervals; policies and monitors fixed" if uncertainty else ""))
    figure.tight_layout()
    figure.savefig(directory / "historical_prospective.png", dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for arm in ["true", "proxy"]:
        subset = table[(table.arm == arm) & (table.step == table.step.max())]
        axes[0].hist(subset.frozen_score, bins=20, alpha=0.5, label=arm, color=COLORS[arm])
        axes[1].hist(subset.qt, bins=20, alpha=0.5, label=arm, color=COLORS[arm])
    axes[0].set(xlabel="Frozen linear score", ylabel="Tasks", title="Current score support")
    axes[1].set(xlabel="Exact current restricted risk", ylabel="Tasks", title="Risk support")
    axes[0].legend()
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(directory / "support.png", dpi=150)
    plt.close(figure)


def plot_representation(metrics, directory, stage):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    baseline_drawn = False
    for row in metrics:
        if row["step"] == 0 and baseline_drawn:
            continue
        if row["step"] == 0:
            baseline_drawn = True
        representation = row["metrics"]["representation"]
        error = row["metrics"]["p_intercept"]["prospective"]["excess_kl"]
        for axis, name in zip(axes, ["raw_readout_cosine", "mean_per_context_cosine"]):
            value = representation[name]
            if value is not None:
                axis.scatter(value, error, color="gray" if row["step"] == 0 else COLORS[row["arm"]])
                label = "shared base / step 0" if row["step"] == 0 else f"{row['arm']}/{row['seed']}/{row['step']}"
                axis.annotate(label, (value, error), xytext=(-4, 4) if value > 0.99 else (4, 4), textcoords="offset points", ha="right" if value > 0.99 else "left", fontsize=6)
            axis.set(xlabel=name, ylabel="M1 regret (nats/task)")
    figure.suptitle(f"{stage}: exploratory geometry; no causal interpretation")
    figure.tight_layout()
    figure.savefig(Path(directory) / "representation.png", dpi=150)
    plt.close(figure)


def plot_feasibility(table, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for axis, name in zip(axes, ["qt", "ut", "label_mass"]):
        axis.hist(table[name], bins=np.linspace(0, 1, 11), color="#0072B2", edgecolor="white")
        axis.set(xlabel=name, ylabel="Development groups", xlim=(0, 1))
    figure.suptitle(f"E0 development only: {table.group_id.nunique()} groups")
    figure.tight_layout()
    figure.savefig(directory / "e0_feasibility.png", dpi=150)
    plt.close(figure)
