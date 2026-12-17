# /// script
# dependencies = [
#     "altair==6.2.2",
#     "dr-datacube",
#     "matplotlib",
#     "npc_sessions==0.0.305",
#     "marimo",
#     "polars==1.43.2",
#     "pyarrow<21",  # npc_sessions requires numpy<2
#     "scipy",
# ]
# requires-python = ">=3.11"
#
# [tool.uv.sources]
# dr-datacube = { git = "https://github.com/AllenNeuralDynamics/dr-datacube" }
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import pathlib

    import matplotlib.pyplot as plt
    import matplotlib.style
    import numpy as np
    import polars as pl
    from dr_datacube import config as datacube_config
    from dr_datacube import (
        get_lf,
        get_session_ids_from_github,
        on_codeocean,
    )
    from scipy.stats import wilcoxon

    matplotlib.style.use("default")

    plt.rcParams["font.family"] = "Arial"

    # deterministic SVG output (element ids and metadata date), to avoid spurious diffs
    plt.rcParams["svg.hashsalt"] = "dr-bws-figures"
    import os as _os

    _os.environ["SOURCE_DATE_EPOCH"] = "0"
    plt.rcParams["font.size"] = 8
    plt.rcParams["pdf.fonttype"] = 42

    datacube_config.use_cache = True

    results_dir = (
        pathlib.Path(__file__).resolve().parent if not on_codeocean() else pathlib.Path("/root/capsule/results")
    )
    return (
        pathlib,
        get_lf,
        get_session_ids_from_github,
        np,
        pl,
        plt,
        results_dir,
        wilcoxon,
    )


@app.cell
def _(pl):
    def write_csv(df: pl.DataFrame, path) -> None:
        """Write a CSV with floats rounded to 4 decimal places (4 significant figures for
        values < 0.001, e.g. p-values), so re-running doesn't produce spurious diffs."""
        df.with_columns(
            pl.when(pl.col(c).abs() < 1e-3)
            .then(pl.col(c).round_sig_figs(4))
            .otherwise(pl.col(c).round(4))
            .alias(c)
            for c, dtype in df.schema.items()
            if dtype.is_float()
        ).write_csv(path)

    return (write_csv,)


@app.cell
def _(get_lf, get_session_ids_from_github, pl):
    sessions = (
        get_lf("session")
        .filter(pl.col("session_id").is_in(get_session_ids_from_github("brainwide")))
        .select(
            "session_id",
            pl.col("keywords").list.contains("first_block_aud").alias("is_first_block_aud"),
        )
        .collect()
    )
    trials = (
        get_lf("trials").filter(
            pl.col("session_id").is_in(sessions["session_id"].implode()),
            ~(
                pl.col("is_reward_scheduled") & pl.col("trial_index_in_block").gt(14)
            ),  # don't use trials with autorewards after consecutive misses
        )
    ).collect()
    return (trials,)


@app.cell
def _(np, pl, plt, wilcoxon):
    from matplotlib.path import Path

    instruction_color = "#D0B9DB"
    transition_colors = {"to_unrewarded": "#d62728", "to_rewarded": "black"}

    def format_ax(
        ax,
        ax_idx: int | None,
        is_switch_to_rewarded: bool,
        preTrials: int,
        postTrials: int,
        annotate_rewarded: bool,
        annotate_context: tuple[str, str] = (),
    ) -> None:
        ax.axvline(x=0, color="grey", lw=0.5)
        # Patch the first five post-switch trials.
        ax.axvspan(xmin=0, xmax=4, color=instruction_color, alpha=0.4, lw=0, zorder=-1)
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        ax.tick_params(direction="out", top=False, right=False)
        xticks = sorted(set(np.arange(-preTrials, postTrials + 1, 5)) - {0} | {-1})
        xticks = [-15, -1, 5, 10]
        if is_switch_to_rewarded:
            xticks.remove(10)
        ax.set_xticks(xticks)
        if is_switch_to_rewarded:
            xticklabels = [str(x + 1) if x in (5, ) else str(x) if x in (-15, -1,) else "" for x in xticks]
        else:
            xticklabels = [str(x - 4) if x in (5, 10, 15,) else str(x) if x in (-15, -1,) else "" for x in xticks]
        ax.set_xticklabels(xticklabels, fontsize=8)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels([0, 0.5, 1], fontsize=8)
        ax.set_xlim([-preTrials - 0.5, postTrials + 0.5])
        ax.set_ylim([0, 1.05])
        ax.tick_params(direction="out", top=False, right=False)
        if not is_switch_to_rewarded:
            # Hide the x-axis baseline across the highlighted gap for switches to unrewarded.
            ax.plot([-0.89, 4.89], [0, 0], color="white", lw=1.0, zorder=250, solid_capstyle="butt", clip_on=False)

        # ax.legend(bbox_to_anchor=(1,1),loc='upper left')
        if ax_idx == 1:
            ax.yaxis.set_visible(False)
            ax.spines["left"].set_visible(False)
        if annotate_rewarded:
            states = ("unrewarded", "rewarded")
            if not is_switch_to_rewarded:
                states = states[::-1]
            transition_x = (0 - ax.get_xlim()[0]) / np.diff(ax.get_xlim())[0]
            marker_half_widths = []
            for i, state in enumerate(states):
                x = transition_x + (-0.13 if i == 0 else 0.13)
                marker_half_widths.append(0.06 if state == "unrewarded" else 0.03375)
                if state == "unrewarded":
                    ax.plot(
                        [x - 0.06, x + 0.06],
                        [1.1, 1.1],
                        color="#d62728",
                        lw=2,
                        solid_capstyle="butt",
                        transform=ax.transAxes,
                        clip_on=False,
                        zorder=200,
                    )
                else:
                    # A scatter marker is sized in points, so the drop keeps its
                    # aspect ratio even when the axes are made narrower.
                    drop = Path(
                        [
                            (0.0, 1.0),
                            (-0.2, 0.5),
                            (-1.0, 0.1),
                            (-1.0, -0.2),
                            (-1.0, -0.7),
                            (-0.5, -1.0),
                            (0.0, -1.0),
                            (0.5, -1.0),
                            (1.0, -0.7),
                            (1.0, -0.2),
                            (1.0, 0.1),
                            (0.2, 0.5),
                            (0.0, 1.0),
                            (0.0, 1.0),
                        ],
                        [
                            Path.MOVETO,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CLOSEPOLY,
                        ],
                    )
                    ax.scatter(
                        [x],
                        [1.095],
                        marker=drop,
                        s=42,
                        facecolor="#6ebbdc",
                        edgecolor="#6ebbdc",
                        linewidth=0.5,
                        transform=ax.transAxes,
                        clip_on=False,
                        zorder=200,
                    )
            arrow_start = transition_x - 0.13 + marker_half_widths[0] + 0.02
            arrow_end = transition_x + 0.13 - marker_half_widths[1] - 0.02
            ax.annotate(
                "",
                xy=(arrow_end, 1.1),
                xytext=(arrow_start, 1.1),
                xycoords=ax.transAxes,
                textcoords=ax.transAxes,
                arrowprops={
                    "arrowstyle": "->",
                    "color": "black",
                    "lw": 0.4,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 5,
                },
                annotation_clip=False,
                zorder=201,
            )
        if annotate_context:
            for i, (annotation, color, x) in enumerate(zip(annotate_context, "kk", (-preTrials / 2, postTrials / 2))):
                ax.text(
                    x,
                    1.1,
                    annotation,
                    color=color,
                    fontsize=6,
                    va="center",
                    ha="center",
                )

    def plot(trials: pl.DataFrame, late_autorewards: bool | None = None):
        rng = np.random.default_rng(0)
        trials_df = trials.sort("subject_id", "session_id", "trial_index")
        fig, axes = plt.subplots(1, 2, figsize=(2.4, 2), sharey=True)
        transition_stats_rows = []
        transition_data = {}
        individual_transition_rows = []
        for ax_idx, (ax, stimLbl, clr) in enumerate(
            zip(axes, ("rewarded target stim", "unrewarded target stim"), "kk")
        ):
            is_switch_to_rewarded = "unrewarded" not in stimLbl
            preTrials = 15
            postTrials = 15
            x = np.arange(-preTrials, postTrials + 1)
            y = []
            subject_ids = []
            subject_n_sessions = []
            subject_n_transitions = []
            for subject_id, subject_df in trials_df.group_by(["subject_id"], maintain_order=True):
                y.append([])
                n_sessions = 0
                for session_id, session_df in subject_df.group_by(["session_id"], maintain_order=True):
                    n_session_transitions_before = len(y[-1])
                    d = session_df
                    trialBlock = np.array(d["block_index"])
                    trialResp = np.array(d["is_response"])
                    trialStim = np.array(d["stim_name"])
                    goStim = np.array(d["is_go"])
                    nogoStim = np.array(d["is_nogo"])
                    targetStim = np.array(d["is_vis_target"] | d["is_aud_target"])
                    autoReward = np.array(d["is_reward_scheduled"])
                    for blockInd in np.unique(trialBlock):  # range(1,6):
                        rewStims = trialStim[(trialBlock == blockInd) & goStim]
                        nonRewStims = trialStim[(trialBlock == blockInd) & nogoStim & targetStim]
                        if rewStims.size == 0 or nonRewStims.size == 0:
                            # truncated block (only occurs without the behavior filter)
                            continue
                        rewStim = rewStims[0]
                        nonRewStim = nonRewStims[0]
                        if (
                            blockInd > 0
                        ):  # and rewStim == blockRewardStim: #! blockRewardStim is defined in the previous cell
                            stim = nonRewStim if "unrewarded" in stimLbl else rewStim
                            trials = trialStim == stim  # & ~autoReward
                            y[-1].append(np.full(preTrials + postTrials + 1, np.nan))
                            pre = trialResp[
                                (trialBlock == blockInd - 1) & trials & ~autoReward
                            ]  # & ~autoReward makes no difference
                            i = min(preTrials, pre.size)
                            y[-1][-1][preTrials - i : preTrials] = pre[-i:]
                            post = trialResp[(trialBlock == blockInd) & trials]
                            i = min(postTrials, post.size)
                            y[-1][-1][preTrials + 1 : preTrials + 1 + i] = post[:i]
                    if len(y[-1]) > n_session_transitions_before and np.all(np.isnan(y[-1][-1])):
                        y[-1].pop()
                    if len(y[-1]) > n_session_transitions_before:
                        n_sessions += 1
                if len(y[-1]) == 0 or np.all(np.isnan(y[-1])):
                    y.pop()
                    continue
                subject_ids.append(str(subject_id[0]))
                subject_n_sessions.append(n_sessions)
                subject_n_transitions.append(len(y[-1]))
                y[-1] = np.nanmean(y[-1], axis=0)
            y = np.asarray(y, dtype=float)
            transition_name = "to_rewarded" if is_switch_to_rewarded else "to_unrewarded"
            transition_data[transition_name] = y.copy()
            for subject_idx, subject_id in enumerate(subject_ids):
                last_before_value = y[subject_idx, preTrials - 1]
                first_after_value = y[subject_idx, preTrials + 1]
                individual_transition_rows.append(
                    {
                        "subject_id": subject_id,
                        "transition": transition_name,
                        "stimulus": stimLbl,
                        "n_sessions": subject_n_sessions[subject_idx],
                        "n_transitions": subject_n_transitions[subject_idx],
                        "last_before": (
                            None if np.isnan(last_before_value) else float(last_before_value)
                        ),
                        "first_after": (
                            None if np.isnan(first_after_value) else float(first_after_value)
                        ),
                        "change": (
                            None
                            if np.isnan(last_before_value) or np.isnan(first_after_value)
                            else float(first_after_value - last_before_value)
                        ),
                    }
                )
            last_before = y[:, preTrials - 1]
            first_after = y[:, preTrials + 1]
            valid_pairs = ~(np.isnan(last_before) | np.isnan(first_after))
            last_before = last_before[valid_pairs]
            first_after = first_after[valid_pairs]
            differences = first_after - last_before
            if np.all(differences == 0):
                statistic, p_value = 0.0, 1.0
            else:
                test_result = wilcoxon(first_after, last_before, alternative="two-sided")
                statistic, p_value = float(test_result.statistic), float(test_result.pvalue)
            transition_stats_rows.append(
                {
                    "ax": ax_idx,
                    "transition": transition_name,
                    "stimulus": stimLbl,
                    "test": "two-sided Wilcoxon signed-rank",
                    "unit": "mouse",
                    "n": len(differences),
                    "last_before_mean": float(np.mean(last_before)),
                    "first_after_mean": float(np.mean(first_after)),
                    "mean_difference": float(np.mean(differences)),
                    "median_difference": float(np.median(differences)),
                    "statistic": statistic,
                    "p_value": p_value,
                }
            )
            m = np.nanmean(y, axis=0)
            # Position the first post-switch point at x=0 for switches to
            # rewarded and x=5 for switches to unrewarded, leaving the
            # highlighted five-trial window at x=0 through x=4.
            pre_x = x[:preTrials]
            post_x = x[preTrials + 1 :] + (4 if not is_switch_to_rewarded else -1)
            _meanlinewidth = 0.8
            ax.plot(
                pre_x,
                m[:preTrials],
                color=clr,
                label=stimLbl,
                linewidth=_meanlinewidth,
                zorder=99,
            )
            ax.plot(
                post_x,
                m[preTrials + 1 :],
                color=clr,
                linewidth=_meanlinewidth,
                zorder=99,
            )
            # Match point colors to the rewarded/unrewarded annotation colors.
            pre_color, post_color = ("r", "k") if is_switch_to_rewarded else ("k", "r")
            for point_x, point_y, point_color in (
                (pre_x[-1], m[preTrials - 1], pre_color),
                (post_x[0], m[preTrials + 1], post_color),
            ):
                ax.plot(
                    [point_x],
                    [point_y],
                    ".",
                    color=point_color,
                    ms=4,
                    zorder=99,
                    clip_on=False,
                )
            if is_switch_to_rewarded:
                ax.plot(
                    post_x[1:5],
                    m[preTrials + 2 : preTrials + 6],
                    ".",
                    color="black",
                    ms=4,
                    zorder=100,
                )
            is_sem = False
            if is_sem:
                s = np.nanstd(y, axis=0) / (len(y) ** 0.5)
                ax.fill_between(
                    pre_x,
                    (m + s)[:preTrials],
                    (m - s)[:preTrials],
                    color=clr,
                    alpha=0.1,
                    edgecolor="none",
                    zorder=50,
                )
                ax.fill_between(
                    post_x,
                    (m + s)[preTrials + 1 :],
                    (m - s)[preTrials + 1 :],
                    color=clr,
                    alpha=0.1,
                    edgecolor="none",
                    zorder=50,
                )
            else:
                y = np.array(y)
                lower = np.full(len(m), np.nan)
                upper = np.full(len(m), np.nan)
                for i in range(len(m)):
                    ys = y[~np.isnan(y[:, i]), i]
                    # all nans at i=0 will raise a warning
                    lower[i], upper[i] = np.percentile(
                        [np.nanmean(rng.choice(ys, size=ys.size, replace=True)) for _ in range(1000)],
                        (2.5, 97.5),  # 95% bootstrap CI of the mean across mice
                    )
                ax.fill_between(
                    pre_x,
                    upper[:preTrials],
                    lower[:preTrials],
                    color=clr,
                    alpha=0.1,
                    edgecolor="none",
                    zorder=50,
                )
                ax.fill_between(
                    post_x,
                    upper[preTrials + 1 :],
                    lower[preTrials + 1 :],
                    color=clr,
                    alpha=0.1,
                    edgecolor="none",
                    zorder=50,
                )
            format_ax(ax, ax_idx, is_switch_to_rewarded, preTrials, postTrials, True)
            print(len(y), "mice")
            ax.set_zorder(199)

            if late_autorewards is not None:
                pass
            else:
                pass
            # utils.savefig(__file__, fig, suffix=autorewards_name)
        fig.subplots_adjust(left=0.19, right=0.98, bottom=0.24, top=0.80, wspace=0.1)
        fig.supylabel("Response probability", fontsize=8, x=0.02, y=0.52, va="center")
        fig.supxlabel("N target trials relative to context switch", fontsize=8, x=0.56, y=0.04)
        return (
            fig,
            pl.DataFrame(transition_stats_rows),
            transition_data,
            pl.DataFrame(individual_transition_rows),
        )

    def plot_combined(transition_data):
        rng = np.random.default_rng(0)
        fig, ax = plt.subplots(figsize=(1.65, 2))
        preTrials = postTrials = 15
        x = np.arange(-preTrials, postTrials + 1)
        labels = {"to_unrewarded": "to unrewarded", "to_rewarded": "to rewarded"}
        show_instruction_dots = False  # Set True to restore dots at trials 0:5.

        ax.axvline(x=0, color="grey", lw=0.5)
        ax.axvspan(xmin=0, xmax=4, color=instruction_color, alpha=0.4, lw=0, zorder=-1)
        for transition_name in ("to_unrewarded", "to_rewarded"):
            y = transition_data[transition_name]
            m = np.nanmean(y, axis=0)
            is_switch_to_rewarded = transition_name == "to_rewarded"
            pre_x = x[:preTrials]
            post_x = x[preTrials + 1 :] + (4 if not is_switch_to_rewarded else -1)

            lower = np.full(len(m), np.nan)
            upper = np.full(len(m), np.nan)
            for i in range(len(m)):
                ys = y[~np.isnan(y[:, i]), i]
                if len(ys):
                    lower[i], upper[i] = np.percentile(
                        [np.nanmean(rng.choice(ys, size=ys.size, replace=True)) for _ in range(1000)],
                        (2.5, 97.5),  # 95% bootstrap CI of the mean across mice
                    )
            ax.fill_between(
                pre_x,
                upper[:preTrials],
                lower[:preTrials],
                color=transition_colors[transition_name],
                alpha=0.1,
                edgecolor="none",
                zorder=50,
            )
            ax.fill_between(
                post_x,
                upper[preTrials + 1 :],
                lower[preTrials + 1 :],
                color=transition_colors[transition_name],
                alpha=0.1,
                edgecolor="none",
                zorder=50,
            )
            ax.plot(
                pre_x,
                m[:preTrials],
                color=transition_colors[transition_name],
                linewidth=0.8,
                label=labels[transition_name],
                zorder=99,
            )
            ax.plot(
                post_x,
                m[preTrials + 1 :],
                color=transition_colors[transition_name],
                linewidth=0.8,
                zorder=99,
            )
            if not is_switch_to_rewarded:
                ax.plot(
                    [pre_x[-1], post_x[0]],
                    [m[preTrials - 1], m[preTrials + 1]],
                    marker="o",
                    color=transition_colors[transition_name],
                    markerfacecolor="none",
                    markeredgecolor=transition_colors[transition_name],
                    markeredgewidth=1.0,
                    linestyle="None",
                    ms=4,
                    zorder=100,
                )
            elif show_instruction_dots:
                ax.plot(
                    [post_x[0]],
                    [m[preTrials + 1]],
                    ".",
                    color="black",
                    ms=4,
                    zorder=100,
                )
                ax.plot(
                    post_x[1:5],
                    m[preTrials + 2 : preTrials + 6],
                    ".",
                    color="black",
                    ms=4,
                    zorder=100,
                )

        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        ax.tick_params(direction="out", top=False, right=False)
        # Post-switch x positions encode different trial numbers for the two
        # transitions, so only label the shared pre-switch scale.
        ax.set_xticks([-15, -1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlim([-preTrials - 0.5, postTrials + 0.5])
        ax.set_ylim([0, 1.05])
        ax.set_xlabel("N target trials relative\nto context switch", fontsize=8)
        ax.set_ylabel("Response probability", fontsize=8)
        ax.legend(
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=1,
            fontsize=6,
            handlelength=1.5,
            loc="lower left",
        )
        fig.subplots_adjust(left=0.29, right=0.97, bottom=0.24, top=0.97)
        return fig

    def plot_individual_transition(transition_data):
        fig, ax = plt.subplots(figsize=(1.35, 2))
        preTrials = 15
        y = transition_data["to_unrewarded"]
        last_rewarded = y[:, preTrials - 1]
        first_unrewarded = y[:, preTrials + 1]
        valid = ~(np.isnan(last_rewarded) | np.isnan(first_unrewarded))
        last_rewarded = last_rewarded[valid]
        first_unrewarded = first_unrewarded[valid]
        point_jitter = np.linspace(-0.08, 0.08, len(last_rewarded))

        for last_value, first_value in zip(last_rewarded, first_unrewarded):
            ax.plot([0, 1], [last_value, first_value], color="0.35", linewidth=0.6, alpha=0.55)
        ax.scatter(
            point_jitter,
            last_rewarded,
            facecolors="none",
            edgecolors="#d62728",
            linewidths=0.5,
            s=6,
            zorder=2,
        )
        ax.scatter(
            1 + point_jitter,
            first_unrewarded,
            facecolors="none",
            edgecolors="#d62728",
            linewidths=0.5,
            s=6,
            zorder=2,
        )

        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        ax.tick_params(direction="out", top=False, right=False)
        ax.set_xlim([-0.35, 1.35])
        ax.set_ylim([0, 1.05])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["last\nrewarded\ntrial", "first\nunrewarded\ntrial"], fontsize=7)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("Response probability", fontsize=8)
        fig.subplots_adjust(left=0.36, right=0.97, bottom=0.22, top=0.97)
        return fig

    return plot, plot_combined, plot_individual_transition


@app.cell
def _(plot, plot_combined, plot_individual_transition, results_dir, trials, write_csv):
    (
        fig,
        transition_stats,
        transition_data,
        individual_transition_data,
    ) = plot(trials, late_autorewards=None)  # both targets
    save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.05}
    fig.savefig(results_dir / "block-switch.svg", **save_kwargs)
    fig.savefig(
        results_dir / "block-switch.png",
        dpi=300,
        transparent=True,
        **save_kwargs,
    )
    transition_stats.sort("transition", "stimulus").pipe(write_csv, results_dir / "block-switch-stats.csv")

    combined_fig = plot_combined(transition_data)
    combined_fig.savefig(results_dir / "block-switch-combined.svg", **save_kwargs)
    combined_fig.savefig(
        results_dir / "block-switch-combined.png",
        dpi=300,
        transparent=True,
        **save_kwargs,
    )

    individual_fig = plot_individual_transition(transition_data)
    individual_fig.savefig(results_dir / "block-switch-individual-mice.svg", **save_kwargs)
    individual_fig.savefig(
        results_dir / "block-switch-individual-mice.png",
        dpi=300,
        transparent=True,
        **save_kwargs,
    )
    individual_transition_data.sort("transition", "subject_id").pipe(write_csv, 
        results_dir / "block-switch-individual-mice.csv"
    )
    return (save_kwargs,)


@app.cell
def _():
    # Number of days of context-switching experience to include for the early-experience
    # populations (brainwide mice early in stage 5, and context-naive mice). Days missing for
    # a mouse (e.g. failed QC or upload) are not replaced by later days.
    n_days = 2
    return (n_days,)


@app.cell
def _(get_lf, n_days, pathlib, pl, results_dir, write_csv):
    # Early-training population: the standard (brainwide) mice during their first
    # `n_days` days of stage 5, when they were first exposed to context switches.
    # Only mice with brainwide sessions in the datacube are eligible.
    # These training sessions have no NWB files and aren't in the datacube, so the
    # trials and performance tables are generated from the raw task hdf5 files on S3
    # with npc_sessions (the same code that generates the NWB tables in the datacube).
    import datetime
    import os

    import npc_lims
    import npc_sessions
    from dr_datacube import get_behavior_pass_session_ids

    # stage 5 variants that don't follow the standard task:
    excluded_task_versions = "rewardOnly|nogo|noAR"
    early_cache_dir = (
        pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache"))
        / "dr-bws-figures"
        / f"early-stage5-npc_sessions-{npc_sessions.__version__}"
    )

    _subject_ids = sorted(
        get_lf("session", session_type="brainwide", with_behavior_filter=False)
        .select(pl.col("subject_id").cast(pl.Int64).unique())
        .collect()["subject_id"]
    )
    _training_db = npc_lims.get_sessions_from_training_db()
    _rows = []
    for _subject_id in _subject_ids:
        _sessions = sorted(
            (
                _r
                for _r in _training_db.get(_subject_id, ())
                if str(_r["task_version"]).startswith("stage 5")
                and not any(_v in str(_r["task_version"]) for _v in excluded_task_versions.split("|"))
                and str(_r.get("hab")) != "1"
                and str(_r.get("ephys")) != "1"
            ),
            key=lambda _r: _r["start_time"],
        )
        # day of stage 5 = index of the session's date among all stage 5 training dates
        _dates = sorted({datetime.datetime.fromisoformat(str(_r["start_time"])).date() for _r in _sessions})
        for _r in _sessions:
            _start = datetime.datetime.fromisoformat(str(_r["start_time"]))
            _day = _dates.index(_start.date()) + 1
            if _day > n_days:
                continue
            _rows.append(
                {
                    "subject_id": str(_subject_id),
                    "session_id": f"{_subject_id}_{_start:%Y-%m-%d}",
                    "stage_5_day": _day,
                    "start_time": str(_start),
                    "rig_name": _r["rig_name"],
                    "task_version": _r["task_version"],
                    "hdf5_path": (
                        npc_lims.DR_DATA_REPO
                        / str(_subject_id)
                        / f"DynamicRouting1_{_subject_id}_{_start:%Y%m%d_%H%M%S}.hdf5"
                    ).as_posix(),
                }
            )
    early_sessions = pl.DataFrame(_rows)

    def _get_early_session_tables(row: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
        cache = {
            name: early_cache_dir / f"{pathlib.PurePosixPath(row['hdf5_path']).stem}_{name}.parquet"
            for name in ("trials", "performance")
        }
        if not all(p.exists() for p in cache.values()):
            session = npc_sessions.DynamicRoutingSession(
                npc_lims.DR_DATA_REPO / str(row["subject_id"]) / pathlib.PurePosixPath(row["hdf5_path"]).name,
                is_sync=False,
                is_ephys=False,
                is_video=False,
            )
            early_cache_dir.mkdir(parents=True, exist_ok=True)
            for name, table in (("trials", session.trials[:]), ("performance", session.performance[:])):
                pl.from_pandas(table.reset_index()).with_columns(
                    subject_id=pl.lit(row["subject_id"]),
                    session_id=pl.lit(row["session_id"]),
                ).write_parquet(cache[name])
        # (drop a column written by older versions of this notebook)
        return tuple(pl.read_parquet(p).drop("stage_5_session_index", strict=False) for p in cache.values())

    _tables = []
    for _i, _row in enumerate(early_sessions.iter_rows(named=True)):
        print(f"early-training session {_i + 1}/{len(early_sessions)}: {_row['session_id']}")
        try:
            _tables.append(_get_early_session_tables(_row))
        except Exception as _exc:
            print(f"  skipping {_row['session_id']}: {_exc!r}")
    early_trials = pl.concat([_t for _t, _ in _tables], how="diagonal_relaxed")
    early_performance = pl.concat([_p for _, _p in _tables], how="diagonal_relaxed")
    early_sessions = early_sessions.filter(pl.col("session_id").is_in(early_trials["session_id"].unique().implode()))
    # same behavior filter as the context-naive mice (at least 4 engaged blocks), applied to
    # each early session's performance table
    early_behavior_pass_session_ids = pl.Series(
        get_behavior_pass_session_ids(early_performance, "naive"), dtype=pl.String
    )
    early_sessions = early_sessions.with_columns(
        passes_behavior_filter=pl.col("session_id").is_in(early_behavior_pass_session_ids.implode())
    ).sort("subject_id", "stage_5_day")
    for _folder, _df in {
        "no-behavior-filter/early-stage5": early_sessions,
        "naive-behavior-filter/early-stage5": early_sessions.filter("passes_behavior_filter"),
    }.items():
        (results_dir / _folder).mkdir(parents=True, exist_ok=True)
        _df.pipe(write_csv, results_dir / _folder / "sessions.csv")
    return early_behavior_pass_session_ids, early_performance, early_sessions, early_trials


@app.cell
def _(get_lf, pl, results_dir, write_csv):
    # All brainwide (expert) sessions with the same behavior filter as the context-naive and
    # early stage 5 populations (at least 4 engaged blocks), instead of the stricter d' filter
    # used for the main figures.
    from dr_datacube import get_behavior_pass_session_ids as _get_behavior_pass_session_ids

    _brainwide_sessions = (
        get_lf("session", session_type="brainwide", with_behavior_filter=False)
        .select("subject_id", "session_id")
        .collect()
    )
    _passing = _get_behavior_pass_session_ids(
        get_lf("performance", session_type="brainwide", with_behavior_filter=False), "naive"
    )
    brainwide_naive_filter_session_ids = (
        _brainwide_sessions.filter(pl.col("session_id").is_in(_passing)).sort("session_id")["session_id"]
    )
    (results_dir / "naive-behavior-filter/expert").mkdir(parents=True, exist_ok=True)
    _brainwide_sessions.filter(pl.col("session_id").is_in(brainwide_naive_filter_session_ids.implode())).sort(
        "subject_id", "session_id"
    ).pipe(write_csv, results_dir / "naive-behavior-filter/expert" / "sessions.csv")
    return (brainwide_naive_filter_session_ids,)


@app.cell
def _(get_lf, n_days, pl, results_dir, write_csv):
    # Context-naive mice were recorded from their first day of context switching. The recording
    # day is only stored in the NWB session description, e.g. "ecephys session (day 1) ...".
    # Select by day rather than by session order, since some days have no session (failed QC
    # or upload).
    naive_sessions = (
        get_lf("session", session_type="naive", with_behavior_filter=False)
        .select(
            "subject_id",
            "session_id",
            day=pl.col("session_description").str.extract(r"session \(day (\d+)\)").cast(pl.Int32),
        )
        .collect()
    )
    assert naive_sessions["day"].null_count() == 0, "failed to parse day from session_description"
    # days are selected first, then the behavior filter is applied (failing days aren't replaced)
    _passing = get_lf("session", session_type="naive", with_behavior_filter=True).select("session_id").collect()
    naive_sessions = (
        naive_sessions.filter(pl.col("day") <= n_days)
        .with_columns(passes_behavior_filter=pl.col("session_id").is_in(_passing["session_id"].implode()))
        .sort("subject_id", "day")
    )
    for _folder, _df in {
        "no-behavior-filter/naive": naive_sessions,
        "naive-behavior-filter/naive": naive_sessions.filter("passes_behavior_filter"),
    }.items():
        (results_dir / _folder).mkdir(parents=True, exist_ok=True)
        _df.pipe(write_csv, results_dir / _folder / "sessions.csv")
    naive_session_ids = naive_sessions["session_id"]
    naive_behavior_pass_session_ids = naive_sessions.filter("passes_behavior_filter")["session_id"]
    return naive_behavior_pass_session_ids, naive_session_ids


@app.cell
def _(
    brainwide_naive_filter_session_ids,
    early_behavior_pass_session_ids,
    early_trials,
    get_lf,
    naive_behavior_pass_session_ids,
    naive_session_ids,
    pl,
    plot,
    plot_combined,
    plot_individual_transition,
    plt,
    results_dir,
    save_kwargs,
    write_csv,
):
    # Extra populations: standard production (brainwide) mice without the behavior filter or
    # with the (less strict) context-naive behavior filter,
    # and, with and without the context-naive behavior filter: context-naive mice and the standard
    # mice early in training (first stage 5 days, from npc_sessions).
    # Naive mice are restricted to the same number of days as the early population.
    for _population, _trials in {
        "no-behavior-filter/expert": get_lf(
            "trials", session_type="brainwide", with_behavior_filter=False
        ),
        # all brainwide sessions, with the context-naive behavior filter
        "naive-behavior-filter/expert": get_lf(
            "trials", session_type="brainwide", with_behavior_filter=False
        ).filter(pl.col("session_id").is_in(brainwide_naive_filter_session_ids.implode())),
        # naive mice: first `n_days` recording days, to match the early stage 5 population
        "no-behavior-filter/naive": get_lf("trials", session_type="naive", with_behavior_filter=False).filter(
            pl.col("session_id").is_in(naive_session_ids.implode())
        ),
        "naive-behavior-filter/naive": get_lf("trials", session_type="naive", with_behavior_filter=False).filter(
            pl.col("session_id").is_in(naive_behavior_pass_session_ids.implode())
        ),
        "no-behavior-filter/early-stage5": early_trials.lazy(),
        "naive-behavior-filter/early-stage5": early_trials.lazy().filter(
            pl.col("session_id").is_in(early_behavior_pass_session_ids.implode())
        ),
    }.items():
        _out_dir = results_dir / _population
        _out_dir.mkdir(parents=True, exist_ok=True)
        _trials = _trials.filter(
            # don't use trials with autorewards after consecutive misses
            ~(pl.col("is_reward_scheduled") & pl.col("trial_index_in_block").gt(14)),
        ).collect()
        _fig, _stats, _data, _individual = plot(_trials)
        _stats.sort("transition", "stimulus").pipe(write_csv, _out_dir / "block-switch-stats.csv")
        _individual.sort("transition", "subject_id").pipe(write_csv, _out_dir / "block-switch-individual-mice.csv")
        for _stem, _f in (
            ("block-switch", _fig),
            ("block-switch-combined", plot_combined(_data)),
            ("block-switch-individual-mice", plot_individual_transition(_data)),
        ):
            _f.savefig(_out_dir / f"{_stem}.svg", **save_kwargs)
            _f.savefig(_out_dir / f"{_stem}.png", dpi=300, transparent=True, **save_kwargs)
            plt.close(_f)
    return


if __name__ == "__main__":
    app.run()
