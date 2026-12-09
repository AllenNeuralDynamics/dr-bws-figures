# /// script
# dependencies = [
#     "altair==6.2.2",
#     "dr-datacube",
#     "matplotlib",
#     "marimo",
#     "polars==1.43.2",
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

    matplotlib.style.use("default")

    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 8
    plt.rcParams["pdf.fonttype"] = 42

    datacube_config.use_cache = True

    results_dir = (
        pathlib.Path(__file__).resolve().parent
        if not on_codeocean()
        else pathlib.Path("/root/capsule/results")
    )

    first_block_aud = True
    subject_traces = True
    error_bars = "ci95"
    return (
        error_bars,
        first_block_aud,
        get_lf,
        get_session_ids_from_github,
        np,
        pl,
        plt,
        results_dir,
        subject_traces,
    )


@app.cell
def _(get_lf, get_session_ids_from_github, pl):
    sessions = (
        get_lf("session")
        .filter(pl.col("session_id").is_in(get_session_ids_from_github("brainwide")))
        .select(
            "session_id",
            pl.col("keywords").list.contains("first_block_aud").alias("is_first_block_aud"),
        )
    )
    return (sessions,)


@app.cell
def _(get_lf, pl, results_dir, sessions):
    target_response_rate = (
        get_lf("performance")
        .join(sessions.lazy(), on="session_id", how="inner")
        # pivot so we have block index, rew modal, response rate, and 'target [str]' as cols
        .unpivot(
            on=["vis_target_response_rate", "aud_target_response_rate"],
            value_name="response_rate",
            variable_name="target",
            index=[
                "subject_id",
                "session_id",
                "block_index",
                "rewarded_modality",
                "vis_dprime",
                "aud_dprime",
                "cross_modality_dprime",
                "signed_cross_modality_dprime",
                "is_first_block_aud",
            ],
        )
        .with_columns(pl.col("target").str.split("_").list.first())
        .sort("session_id", "is_first_block_aud", "block_index", "rewarded_modality")
        .collect()
    )
    target_response_rate.write_csv(results_dir / "block_perf.csv")
    target_response_rate
    return (target_response_rate,)


@app.cell
def _(pl, results_dir, target_response_rate):
    target_response_rate_agg = (
        target_response_rate.group_by(
            "subject_id", "block_index", "rewarded_modality", "target", "is_first_block_aud"
        )
        .agg(
            pl.all(),
            pl.col(
                "response_rate",
                "cross_modality_dprime",
                "signed_cross_modality_dprime",
                "aud_dprime",
                "vis_dprime",
            )
            .median()
            .name.suffix("_median"),
            pl.col("session_id").n_unique().alias("n_sessions"),
        )
        .group_by("block_index", "rewarded_modality", "target", "is_first_block_aud")
        .agg(
            pl.selectors.ends_with("_median").median(),
            pl.col("subject_id").n_unique().alias("n_subjects"),
            pl.col("n_sessions").sum(),
        )
        .sort("is_first_block_aud", "block_index", "rewarded_modality")
    )
    target_response_rate_agg.write_csv(results_dir / "block_perf_agg.csv")
    target_response_rate_agg
    return (target_response_rate_agg,)


@app.cell
def _(target_response_rate_agg):
    (
        target_response_rate_agg.plot.line(
            x="block_index:N",
            y="response_rate_median",
            color="target",
            column="is_first_block_aud",
            tooltip=["response_rate_median", "rewarded_modality", "n_subjects"],
        ).properties(width=200)
    )


@app.cell
def _(target_response_rate_agg):
    (
        target_response_rate_agg.plot.line(
            x="block_index:N",
            y="signed_cross_modality_dprime_median",
            color="target",
            column="is_first_block_aud",
            tooltip=["signed_cross_modality_dprime_median", "rewarded_modality", "n_subjects"],
        ).properties(width=200)
    )


@app.cell
def _(pl, target_response_rate_agg):
    (
        target_response_rate_agg.unpivot(
            on=["aud_dprime_median", "vis_dprime_median"],
            index=["block_index", "rewarded_modality", "is_first_block_aud", "n_subjects"],
            value_name="dprime",
            variable_name="modality",
        )
        .with_columns(pl.col("modality").str.split("_").list.first())
        .plot.line(
            x="block_index:N",
            y="dprime",
            color="modality",
            column="is_first_block_aud",
            tooltip=["dprime", "rewarded_modality", "n_subjects"],
        )
        .properties(width=200)
    )


@app.cell
def _():
    # Use stimulus colors for response traces and context colors for block headers.
    colors = {"vis": "#2ca02c", "aud": "#BF00BF"}
    stimulus_labels = {"vis": "V+", "aud": "A+"}
    context_colors = {"vis": "#4258A7", "aud": "#F36B10"}
    context_backgrounds = {"vis": "#E6E7E8", "aud": "white"}
    figure_kwargs = {"figsize": (1.75, 2)}

    def add_bootstrap_ci(summary, subject_data, value_col, group_cols, n_boot=10_000, seed=0):
        """Add 95% bootstrap CI (percentile method) of the across-mouse median."""
        import numpy as _np
        import polars as _pl

        rng = _np.random.default_rng(seed)
        rows = []
        for keys, group in subject_data.group_by(group_cols, maintain_order=True):
            values = group[value_col].drop_nulls().drop_nans().to_numpy()
            if values.size == 0:
                lower = upper = _np.nan
            else:
                samples = rng.choice(values, size=(n_boot, values.size), replace=True)
                lower, upper = _np.percentile(_np.median(samples, axis=1), (2.5, 97.5))
            rows.append(dict(zip(group_cols, keys)) | {"ci_lower": lower, "ci_upper": upper})
        ci = _pl.DataFrame(rows).cast({c: subject_data.schema[c] for c in group_cols})
        return summary.join(ci, on=group_cols, how="left").sort(group_cols[::-1])

    def format_ax(ax, data, targets):
        block_modalities = (
            data.select("block_index", "rewarded_modality")
            .unique()
            .sort("block_index")
            .rows()
        )
        block_ticks = [block_index for block_index, _ in block_modalities]
        ax.set(
            xlabel="Block #",
            xticks=block_ticks,
            xticklabels=[str(block_index + 1) for block_index in block_ticks],
            xlim=(block_ticks[0] - 0.5, block_ticks[-1] + 0.5),
        )
        for block_index, rewarded_modality in block_modalities:
            ax.axvspan(
                block_index - 0.5,
                block_index + 0.5,
                ymin=1,
                ymax=1.08,
                facecolor=context_backgrounds[rewarded_modality],
                edgecolor="none",
                clip_on=False,
            )
            ax.text(
                block_index,
                1.04,
                "AUD" if rewarded_modality == "aud" else "VIS",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=6,
                color=context_colors[rewarded_modality],
                clip_on=False,
            )
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        ax.tick_params(direction="out", top=False, right=False, labelsize=8)
        # if len(targets) == 2:
        #     ax.legend(frameon=False)
    return add_bootstrap_ci, colors, figure_kwargs, format_ax, stimulus_labels


@app.cell
def _(
    add_bootstrap_ci,
    colors,
    error_bars,
    figure_kwargs,
    first_block_aud,
    format_ax,
    np,
    pl,
    plt,
    results_dir,
    stimulus_labels,
    subject_traces,
    target_response_rate,
):
    _targets = ["vis", "aud"]

    _subject_data = (
        target_response_rate.filter(
            pl.col("is_first_block_aud") == first_block_aud,
        )
        .group_by("subject_id", "block_index", "rewarded_modality", "target")
        .agg(pl.col("response_rate").median())
        .sort("subject_id", "target", "block_index")
    )
    if len(_targets) == 1:
        _subject_data = _subject_data.filter(pl.col("target") == _targets[0])

    _summary = (
        _subject_data.group_by("block_index", "target")
        .agg(
            pl.col("response_rate").median().alias("median"),
            pl.col("response_rate").std().fill_null(0).alias("std"),
            pl.len().alias("n_subjects"),
        )
        .sort("target", "block_index")
    )
    _summary = add_bootstrap_ci(
        _summary, _subject_data, "response_rate", ["block_index", "target"]
    )

    if error_bars not in {"none", "sem", "ci95"}:
        raise ValueError("error_bars must be one of: 'none', 'sem', or 'ci95'")

    _fig, _ax = plt.subplots(**figure_kwargs)

    for _target in _targets:
        _subject_target = _subject_data.filter(pl.col("target") == _target)
        if subject_traces:
            for _trace in _subject_target.partition_by("subject_id", as_dict=False):
                _ax.plot(
                    _trace["block_index"].to_numpy(),
                    _trace["response_rate"].to_numpy(),
                    color=colors[_target],
                    # alpha=0.15,
                    linewidth=0.05,
                    zorder=1,
                    clip_on=False,
                )

        _target_summary = _summary.filter(pl.col("target") == _target)
        if _target_summary.is_empty():
            continue

        _meanlinewidth = 0.8 
        _x = _target_summary["block_index"].to_numpy()
        _median = _target_summary["median"].to_numpy()
        _ax.plot(
            _x,
            _median,
            color=colors[_target],
            # marker=".",
            markersize=2,
            linewidth=_meanlinewidth,
            label=f"{stimulus_labels[_target]} target",
            zorder=3,
            clip_on=False,
        )

        if error_bars != "none":
            if error_bars == "ci95":
                # 95% bootstrap CI of the across-mouse median
                _lower = _target_summary["ci_lower"].to_numpy()
                _upper = _target_summary["ci_upper"].to_numpy()
            else:
                _sem = _target_summary["std"].to_numpy() / np.sqrt(
                    _target_summary["n_subjects"].to_numpy()
                )
                _lower = np.clip(_median - _sem, 0, 1)
                _upper = np.clip(_median + _sem, 0, 1)
            _ax.errorbar(
                _x,
                _median,
                yerr=np.vstack((_median - _lower, _upper - _median)),
                fmt="none",
                ecolor=colors[_target],
                elinewidth=_meanlinewidth,
                capsize=0,
                zorder=2,
                clip_on=False,
            )

    format_ax(_ax, _subject_data, _targets)
    _ax.set(
        ylabel="Response probability"
        if len(_targets) == 2
        else f"{_targets[0].capitalize()} target response probability",
        ylim=(0, 1.05),
        yticks=(0, 0.5, 1.0),
    )
    _fig.tight_layout()
    _summary.join(
        _subject_data.group_by("target").agg(pl.col("subject_id").n_unique().alias("n_subjects_total")),
        on="target",
    ).with_columns(
        pl.lit(
            target_response_rate.filter(pl.col("is_first_block_aud") == first_block_aud)["session_id"].n_unique()
        ).alias("n_sessions_total")
    ).write_csv(results_dir / "response-probability-stats.csv")
    _fig.savefig(results_dir / "response-probability.svg")
    _fig.savefig(results_dir / "response-probability.png", transparent=True, dpi=450)
    _fig


@app.cell
def _(
    add_bootstrap_ci,
    error_bars,
    figure_kwargs,
    first_block_aud,
    format_ax,
    np,
    pl,
    plt,
    results_dir,
    stimulus_labels,
    subject_traces,
    target_response_rate,
):
    _subject_data = (
        target_response_rate.filter(
            pl.col("is_first_block_aud") == first_block_aud,
            pl.col("target")
            == "aud",  # doesn't matter which we choose here - signed dprime is the same
        )
        .group_by("subject_id", "block_index", "rewarded_modality", "target")
        .agg(pl.col("signed_cross_modality_dprime").median())
        .sort("subject_id", "target", "block_index")
    )
    _summary = (
        _subject_data.group_by("block_index", "target")
        .agg(
            pl.col("signed_cross_modality_dprime").median().alias("median"),
            pl.col("signed_cross_modality_dprime").std().fill_null(0).alias("std"),
            pl.len().alias("n_subjects"),
        )
        .sort("target", "block_index")
    )
    _summary = add_bootstrap_ci(
        _summary, _subject_data, "signed_cross_modality_dprime", ["block_index", "target"]
    )

    if error_bars not in {"none", "sem", "ci95"}:
        raise ValueError("error_bars must be one of: 'none', 'sem', or 'ci95'")

    _fig, _ax = plt.subplots(**figure_kwargs)

    if subject_traces:
        for _trace in _subject_data.partition_by("subject_id", as_dict=False):
            _ax.plot(
                _trace["block_index"].to_numpy(),
                _trace["signed_cross_modality_dprime"].to_numpy(),
                color="k",
                # alpha=0.15,
                linewidth=0.05,
                zorder=1,
                clip_on=False,
            )

    _x = _summary["block_index"].to_numpy()
    _median = _summary["median"].to_numpy()
    _meanlinewidth = 0.8

    _ax.plot(
        _x,
        _median,
        color="k",
        # marker=".",
        markersize=2,
        linewidth=_meanlinewidth,
        zorder=3,
        clip_on=False,
    )

    if error_bars != "none":
        if error_bars == "ci95":
            # 95% bootstrap CI of the across-mouse median
            _lower = _summary["ci_lower"].to_numpy()
            _upper = _summary["ci_upper"].to_numpy()
        else:
            _sem = _summary["std"].to_numpy() / np.sqrt(_summary["n_subjects"].to_numpy())
            _lower = _median - _sem
            _upper = _median + _sem
        _ax.errorbar(
            _x,
            _median,
            yerr=np.vstack((_median - _lower, _upper - _median)),
            fmt="none",
            ecolor="k",
            elinewidth=_meanlinewidth,
            capsize=0,
            zorder=2,
            clip_on=False,
        )

    format_ax(_ax, _subject_data, [])
    _ax.set(
        ylabel="Cross-modal d'",
        ylim=(-3.5, 3.5),
    )
    _ax.axhline(0, lw=0.5, zorder=0, c="grey")
    _fig.tight_layout()
    _fig.savefig(results_dir / "cross-modality-dprime.svg")
    _fig.savefig(results_dir / "cross-modality-dprime.png", transparent=True, dpi=450)
    _fig


@app.cell
def _(
    add_bootstrap_ci,
    colors,
    error_bars,
    figure_kwargs,
    first_block_aud,
    format_ax,
    np,
    pl,
    plt,
    results_dir,
    subject_traces,
    target_response_rate,
):
    _modalities = ["vis", "aud"]

    _subject_data = (
        target_response_rate.filter(
            pl.col("is_first_block_aud") == first_block_aud,
        )
        .unpivot(
            on=["aud_dprime", "vis_dprime"],
            index=["subject_id", "block_index", "rewarded_modality"],
            value_name="dprime",
            variable_name="modality",
        )
        .with_columns(pl.col("modality").str.split("_").list.get(0))
        .group_by("subject_id", "block_index", "modality", "rewarded_modality")
        .agg(pl.col("dprime").median())
        .sort("subject_id", "modality", "block_index")
    )
    if len(_modalities) == 1:
        _subject_data = _subject_data.filter(pl.col("modality") == _modalities[0])

    _summary = (
        _subject_data.group_by("block_index", "modality")
        .agg(
            pl.col("dprime").median().alias("median"),
            pl.col("dprime").std().fill_null(0).alias("std"),
            pl.len().alias("n_subjects"),
        )
        .sort("modality", "block_index")
    )
    _summary = add_bootstrap_ci(
        _summary, _subject_data, "dprime", ["block_index", "modality"]
    )

    if error_bars not in {"none", "sem", "ci95"}:
        raise ValueError("error_bars must be one of: 'none', 'sem', or 'ci95'")

    _fig, _ax = plt.subplots(**figure_kwargs)

    for _modality in _modalities:
        _subject_target = _subject_data.filter(pl.col("modality") == _modality)
        if subject_traces:
            for _trace in _subject_target.partition_by("subject_id", as_dict=False):
                _ax.plot(
                    _trace["block_index"].to_numpy(),
                    _trace["dprime"].to_numpy(),
                    color=colors[_modality],
                    # alpha=0.15,
                    linewidth=0.05,
                    zorder=1,
                    clip_on=False,
                )

        _target_summary = _summary.filter(pl.col("modality") == _modality)
        if _target_summary.is_empty():
            continue

        _x = _target_summary["block_index"].to_numpy()
        _median = _target_summary["median"].to_numpy()
        _meanlinewidth = 0.8
        _ax.plot(
            _x,
            _median,
            color=colors[_modality],
            # marker=".",
            markersize=2,
            linewidth=_meanlinewidth,
            label=stimulus_labels[_modality],
            zorder=3,
            clip_on=False,
        )

        if error_bars != "none":
            if error_bars == "ci95":
                # 95% bootstrap CI of the across-mouse median
                _lower = _target_summary["ci_lower"].to_numpy()
                _upper = _target_summary["ci_upper"].to_numpy()
            else:
                _sem = _target_summary["std"].to_numpy() / np.sqrt(
                    _target_summary["n_subjects"].to_numpy()
                )
                _lower = _median - _sem
                _upper = _median + _sem
            _ax.errorbar(
                _x,
                _median,
                yerr=np.vstack((_median - _lower, _upper - _median)),
                fmt="none",
                ecolor=colors[_modality],
                elinewidth=_meanlinewidth,
                capsize=0,
                zorder=2,
                clip_on=False,
            )

    format_ax(_ax, _subject_data, _modalities)
    _ax.set(
        ylabel="d'" if len(_modalities) == 2 else f"{_modalities[0].capitalize()} d'",
        ylim=(-0.99, 4),
    )
    _ax.axhline(0, lw=0.5, zorder=0, c="grey")
    _fig.tight_layout()
    _fig.savefig(results_dir / "intramodal-dprime.svg")
    _fig.savefig(results_dir / "intramodal-dprime.png", transparent=True, dpi=450)
    _fig


@app.cell
def _(get_lf, pl):
    # Extra populations without the standard behavior filter:
    # standard production (brainwide) mice and context-naive mice.
    populations = {
        "brainwide-no-behavior-filter": "brainwide",
        "naive-no-behavior-filter": "naive",
    }
    population_response_rate = {}
    for _name, _session_type in populations.items():
        _perf = get_lf(
            "performance", session_type=_session_type, with_behavior_filter=False
        ).collect()
        # Define first-block modality from the data (keywords aren't available for all session types).
        _first_block = (
            _perf.sort("block_index")
            .group_by("session_id")
            .agg(pl.col("rewarded_modality").first().alias("first_block_modality"))
        )
        population_response_rate[_name] = (
            _perf.join(_first_block, on="session_id")
            .unpivot(
                on=[
                    "vis_target_response_rate",
                    "vis_nontarget_response_rate",
                    "aud_target_response_rate",
                    "aud_nontarget_response_rate",
                ],
                value_name="response_rate",
                variable_name="stimulus",
                index=[
                    "subject_id",
                    "session_id",
                    "block_index",
                    "rewarded_modality",
                    "first_block_modality",
                ],
            )
            .with_columns(pl.col("stimulus").str.strip_suffix("_response_rate"))  # e.g. "vis_target"
            .sort("session_id", "block_index")
        )
    return (population_response_rate,)


@app.cell
def _(
    add_bootstrap_ci,
    colors,
    figure_kwargs,
    format_ax,
    np,
    pl,
    plt,
    population_response_rate,
    results_dir,
    stimulus_labels,
):
    # One plot per (modality, first-block context): the modality's target (+) is drawn in
    # its stimulus color, the same modality's non-target (-) in grey.
    nontarget_color = "#A0A0A0"
    _meanlinewidth = 0.8
    _stats = []
    for _population, _data in population_response_rate.items():
        _out_dir = results_dir / _population
        _out_dir.mkdir(exist_ok=True)
        for _first in ("vis", "aud"):
            _subject_data = (
                _data.filter(pl.col("first_block_modality") == _first)
                .group_by("subject_id", "block_index", "rewarded_modality", "stimulus")
                .agg(pl.col("response_rate").median())
                .sort("subject_id", "stimulus", "block_index")
            )
            _summary = (
                _subject_data.group_by("block_index", "stimulus")
                .agg(
                    pl.col("response_rate").median().alias("median"),
                    pl.len().alias("n_subjects"),
                )
                .sort("stimulus", "block_index")
            )
            _summary = add_bootstrap_ci(
                _summary, _subject_data, "response_rate", ["block_index", "stimulus"]
            )
            _n_sessions = _data.filter(pl.col("first_block_modality") == _first)["session_id"].n_unique()
            _stats.append(
                _summary.with_columns(
                    population=pl.lit(_population),
                    first_block_modality=pl.lit(_first),
                    n_subjects_total=pl.lit(_subject_data["subject_id"].n_unique()),
                    n_sessions_total=pl.lit(_n_sessions),
                )
            )
            for _modality in ("vis", "aud"):
                _fig, _ax = plt.subplots(**figure_kwargs)
                # draw grey non-target first so the target is on top
                for _is_target in (False, True):
                    _stim = f"{_modality}_{'target' if _is_target else 'nontarget'}"
                    _color = colors[_modality] if _is_target else nontarget_color
                    _z = 10 if _is_target else 0
                    for _trace in _subject_data.filter(pl.col("stimulus") == _stim).partition_by(
                        "subject_id", as_dict=False
                    ):
                        _ax.plot(
                            _trace["block_index"].to_numpy(),
                            _trace["response_rate"].to_numpy(),
                            color=_color,
                            linewidth=0.05,
                            zorder=1 + _z,
                            clip_on=False,
                        )
                    _ts = _summary.filter(pl.col("stimulus") == _stim)
                    _x = _ts["block_index"].to_numpy()
                    _median = _ts["median"].to_numpy()
                    _ax.plot(
                        _x,
                        _median,
                        color=_color,
                        linewidth=_meanlinewidth,
                        label=stimulus_labels[_modality] if _is_target else stimulus_labels[_modality][0] + "-",
                        zorder=3 + _z,
                        clip_on=False,
                    )
                    _ax.errorbar(
                        _x,
                        _median,
                        yerr=np.vstack(
                            (_median - _ts["ci_lower"].to_numpy(), _ts["ci_upper"].to_numpy() - _median)
                        ),
                        fmt="none",
                        ecolor=_color,
                        elinewidth=_meanlinewidth,
                        capsize=0,
                        zorder=2 + _z,
                        clip_on=False,
                    )
                format_ax(_ax, _subject_data, ["vis", "aud"])
                _ax.set(ylabel="Response probability", ylim=(0, 1.05), yticks=(0, 0.5, 1.0))
                _fig.tight_layout()
                _stem = f"response-probability-{_modality}-{_first}-first"
                _fig.savefig(_out_dir / f"{_stem}.svg")
                _fig.savefig(_out_dir / f"{_stem}.png", transparent=True, dpi=450)
                plt.close(_fig)
    for _population, _df in pl.concat(_stats).partition_by("population", as_dict=True).items():
        _df.write_csv(results_dir / _population[0] / "response-probability-stats.csv")
    return


if __name__ == "__main__":
    app.run()
