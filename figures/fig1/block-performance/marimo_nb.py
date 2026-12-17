# /// script
# dependencies = [
#     "altair==6.2.2",
#     "dr-datacube",
#     "matplotlib",
#     "npc_sessions==0.0.305",
#     "marimo",
#     "polars==1.43.2",
#     "pyarrow<21",  # npc_sessions requires numpy<2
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

    # deterministic SVG output (element ids and metadata date), to avoid spurious diffs
    plt.rcParams["svg.hashsalt"] = "dr-bws-figures"
    import os as _os

    _os.environ["SOURCE_DATE_EPOCH"] = "0"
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
        pathlib,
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
    )
    return (sessions,)


@app.cell
def _(get_lf, pl, results_dir, sessions, write_csv):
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
        .sort("session_id", "is_first_block_aud", "block_index", "rewarded_modality", "target")
        .collect()
    )
    target_response_rate.pipe(write_csv, results_dir / "block_perf.csv")
    target_response_rate
    return (target_response_rate,)


@app.cell
def _(pl, results_dir, target_response_rate, write_csv):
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
        .sort("is_first_block_aud", "block_index", "rewarded_modality", "target")
    )
    target_response_rate_agg.pipe(write_csv, results_dir / "block_perf_agg.csv")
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
    write_csv,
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
    ).sort("target", "block_index").pipe(write_csv, results_dir / "response-probability-stats.csv")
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
    early_performance,
    get_lf,
    naive_behavior_pass_session_ids,
    naive_session_ids,
    pl,
):
    # Extra populations: standard production (brainwide) mice without the behavior filter or
    # with the (less strict) context-naive behavior filter,
    # and, with and without the context-naive behavior filter: context-naive mice and the standard
    # mice early in training (first stage 5 days, from npc_sessions).
    # Naive mice are restricted to the same number of days as the early population.
    populations = {
        "no-behavior-filter/expert": get_lf(
            "performance", session_type="brainwide", with_behavior_filter=False
        ),
        # all brainwide sessions, with the context-naive behavior filter
        "naive-behavior-filter/expert": get_lf(
            "performance", session_type="brainwide", with_behavior_filter=False
        ).filter(pl.col("session_id").is_in(brainwide_naive_filter_session_ids.implode())),
        # naive mice: first `n_days` recording days, to match the early stage 5 population
        "no-behavior-filter/naive": get_lf("performance", session_type="naive", with_behavior_filter=False).filter(
            pl.col("session_id").is_in(naive_session_ids.implode())
        ),
        "naive-behavior-filter/naive": get_lf("performance", session_type="naive", with_behavior_filter=False).filter(
            pl.col("session_id").is_in(naive_behavior_pass_session_ids.implode())
        ),
        "no-behavior-filter/early-stage5": early_performance.lazy(),
        "naive-behavior-filter/early-stage5": early_performance.lazy().filter(
            pl.col("session_id").is_in(early_behavior_pass_session_ids.implode())
        ),
    }
    population_response_rate = {}
    for _name, _perf in populations.items():
        _perf = _perf.collect()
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
    write_csv,
):
    # One plot per (modality, first-block context): the modality's target (+) is drawn in
    # its stimulus color, the same modality's non-target (-) in grey.
    nontarget_color = "#A0A0A0"
    _meanlinewidth = 0.8
    _stats = []
    for _population, _data in population_response_rate.items():
        _out_dir = results_dir / _population
        _out_dir.mkdir(parents=True, exist_ok=True)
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
        _df.sort("first_block_modality", "stimulus", "block_index").pipe(write_csv, results_dir / _population[0] / "response-probability-stats.csv")
    return


if __name__ == "__main__":
    app.run()
