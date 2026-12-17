# /// script
# dependencies = [
#     "dr-datacube",
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "pydantic-settings",
#     "polars==1.43.2",
#     "scipy",
# ]
# requires-python = ">=3.11"
#
# [tool.uv.sources]
# dr-datacube = { git = "https://github.com/AllenNeuralDynamics/dr-datacube" }
# ///

"""Activity drift: unit QC extinction, drift distribution, and example rasters.

Unit QC criteria follow `is_qc_pass` in npc_sessions (`DynamicRoutingSession._units`):
`decoder_label != 'noise'`, `presence_ratio >= 0.7`, `isi_violations_ratio <= 0.5`,
`amplitude_cutoff <= 0.1` and `activity_drift < 0.2` (nan values fail).
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def _():
    import logging
    from pathlib import Path

    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import scipy.stats
    from dr_datacube import config as datacube_config
    from dr_datacube import get_lf, on_codeocean
    from pydantic_settings import BaseSettings, SettingsConfigDict

    class DriftSettings(BaseSettings):
        """CLI settings for the activity drift figures, with the paper run as defaults."""

        model_config = SettingsConfigDict(
            cli_parse_args=True,
            cli_kebab_case=False,
            cli_ignore_unknown_args=True,
        )

        # example units, found by searching units that pass all QC criteria except activity
        # drift: the low-drift unit has strong pre-stimulus context modulation; the high-drift
        # unit has a significant VIS vs AUD pre-stimulus difference (Mann-Whitney) that vanishes
        # after detrending firing rate over trials, and little sensory response
        low_drift_unit_id: str = "668755_2023-08-31_B-224"
        high_drift_unit_id: str = "822061_2026-01-13_E-70"
        presence_not_drift_unit_id: str = "715710_2024-07-15_D-497"
        activity_drift_threshold: float = 0.2
        logging_level: str = "INFO"
        # raster settings (as in fig1/raster)
        xlim_min: float = -1.5
        xlim_max: float = 1.5
        max_psth_spike_rate: float = -1.0
        display_block_index: bool = False
        plot_blockwise_psths: bool = False
        show_epoch_schematic: bool = False
        fig_width_per_unit: float = 2.0
        fig_height: float = 5.0
        figscale: float = 1.0
        plot_blockwise_rate: bool = True
        psth_blockwise_gap: float = 25.0

        @property
        def example_units(self) -> dict[str, str]:
            return {
                self.low_drift_unit_id: "Context-modulated,\nactivity drift < 0.1",
                self.high_drift_unit_id: f"Apparent context modulation\nfrom drift (> {self.activity_drift_threshold:g})",
                self.presence_not_drift_unit_id: f"Presence ratio > 0.95,\nactivity drift > {self.activity_drift_threshold:g}",
            }

        @property
        def max_psth_spike_rate_value(self) -> float | None:
            return None if self.max_psth_spike_rate <= 0 else self.max_psth_spike_rate

        @property
        def fig_height_value(self) -> float | None:
            return self.fig_height if self.fig_height > 0 else None

    settings = DriftSettings()

    datacube_config.use_cache = True
    logging.basicConfig(level=getattr(logging, settings.logging_level.upper()))

    plt.rcParams["font.family"] = "Arial"

    # deterministic SVG output (element ids and metadata date), to avoid spurious diffs
    plt.rcParams["svg.hashsalt"] = "dr-bws-figures"
    import os as _os

    _os.environ["SOURCE_DATE_EPOCH"] = "0"
    plt.rcParams["font.size"] = 8
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"

    results_dir = (
        Path(__file__).resolve().parent
        if not on_codeocean()
        else Path("/root/capsule/results")
    )
    return get_lf, np, patches, pl, plt, results_dir, scipy, settings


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
def _(get_lf, pl):
    # all units in the datacube (default session set: behavior-passing brainwide sessions)
    unit_metrics = (
        get_lf("unit_metrics")
        .select(
            "unit_id",
            "session_id",
            "location",
            "decoder_label",
            "presence_ratio",
            "isi_violations_ratio",
            "amplitude_cutoff",
            "activity_drift",
            "firing_rate",
            "is_qc_pass",
        )
        .collect()
    )
    return (unit_metrics,)


@app.cell
def _(pl, settings):
    # QC criteria in the order applied in npc_sessions `is_qc_pass`, with activity drift last.
    # NaN comparisons evaluate False (as in pandas), so nan values fail each criterion.
    def _not_nan_and(col, expr):
        return pl.col(col).is_not_nan() & expr

    qc_steps = (
        ("Not noise", "noise", pl.col("decoder_label") != "noise"),
        (
            "Presence ratio ≥ 0.7",
            "presence ratio < 0.7",
            _not_nan_and("presence_ratio", pl.col("presence_ratio") >= 0.7),
        ),
        (
            "ISI violations ratio ≤ 0.5",
            "ISI violations ratio > 0.5",
            _not_nan_and("isi_violations_ratio", pl.col("isi_violations_ratio") <= 0.5),
        ),
        (
            "Amplitude cutoff ≤ 0.1",
            "amplitude cutoff > 0.1\nor nan",
            _not_nan_and("amplitude_cutoff", pl.col("amplitude_cutoff") <= 0.1),
        ),
        (
            f"Activity drift < {settings.activity_drift_threshold:g}",
            f"activity drift ≥ {settings.activity_drift_threshold:g}\nor nan",
            _not_nan_and(
                "activity_drift",
                pl.col("activity_drift") < settings.activity_drift_threshold,
            ),
        ),
    )
    non_drift_qc = pl.all_horizontal([expr for *_, expr in qc_steps[:-1]])
    return non_drift_qc, qc_steps


@app.cell
def _(pl, qc_steps, results_dir, unit_metrics, write_csv):
    extinction_rows = []
    remaining = unit_metrics
    extinction_rows.append(
        dict(step=0, criterion="All units", n_remaining=remaining.height, n_removed=0, n_removed_nan=0)
    )
    for step, (criterion, _removed_label, expr) in enumerate(qc_steps, start=1):
        passed = remaining.filter(expr)
        removed = remaining.filter(~expr)
        column = {
            1: None,
            2: "presence_ratio",
            3: "isi_violations_ratio",
            4: "amplitude_cutoff",
            5: "activity_drift",
        }[step]
        extinction_rows.append(
            dict(
                step=step,
                criterion=criterion,
                n_remaining=passed.height,
                n_removed=removed.height,
                n_removed_nan=0 if column is None else int(removed[column].is_nan().sum()),
            )
        )
        remaining = passed
    extinction = pl.DataFrame(extinction_rows).with_columns(
        pct_of_all=pl.col("n_remaining") / unit_metrics.height * 100,
        pct_removed_of_previous=pl.col("n_removed")
        / pl.col("n_remaining").shift(1)
        * 100,
    )
    # sanity check against the precomputed column in the units table:
    assert extinction["n_remaining"][-1] == unit_metrics["is_qc_pass"].sum(), (
        "QC criteria do not reproduce `is_qc_pass`"
    )
    extinction.pipe(write_csv, results_dir / "unit-extinction.csv")
    extinction
    return (extinction,)


@app.cell
def _(extinction, np, plt, qc_steps, results_dir):
    import re

    def _sankey(extinction, qc_steps):
        counts = extinction["n_remaining"].to_numpy()
        removed = extinction["n_removed"].to_numpy()
        n_all = counts[0]
        scale = 1 / n_all  # bar height in axis units per unit
        bar_width = 0.12
        gap = 0.18  # vertical gap between main flow and removed terminals
        main_color = "#B5B5B5"
        bar_color = "#606060"
        drift_color = "#8C8C8C"
        removed_color = "#DDDDDD"

        fig, ax = plt.subplots(figsize=(7.0, 3.2))

        def sigmoid_band(x0, x1, top0, bot0, top1, bot1, color):
            t = np.linspace(0, 1, 60)
            s = 3 * t**2 - 2 * t**3
            x = x0 + (x1 - x0) * t
            upper = top0 + (top1 - top0) * s
            lower = bot0 + (bot1 - bot0) * s
            ax.fill_between(x, lower, upper, color=color, linewidth=0)

        # main bars: top-aligned at y=1
        for i, n in enumerate(counts):
            ax.add_patch(
                plt.Rectangle(
                    (i - bar_width / 2, 1 - n * scale),
                    bar_width,
                    n * scale,
                    color="black" if i == len(counts) - 1 else bar_color,
                    linewidth=0,
                )
            )
            label = "All units" if i == 0 else qc_steps[i - 1][0]
            # break before the comparison operator, e.g. "Presence ratio\n≥ 0.7"
            label = re.sub(r" (?=[<>≤≥])", "\n", label) if re.search(r"[<>≤≥]", label) else label + "\n"
            ax.text(
                i,
                1.03,
                f"{label}\n{n:,} ({n / n_all:.0%})",
                ha="center",
                va="bottom",
                fontsize=7,
                fontweight="bold" if i == len(counts) - 1 else "normal",
            )

        # flows between stages
        for i in range(len(counts) - 1):
            n_keep = counts[i + 1]
            n_out = removed[i + 1]
            x0, x1 = i + bar_width / 2, i + 1 - bar_width / 2
            # kept: top portion of bar flows straight across
            sigmoid_band(x0, x1, 1, 1 - n_keep * scale, 1, 1 - n_keep * scale, main_color)
            # removed: bottom portion curves down to a terminal below the main flow
            src_top = 1 - n_keep * scale
            src_bot = 1 - counts[i] * scale
            term_top = -gap
            term_bot = -gap - n_out * scale
            x_term = i + 0.62
            removed_label = qc_steps[i][1]
            if extinction["n_removed_nan"][i + 1] == 0:
                removed_label = removed_label.replace("\nor nan", "")
            color = drift_color if i == len(counts) - 2 else removed_color
            sigmoid_band(x0, x_term, src_top, src_bot, term_top, term_bot, color)
            ax.add_patch(
                plt.Rectangle(
                    (x_term, term_bot),
                    0.02,
                    n_out * scale,
                    color=color,
                    linewidth=0,
                )
            )
            ax.text(
                x_term + 0.05,
                term_top,
                f"{removed_label}\n−{n_out:,}",
                ha="left",
                va="top",
                fontsize=6.5,
                color="#404040",
            )

        ax.set_xlim(-0.4, len(counts) - 0.4)
        ax.set_ylim(-gap - removed.max() * scale - 0.15, 1.3)
        ax.axis("off")
        fig.tight_layout()
        return fig

    sankey_fig = _sankey(extinction, qc_steps)
    sankey_fig.savefig(results_dir / "unit-extinction-sankey.png", dpi=300, bbox_inches="tight")
    sankey_fig.savefig(results_dir / "unit-extinction-sankey.svg", bbox_inches="tight")
    sankey_fig
    return


@app.cell
def _(non_drift_qc, np, pl, plt, results_dir, settings, unit_metrics, write_csv):
    threshold = settings.activity_drift_threshold
    drift_all = unit_metrics.filter(
        pl.col("decoder_label") != "noise", pl.col("activity_drift").is_not_nan()
    )["activity_drift"].to_numpy()
    drift_other_qc = unit_metrics.filter(
        non_drift_qc, pl.col("activity_drift").is_not_nan()
    )["activity_drift"].to_numpy()

    hist_fig, hist_ax = plt.subplots(figsize=(3.0, 2.2))
    bins = np.arange(0, 0.6 + 0.01, 0.01)
    hist_ax.axvspan(0, threshold, color="#E6E7E8", linewidth=0, zorder=-1)
    hist_ax.hist(drift_all, bins=bins, color="#B0B0B0", label="All non-noise units")
    hist_ax.hist(
        drift_other_qc,
        bins=bins,
        histtype="step",
        color="black",
        linewidth=0.8,
        label="Pass other QC criteria",
    )
    hist_ax.text(
        threshold / 2,
        0.97,
        f"pass\n(< {threshold:g})",
        transform=hist_ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=7,
    )
    hist_ax.set_xlim(0, bins[-1])
    hist_ax.set_xlabel("Activity drift")
    hist_ax.set_ylabel("Units")
    hist_ax.spines[["top", "right"]].set_visible(False)
    hist_ax.legend(frameon=False, fontsize=6, loc="center right")
    hist_fig.tight_layout()
    hist_fig.savefig(results_dir / "activity-drift-histogram.png", dpi=300, bbox_inches="tight")
    hist_fig.savefig(results_dir / "activity-drift-histogram.svg", bbox_inches="tight")

    pl.DataFrame(
        dict(
            population=["all non-noise units", "pass other QC criteria"],
            n_units=[drift_all.size, drift_other_qc.size],
            median=[np.median(drift_all), np.median(drift_other_qc)],
            frac_below_threshold=[
                (drift_all < threshold).mean(),
                (drift_other_qc < threshold).mean(),
            ],
            frac_below_0p1=[(drift_all < 0.1).mean(), (drift_other_qc < 0.1).mean()],
        )
    ).pipe(write_csv, results_dir / "activity-drift-histogram-stats.csv")
    hist_fig
    return


@app.cell
def _(non_drift_qc, np, pl, plt, results_dir, scipy, settings, unit_metrics, write_csv):
    _threshold = settings.activity_drift_threshold
    fr_drift = unit_metrics.filter(
        non_drift_qc,
        pl.col("activity_drift").is_not_nan(),
        pl.col("firing_rate") > 0,
    )
    fr = fr_drift["firing_rate"].to_numpy()
    drift = fr_drift["activity_drift"].to_numpy()

    fr_fig, fr_ax = plt.subplots(figsize=(3.0, 2.4))
    hb = fr_ax.hexbin(
        fr,
        drift,
        xscale="log",
        gridsize=(50, 40),
        bins="log",
        cmap="Greys",
        mincnt=1,
        linewidths=0,
        rasterized=True,
    )
    fr_bins = np.logspace(np.log10(fr.min()), np.log10(fr.max()), 25)
    which = np.digitize(fr, fr_bins)
    centers, medians = [], []
    for b in np.unique(which):
        sel = which == b
        if sel.sum() >= 50:
            centers.append(np.exp(np.log(fr[sel]).mean()))
            medians.append(np.median(drift[sel]))
    fr_ax.plot(centers, medians, color="#D62728", linewidth=1.2, label="median")
    fr_ax.axhline(_threshold, color="black", linestyle="--", linewidth=0.8)
    fr_ax.set_xlabel("Firing rate (Hz)")
    fr_ax.set_ylabel("Activity drift")
    fr_ax.set_ylim(0, drift.max())
    fr_ax.spines[["top", "right"]].set_visible(False)
    fr_ax.legend(frameon=False, fontsize=6, loc="upper left")
    cbar = fr_fig.colorbar(hb, ax=fr_ax, pad=0.02)
    cbar.set_label("Units")
    fr_fig.tight_layout()
    fr_fig.savefig(results_dir / "activity-drift-vs-firing-rate.png", dpi=300, bbox_inches="tight")
    fr_fig.savefig(results_dir / "activity-drift-vs-firing-rate.svg", bbox_inches="tight", dpi=300)

    rho = scipy.stats.spearmanr(fr, drift)
    pl.DataFrame(
        dict(
            population=["pass QC criteria other than activity drift"],
            n_units=[fr.size],
            spearman_rho=[rho.statistic],
            spearman_p=[rho.pvalue],
        )
    ).pipe(write_csv, results_dir / "activity-drift-vs-firing-rate-stats.csv")
    fr_fig
    return


@app.cell
def _(get_lf, pl, settings):
    unit_ids = tuple(settings.example_units)
    session_ids = tuple(dict.fromkeys("_".join(u.split("_")[:2]) for u in unit_ids))
    units = pl.concat(
        [
            get_lf("units", session_id=session_id)
            .filter(pl.col("unit_id").is_in(unit_ids))
            .select("unit_id", "session_id", "location", "structure", "spike_times")
            .collect()
            for session_id in session_ids
        ]
    )
    trials = (
        get_lf("trials")
        .filter(pl.col("session_id").is_in(session_ids))
        .sort("session_id", "trial_index")
        .collect()
    )
    missing_unit_ids = sorted(set(unit_ids) - set(units["unit_id"]))
    if missing_unit_ids:
        raise ValueError(f"Units not found: {missing_unit_ids}")
    return trials, unit_ids, units


@app.cell
def _(np, pl, results_dir, scipy, settings, trials, unit_ids, unit_metrics, units, write_csv):
    # baseline context modulation of example units: spike rate in the 1.5 s before stimulus
    # onset on non-instruction trials, VIS vs AUD context
    def context_modulation(unit_id):
        unit = units.filter(pl.col("unit_id") == unit_id)
        spike_times = np.sort(np.asarray(unit["spike_times"][0], dtype=float))
        session_trials = trials.filter(
            pl.col("session_id") == unit["session_id"][0], ~pl.col("is_instruction")
        )
        stim = session_trials["stim_start_time"].to_numpy()
        is_vis = session_trials["is_vis_rewarded"].to_numpy()
        rates = (
            np.searchsorted(spike_times, stim) - np.searchsorted(spike_times, stim - 1.5)
        ) / 1.5
        vis, aud = rates[is_vis].mean(), rates[~is_vis].mean()
        return dict(
            unit_id=unit_id,
            group=settings.example_units[unit_id].replace("\n", " "),
            baseline_rate_vis_context=vis,
            baseline_rate_aud_context=aud,
            baseline_context_modulation_index=(vis - aud) / (vis + aud),
            baseline_context_mannwhitney_p=scipy.stats.mannwhitneyu(
                rates[is_vis], rates[~is_vis]
            ).pvalue,
        )

    example_units = pl.DataFrame([context_modulation(u) for u in unit_ids]).join(
        unit_metrics.drop("session_id"), on="unit_id", how="left", maintain_order="left"
    )
    example_units.pipe(write_csv, results_dir / "example-units.csv")
    example_units
    return (example_units,)


@app.cell
def _(np):
    def make_psth(
        spike_times,
        start_times,
        window_duration,
        bin_size=0.025,
        smoothing_window=0.05,
    ):
        """Return a trial-averaged boxcar-smoothed PSTH using only NumPy."""
        spike_times = np.sort(np.asarray(spike_times, dtype=float).reshape(-1))
        start_times = np.asarray(start_times, dtype=float).reshape(-1)
        if start_times.size == 0:
            raise ValueError("Cannot compute a PSTH without trial start times")

        shifted_starts = start_times - smoothing_window / 2
        padded_duration = window_duration + smoothing_window
        bins = np.arange(0, padded_duration + bin_size, bin_size)
        counts = np.zeros(bins.size - 1, dtype=float)
        for start_time in shifted_starts:
            start_index, stop_index = np.searchsorted(
                spike_times, (start_time, start_time + padded_duration)
            )
            counts += np.histogram(
                spike_times[start_index:stop_index] - start_time,
                bins=bins,
            )[0]

        kernel_size = max(1, round(smoothing_window / bin_size))
        kernel = np.ones(kernel_size, dtype=float)
        rates = np.convolve(counts / start_times.size, kernel)
        rates /= bin_size * kernel.size
        return rates[kernel.size - 1 : -kernel.size], bins[: -kernel.size - 1]

    return (make_psth,)


@app.cell
def _(make_psth, np, patches, pl, plt):
    VIS_CONTEXT_COLOR = "#4258A7"
    AUD_CONTEXT_COLOR = "#F36B10"
    VIS_TARGET_COLOR = "#2ca02c"
    AUD_TARGET_COLOR = "#BF00BF"
    INSTRUCTION_COLOR = "#D0B9DB"

    def add_unit_spikes(trials_for_session, spike_times, x_min):
        pad_start = -x_min + 0.5
        bounds = trials_for_session.select(
            pl.col("start_time") - pad_start,
            "stop_time",
        ).to_numpy()
        spike_ranges = np.searchsorted(spike_times, bounds)
        spikes_by_trial = tuple(
            spike_times[start:stop]
            for start, stop in spike_ranges
        )
        return (
            trials_for_session.with_columns(
                pl.Series("spike_times", spikes_by_trial, dtype=pl.List(pl.Float64))
            )
            .with_row_index()
            .explode("spike_times", empty_as_null=True)
            .with_columns(
                stim_centered_spike_times=pl.col("spike_times")
                - pl.col("stim_start_time")
            )
            .group_by(
                pl.all().exclude("spike_times", "stim_centered_spike_times"),
                maintain_order=True,
            )
            .all()
            .filter(pl.col("stim_name").is_in(("vis1", "sound1", "vis2", "sound2")))
        )

    def plot_unit(ax, unit_id, units, all_trials, settings, *, is_first_column):
        x_min = settings.xlim_min
        x_max = settings.xlim_max
        unit = units.filter(pl.col("unit_id") == unit_id)
        session_id = unit["session_id"][0]
        location = unit["location"][0]
        spike_times = np.sort(np.asarray(unit["spike_times"][0], dtype=float))
        session_trials = all_trials.filter(pl.col("session_id") == session_id)
        trials = add_unit_spikes(session_trials, spike_times, x_min)
        if trials.is_empty():
            raise ValueError(f"No plotted trials found for {unit_id}")

        n_blocks = trials["block_index"].n_unique()
        nominal_rows_per_block = 12
        block_height = 8 * nominal_rows_per_block / n_blocks
        last_y = 0.0

        for block_index in sorted(trials["block_index"].unique()):
            block = trials.filter(pl.col("block_index") == block_index).sort("trial_index")
            y_positions = (
                np.linspace(0, block_height, len(block), endpoint=False)
                + block_index * block_height
            )
            half_row = 0.5 * np.diff(y_positions).mean()
            y_positions += half_row
            is_vis_context = bool(block["is_vis_rewarded"][0])
            n_instruction = max(
                block.filter(
                    pl.col(f"is_{modality}_rewarded"),
                    pl.col("is_reward_scheduled"),
                    pl.col("trial_index_in_block") < 14,
                ).height
                for modality in ("aud", "vis")
            )

            if n_instruction:
                ax.axhspan(
                    y_positions[0] - half_row,
                    y_positions[n_instruction - 1] + half_row,
                    color=INSTRUCTION_COLOR,
                    alpha=0.5,
                    linewidth=0,
                    zorder=-1,
                )
            if is_vis_context and len(block) > n_instruction:
                ax.axhspan(
                    y_positions[n_instruction] - half_row,
                    y_positions[-1] + half_row,
                    color="#E6E7E8",
                    linewidth=0,
                    zorder=-1,
                )

            if is_first_column:
                ax.text(
                    x_min - 0.6,
                    y_positions[0] + block_height / 2,
                    str(block_index + 1)
                    if settings.display_block_index
                    else ("VIS" if is_vis_context else "AUD"),
                    color=VIS_CONTEXT_COLOR if is_vis_context else AUD_CONTEXT_COLOR,
                    ha="center",
                    va="center",
                )

            for trial, y_position in zip(block.iter_rows(named=True), y_positions):
                if trial["is_reward_scheduled"] and trial["trial_index_in_block"] > 10:
                    ax.axhspan(
                        y_position - half_row,
                        y_position + half_row,
                        color=INSTRUCTION_COLOR,
                        alpha=0.5,
                        linewidth=0,
                        zorder=-1,
                    )
                centered_spikes = np.asarray(trial["stim_centered_spike_times"])
                if centered_spikes.size and centered_spikes[0] is not None:
                    ax.eventplot(
                        centered_spikes,
                        lineoffsets=y_position,
                        linewidths=0.2,
                        linelengths=0.4,
                        color="black",
                        zorder=99,
                    )
            last_y = y_positions[-1]

        bin_size = 0.025
        pad_start = -x_min + 0.5
        panel_height = nominal_rows_per_block
        panel_gap = 5
        panel_top = last_y + panel_gap
        panel_definitions = (("vis1", "V+", VIS_TARGET_COLOR), ("sound1", "A+", AUD_TARGET_COLOR))
        panel_traces = {}

        for stimulus, label, _ in panel_definitions:
            traces = []
            for context, color in (("vis", VIS_CONTEXT_COLOR), ("aud", AUD_CONTEXT_COLOR)):
                block_rates = []
                bin_edges = None
                for block in trials.partition_by("block_index", maintain_order=True):
                    selected = block.filter(
                        pl.col(f"is_{context}_rewarded"),
                        pl.col("stim_name") == stimulus,
                    )
                    if selected.is_empty():
                        continue
                    rates, bin_edges = make_psth(
                        spike_times,
                        selected["stim_start_time"].to_numpy() - pad_start,
                        pad_start + x_max,
                        bin_size,
                    )
                    block_rates.append(rates)
                if block_rates:
                    if settings.plot_blockwise_psths:
                        traces.extend(
                            (rates, bin_edges - pad_start, color, False)
                            for rates in block_rates
                        )
                    traces.append(
                        (np.mean(block_rates, axis=0), bin_edges - pad_start, color, True)
                    )
            panel_traces[label] = traces

        peak_rate = max(
            (
                float(np.max(rates))
                for traces in panel_traces.values()
                for rates, _, _, _ in traces
            ),
            default=1.0,
        )
        max_rate = (
            settings.max_psth_spike_rate_value
            if settings.max_psth_spike_rate_value is not None
            else max(1.0, peak_rate / 0.95)
        )
        panel_bounds = []
        for _, label, label_color in panel_definitions:
            panel_min, panel_max = panel_top, panel_top + panel_height
            panel_bounds.append((panel_min, panel_max))
            for rates, bin_edges, color, is_mean in panel_traces[label]:
                scaled_rates = rates / max_rate * panel_height
                ax.plot(
                    bin_edges + np.diff(bin_edges)[0] / 2,
                    panel_max - scaled_rates,
                    color=color,
                    linewidth=1.125 if is_mean else 0.45,
                    alpha=1.0 if is_mean else 0.3,
                )
            if is_first_column:
                ax.text(
                    x_min - 0.6,
                    (panel_min + panel_max) / 2,
                    label,
                    color=label_color,
                    fontsize=8,
                    ha="center",
                    va="center",
                )
            panel_top = panel_max + panel_gap

        scale_hz = max(1, int(max_rate / 4))
        scale_length = panel_height * scale_hz / max_rate
        scale_center = (panel_bounds[0][1] + panel_bounds[1][0]) / 2
        scale_x = x_min + 0.03 * (x_max - x_min)
        ax.plot(
            [scale_x, scale_x],
            [scale_center - scale_length / 2, scale_center + scale_length / 2],
            color="black",
            linewidth=1.5,
            clip_on=False,
        )
        ax.text(
            scale_x + 0.05 * (x_max - x_min),
            scale_center,
            f"{scale_hz} Hz",
            fontsize=6,
            ha="left",
            va="center",
        )

        ax.set_xlim(x_min, x_max)

        y_min = -0.5
        if settings.show_epoch_schematic:
            schematic_height = nominal_rows_per_block * 0.55
            schematic_bottom = -3.0
            schematic_top = schematic_bottom - schematic_height
            for label, start, stop, facecolor in (
                ("Baseline", x_min, 0.0, "white"),
                ("Resp", 0.1, min(1.0, x_max), [0.85, 0.95, 1.0]),
            ):
                ax.add_patch(
                    patches.Rectangle(
                        (start, schematic_top),
                        stop - start,
                        schematic_bottom - schematic_top,
                        linewidth=0.5,
                        edgecolor="black",
                        facecolor=facecolor,
                        clip_on=False,
                        zorder=200,
                    )
                )
                ax.text(
                    (start + stop) / 2,
                    (schematic_top + schematic_bottom) / 2,
                    label,
                    fontsize=6,
                    ha="center",
                    va="center",
                    zorder=201,
                )
            stimulus_bottom = schematic_top - 0.75
            stimulus_top = stimulus_bottom - schematic_height * 0.9
            ax.add_patch(
                patches.Rectangle(
                    (0.0, stimulus_top),
                    min(0.5, x_max),
                    stimulus_bottom - stimulus_top,
                    linewidth=0.5,
                    edgecolor="black",
                    facecolor=[1.0, 0.9, 0.75],
                    clip_on=False,
                    zorder=200,
                )
            )
            ax.text(0.25, stimulus_top - 0.5, "stim", fontsize=6, ha="center", va="bottom")
            y_min = stimulus_top - 1.0

        data_bottom = panel_bounds[-1][1]
        axis_bottom = data_bottom + 3.5

        if settings.plot_blockwise_rate:
            sorted_spikes = np.sort(spike_times)

            def block_rate(block, start, stop):
                trial_starts = block["stim_start_time"].to_numpy()
                if trial_starts.size == 0:
                    return np.nan
                counts = np.searchsorted(
                    sorted_spikes, trial_starts + stop
                ) - np.searchsorted(sorted_spikes, trial_starts + start)
                return float(counts.mean()) / (stop - start)

            block_ids = sorted(trials["block_index"].unique())
            baseline_rates = []
            vis_rates = []
            aud_rates = []
            block_is_vis = []
            for block_index in block_ids:
                block = trials.filter(pl.col("block_index") == block_index)
                block_is_vis.append(bool(block["is_vis_rewarded"][0]))
                baseline_rates.append(block_rate(block, -0.5, 0.0))
                vis_rates.append(
                    block_rate(block.filter(pl.col("stim_name") == "vis1"), 0.0, 0.5)
                )
                aud_rates.append(
                    block_rate(block.filter(pl.col("stim_name") == "sound1"), 0.0, 0.5)
                )

            block_edges = np.linspace(x_min, x_max, len(block_ids) + 1)
            block_centers = (block_edges[:-1] + block_edges[1:]) / 2
            rate_panel_height = nominal_rows_per_block
            rate_panel_gap = panel_gap
            rate_region_top = axis_bottom + settings.psth_blockwise_gap
            rate_panels = (
                ("baseline", baseline_rates, "black"),
                ("V+", vis_rates, VIS_TARGET_COLOR),
                ("A+", aud_rates, AUD_TARGET_COLOR),
            )
            rate_bounds = tuple(
                (
                    rate_region_top + index * (rate_panel_height + rate_panel_gap),
                    rate_region_top + index * (rate_panel_height + rate_panel_gap) + rate_panel_height,
                )
                for index in range(len(rate_panels))
            )
            rate_region_bottom = rate_bounds[-1][1]

            for index, is_vis_context in enumerate(block_is_vis):
                if is_vis_context:
                    ax.add_patch(
                        patches.Rectangle(
                            (block_edges[index], rate_region_top),
                            block_edges[index + 1] - block_edges[index],
                            rate_region_bottom - rate_region_top,
                            facecolor="#E6E7E8",
                            edgecolor="none",
                            zorder=-1,
                            clip_on=False,
                        )
                    )
                ax.text(
                    block_centers[index],
                    rate_region_bottom + 1.0,
                    "VIS" if is_vis_context else "AUD",
                    color=VIS_CONTEXT_COLOR if is_vis_context else AUD_CONTEXT_COLOR,
                    fontsize=7,
                    ha="center",
                    va="top",
                    clip_on=False,
                )

            all_rates = np.concatenate(
                [np.asarray(rates, dtype=float) for _, rates, _ in rate_panels]
            )
            max_block_rate = max(1.0, float(np.nanmax(all_rates)))
            for (label, rates, color), (panel_top, panel_bottom) in zip(
                rate_panels, rate_bounds
            ):
                y_values = panel_bottom - np.asarray(rates) / max_block_rate * rate_panel_height
                ax.plot(
                    block_centers,
                    y_values,
                    color=color,
                    marker="o",
                    markersize=2.0,
                    linewidth=0.75,
                    clip_on=False,
                )
                if is_first_column:
                    ax.text(
                        x_min - 0.6,
                        (panel_top + panel_bottom) / 2,
                        label,
                        color=color,
                        fontsize=8,
                        ha="center",
                        va="center",
                        clip_on=False,
                    )

            scale_hz_block = max(1, int(max_block_rate / 2))
            block_scale_length = rate_panel_height * scale_hz_block / max_block_rate
            block_scale_center = (rate_region_top + rate_region_bottom) / 2
            block_scale_x = x_min + 0.02 * (x_max - x_min)
            ax.plot(
                [block_scale_x, block_scale_x],
                [
                    block_scale_center - block_scale_length / 2,
                    block_scale_center + block_scale_length / 2,
                ],
                color="black",
                linewidth=1.5,
                clip_on=False,
            )
            ax.text(
                block_scale_x + 0.03 * (x_max - x_min),
                block_scale_center,
                f"{scale_hz_block} Hz",
                fontsize=6,
                ha="left",
                va="center",
            )
            axis_bottom = rate_region_bottom + 2.0

        ax.plot(
            [0, 0],
            [y_min, data_bottom],
            color="grey",
            linewidth=0.3,
            zorder=1,
        )
        ax.set_ylim(y_min, axis_bottom)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.invert_yaxis()
        ax.set_aspect("auto")
        ax.set_title(location, fontsize=8)

        if is_first_column:
            ax.set_ylabel("← trials")
            ax.yaxis.set_label_coords(
                x_min - 0.9,
                last_y / 2,
                transform=ax.transData,
            )

        if is_first_column:
            time_bar_y = data_bottom + 1.5
            if x_min < 0:
                ax.plot(
                    [x_min, 0.0],
                    [time_bar_y] * 2,
                    color="black",
                    linewidth=1.5,
                    clip_on=False,
                )
                ax.text(
                    x_min,
                    time_bar_y + 1.2,
                    f"{abs(x_min):g} s\nbaseline",
                    fontsize=6,
                    ha="left",
                    va="top",
                )
            ax.plot(
                [0.03, 0.5],
                [time_bar_y] * 2,
                color="grey",
                linewidth=1.5,
                clip_on=False,
            )
            ax.text(
                0.03,
                time_bar_y + 1.2,
                "0.5 s\nstim",
                fontsize=6,
                ha="left",
                va="top",
                color="grey",
            )

    def plot_raster(unit_ids, units, trials, settings, example_units):
        figure, axes = plt.subplots(
            1,
            len(unit_ids),
            figsize=(
                settings.fig_width_per_unit * len(unit_ids) * settings.figscale,
                settings.fig_height_value * settings.figscale,
            ),
            sharey=True,
        )
        for index, (axis, unit_id) in enumerate(zip(axes, unit_ids)):
            plot_unit(
                axis,
                unit_id,
                units,
                trials,
                settings,
                is_first_column=index == 0,
            )
            row = example_units.filter(pl.col("unit_id") == unit_id).row(0, named=True)
            axis.set_title(
                f"{settings.example_units[unit_id]}\n\n{row['location']}\n"
                f"drift {row['activity_drift']:.2f}, presence {row['presence_ratio']:.2f}",
                fontsize=7,
            )
        figure.set_dpi(300)
        return figure

    return (plot_raster,)


@app.cell
def _(example_units, plot_raster, plt, results_dir, settings, trials, unit_ids, units):
    raster_fig = plot_raster(unit_ids, units, trials, settings, example_units)
    raster_fig.savefig(results_dir / "example-rasters.png", dpi=300, bbox_inches="tight")
    raster_fig.savefig(results_dir / "example-rasters.svg", bbox_inches="tight")
    plt.close(raster_fig)
    return


if __name__ == "__main__":
    app.run()
