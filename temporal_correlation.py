"""Time autocorrelation of a per-cell quantity (nematic order by default).

Run from the project root, after the index script has built indices/<name>.pkl:
    python temporal_correlation.py

For every start frame t and lag tau we compute the covariance

    C(t, tau) = mean over cells i present in both frames of
                da_i(t) * da_i(t + tau)

where da = value - (mean of all cleaned cells in that frame).
Everything else is built from that one table:

    1. Aggregate curve : average over ALL start frames, divided by C(0).
    2. Window curves   : the same, but only over start frames in the early,
                         middle or late part of the movie.
    3. Heatmap         : C(t, tau) / C(t, 0) for each start frame separately.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import utils.database as db
from utils.database import SeriesKeys
from correlation_helpers import (
    OUTPUT_DIR,
    WINDOW_COLORS,
    clean_index,
    first_crossing,
    limit_frames,
    load_index,
    plot_with_error,
    style_correlation_axis,
    window_name,
)

# Longest lag as a fraction of the movie length.
MAX_LAG_FRACTION = 0.5

# Number of start-time windows (equal numbers of start frames each).
N_WINDOWS = 3

# A window's curve is only drawn at lags where at least this fraction of its
# start frames still have a partner frame inside the movie. This stops the
# late window's tail from really describing only its earliest start frames.
MIN_START_FRACTION = 0.5

VARIABLE = SeriesKeys.OMEGA
# Only frames in [FIRST_FRAME, LAST_FRAME] are used (None = no limit).
# Everything downstream (lag range, windows, heatmap) adapts to this range.
FIRST_FRAME: int | None = None
LAST_FRAME: int | None = 200


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def timestamp_to_frame(
    seconds: float, timestamps: pd.DataFrame, max_gap: float | None = None
) -> int | None:
    """Frame whose time is closest to `seconds`.

    If max_gap (in seconds) is given and the closest frame is farther away
    than that, return None. That is how a lag past the end of the movie is
    detected, instead of silently snapping to the last frame.
    """
    gaps = (timestamps["time_sec"] - seconds).abs()
    nearest = gaps.idxmin()  # the row label of the smallest gap

    if max_gap is not None and gaps.loc[nearest] > max_gap:
        return None

    return int(timestamps["frame"].loc[nearest])


def get_valid_ids(
    curr_frame: int, next_frame: int, values: dict[int, pd.Series]
) -> list:
    """Cell ids present (and usable) in both frames.

    Cells that divided, died, left the field of view, or were removed by
    cleaning in either frame are excluded.
    """
    return values[curr_frame].index.intersection(values[next_frame].index).tolist()


def calc_correlation(
    start_frame_values: np.ndarray,
    end_frame_values: np.ndarray,
    start_mean: float,
    end_mean: float,
) -> float:
    """Mean product of fluctuations (covariance), NOT normalized.

    start_frame_values[k] and end_frame_values[k] must be the same cell.
    The means should be over the whole frame, not just these cells.
    """
    assert start_frame_values.shape == end_frame_values.shape

    fluctuations_start = start_frame_values - start_mean
    fluctuations_end = end_frame_values - end_mean

    return float(np.mean(fluctuations_start * fluctuations_end))


# ------------------------------------------------------------------
# The (start frame x lag) table
# ------------------------------------------------------------------


@dataclass
class PairMatrix:
    """Covariance and pair counts for every (start frame, lag).

    Rows are start frames (in time order), columns are lags.
    covariance is NaN, and n_pairs is 0, where the start frame has no
    partner frame at that lag (the lag runs past the end of the movie).
    """

    start_times: np.ndarray  # seconds, one per row
    lags_sec: np.ndarray  # seconds, one per column
    covariance: np.ndarray  # (n_start, n_lags)
    n_pairs: np.ndarray  # (n_start, n_lags), cells used


def compute_pair_matrix(
    values: dict[int, pd.Series],
    timestamps: pd.DataFrame,
    max_lag_fraction: float = MAX_LAG_FRACTION,
) -> PairMatrix:
    """Compute C(start frame, lag) for lags 0, dt, 2*dt, ... (dt = frame interval)."""
    # Only use frames that have both data and a timestamp
    # (the timestamps table can include a frame 0 that is not in the index).
    frames = sorted(set(values) & set(timestamps["frame"]))
    timestamps = timestamps[timestamps["frame"].isin(frames)].reset_index(drop=True)
    time_of = dict(zip(timestamps["frame"], timestamps["time_sec"]))

    interval = float(np.median(np.diff(timestamps["time_sec"])))
    duration = time_of[frames[-1]] - time_of[frames[0]]
    n_lags = int(duration * max_lag_fraction / interval)
    lags_sec = np.arange(n_lags + 1) * interval

    # Whole-frame means, computed once
    means = {frame: values[frame].mean() for frame in frames}

    covariance = np.full((len(frames), len(lags_sec)), np.nan)
    n_pairs = np.zeros((len(frames), len(lags_sec)), dtype=int)

    for j, lag in enumerate(lags_sec):
        print(f"Computing lag {j}/{n_lags}", end="\r")

        for i, start in enumerate(frames):
            end = timestamp_to_frame(
                time_of[start] + lag, timestamps, max_gap=interval / 2
            )
            if end is None:
                continue

            valid_ids = get_valid_ids(start, end, values)
            if not valid_ids:
                continue

            # .loc[valid_ids] puts both frames in the same cell order
            covariance[i, j] = calc_correlation(
                values[start].loc[valid_ids].to_numpy(),
                values[end].loc[valid_ids].to_numpy(),
                means[start],
                means[end],
            )
            n_pairs[i, j] = len(valid_ids)

    print()

    return PairMatrix(
        start_times=np.array([time_of[f] for f in frames]),
        lags_sec=lags_sec,
        covariance=covariance,
        n_pairs=n_pairs,
    )


def aggregate(
    matrix: PairMatrix,
    rows: np.ndarray | None = None,
    min_start_fraction: float = 0.0,
) -> pd.DataFrame:
    """Combine start frames (all, or just `rows`) into one curve C(tau).

    Each start frame is weighted by how many cells it contributed, so every
    (cell, start frame) pair counts equally. The curve is divided by its own
    lag-0 value, so every curve starts at exactly 1.

    Lags where fewer than `min_start_fraction` of the chosen start frames
    have a partner frame are set to NaN.

    Error bars (shaded bands in the plots) are 1/sqrt(n), with two choices of n:
        err_per_start : n = average cells per start frame at that lag
        err_summed    : n = cells summed over all start frames (n_pairs)

    Returns columns: lag_sec, covariance, correlation, n_pairs,
    mean_n_per_start, err_per_start, err_summed.
    """
    if rows is None:
        rows = np.arange(len(matrix.start_times))

    covariance = matrix.covariance[rows]
    n = matrix.n_pairs[rows]

    pairs = n.sum(axis=0)
    weighted = np.nansum(covariance * n, axis=0)  # NaN cells have n = 0

    mean_cov = np.full(len(pairs), np.nan)
    np.divide(weighted, pairs, out=mean_cov, where=pairs > 0)

    start_fraction = (n > 0).mean(axis=0)
    mean_cov[start_fraction < min_start_fraction] = np.nan

    # Average cells per start frame, over start frames that have a partner
    n_starts = (n > 0).sum(axis=0)
    mean_n = np.full(len(pairs), np.nan)
    np.divide(pairs, n_starts, out=mean_n, where=n_starts > 0)

    with np.errstate(divide="ignore", invalid="ignore"):
        err_per_start = np.where(np.isfinite(mean_cov), 1 / np.sqrt(mean_n), np.nan)
        err_summed = np.where(np.isfinite(mean_cov), 1 / np.sqrt(pairs), np.nan)

    return pd.DataFrame(
        {
            "lag_sec": matrix.lags_sec,
            "covariance": mean_cov,
            "correlation": mean_cov / mean_cov[0],
            "n_pairs": pairs,
            "mean_n_per_start": mean_n,
            "err_per_start": err_per_start,
            "err_summed": err_summed,
        }
    )


def compute_time_correlation(
    values: dict[int, pd.Series],
    timestamps: pd.DataFrame,
    max_lag_fraction: float = MAX_LAG_FRACTION,
) -> pd.DataFrame:
    """Aggregate curve over all start frames (convenience wrapper)."""
    return aggregate(compute_pair_matrix(values, timestamps, max_lag_fraction))


def split_windows(matrix: PairMatrix, n_windows: int = N_WINDOWS) -> list[np.ndarray]:
    """Row indices of the start frames in each window, in time order."""
    return np.array_split(np.arange(len(matrix.start_times)), n_windows)


def window_label(matrix: PairMatrix, rows: np.ndarray, i: int) -> str:
    start_h = matrix.start_times[rows[0]] / 3600
    end_h = matrix.start_times[rows[-1]] / 3600
    return f"{window_name(i)} (starts {start_h:.1f}–{end_h:.1f} h)"


def per_start_correlation(matrix: PairMatrix) -> np.ndarray:
    """C(t, tau) / C(t, 0) for each start frame separately (NaN where no pairs)."""
    corr = matrix.covariance / matrix.covariance[:, [0]]
    return np.where(matrix.n_pairs > 0, corr, np.nan)


def per_start_correlation_time(matrix: PairMatrix, corr: np.ndarray) -> np.ndarray:
    """First 1/e crossing (seconds) of each start frame's own curve; NaN if none."""
    taus = np.full(len(corr), np.nan)

    for i, row in enumerate(corr):
        row_df = pd.DataFrame({"lag_sec": matrix.lags_sec, "correlation": row})
        taus[i] = correlation_time(row_df)

    return taus


def correlation_time(df: pd.DataFrame) -> float:
    """First lag (seconds) where the correlation falls below 1/e, interpolated.

    Returns nan if it never gets that low.
    """
    return first_crossing(df["lag_sec"], df["correlation"])


# ------------------------------------------------------------------
# Plots (main() calls plt.show() once at the end)
# ------------------------------------------------------------------


def plot_correlation(df: pd.DataFrame, tau_sec: float, name: str, save_path: Path):
    """Figure 1: aggregate curve over all start frames, with pair counts."""
    lag_hours = df["lag_sec"] / 3600

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    plot_with_error(ax1, lag_hours, df["correlation"], df["err_per_start"], linewidth=2)
    style_correlation_axis(ax1)
    if np.isfinite(tau_sec):
        ax1.axvline(tau_sec / 3600, color="gray", linewidth=0.8, linestyle=":")
        ax1.annotate(
            f"τ = {tau_sec / 3600:.2f} h",
            xy=(tau_sec / 3600, 0.95),
            xytext=(5, 0),
            textcoords="offset points",
            va="top",
        )
    ax1.set_title(f"{name} Time Autocorrelation vs. Lag (all start times)")

    ax2.plot(lag_hours, df["n_pairs"], linewidth=1.5)
    ax2.set_title("Cell Pairs Used vs. Lag")
    ax2.set_xlabel("Lag τ (hours)")
    ax2.set_ylabel("N(τ)")
    ax2.grid(True)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)


def plot_log_correlation(df: pd.DataFrame, name: str, save_path: Path):
    """Figure 4: Aggregate curve plotted on an x-log scale"""
    fig, ax = plt.subplots(1, 1)
    ax.set_yscale("log")
    ax.set_xscale("log")
    plot_with_error(
        ax, df["lag_sec"] / 3600, df["correlation"], df["err_per_start"], linewidth=2
    )
    ax.set_title(f"{name} Time Autocorrelation vs. Lag (All Start Times - Log Scale)")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)


def plot_semilog(df: pd.DataFrame, name: str, save_path: Path):
    """Figure 4: Aggregate curve plotted on an x-log scale"""
    fig, ax = plt.subplots(1, 1)
    ax.set_yscale("log")
    plot_with_error(
        ax, df["lag_sec"] / 3600, df["correlation"], df["err_per_start"], linewidth=2
    )
    ax.set_title(
        f"{name} Time Autocorrelation vs. Lag (All Start Times - Semilog Scale)"
    )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)


def plot_windows(
    window_dfs: list[pd.DataFrame],
    labels: list[str],
    aggregate_df: pd.DataFrame,
    name: str,
    save_path: Path,
):
    """Figure 2: one curve per start-time window, plus the aggregate for reference."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    plot_with_error(
        ax,
        aggregate_df["lag_sec"] / 3600,
        aggregate_df["correlation"],
        aggregate_df["err_summed"],
        color="gray",
        linewidth=1.2,
        linestyle="--",
        label="All start times",
    )

    for i, (df, label) in enumerate(zip(window_dfs, labels)):
        plot_with_error(
            ax,
            df["lag_sec"] / 3600,
            df["correlation"],
            df["err_summed"],
            color=WINDOW_COLORS[i % len(WINDOW_COLORS)],
            linewidth=2,
            label=label,
        )

    style_correlation_axis(ax)
    ax.set_title(f"{name} Autocorrelation by Start Time")
    ax.set_xlabel("Lag τ (hours)")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)


def plot_heatmap(
    matrix: PairMatrix, boundaries_sec: list[float], name: str, save_path: Path
):
    """Figure 3: C(t, tau) / C(t, 0). Rows are start times, columns are lags."""
    corr = per_start_correlation(matrix)
    masked = np.ma.masked_invalid(corr)

    lags_h = matrix.lags_sec / 3600
    starts_h = matrix.start_times / 3600
    half_lag = (lags_h[1] - lags_h[0]) / 2
    half_start = np.median(np.diff(starts_h)) / 2
    extent = [
        lags_h[0] - half_lag,
        lags_h[-1] + half_lag,
        starts_h[0] - half_start,
        starts_h[-1] + half_start,
    ]

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e5e5e5")  # no data: the lag runs past the end of the movie

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(
        masked,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap=cmap,
        vmin=0,
        vmax=1,
    )
    fig.colorbar(im, ax=ax, label="C(t, τ) / C(t, 0)")

    handles = []
    # Black line: the first lag where each start time's correlation falls to 1/e
    # (first crossing only, so noise at long lags can't add stray marks)
    tau_per_start = per_start_correlation_time(matrix, corr) / 3600
    if np.isfinite(tau_per_start).any():
        ax.plot(tau_per_start, starts_h, color="black", linewidth=1.2)
        handles.append(Line2D([], [], color="black", label="C = 1/e"))

    # Dashed lines: window boundaries used in figure 2
    for boundary in boundaries_sec:
        ax.axhline(boundary / 3600, color="gray", linewidth=0.8, linestyle="--")
    if boundaries_sec:
        handles.append(
            Line2D([], [], color="gray", linestyle="--", label="window edges")
        )

    ax.legend(handles=handles, loc="upper right")
    ax.set_title(f"{name} Autocorrelation by Start Time and Lag")
    ax.set_xlabel("Lag τ (hours)")
    ax.set_ylabel("Start time t (hours)")

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)


def main():
    database_path, index = load_index()
    timestamps: pd.DataFrame = db.get_timestamps(database_path)["timestamps"]

    values = limit_frames(clean_index(index, VARIABLE), FIRST_FRAME, LAST_FRAME)
    if not values:
        raise ValueError(
            f"No frames in range [{FIRST_FRAME}, {LAST_FRAME}]; "
            f"the index has frames {min(index)}–{max(index)}."
        )
    matrix = compute_pair_matrix(values, timestamps)

    # 1. Aggregate over all start frames
    aggregate_df = aggregate(matrix, min_start_fraction=MIN_START_FRACTION)
    aggregate_tau = correlation_time(aggregate_df)

    # 2. One curve per start-time window
    windows = split_windows(matrix)
    window_dfs = [aggregate(matrix, rows, MIN_START_FRACTION) for rows in windows]
    labels = [window_label(matrix, rows, i) for i, rows in enumerate(windows)]

    # Boundaries between windows, halfway between neighboring start frames
    boundaries = [
        (matrix.start_times[a[-1]] + matrix.start_times[b[0]]) / 2
        for a, b in zip(windows[:-1], windows[1:])
    ]

    name = str(VARIABLE).replace("_", " ").title()
    stem = f"{database_path.stem}_{VARIABLE}"

    OUTPUT_DIR.mkdir(exist_ok=True)
    aggregate_df.to_csv(OUTPUT_DIR / f"{stem}_time_correlation.csv", index=False)
    pd.concat(
        [df.assign(window=label) for df, label in zip(window_dfs, labels)]
    ).to_csv(OUTPUT_DIR / f"{stem}_time_correlation_windows.csv", index=False)
    pd.DataFrame(
        per_start_correlation(matrix),
        index=pd.Index(matrix.start_times / 3600, name="start_hours"),
        columns=matrix.lags_sec / 3600,
    ).to_csv(OUTPUT_DIR / f"{stem}_time_correlation_heatmap.csv")

    # Correlation times (1/e crossing)
    def report(label, tau):
        text = f"{tau / 3600:.2f} h" if np.isfinite(tau) else "not reached"
        print(f"  {label}: {text}")

    print("Correlation time (1/e):")
    report("all start times", aggregate_tau)
    for df, label in zip(window_dfs, labels):
        report(label, correlation_time(df))

    plot_correlation(
        aggregate_df, aggregate_tau, name, OUTPUT_DIR / f"{stem}_time_correlation.png"
    )
    plot_windows(
        window_dfs,
        labels,
        aggregate_df,
        name,
        OUTPUT_DIR / f"{stem}_time_correlation_windows.png",
    )
    plot_heatmap(
        matrix,
        boundaries,
        name,
        OUTPUT_DIR / f"{stem}_time_correlation_heatmap.png",
    )
    plot_log_correlation(
        aggregate_df, name, OUTPUT_DIR / f"{stem}_time_correlation_log.png"
    )
    plot_semilog(
        aggregate_df, name, OUTPUT_DIR / f"{stem}_time_correlation_semilog.png"
    )

    plt.show()


if __name__ == "__main__":
    main()
