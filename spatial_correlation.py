"""Spatial correlation of a per-cell quantity (weighted nematic order by default).

Run from the project root, after the index script has built indices/<name>.pkl:
    python spatial_correlation.py

For every frame, every pair of cells (i, j) whose centers are less than R_MAX
apart is put into a distance bin, and in each bin we average

    da_i * da_j        where da = value - (mean of all cleaned cells in that frame).

Pairs from all frames in [FIRST_FRAME, LAST_FRAME] are pooled (every pair counts
equally) and divided by the pooled variance C(0), so the curve starts at exactly
1 at r = 0. Distances are measured in cell diameters, sqrt(median cell area).

The figure shows the pooled curve plus one curve per early / middle / late
window of frames. The shaded band is +/- 1/sqrt(n), where n is the number of
pairs in that distance bin, averaged over the frames used for the curve.
The same curves are also saved on log-log and semilog-y axes (r = 0 left out).

Caveat: the frame mean is subtracted, not a local mean. If one region of the
wing always has a higher value than another, that shows up as long-range
correlation that comes from anatomy rather than from cell-cell interactions.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import utils.database as db
from utils.database import Tables, SeriesKeys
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

VARIABLE = SeriesKeys.OMEGA
# Only frames in [FIRST_FRAME, LAST_FRAME] are used (None = no limit).
FIRST_FRAME: int | None = None
LAST_FRAME: int | None = 200

# Largest distance and bin width, in cell diameters.
R_MAX_DIAMETERS = 30.0
DR_DIAMETERS = 0.5

# Number of frame windows (equal numbers of frames each).
N_WINDOWS = 3

# Font size of the x- and y-axis labels.
LABEL_FONTSIZE = 14


# ------------------------------------------------------------------
# Per-frame data
# ------------------------------------------------------------------


def frame_points(cells: pd.DataFrame, values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(xy, values) for the cleaned cells of one frame, in the same row order.

    xy has shape (n_cells, 2); row k of xy and values[k] are the same cell.
    Cells with a missing center are dropped.
    """
    centers = (
        cells.drop_duplicates(SeriesKeys.CELL_ID)
        .set_index(SeriesKeys.CELL_ID)
        .loc[values.index, [SeriesKeys.CENTER_X, SeriesKeys.CENTER_Y]]
        .to_numpy(dtype=float)
    )
    keep = np.isfinite(centers).all(axis=1)
    return centers[keep], values.to_numpy()[keep]


def cell_diameter(index: dict, values: dict[int, pd.Series]) -> float:
    """sqrt(median cell area) in pixels, over the cleaned cells of all used frames."""
    areas = [
        index[frame][Tables.CELLS]
        .drop_duplicates(SeriesKeys.CELL_ID)
        .set_index(SeriesKeys.CELL_ID)
        .loc[series.index, SeriesKeys.AREA]
        for frame, series in values.items()
    ]
    return float(np.sqrt(np.nanmedian(pd.concat(areas).to_numpy(dtype=float))))


def frame_pair_sums(
    xy: np.ndarray, values: np.ndarray, bin_edges_px: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """For one frame: per-bin sum of da_i * da_j, per-bin pair count, and sum of da^2.

    Each pair of cells is counted once, and a cell is never paired with itself.
    """
    n_bins = len(bin_edges_px) - 1
    d_values = values - values.mean()

    pairs = cKDTree(xy).query_pairs(r=bin_edges_px[-1], output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    dist = np.linalg.norm(xy[i] - xy[j], axis=1)

    # Bin k holds edges[k] <= dist < edges[k + 1]; a pair exactly at r_max is dropped.
    which = np.digitize(dist, bin_edges_px) - 1
    in_range = which < n_bins
    which = which[in_range]
    products = d_values[i[in_range]] * d_values[j[in_range]]

    product_sums = np.bincount(which, weights=products, minlength=n_bins)
    pair_counts = np.bincount(which, minlength=n_bins)
    return product_sums, pair_counts, float(np.sum(d_values**2))


# ------------------------------------------------------------------
# The (frame x distance bin) table
# ------------------------------------------------------------------


@dataclass
class SpatialTable:
    """Pair sums for every (frame, distance bin). Rows are frames in time order."""

    frames: np.ndarray  # (n_frames,)
    bin_edges: np.ndarray  # (n_bins + 1,), in cell diameters
    product_sums: np.ndarray  # (n_frames, n_bins), sum of da_i * da_j
    pair_counts: np.ndarray  # (n_frames, n_bins)
    square_sums: np.ndarray  # (n_frames,), sum of da^2 over cells
    cell_counts: np.ndarray  # (n_frames,)


def compute_spatial_table(
    index: dict,
    values: dict[int, pd.Series],
    diameter_px: float,
    r_max: float = R_MAX_DIAMETERS,
    dr: float = DR_DIAMETERS,
) -> SpatialTable:
    frames = np.array(sorted(values))
    bin_edges = np.arange(0, r_max + dr / 2, dr)
    bin_edges_px = bin_edges * diameter_px
    n_bins = len(bin_edges) - 1

    product_sums = np.zeros((len(frames), n_bins))
    pair_counts = np.zeros((len(frames), n_bins), dtype=np.int64)
    square_sums = np.zeros(len(frames))
    cell_counts = np.zeros(len(frames), dtype=np.int64)

    for row, frame in enumerate(frames):
        print(f"Computing frame {row + 1}/{len(frames)}", end="\r")

        xy, frame_values = frame_points(index[frame][Tables.CELLS], values[frame])
        if len(frame_values) < 2:
            continue

        product_sums[row], pair_counts[row], square_sums[row] = frame_pair_sums(
            xy, frame_values, bin_edges_px
        )
        cell_counts[row] = len(frame_values)

    print()

    return SpatialTable(
        frames, bin_edges, product_sums, pair_counts, square_sums, cell_counts
    )


def aggregate_spatial(table: SpatialTable, rows: np.ndarray | None = None) -> pd.DataFrame:
    """Pool the chosen frames (all, or just `rows`) into one curve C(r) / C(0).

    The first row is r = 0, where the curve is 1 by definition (each cell with
    itself). Empty distance bins are left out.

    Returns columns: r_diam (bin centers), covariance, correlation, n_pairs
    (summed over frames), mean_pairs_per_frame, err = 1/sqrt(mean_pairs_per_frame).
    """
    if rows is None:
        rows = np.arange(len(table.frames))

    product_sums = table.product_sums[rows].sum(axis=0)
    pair_counts = table.pair_counts[rows].sum(axis=0)
    variance = table.square_sums[rows].sum() / table.cell_counts[rows].sum()

    has_pairs = pair_counts > 0
    covariance = product_sums[has_pairs] / pair_counts[has_pairs]
    mean_pairs = pair_counts[has_pairs] / len(rows)
    centers = (table.bin_edges[:-1] + table.bin_edges[1:]) / 2

    df = pd.DataFrame(
        {
            "r_diam": centers[has_pairs],
            "covariance": covariance,
            "correlation": covariance / variance,
            "n_pairs": pair_counts[has_pairs],
            "mean_pairs_per_frame": mean_pairs,
            "err": 1 / np.sqrt(mean_pairs),
        }
    )
    origin = pd.DataFrame(
        {
            "r_diam": [0.0],
            "covariance": [variance],
            "correlation": [1.0],
            "n_pairs": [0],
            "mean_pairs_per_frame": [np.nan],
            "err": [0.0],
        }
    )
    return pd.concat([origin, df], ignore_index=True)


def correlation_length(df: pd.DataFrame) -> float:
    """First distance (cell diameters) where C(r)/C(0) falls below 1/e."""
    return first_crossing(df["r_diam"], df["correlation"])


def window_label(table: SpatialTable, rows: np.ndarray, i: int, time_of: dict) -> str:
    first, last = table.frames[rows[0]], table.frames[rows[-1]]
    if first in time_of and last in time_of:
        return f"{window_name(i)} ({time_of[first] / 3600:.1f}–{time_of[last] / 3600:.1f} h)"
    return f"{window_name(i)} (frames {first}–{last})"


# ------------------------------------------------------------------
# Plot
# ------------------------------------------------------------------


def plot_spatial(
    pooled_df: pd.DataFrame,
    window_dfs: list[pd.DataFrame],
    labels: list[str],
    diameter_px: float,
    name: str,
    save_path,
):
    """C(r)/C(0) for all frames pooled and for each window, with pair counts below."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    plot_with_error(
        ax1,
        pooled_df["r_diam"],
        pooled_df["correlation"],
        pooled_df["err"],
        color="gray",
        linewidth=1.2,
        linestyle="--",
        label="All frames",
    )
    for i, (df, label) in enumerate(zip(window_dfs, labels)):
        plot_with_error(
            ax1,
            df["r_diam"],
            df["correlation"],
            df["err"],
            color=WINDOW_COLORS[i % len(WINDOW_COLORS)],
            linewidth=2,
            label=label,
        )

    style_correlation_axis(ax1, ylabel="C(r) / C(0)")
    ax1.yaxis.label.set_size(LABEL_FONTSIZE)
    xi = correlation_length(pooled_df)
    if np.isfinite(xi):
        ax1.axvline(xi, color="gray", linewidth=0.8, linestyle=":")
        ax1.annotate(
            f"ξ = {xi:.2f} cell diameters",
            xy=(xi, 0.95),
            xytext=(5, 0),
            textcoords="offset points",
            va="top",
        )
    ax1.set_title(f"{name} Spatial Correlation vs. Distance")
    ax1.legend(loc="upper right")

    pairs = pooled_df.iloc[1:]  # skip the r = 0 row
    ax2.plot(pairs["r_diam"], pairs["mean_pairs_per_frame"], color="gray", linewidth=1.5)
    ax2.set_title("Cell Pairs per Frame vs. Distance (all frames)")
    ax2.set_ylabel("n(r)", fontsize=LABEL_FONTSIZE)
    ax2.set_xlabel(
        f"r (cell diameters; 1 cell diameter = {diameter_px:.1f} px)",
        fontsize=LABEL_FONTSIZE,
    )
    ax2.grid(True)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)


def plot_spatial_scaled(
    pooled_df: pd.DataFrame,
    window_dfs: list[pd.DataFrame],
    labels: list[str],
    diameter_px: float,
    name: str,
    save_path,
    log_x: bool,
):
    """C(r)/C(0) on a log y-axis (and a log x-axis if log_x).

    The r = 0 row is left out (it is 1 by definition and can't sit on a log
    x-axis); non-positive correlations are simply not drawn on the log y-axis.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))
    # Set the scales before plotting: plot_with_error clips its band using them.
    ax.set_yscale("log")
    if log_x:
        ax.set_xscale("log")

    curves = [(pooled_df, "All frames", dict(color="gray", linewidth=1.2, linestyle="--"))]
    curves += [
        (df, label, dict(color=WINDOW_COLORS[i % len(WINDOW_COLORS)], linewidth=2))
        for i, (df, label) in enumerate(zip(window_dfs, labels))
    ]
    for df, label, style in curves:
        df = df.iloc[1:]  # skip the r = 0 row
        plot_with_error(ax, df["r_diam"], df["correlation"], df["err"], label=label, **style)

    ax.axhline(1 / np.e, color="gray", linewidth=0.8, linestyle="--")
    ax.annotate(
        "1/e",
        xy=(0, 1 / np.e),
        xycoords=("axes fraction", "data"),
        xytext=(3, 3),
        textcoords="offset points",
        ha="left",
        color="gray",
    )  # left edge, so the upper-right legend doesn't cover it
    xi = correlation_length(pooled_df)
    if np.isfinite(xi):
        ax.axvline(xi, color="gray", linewidth=0.8, linestyle=":")

    scale = "Log" if log_x else "Semilog"
    ax.set_title(f"{name} Spatial Correlation vs. Distance ({scale} Scale)")
    ax.set_ylabel("C(r) / C(0)", fontsize=LABEL_FONTSIZE)
    ax.set_xlabel(
        f"r (cell diameters; 1 cell diameter = {diameter_px:.1f} px)",
        fontsize=LABEL_FONTSIZE,
    )
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)


def main():
    database_path, index = load_index()

    values = limit_frames(clean_index(index, VARIABLE), FIRST_FRAME, LAST_FRAME)
    if not values:
        raise ValueError(
            f"No frames in range [{FIRST_FRAME}, {LAST_FRAME}]; "
            f"the index has frames {min(index)}–{max(index)}."
        )

    diameter_px = cell_diameter(index, values)
    print(f"Cell diameter: {diameter_px:.2f} px")

    table = compute_spatial_table(index, values, diameter_px)

    pooled_df = aggregate_spatial(table)
    windows = np.array_split(np.arange(len(table.frames)), N_WINDOWS)
    window_dfs = [aggregate_spatial(table, rows) for rows in windows]

    timestamps = db.get_timestamps(database_path)["timestamps"]
    time_of = dict(zip(timestamps["frame"], timestamps["time_sec"]))
    labels = [window_label(table, rows, i, time_of) for i, rows in enumerate(windows)]

    name = str(VARIABLE).replace("_", " ").title()
    stem = f"{database_path.stem}_{VARIABLE}"

    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.concat(
        [pooled_df.assign(window="All frames")]
        + [df.assign(window=label) for df, label in zip(window_dfs, labels)]
    ).assign(cell_diameter_px=diameter_px).to_csv(
        OUTPUT_DIR / f"{stem}_spatial_correlation.csv", index=False
    )

    print("Correlation length (1/e), in cell diameters:")
    for label, df in [("All frames", pooled_df)] + list(zip(labels, window_dfs)):
        xi = correlation_length(df)
        text = f"{xi:.2f} ({xi * diameter_px:.1f} px)" if np.isfinite(xi) else "not reached"
        print(f"  {label}: {text}")

    plot_spatial(
        pooled_df,
        window_dfs,
        labels,
        diameter_px,
        name,
        OUTPUT_DIR / f"{stem}_spatial_correlation.png",
    )
    for log_x, suffix in [(True, "log"), (False, "semilog")]:
        plot_spatial_scaled(
            pooled_df,
            window_dfs,
            labels,
            diameter_px,
            name,
            OUTPUT_DIR / f"{stem}_spatial_correlation_{suffix}.png",
            log_x=log_x,
        )

    plt.show()


if __name__ == "__main__":
    main()
