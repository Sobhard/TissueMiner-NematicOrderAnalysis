"""Code shared by temporal_correlation.py and spatial_correlation.py.

Loading and cleaning the per-frame index, and the plotting style used by
every correlation figure.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import utils.database as db
from utils.database import Tables, SeriesKeys

BOUNDARY_CELL_ID = 10000
IQR_MULTIPLIER = 15

OUTPUT_DIR = Path("figures")

WINDOW_NAMES = ["Early", "Middle", "Late"]
WINDOW_COLORS = ["#0072B2", "#E69F00", "#009E73"]


# ------------------------------------------------------------------
# Loading and cleaning
# ------------------------------------------------------------------


def load_index() -> tuple[Path, dict[int, dict[str, pd.DataFrame]]]:
    """(database path, index) where index maps frame -> {table name -> DataFrame}."""
    database_path = db.get_database_path()
    index_path = Path("indices") / f"{database_path.stem}.pkl"

    if not index_path.exists():
        raise FileNotFoundError(
            f"{index_path} not found. Run the index script first to build it."
        )

    return database_path, pd.read_pickle(index_path)


def clean_frame_values(cells: pd.DataFrame, variable: SeriesKeys) -> pd.Series:
    """One frame's values, indexed by cell_id, with unusable cells removed.

    Removes the boundary cell, duplicate ids, NaN/inf, and extreme outliers.
    """
    values = cells.set_index(SeriesKeys.CELL_ID)[variable].astype(float)

    values = values.drop(BOUNDARY_CELL_ID, errors="ignore")
    values = values[~values.index.duplicated()]
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return values

    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    lower = q1 - IQR_MULTIPLIER * iqr
    upper = q3 + IQR_MULTIPLIER * iqr

    return values[(values >= lower) & (values <= upper)]


def clean_index(index: dict, variable: SeriesKeys) -> dict[int, pd.Series]:
    """frame -> cleaned Series (cell_id -> value), for every frame."""
    return {
        frame: clean_frame_values(frame_data[Tables.CELLS], variable)
        for frame, frame_data in index.items()
    }


def limit_frames(
    values: dict,
    first_frame: int | None = None,
    last_frame: int | None = None,
) -> dict:
    """Keep only frames in [first_frame, last_frame]; None means no limit."""
    return {
        frame: item
        for frame, item in values.items()
        if (first_frame is None or frame >= first_frame)
        and (last_frame is None or frame <= last_frame)
    }


def window_name(i: int) -> str:
    return WINDOW_NAMES[i] if i < len(WINDOW_NAMES) else f"Window {i + 1}"


# ------------------------------------------------------------------
# Correlation length / time
# ------------------------------------------------------------------


def first_crossing(x, corr, threshold: float = 1 / np.e) -> float:
    """First x where corr falls below threshold, linearly interpolated.

    Returns nan if it never gets that low (or starts below it).
    """
    x = np.asarray(x, dtype=float)
    corr = np.asarray(corr, dtype=float)

    below = np.where(corr < threshold)[0]
    if len(below) == 0 or below[0] == 0:
        return np.nan

    i = below[0]
    frac = (corr[i - 1] - threshold) / (corr[i - 1] - corr[i])
    return float(x[i - 1] + frac * (x[i] - x[i - 1]))


# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------


def style_correlation_axis(ax, ylabel: str = "C(τ) / C(0)"):
    """Zero line, dashed 1/e line, y-label and grid."""
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axhline(1 / np.e, color="gray", linewidth=0.8, linestyle="--")
    ax.annotate(
        "1/e",
        xy=(1, 1 / np.e),
        xycoords=("axes fraction", "data"),
        xytext=(-3, 3),
        textcoords="offset points",
        ha="right",
        color="gray",
    )
    ax.set_ylabel(ylabel)
    ax.grid(True)


def plot_with_error(ax, x, corr, err, **line_kwargs):
    """Plot corr against x with a shaded band of +/- err.

    The band uses the line's color. On a log y-axis the lower edge is clipped
    to stay positive, and the y-limits are kept to what the line alone needs.
    """
    x = np.asarray(x, dtype=float)
    corr = np.asarray(corr, dtype=float)
    err = np.asarray(err, dtype=float)

    (line,) = ax.plot(x, corr, **line_kwargs)

    lower = corr - err
    upper = corr + err
    log_y = ax.get_yscale() == "log"
    if log_y:
        ylim = ax.get_ylim()
        lower = np.where(lower > 0, lower, ylim[0])

    ax.fill_between(x, lower, upper, color=line.get_color(), alpha=0.25, linewidth=0)

    if log_y:
        ax.set_ylim(ylim)

    return line
