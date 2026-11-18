"""This code will evaluate metrics over all the frames of the database"""

import utils.database as db
from utils.database import Tables, SeriesKeys
from utils import cellmath
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from scipy import stats
import time

# Agregate frame data into a .pkl file for easy analytics
index_path = Path(f"indices/{str(db.get_database_path())[5:-7]}.pkl")
index_path.parent.mkdir(parents=True, exist_ok=True)

if not index_path.exists():

    tmp_index = dict()
    frame_count = db.get_frame_count(db.get_database_path())

    for i in range(1, frame_count + 1):
        start_time = time.perf_counter()

        frame_data = db.get_frame(i, db.get_database_path())
        frame_cache = cellmath.create_dbond_vertex_cache(
            frame_data[Tables.DBONDS], frame_data[Tables.VERTICES]
        )

        # Creating series in the CELLS dataframe for nematic roder, hexatic order, shoelace_area and aspect ratio
        nematic_orders = cellmath.nematic_order_dict(
            frame_data[Tables.CELLS], frame_cache, False
        )

        hexatic_orders = cellmath.order_dict(
            frame_data[Tables.CELLS],
            frame_cache,
            6,
            use_reference=False,
        )

        aspect_ratios = cellmath.aspect_ratio_dict(
            frame_data[Tables.CELLS], frame_cache
        )

        omegas = cellmath.weighted_order_dict(nematic_orders, aspect_ratios)

        frame_data[Tables.CELLS][SeriesKeys.ASPECT_RATIO] = frame_data[Tables.CELLS][
            SeriesKeys.CELL_ID
        ].map(aspect_ratios)

        frame_data[Tables.CELLS][SeriesKeys.NEMATIC_ORDER] = frame_data[Tables.CELLS][
            SeriesKeys.CELL_ID
        ].map(nematic_orders)

        frame_data[Tables.CELLS][SeriesKeys.HEXATIC_ORDER] = frame_data[Tables.CELLS][
            SeriesKeys.CELL_ID
        ].map(hexatic_orders)

        frame_data[Tables.CELLS][SeriesKeys.OMEGA] = frame_data[Tables.CELLS][
            SeriesKeys.CELL_ID
        ].map(omegas)

        tmp_index[i] = frame_data

        end_time = time.perf_counter()
        print(
            f"done with frame {i}/{frame_count} in {(end_time - start_time):.6f}s",
            end="\r",
        )

    with open(index_path, "wb") as f:
        pickle.dump(tmp_index, f)


index: dict[int, pd.DataFrame] = pd.read_pickle(index_path)
timestamps: pd.Series = db.get_timestamps(db.get_database_path())["timestamps"][
    "time_sec"
][1:]


GAMMA_IQR_MULTIPLIER = (
    15  # drop values more than this many IQRs above Q3 before fitting
)


def clean_for_gamma(values, iqr_multiplier=GAMMA_IQR_MULTIPLIER):
    """Keep finite, positive values and drop extreme upper outliers."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < 2:
        return values
    q1, q3 = np.percentile(values, [25, 75])
    upper = q3 + iqr_multiplier * (q3 - q1)
    return values[values <= upper]


def fit_gamma(values):
    """Fit a 2-parameter gamma (location fixed at 0). Returns (k, beta)."""
    values = clean_for_gamma(values)
    if len(values) < 3 or np.allclose(values, values[0]):
        return np.nan, np.nan
    try:
        k, _, scale = stats.gamma.fit(values, floc=0)
        return k, 1.0 / scale
    except Exception:
        return np.nan, np.nan


# CREATING THE ORDER VS TIME PLOTS
average_nematic_orders = []

for frame_data in index.values():
    mean_nematic = np.mean(frame_data[Tables.CELLS][SeriesKeys.NEMATIC_ORDER][1:])
    average_nematic_orders.append(mean_nematic)


average_aspect_ratios = []

for frame_data in index.values():

    # Clean the aspect ratio data
    aspect_ratios = np.asarray(
        frame_data[Tables.CELLS][SeriesKeys.ASPECT_RATIO], dtype=float
    )

    # Remove NaN values
    aspect_ratios = aspect_ratios[~np.isnan(aspect_ratios)]

    if len(aspect_ratios) == 0:
        average_aspect_ratios.append(np.nan)
        continue

    q1 = np.percentile(aspect_ratios, 25)
    q3 = np.percentile(aspect_ratios, 75)
    iqr = q3 - q1

    lower = q1 - 15 * iqr
    upper = q3 + 15 * iqr

    eliminated_vals = aspect_ratios[(aspect_ratios < lower) | (aspect_ratios > upper)]

    aspect_ratios = aspect_ratios[(aspect_ratios >= lower) & (aspect_ratios <= upper)]

    if len(eliminated_vals) > 0:
        print(f"Eliminated aspect ratio values: {eliminated_vals}")

    mean_aspect = np.mean(aspect_ratios)
    average_aspect_ratios.append(mean_aspect)

average_hexatic_orders = []

for frame_data in index.values():
    mean_hexatic = np.mean(frame_data[Tables.CELLS][SeriesKeys.HEXATIC_ORDER][1:])
    average_hexatic_orders.append(mean_hexatic)

average_omegas = []

for frame_data in index.values():

    # Clean the omega data
    omegas = np.asarray(frame_data[Tables.CELLS][SeriesKeys.OMEGA], dtype=float)

    # Remove NaN values
    omegas = omegas[~np.isnan(omegas)]

    mean_omega = np.mean(omegas)
    if average_omegas:
        if abs(average_omegas[-1] - mean_omega) > 0.1:
            average_omegas.append(average_omegas[-1])
            continue

    average_omegas.append(mean_omega)

aspect_ratio_k, aspect_ratio_beta = [], []
area_k, area_beta = [], []

for frame_data in index.values():
    cells = frame_data[Tables.CELLS]

    k, beta = fit_gamma(cells[SeriesKeys.ASPECT_RATIO] - 1)
    aspect_ratio_k.append(k)
    aspect_ratio_beta.append(beta)

    k, beta = fit_gamma(cells[SeriesKeys.AREA])
    area_k.append(k)
    area_beta.append(beta)


fig, axes = plt.subplots(4, 2, figsize=(12, 16), sharex=True)
(ax1, ax2), (ax3, ax4), (ax5, ax6), (ax7, ax8) = axes

frame_counts = range(len(index.values()))

# --- Nematic Order ---
ax1.plot(timestamps, average_nematic_orders)
ax1.set_title("Average Nematic Order vs. Time")
ax1.set_ylabel("Nematic Order")
ax1.grid(True)

# --- Aspect Ratio ---
ax2.plot(timestamps, average_aspect_ratios)
ax2.set_title("Average Aspect Ratio vs. Time")
ax2.set_ylabel("Aspect Ratio")
ax2.grid(True)

# --- Hexatic Order ---
ax3.plot(timestamps, average_hexatic_orders)
ax3.set_title("Average Hexatic Order vs. Time")
ax3.set_ylabel("Hexatic Order")
ax3.grid(True)

# ---  OMEGAS ---
ax4.plot(timestamps, average_omegas)
ax4.set_title("Average Omega vs. Time")
ax4.set_ylabel("Weighted Nematic Order")
ax4.grid(True)

# --- Aspect Ratio Gamma k ---
ax5.plot(timestamps, aspect_ratio_k)
ax5.set_title("Aspect Ratio Gamma Shape (k) vs. Time")
ax5.set_ylabel("k")
ax5.grid(True)

# --- Aspect Ratio Gamma beta ---
ax6.plot(timestamps, aspect_ratio_beta)
ax6.set_title("Aspect Ratio Gamma Rate (β) vs. Time")
ax6.set_ylabel("β")
ax6.grid(True)

# --- Area Gamma k ---
ax7.plot(timestamps, area_k)
ax7.set_title("Area Gamma Shape (k) vs. Time")
ax7.set_xlabel("Time (s)")
ax7.set_ylabel("k")
ax7.grid(True)

# --- Area Gamma beta ---
ax8.plot(timestamps, area_beta)
ax8.set_title("Area Gamma Rate (β) vs. Time")
ax8.set_xlabel("Time (s)")
ax8.set_ylabel("β")
ax8.grid(True)


plt.tight_layout()
plt.show()
