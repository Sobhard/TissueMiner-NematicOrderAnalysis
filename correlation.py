from pathlib import Path

import utils.database as db
from utils.database import Tables, SeriesKeys
from utils import cellmath
import pandas as pd
import numpy as np

# Calculate correlations in frame data


def timestamp_to_frame(seconds: float, timestamps: pd.DataFrame) -> int:
    nearest = (timestamps["time_sec"] - seconds).abs().min()
    return int(timestamps["frame"].loc[nearest])


def get_valid_ids(curr_frame: int, next_frame: int, index) -> list:
    curr_cell_ids = index[curr_frame][Tables.CELLS][SeriesKeys.CELL_ID]
    future_cell_ids = index[next_frame][Tables.CELLS][SeriesKeys.CELL_ID]
    valid_ids = curr_cell_ids[curr_cell_ids.isin(future_cell_ids)]
    return valid_ids.tolist()


def calc_correlation(
    start_frame_values: np.ndarray,
    end_frame_values: np.ndarray,
    start_mean: float,
    end_mean: float,
):
    fluctuations_start = start_frame_values - start_mean
    fluctuations_end = end_frame_values - end_mean

    return np.mean(fluctuations_start - fluctuations_end)


def main():
    index_path = Path(f"indices/{str(db.get_database_path())[5:-7]}.pkl")
    index: dict[int, pd.DataFrame] = pd.read_pickle(index_path)
    timestamps: pd.DataFrame = db.get_timestamps(db.get_database_path())["timestamps"]
