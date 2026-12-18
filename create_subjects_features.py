import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import read_dataset as rd


DATASET_PATH = "Dataset"
NUMBER_OF_SUBJECTS = 15

# More: "climbing_down", "climbing_up", "jumping", "lying"
ACTIVITIES = ["running", "sitting", "standing", "walking"]

# Forearm is left out
BODY_PARTS = ["shin", "waist", "thigh", "head", "chest", "upperarm"]

# Any of ["acc", "gyr", "mag"]
SENSORS = ["acc"]

WINDOW_SIZE = 50  # samples per window
WINDOW_OVERLAP = 25  # percent

# Processes to use, -1 = all CPU cores
N_JOBS = -1


def get_function_duration(start_time):
    end = time.time()
    hours, rem = divmod(end - start_time, 3600)
    minutes, seconds = divmod(rem, 60)
    print("{:0>2}:{:0>2}:{:05.2f}".format(int(hours), int(minutes), seconds), "\n")


def remove_unwanted_columns(temp_df):
    if not {'id', 'attr_time'}.issubset(temp_df.columns):
        return temp_df
    return temp_df.drop(['id', 'attr_time'], axis = 1)


def build_activity_frame(sensor_files, activity):
    body_part_frames = [pd.DataFrame(remove_unwanted_columns(data))
                        for file_name, data in sensor_files
                        if any(body_part in file_name for body_part in BODY_PARTS)]
    frame = pd.concat(body_part_frames, axis = 1, ignore_index = True)
    frame = frame.dropna()
    frame["label"] = activity
    return frame


# Returns an array of shape (windows, WINDOW_SIZE, columns)
def make_windows(frame):
    data = frame.drop(columns = "label").to_numpy(dtype = float)
    step = WINDOW_SIZE - int(WINDOW_OVERLAP / 100 * WINDOW_SIZE)
    starts = np.arange(0, len(data) - WINDOW_SIZE, step)
    return data[starts[:, None] + np.arange(WINDOW_SIZE)]


# Per column: std, mean, first 10% of the FFT
# Cross-correlation instead: np.absolute(np.fft.ifft(np.fft.fft(w, axis = 1) * np.fft.fft(np.flip(w, axis = 1), axis = 1), axis = 1))
def calculate_features(windows):
    fourier = np.absolute(np.fft.fft(windows, axis = 1))[:, :int(WINDOW_SIZE * 0.1), :]
    std = windows.std(axis = 1, ddof = 1)[:, None, :]
    mean = windows.mean(axis = 1)[:, None, :]
    features = np.concatenate([std, mean, fourier], axis = 1)

    # (windows, features per column, columns) -> one row per window, grouped by column
    return features.transpose(0, 2, 1).reshape(len(windows), -1)


def create_subject_features(subject_index):
    start = time.time()
    sensor_files = rd.get_subject_data(DATASET_PATH, subject_index + 1, ACTIVITIES, SENSORS)
    activity_frames = [build_activity_frame(sensor_files[activity], activity) for activity in ACTIVITIES]

    # Balance the classes
    size = min(frame.shape[0] for frame in activity_frames)
    activity_frames = [frame.iloc[:size] for frame in activity_frames]

    # Window each activity separately
    x = []
    y = []
    for activity, frame in zip(ACTIVITIES, activity_frames):
        windows = make_windows(frame)
        x.append(calculate_features(windows))
        y += [activity] * len(windows)

    x = pd.DataFrame(np.concatenate(x))
    y = pd.DataFrame({"0": y})
    keep = x.notna().all(axis = 1)
    x[keep].to_csv("SubjectsFeatures/subject_" + str(subject_index) + "_x.csv", index = False)
    y[keep].to_csv("SubjectsFeatures/subject_" + str(subject_index) + "_y.csv", index = False)
    print("subject", subject_index, "done:", int(keep.sum()), "windows of", size, "rows per activity")
    get_function_duration(start)


if __name__ == "__main__":
    os.makedirs("SubjectsFeatures", exist_ok = True)
    all_subjects_time = time.time()
    
    # One process per subject, on all CPU cores
    Parallel(n_jobs = N_JOBS)(delayed(create_subject_features)(i) for i in range(NUMBER_OF_SUBJECTS))

    print("Full Execution time: ")
    get_function_duration(all_subjects_time)
