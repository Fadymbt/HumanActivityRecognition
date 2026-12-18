import os
import pandas as pd


# Activity folder -> name used in its CSV folder
ACTIVITY_FOLDERS = {
    "running": "running",
    "sitting": "sitting",
    "standing": "standing",
    "walking": "walking",
    "climbing_down": "climbingdown",
    "climbing_up": "climbingup",
    "jumping": "jumping",
    "lying": "lying",
}

# Sorted, so the body parts are in the same columns for every subject and activity
def read_csv_files(folder):
    all_files = []
    for root, dirs, files in os.walk(folder):
        for file in sorted(files):
            if file != "readMe" and file != ".DS_Store":
                all_files.append([file[:-4], pd.read_csv(folder + "/" + file)])
    return all_files

# sensors can be any, some, or all of ["acc", "gyr", "mag", "gps", "lig", "mic"]
def get_subject_data(path, subject_number, activities, sensors = ("acc",)):

    subject_path = path + "/subject_" + str(subject_number)
    return {
        activity: [sensor_file
                   for sensor in sensors
                   for sensor_file in read_csv_files(
                       subject_path + "/" + activity + "/" + sensor + "_" + ACTIVITY_FOLDERS[activity] + "_csv")]
        for activity in activities
    }
