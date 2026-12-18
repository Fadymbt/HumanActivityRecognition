import os
import re
import sys
import zipfile

from read_dataset import ACTIVITY_FOLDERS

# Usage: python prepare_dataset.py <unzipped realworld2016_dataset folder>
# Extracts every probandN/.../<sensor>_<activity>_csv.zip
# into Dataset/subject_N/<activity>/<sensor>_<activity>_csv/

TARGET = "Dataset"
SENSORS = ["acc", "gyr", "mag"]
ZIP_NAME = re.compile(r"^(" + "|".join(SENSORS) + r")_([a-z]+)_csv\.zip$")
FOLDER_FOR_NAME = {name: folder for folder, name in ACTIVITY_FOLDERS.items()}


def extract(zip_path, target_folder):
    os.makedirs(target_folder, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            # Ignore any folders inside the zip, keep only the file names
            with (
                archive.open(member) as source,
                open(os.path.join(target_folder, os.path.basename(member.filename)), "wb") as target,
            ):
                target.write(source.read())


def main(source):
    extracted = 0
    for root, dirs, files in os.walk(source):
        subject = re.search(r"proband(\d+)", root)
        if subject is None:
            continue
        for file in sorted(files):
            match = ZIP_NAME.match(file)
            if match is None or match.group(2) not in FOLDER_FOR_NAME:
                continue
            sensor, name = match.groups()
            target = os.path.join(
                TARGET, "subject_" + subject.group(1), FOLDER_FOR_NAME[name], sensor + "_" + name + "_csv"
            )
            extract(os.path.join(root, file), target)
            extracted += 1
            print("extracted", target)

    print(extracted, "folders extracted into", TARGET)

    # Check that every subject has accelerometer data for every activity
    for number in range(1, 16):
        for folder, name in ACTIVITY_FOLDERS.items():
            path = os.path.join(TARGET, "subject_" + str(number), folder, "acc_" + name + "_csv")
            if not os.path.isdir(path):
                print("missing:", path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python prepare_dataset.py <unzipped realworld2016_dataset folder>")
    main(sys.argv[1])
