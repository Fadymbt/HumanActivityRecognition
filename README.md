# Human Activity Recognition

[![Lint](https://github.com/Fadymbt/HumanActivityRecognition/actions/workflows/lint.yml/badge.svg)](https://github.com/Fadymbt/HumanActivityRecognition/actions/workflows/lint.yml)

Classifies what a person is doing (running, sitting, standing, walking) from body-worn accelerometer data, and measures how well seven classic machine learning models generalise to **people they have never seen**.

University project for a Data Science seminar.

## Results

Leave-one-subject-out evaluation over 15 subjects: each model is trained on 14 people and tested on the remaining one, 15 times. Mean ± standard deviation across subjects:

| Classifier | Accuracy (%) | F1 macro (%) |
|---|---|---|
| Random Forest | **92.62 ± 7.75** | **91.86 ± 9.54** |
| K-Nearest Neighbours | 85.95 ± 10.46 | 84.44 ± 12.41 |
| Decision Tree | 85.57 ± 13.44 | 84.07 ± 16.28 |
| AdaBoost (Decision Tree) | 84.20 ± 17.10 | 82.43 ± 20.40 |
| Gaussian Naive Bayes | 84.12 ± 16.61 | 80.93 ± 22.09 |
| MLP | 83.26 ± 11.44 | 81.27 ± 13.68 |
| SVM (SVC) | 83.24 ± 21.31 | 80.54 ± 26.10 |

**Takeaways**

- Random Forest is clearly best on unseen people, at about 92.6% accuracy, and also the most consistent across subjects.
- The spread between people is large (std of 8 to 21 points). Some subjects wore sensors rotated or upside down (e.g. subjects 3, 8 and 15), which shifts the raw x/y/z readings the features are built on.
- Per-subject numbers are in `Output/results.csv` and the table above is `Output/summary.csv` after a run.

### A bug that inflated earlier results

An earlier version of this project reported about 97% accuracy. While reviewing it I found that the sensor files were read in filesystem order, which differed between activity folders. So the same feature column held, for example, the shin sensor in running data but the thigh sensor in sitting data. The models could partly recognise the activity from *which sensor sat in which column* instead of from the movement itself. Reading the files in sorted order fixed it. At the same time:

- feature scaling is now fitted on the training subjects only (it used to be fitted per subject, including the test subject),
- class balancing keeps one continuous block of each recording instead of deleting random samples, which had punched gaps into the time series,
- each activity is windowed on its own, so no window mixes two activities,
- random seeds are fixed, so runs are reproducible.

The numbers above are from the fixed pipeline.

The same person (subject 8, whose chest sensor was rotated) seen by two models. Random Forest still gets 98.8%, while the SVM falls to chance (25%):

<p float="left">
  <img src="docs/subject8_random_forest.jpg" width="45%" />
  <img src="docs/subject8_svm.jpg" width="45%" />
</p>

## Dataset

[RealWorld HAR (2016)](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld) from the University of Mannheim: 15 subjects wearing sensors on 7 body positions while doing 8 activities.

This project uses:

- **Sensor:** accelerometer only
- **Body positions:** shin, waist, thigh, head, chest, upper arm
- **Activities:** running, sitting, standing, walking

The dataset is not included in this repository. Download `realworld2016_dataset.zip` from the link above, unzip it, then let the script sort the per-sensor zip files into the folder layout the code expects:

```bash
unzip realworld2016_dataset.zip -d realworld2016_dataset
docker run --rm -v "$PWD":/app -u "$(id -u):$(id -g)" har python prepare_dataset.py realworld2016_dataset
```

This creates:

```
Dataset/
  subject_1/
    running/
      acc_running_csv/*.csv
    sitting/
      acc_sitting_csv/*.csv
    ...
  subject_2/
  ...
  subject_15/
```

For some subjects the climbing activities were recorded in several sessions (`acc_climbingdown_1_csv.zip`, `_2`, ...). The script reports those as missing. They are not used by the default four activities.

## Method

1. **Windowing.** Sensor files are read in sorted order so every column is the same sensor for every subject. Each activity's signal is cut into sliding windows of 50 samples with 25% overlap.
2. **Features.** For every window and every axis of every body position: mean, standard deviation, and the first 10% of the FFT magnitudes (`create_subjects_features.py`).
3. **Scaling.** Features are standardised with `StandardScaler`, fitted on the 14 training subjects only and then applied to the test subject.
4. **Evaluation.** Leave-one-subject-out cross-validation with 7 scikit-learn classifiers. Accuracy, macro F1 and a confusion matrix are saved for every subject and model (`main.py`).

## Project structure

| File | What it does |
|---|---|
| `prepare_dataset.py` | Unzips the original download into the `Dataset/` layout |
| `read_dataset.py` | Loads the raw CSVs per subject, activity and body position |
| `create_subjects_features.py` | Windows the signals and builds the feature table for each subject into `SubjectsFeatures/` |
| `main.py` | Trains and evaluates the classifiers, writes results and plots to `Output/` |

## Running it

Everything runs in Docker, so no local Python is needed.

```bash
docker build -t har .

# 1. Build features (writes SubjectsFeatures/)
docker run --rm -v "$PWD":/app -u "$(id -u):$(id -g)" har python create_subjects_features.py

# 2. Train and evaluate (writes Output/)
docker run --rm -v "$PWD":/app -u "$(id -u):$(id -g)" har python main.py
```

Both scripts run the 15 subjects in parallel on all CPU cores. Set `N_JOBS` at the top of each script to `-2` to leave one core free, or to a small number if you run out of memory.

**Stack:** Python 3.13, NumPy, pandas, scikit-learn, Matplotlib.

## Code style

The code is formatted and linted with [Ruff](https://docs.astral.sh/ruff/) (`ruff format` and `ruff check`), which also runs on every pull request.

## Versions

- **v2.0 (current):** the same method and the same results as v1.0, refactored. The copy-pasted blocks became loops, the features are computed with NumPy, and subjects run in parallel, so a full run takes about 11 minutes instead of 31. Activities, body parts and sensors are set at the top of `create_subjects_features.py`.
- **[v1.0](https://github.com/Fadymbt/HumanActivityRecognition/tree/v1.0):** the original code, with the evaluation bugs described above fixed.

## License

MIT, see [LICENSE](LICENSE).
