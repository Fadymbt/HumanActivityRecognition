# Human Activity Recognition

Classifies what a person is doing (running, sitting, standing, walking) from body-worn accelerometer data, and measures how well seven classic machine learning models generalise to **people they have never seen**.

<!-- TODO: one line on context, e.g. "University project for <course>, <year>" or "Bachelor thesis, <university>, <year>". Say if it was a team project and what your part was. -->

## Results

Leave-one-subject-out evaluation over 15 subjects: each model is trained on 14 people and tested on the remaining one, 15 times. Mean ± standard deviation across subjects:

| Classifier | Accuracy (%) | F1 macro (%) |
|---|---|---|
| K-Nearest Neighbours | **97.68 ± 6.41** | **97.15 ± 8.42** |
| Random Forest | 97.52 ± 6.81 | 96.98 ± 8.84 |
| SVM (SVC) | 96.33 ± 8.81 | 95.46 ± 11.15 |
| MLP | 96.30 ± 8.75 | 95.30 ± 11.40 |
| Gaussian Naive Bayes | 94.01 ± 7.49 | 93.37 ± 9.36 |
| Decision Tree | 87.07 ± 22.57 | 85.50 ± 24.39 |
| AdaBoost (Decision Tree) | 84.22 ± 26.33 | 82.60 ± 28.77 |

**Takeaways**

- KNN and Random Forest reach about 97.6% accuracy on unseen people.
- Four activities that differ strongly in motion and posture, with six sensor positions, make this an easier setup than the full 8-activity task.
- Single decision trees and AdaBoost score lower and vary a lot from person to person (std above 20 points). They overfit to how individual subjects move.
- Per-subject numbers are in `Output/results.csv` and the table above is `Output/summary.csv` after a run.

<!-- Add 2-3 confusion matrices here, e.g.:
<p float="left">
  <img src="docs/confusion_knn.jpg" width="32%" />
  <img src="docs/confusion_rfc.jpg" width="32%" />
  <img src="docs/confusion_adadtree.jpg" width="32%" />
</p>
-->

## Dataset

[RealWorld HAR (2016)](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld) from the University of Mannheim: 15 subjects wearing sensors on 7 body positions while doing 8 activities.

This project uses:

- **Sensor:** accelerometer only
- **Body positions:** shin, waist, thigh, head, chest, upper arm
- **Activities:** running, sitting, standing, walking

The dataset is not included in this repository. Download it and unpack the accelerometer CSVs so the folder looks like this:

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

## Method

1. **Windowing.** Each signal is cut into sliding windows of 50 samples with 25% overlap (`sliding_window.py`).
2. **Features.** For every window and every axis of every body position: mean, standard deviation, and the first 10% of the FFT magnitudes (`create_subjects_features.py`).
3. **Scaling.** Features are standardised per subject with `StandardScaler`, so each person's data is centred on their own average. This uses no labels, but it does use the test subject's own unlabelled statistics.
4. **Evaluation.** Leave-one-subject-out cross-validation with 7 scikit-learn classifiers. Accuracy, macro F1 and a confusion matrix are saved for every subject and model (`main.py`).

## Project structure

| File | What it does |
|---|---|
| `read_dataset.py` | Loads the raw CSVs per subject, activity and body position |
| `sliding_window.py` | Splits signals into overlapping windows |
| `create_subjects_features.py` | Builds the feature table for each subject into `SubjectsFeatures/` |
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

The full evaluation takes about 14 minutes on a laptop.

**Stack:** Python 3.13, NumPy, pandas, scikit-learn, Matplotlib.

## License

MIT, see [LICENSE](LICENSE).
