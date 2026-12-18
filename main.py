import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


NUMBER_OF_SUBJECTS = 15

# Run all CPU cores, or set to -2 to leave one core free
# set it to 1 to run on a single core
N_JOBS = -1

# Name -> (plot title, model)
CLASSIFIERS = {
    "KNN": ("K Nearest Neighbor for subject ", KNeighborsClassifier(n_neighbors=16)),
    "SVC": ("Support Vector Machine for subject ", make_pipeline(StandardScaler(), SVC(gamma="auto"))),
    "DTree": ("Decision Tree for subject ", DecisionTreeClassifier(random_state=0)),
    "AdaDTree": (
        "Adaboost Decision Tree for subject ",
        AdaBoostClassifier(DecisionTreeClassifier(random_state=0), n_estimators=50, random_state=0),
    ),
    "GNB": ("Gaussian Naive Bayes for subject ", GaussianNB()),
    "RFC": ("Random Forest Classifier for subject ", RandomForestClassifier(max_depth=6, random_state=0)),
    "MLP": (
        "Multilayer Perceptron for subject ",
        MLPClassifier(
            hidden_layer_sizes=(100, 80, 60, 40, 20, 10), max_iter=1000, activation="identity", random_state=0
        ),
    ),
}


def get_function_duration(start_time):
    end = time.time()
    hours, rem = divmod(end - start_time, 3600)
    minutes, seconds = divmod(rem, 60)
    print("{:0>2}:{:0>2}:{:05.2f}".format(int(hours), int(minutes), seconds), "\n")


def get_accuracy(y, y_pred, algorithm_name):
    f1_macro = (
        "f1 score macro "
        + algorithm_name
        + " = "
        + str(round(f1_score(y, y_pred, average="macro") * 100, 4))
        + "%"
    )
    f1_micro = (
        "f1 score micro "
        + algorithm_name
        + " = "
        + str(round(f1_score(y, y_pred, average="micro") * 100, 4))
        + "%"
    )
    acc = "accuracy " + algorithm_name + " = " + str(round(accuracy_score(y, y_pred) * 100, 4)) + "%"
    return f1_macro + "\n" + f1_micro + "\n" + acc


def generate_confusion_matrix(algorithm, x, y, title, index, acc):
    ConfusionMatrixDisplay.from_estimator(algorithm, x, y)
    plt.title(title + str(index + 1))
    plt.xticks(rotation=90)
    plt.xlabel("Predicted label\n" + acc)
    plt.tight_layout()
    folder = "Output/Subject_" + str(index + 1)
    os.makedirs(folder, exist_ok=True)
    plt.savefig(folder + "/" + title + str(index + 1) + ".jpg")
    # Free memory
    plt.close()


def get_subject(subject_number):
    x = pd.read_csv("SubjectsFeatures/subject_" + str(subject_number) + "_x.csv")
    y = pd.read_csv("SubjectsFeatures/subject_" + str(subject_number) + "_y.csv")
    return [x.to_numpy(), y.to_numpy().ravel()]


def split_leave_one_out(all_subjects, test_index):
    x_train = np.concatenate([subject[0] for j, subject in enumerate(all_subjects) if j != test_index])
    y_train = np.concatenate([subject[1] for j, subject in enumerate(all_subjects) if j != test_index])
    x_test, y_test = all_subjects[test_index]

    # Shuffle the training data
    x_train, _, y_train, _ = train_test_split(x_train, y_train, test_size=0.01, random_state=42)

    # Scale using the training subjects only
    scaler = StandardScaler().fit(x_train)
    return scaler.transform(x_train), y_train, scaler.transform(x_test), y_test


def evaluate_subject(all_subjects, i):
    # Train on every other subject, test on subject i
    start = time.time()
    x_train, y_train, x_test, y_test = split_leave_one_out(all_subjects, i)

    results = []
    for name, (title, template) in CLASSIFIERS.items():
        model = clone(template)
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        results.append(
            {
                "subject": i + 1,
                "classifier": name,
                "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
                "f1_macro": round(f1_score(y_test, y_pred, average="macro") * 100, 2),
            }
        )
        generate_confusion_matrix(model, x_test, y_test, title, i, get_accuracy(y_test, y_pred, name))
        print("subject", i + 1, name, "accuracy", results[-1]["accuracy"], "%")

    print("subject", i + 1, "done in:")
    get_function_duration(start)
    return results


def main():
    all_subjects_time = time.time()
    all_subjects = [get_subject(i) for i in range(NUMBER_OF_SUBJECTS)]

    # One process per left-out subject, on all CPU cores
    per_subject = Parallel(n_jobs=N_JOBS)(
        delayed(evaluate_subject)(all_subjects, i) for i in range(NUMBER_OF_SUBJECTS)
    )
    results = [row for subject_results in per_subject for row in subject_results]

    # Save the results and the average per classifier
    os.makedirs("Output", exist_ok=True)
    results = pd.DataFrame(results)
    results.to_csv("Output/results.csv", index=False)
    summary = (
        results.groupby("classifier")[["accuracy", "f1_macro"]]
        .agg(["mean", "std"])
        .round(2)
        .sort_values(("accuracy", "mean"), ascending=False)
    )
    summary.to_csv("Output/summary.csv")
    print("\nAverage over all subjects (leave-one-subject-out):")
    print(summary.to_string())

    print("Full Execution time: ")
    get_function_duration(all_subjects_time)


if __name__ == "__main__":
    main()
