"""Support Vector Machine candidate.

An exact RBF-kernel SVC needs O(n^2) time and is far too slow on about 100k rows.
Instead the RBF kernel is approximated with the Nystroem method and a linear SVM
(LinearSVC) is trained on the approximated feature space. This keeps the kernel
(non-linear) behaviour of an SVM at a practical training cost.
"""
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.models.common import make_scaling


def create_model():
    return Pipeline([
        ("preprocess", make_scaling()),
        ("kernel", Nystroem(kernel="rbf", gamma=0.05, n_components=200, random_state=42)),
        ("classifier", LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=42)),
    ])
