
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def create_model():

    model = Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LinearSVC(
            class_weight="balanced",
            max_iter=5000,
            random_state=42
        ))
    ])

    return model
