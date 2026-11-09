
from sklearn.tree import DecisionTreeClassifier


def create_model():
    model = DecisionTreeClassifier(
        criterion="gini",
        class_weight="balanced",
        random_state=42
    )

    return model
