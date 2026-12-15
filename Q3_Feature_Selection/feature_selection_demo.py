"""Demonstrate filter, wrapper, and embedded feature selection.

Run from the project root:
    python Q3_Feature_Selection/feature_selection_demo.py
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE


def evaluate(name, selector, X_train, X_test, y_train, y_test, feature_names):
    selector.fit(X_train, y_train)
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, random_state=42)
    )
    model.fit(X_train_selected, y_train)
    predictions = model.predict(X_test_selected)

    selected_names = feature_names[selector.get_support()]
    print(f"\n{name}")
    print("-" * len(name))
    print(f"Number of selected features: {len(selected_names)}")
    print("Selected features:", ", ".join(selected_names))
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = np.asarray(data.feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    filter_selector = SelectKBest(score_func=f_classif, k=10)
    evaluate("1. Filter method: SelectKBest + ANOVA F-test",
             filter_selector, X_train, X_test, y_train, y_test, feature_names)

    wrapper_estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, random_state=42)
    )
    wrapper_selector = RFE(
        estimator=wrapper_estimator,
        n_features_to_select=10,
        step=1,
        importance_getter=lambda fitted_pipeline: fitted_pipeline[-1].coef_
    )
    evaluate("2. Wrapper method: Recursive Feature Elimination (RFE)",
             wrapper_selector, X_train, X_test, y_train, y_test, feature_names)

    forest = RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced"
    )
    embedded_selector = SelectFromModel(forest, threshold="mean")
    evaluate("3. Embedded/model-based method: Random Forest importance",
             embedded_selector, X_train, X_test, y_train, y_test, feature_names)


if __name__ == "__main__":
    main()
