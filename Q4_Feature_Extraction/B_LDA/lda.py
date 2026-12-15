"""LDA demonstration using the labelled Iris dataset."""
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def main():
    data = load_iris()
    X, y = data.data, data.target

    lda = make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(n_components=2)
    )
    X_reduced = lda.fit_transform(X, y)

    print("Original shape:", X.shape)
    print("Reduced shape:", X_reduced.shape)
    print("Maximum possible LDA components:", len(data.target_names) - 1)

    plt.figure(figsize=(8, 6))
    for class_value, label in enumerate(data.target_names):
        mask = y == class_value
        plt.scatter(X_reduced[mask, 0], X_reduced[mask, 1],
                    label=label, alpha=0.7)
    plt.xlabel("Linear Discriminant 1")
    plt.ylabel("Linear Discriminant 2")
    plt.title("LDA: Iris Dataset")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
