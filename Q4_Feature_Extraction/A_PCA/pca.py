"""PCA demonstration: reduce 30 numerical features to 2 components."""
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    X_reduced = pca.fit_transform(X_scaled)

    print("Original shape:", X.shape)
    print("Reduced shape:", X_reduced.shape)
    print("Explained variance ratio:", pca.explained_variance_ratio_)
    print("Total variance retained by 2 components:",
          f"{pca.explained_variance_ratio_.sum():.4f}")

    plt.figure(figsize=(8, 6))
    for class_value, label in enumerate(data.target_names):
        mask = y == class_value
        plt.scatter(X_reduced[mask, 0], X_reduced[mask, 1],
                    label=label, alpha=0.7)
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("PCA: Breast Cancer Dataset")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
