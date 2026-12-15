"""UMAP visualization of handwritten digits.

Install umap-learn with: pip install umap-learn
"""
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
import umap


def main():
    data = load_digits()
    X, y = data.data, data.target
    X_scaled = StandardScaler().fit_transform(X)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=42
    )
    X_embedded = reducer.fit_transform(X_scaled)

    print("Input shape:", X.shape)
    print("UMAP embedding shape:", X_embedded.shape)

    plt.figure(figsize=(9, 7))
    scatter = plt.scatter(
        X_embedded[:, 0], X_embedded[:, 1],
        c=y, cmap="tab10", s=12, alpha=0.8
    )
    plt.xlabel("UMAP dimension 1")
    plt.ylabel("UMAP dimension 2")
    plt.title("UMAP Visualization of Handwritten Digits")
    plt.colorbar(scatter, label="Digit label")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
