"""t-SNE visualization of handwritten digits."""
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def main():
    data = load_digits()
    X, y = data.data, data.target

    X = X[:1000]
    y = y[:1000]
    X_scaled = StandardScaler().fit_transform(X)

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        max_iter=1000,
        random_state=42
    )
    X_embedded = tsne.fit_transform(X_scaled)

    print("Input shape:", X.shape)
    print("t-SNE embedding shape:", X_embedded.shape)

    plt.figure(figsize=(9, 7))
    scatter = plt.scatter(
        X_embedded[:, 0], X_embedded[:, 1],
        c=y, cmap="tab10", s=12, alpha=0.8
    )
    plt.xlabel("t-SNE dimension 1")
    plt.ylabel("t-SNE dimension 2")
    plt.title("t-SNE Visualization of Handwritten Digits")
    plt.colorbar(scatter, label="Digit label")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
