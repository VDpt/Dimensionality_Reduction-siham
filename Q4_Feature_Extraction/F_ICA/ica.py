"""FastICA demonstration: recover independent sources from mixtures."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import FastICA


def main():
    rng = np.random.default_rng(42)
    n_samples = 2000
    time = np.linspace(0, 8, n_samples)

    source_1 = np.sign(np.sin(2 * time))
    source_2 = np.sin(3 * time)
    S = np.c_[source_1, source_2]
    S = (S - S.mean(axis=0)) / S.std(axis=0)

    mixing_matrix = np.array([[1.0, 0.5], [0.4, 1.0]])
    X = S @ mixing_matrix.T

    ica = FastICA(
        n_components=2,
        whiten="unit-variance",
        max_iter=1000,
        random_state=42
    )
    S_recovered = ica.fit_transform(X)

    print("Original source shape:", S.shape)
    print("Observed mixture shape:", X.shape)
    print("Recovered component shape:", S_recovered.shape)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(time, S[:, 0], label="Source 1")
    axes[0].plot(time, S[:, 1], label="Source 2", alpha=0.8)
    axes[0].set_title("Original Independent Sources")
    axes[0].legend()

    axes[1].plot(time, X[:, 0], label="Mixture 1")
    axes[1].plot(time, X[:, 1], label="Mixture 2", alpha=0.8)
    axes[1].set_title("Observed Mixtures")
    axes[1].legend()

    axes[2].plot(time, S_recovered[:, 0], label="Recovered component 1")
    axes[2].plot(time, S_recovered[:, 1], label="Recovered component 2", alpha=0.8)
    axes[2].set_title("ICA-Recovered Components")
    axes[2].legend()

    axes[2].set_xlabel("Time")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
