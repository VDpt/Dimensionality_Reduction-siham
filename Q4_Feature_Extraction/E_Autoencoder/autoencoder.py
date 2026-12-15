"""A small neural-network autoencoder using scikit-learn MLPRegressor.

The network learns X -> compressed hidden layer -> reconstructed X.
The hidden-layer activations are the lower-dimensional representation.
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


def main():
    X, _ = make_classification(
        n_samples=1200,
        n_features=20,
        n_informative=12,
        n_redundant=4,
        n_repeated=0,
        n_classes=2,
        random_state=42
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    autoencoder = MLPRegressor(
        hidden_layer_sizes=(8,),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42
    )
    autoencoder.fit(X_scaled, X_scaled)

    weights, biases = autoencoder.coefs_, autoencoder.intercepts_
    compressed = np.maximum(0, X_scaled @ weights[0] + biases[0])
    reconstructed = autoencoder.predict(X_scaled)

    print("Original shape:", X_scaled.shape)
    print("Compressed shape:", compressed.shape)
    print("Reconstructed shape:", reconstructed.shape)
    print("Reconstruction MSE:",
          f"{mean_squared_error(X_scaled, reconstructed):.6f}")


if __name__ == "__main__":
    main()
