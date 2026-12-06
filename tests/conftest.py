import numpy as np
import pytest


def anisotropic(n, d, seed=0, mean_norm=0.6, decay=0.97):
    """Vettori unitari con spettro decrescente e una direzione media marcata (come gli embedding reali)."""
    rng = np.random.default_rng(seed)
    scale = decay ** np.arange(d)
    Z = rng.standard_normal((n, d)) * scale
    mu = rng.standard_normal(d)
    mu *= mean_norm / np.linalg.norm(mu) * np.linalg.norm(Z, axis=1).mean() / np.sqrt(1 - mean_norm**2)
    X = Z + mu
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="session")
def data_small():
    X = anisotropic(6000, 64, seed=1)
    rng = np.random.default_rng(2)
    Q = X[rng.choice(len(X), 40, replace=False)] + 0.05 * rng.standard_normal((40, 64)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return X, Q.astype(np.float32)
