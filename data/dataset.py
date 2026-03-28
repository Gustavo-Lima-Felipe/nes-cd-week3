import numpy as np

def generate_data(n_samples=1000, n_features=5, n_classes=2):
    X = np.random.rand(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)
    return X, y

def train_test_split(X, y, test_size=0.2):
    n_test = int(len(X) * test_size)

    return (
        X[:-n_test], X[-n_test:],
        y[:-n_test], y[-n_test:]
    )