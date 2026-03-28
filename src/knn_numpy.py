import numpy as np

class KNNNumpy:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict(self, X):
        X = np.array(X)

        # Broadcasting: (n_test, 1, d) - (1, n_train, d)
        diff = X[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]

        # Distância euclidiana
        distances = np.sqrt(np.sum(diff ** 2, axis=2))

        # Índices dos k menores
        k_indices = np.argsort(distances, axis=1)[:, :self.k]

        # Labels dos vizinhos
        k_labels = self.y_train[k_indices]

        # Votação
        predictions = []
        for row in k_labels:
            values, counts = np.unique(row, return_counts=True)
            predictions.append(values[np.argmax(counts)])

        return np.array(predictions)