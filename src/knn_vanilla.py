import math
from collections import Counter

class KNNVanilla:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def _distance(self, a, b):
        soma = 0
        for i in range(len(a)):
            soma += (a[i] - b[i]) ** 2
        return math.sqrt(soma)

    def predict(self, X):
        predictions = []

        for x in X:
            distances = []

            for i in range(len(self.X_train)):
                dist = self._distance(x, self.X_train[i])
                distances.append((dist, self.y_train[i]))

            distances.sort(key=lambda x: x[0])

            k_nearest = distances[:self.k]
            labels = [label for _, label in k_nearest]

            most_common = Counter(labels).most_common(1)[0][0]
            predictions.append(most_common)

        return predictions