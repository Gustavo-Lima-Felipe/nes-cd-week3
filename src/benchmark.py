import sys
import os

sys.path.append(os.path.abspath(".."))

from src.knn_vanilla import KNNVanilla
from src.knn_numpy import KNNNumpy
from data.dataset import generate_data, train_test_split

import time

# Gerar dados
X, y = generate_data(2000, 5)
X_train, X_test, y_train, y_test = train_test_split(X, y)

# ===== VANILLA =====
knn_v = KNNVanilla(k=3)

start = time.time()
knn_v.fit(X_train.tolist(), y_train.tolist())
vanilla_fit_time = time.time() - start

start = time.time()
knn_v.predict(X_test.tolist())
vanilla_predict_time = time.time() - start

# ===== NUMPY =====
knn_n = KNNNumpy(k=3)

start = time.time()
knn_n.fit(X_train, y_train)
numpy_fit_time = time.time() - start

start = time.time()
knn_n.predict(X_test)
numpy_predict_time = time.time() - start

# Salvar resultados
with open("../results/benchmark_results.txt", "w") as f:
    f.write(f"Vanilla Fit: {vanilla_fit_time:.6f}s\n")
    f.write(f"Vanilla Predict: {vanilla_predict_time:.6f}s\n")
    f.write(f"NumPy Fit: {numpy_fit_time:.6f}s\n")
    f.write(f"NumPy Predict: {numpy_predict_time:.6f}s\n")

print("Benchmark concluído!")