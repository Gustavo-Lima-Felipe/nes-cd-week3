from src.knn_vanilla import KNNVanilla
from src.knn_numpy import KNNNumpy

def test_knn():
    X_train = [[1, 1], [2, 2], [3, 3]]
    y_train = [0, 0, 1]

    X_test = [[1.5, 1.5]]

    knn_v = KNNVanilla(k=1)
    knn_v.fit(X_train, y_train)
    pred_v = knn_v.predict(X_test)

    knn_n = KNNNumpy(k=1)
    knn_n.fit(X_train, y_train)
    pred_n = knn_n.predict(X_test)

    assert pred_v[0] == pred_n[0]