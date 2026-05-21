import numpy as np
from sklearn.preprocessing import MinMaxScaler


def criar_sequencias(valores: np.ndarray, lookback: int):
    x, y = [], []
    for i in range(lookback, len(valores)):
        x.append(valores[i - lookback : i, 0])
        y.append(valores[i, 0])
    return np.array(x), np.array(y)


def dividir_treino_teste(x: np.ndarray, y: np.ndarray, ratio: float):
    corte = int(len(x) * ratio)
    return x[:corte], x[corte:], y[:corte], y[corte:]


def preparar_dados(serie, lookback: int, train_ratio: float):
    scaler = MinMaxScaler(feature_range=(0, 1))
    valores = scaler.fit_transform(serie.values.reshape(-1, 1))

    x, y = criar_sequencias(valores, lookback)
    x = x.reshape(x.shape[0], x.shape[1], 1)

    x_train, x_test, y_train, y_test = dividir_treino_teste(x, y, train_ratio)
    return x_train, x_test, y_train, y_test, scaler
