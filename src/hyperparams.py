import numpy as np

from src.lstm import montar_lstm
from src.metrics import mae

GRID = [
    {"lstm_units": 32, "batch_size": 16},
    {"lstm_units": 50, "batch_size": 32},
    {"lstm_units": 64, "batch_size": 32},
]


def escolher_hiperparametros(x_train, y_train, x_val, y_val, lookback: int, epochs_busca: int):
    melhor_cfg = GRID[0]
    melhor_mae = float("inf")
    comparacao = []

    for cfg in GRID:
        model = montar_lstm(lookback, cfg["lstm_units"])
        model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=epochs_busca,
            batch_size=cfg["batch_size"],
            verbose=0,
        )
        pred = model.predict(x_val, verbose=0).flatten()
        erro = mae(y_val, pred)
        item = {
            "lstm_units": cfg["lstm_units"],
            "batch_size": cfg["batch_size"],
            "mae_validacao": round(erro, 6),
        }
        comparacao.append(item)
        if erro < melhor_mae:
            melhor_mae = erro
            melhor_cfg = cfg

    return melhor_cfg, comparacao
