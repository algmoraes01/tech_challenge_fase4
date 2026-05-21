import json
from pathlib import Path

import joblib
import numpy as np
from tensorflow.keras.models import load_model

import config


def carregar_artifacts():
    if not config.MODEL_PATH.exists() or not config.SCALER_PATH.exists():
        raise FileNotFoundError(
            "Modelo não encontrado. Execute: python train.py"
        )
    model = load_model(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    meta = {}
    if config.META_PATH.exists():
        meta = json.loads(config.META_PATH.read_text(encoding="utf-8"))
    return model, scaler, meta


def prever_proximos(scaler, model, precos: list[float], lookback: int) -> float:
    if len(precos) < lookback:
        raise ValueError(f"Informe pelo menos {lookback} preços de fechamento")

    janela = np.array(precos[-lookback:], dtype=float).reshape(-1, 1)
    escala = scaler.transform(janela)
    entrada = escala.reshape(1, lookback, 1)
    saida = model.predict(entrada, verbose=0)
    valor = scaler.inverse_transform(saida)[0][0]
    return float(valor)


def prever_fechamentos_futuros(
    scaler, model, precos: list[float], lookback: int, dias: int = 1
) -> list[float]:
    if dias < 1:
        raise ValueError("dias_previsao deve ser >= 1")

    historico = list(precos)
    saidas = []
    for _ in range(dias):
        valor = prever_proximos(scaler, model, historico, lookback)
        saidas.append(round(valor, 4))
        historico.append(valor)
    return saidas
