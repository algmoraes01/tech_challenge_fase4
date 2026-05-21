import json

import joblib
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping

import config
from src.data_loader import baixar_precos, serie_fechamento
from src.hyperparams import escolher_hiperparametros
from src.lstm import montar_lstm
from src.metrics import calcular_metricas
from src.preprocess import preparar_dados

VAL_TUNING_RATIO = 0.15
EPOCHS_BUSCA = 12


def _split_validacao_tuning(x_train, y_train, ratio: float):
    corte = int(len(x_train) * (1 - ratio))
    return (
        x_train[:corte],
        x_train[corte:],
        y_train[:corte],
        y_train[corte:],
    )


def main():
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Baixando {config.SYMBOL}...")
    df = baixar_precos(config.SYMBOL, config.START_DATE, config.END_DATE)
    df.to_csv(config.ARTIFACTS_DIR / "dados_coletados.csv", index=False)
    fechamento = serie_fechamento(df)

    x_train, x_test, y_train, y_test, scaler = preparar_dados(
        fechamento, config.LOOKBACK, config.TRAIN_RATIO
    )

    x_fit, x_val, y_fit, y_val = _split_validacao_tuning(
        x_train, y_train, VAL_TUNING_RATIO
    )

    print("Ajuste de hiperparâmetros (grid em lstm_units e batch_size)...")
    melhor, comparacao = escolher_hiperparametros(
        x_fit, y_fit, x_val, y_val, config.LOOKBACK, EPOCHS_BUSCA
    )
    print("Melhor configuração:", melhor)
    print("Comparação:", comparacao)

    model = montar_lstm(config.LOOKBACK, melhor["lstm_units"])
    early = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

    print("Treinamento final com hiperparâmetros escolhidos...")
    historico = model.fit(
        x_train,
        y_train,
        epochs=config.EPOCHS,
        batch_size=melhor["batch_size"],
        validation_split=0.1,
        callbacks=[early],
        verbose=1,
    )

    pred = model.predict(x_test, verbose=0)
    y_real = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_prev = scaler.inverse_transform(pred).flatten()
    metricas_teste = calcular_metricas(y_real, y_prev)

    pred_val = model.predict(x_val, verbose=0)
    y_val_real = scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()
    y_val_prev = scaler.inverse_transform(pred_val).flatten()
    metricas_validacao = calcular_metricas(y_val_real, y_val_prev)

    print("Métricas validação:", metricas_validacao)
    print("Métricas teste:", metricas_teste)

    model.save(config.MODEL_PATH)
    joblib.dump(scaler, config.SCALER_PATH)

    meta = {
        "symbol": config.SYMBOL,
        "start_date": config.START_DATE,
        "end_date": config.END_DATE,
        "lookback": config.LOOKBACK,
        "train_ratio": config.TRAIN_RATIO,
        "hiperparametros_escolhidos": melhor,
        "comparacao_hiperparametros": comparacao,
        "epochs_treino_final": len(historico.history.get("loss", [])),
        "metricas_validacao": metricas_validacao,
        "metricas_teste": metricas_teste,
    }
    config.META_PATH.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Modelo salvo em {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
