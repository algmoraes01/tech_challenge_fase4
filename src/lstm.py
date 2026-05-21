from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.models import Sequential


def montar_lstm(lookback: int, units: int = 50) -> Sequential:
    model = Sequential(
        [
            LSTM(units, return_sequences=True, input_shape=(lookback, 1)),
            LSTM(units, return_sequences=False),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model
