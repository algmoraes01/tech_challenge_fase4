import pandas as pd
import yfinance as yf


def baixar_precos(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"Sem dados para {symbol} entre {start} e {end}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    df = df.reset_index()
    col_data = "Date" if "Date" in df.columns else df.columns[0]
    df[col_data] = pd.to_datetime(df[col_data])
    df = df.sort_values(col_data).reset_index(drop=True)
    return df


def serie_fechamento(df: pd.DataFrame) -> pd.Series:
    for nome in ("Close", "Adj Close"):
        if nome in df.columns:
            return df[nome].astype(float)
    raise KeyError("Coluna de fechamento não encontrada no dataset")
