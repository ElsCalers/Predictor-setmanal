import pandas as pd
import yfinance as yf

from src.github_storage import (
    save_dataframe,
    load_dataframe
)


def normalize_market_data(df):

    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index.name = "Date"

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    df = df.dropna(
        subset=["Close"]
    )

    return df


def download_data(
    ticker,
    start_date,
    end_date
):

    ticker = ticker.strip().upper()

    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False
    )

    if df.empty:

        raise ValueError(
            f"No se encontraron datos para {ticker}"
        )

    df = normalize_market_data(df)

    save_dataframe(
        df,
        f"{ticker}.csv"
    )

    return df


def load_data(ticker):

    ticker = ticker.strip().upper()

    df = load_dataframe(
        f"{ticker}.csv"
    )

    return normalize_market_data(df)
