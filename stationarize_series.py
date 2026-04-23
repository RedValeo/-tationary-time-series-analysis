import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

DATA_DIR = "Series"
OUT_DIR = "transformed_series"
os.makedirs(OUT_DIR, exist_ok=True)

FILES = [
    "monthly-sales-of-company-x-jan-6.csv",
    "monthly-boston-armed-robberies-j.csv",
    "international-airline-passengers.csv",
    "mean-monthly-air-temperature-deg.csv",
    "weekly-closings-of-the-dowjones-.csv",
    "daily-total-female-births-in-cal.csv",
]

def parse_series(path):
    df = pd.read_csv(path)
    idx_col, value_col = df.columns[0], df.columns[1]

    if idx_col == "Week":
        index = pd.to_datetime(df[idx_col].astype(str) + "-1", format="%Y-W%W-%w")
    else:
        index = pd.to_datetime(df[idx_col])

    series = pd.Series(df[value_col].astype(float).values, index=index, name=value_col)
    return df, idx_col, value_col, series

def adf_test(series):
    series = pd.Series(series).dropna()
    stat, pvalue, lags, nobs, critical_values, icbest = adfuller(series, autolag="AIC")
    return {
        "adf_stat": stat,
        "pvalue": pvalue,
        "lags": lags,
        "nobs": nobs,
        "critical_values": critical_values,
    }

def transform_series(filename, series):
    if filename == "monthly-sales-of-company-x-jan-6.csv":
        transformed = np.log(series).diff()
        method = "Логарифмирование + дифференцирование (lag=1)"
    elif filename == "monthly-boston-armed-robberies-j.csv":
        transformed = series.diff()
        method = "Дифференцирование (lag=1)"
    elif filename == "international-airline-passengers.csv":
        transformed = np.log(series).diff(12).diff()
        method = "Логарифмирование + сезонное дифференцирование (lag=12) + дифференцирование (lag=1)"
    elif filename == "mean-monthly-air-temperature-deg.csv":
        transformed = series.diff(12)
        method = "Сезонное дифференцирование (lag=12)"
    elif filename == "weekly-closings-of-the-dowjones-.csv":
        transformed = series.diff()
        method = "Дифференцирование (lag=1)"
    elif filename == "daily-total-female-births-in-cal.csv":
        transformed = series.copy()
        method = "Преобразование не требуется"
    else:
        transformed = series.copy()
        method = "Не определено"
    return transformed, method

summary = []

for filename in FILES:
    path = os.path.join(DATA_DIR, filename)
    df, idx_col, value_col, series = parse_series(path)

    before = adf_test(series)
    transformed, method = transform_series(filename, series)
    after = adf_test(transformed.dropna())

    result_df = transformed.dropna().reset_index()
    result_df.columns = [idx_col, f"{value_col}_stationary"]
    result_df.to_csv(os.path.join(OUT_DIR, filename), index=False)

    summary.append({
        "Файл": filename,
        "ADF p-value (до)": round(before["pvalue"], 6),
        "Преобразование": method,
        "ADF p-value (после)": round(after["pvalue"], 6),
    })

    plt.figure(figsize=(12, 4))
    plt.plot(series.index, series.values)
    plt.title(f"Исходный ряд: {filename}")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 4))
    plt.plot(transformed.dropna().index, transformed.dropna().values)
    plt.title(f"Стационарный ряд: {filename}")
    plt.tight_layout()
    plt.show()

summary_df = pd.DataFrame(summary)
print(summary_df.to_string(index=False))
