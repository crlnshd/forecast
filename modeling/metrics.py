import numpy as np

def compute_metrics(actual, forecast):
    actual = np.array(actual)
    forecast = np.array(forecast)

    rmse = np.sqrt(np.mean((actual - forecast)**2))

    mape = np.mean(np.abs((actual - forecast) / actual)) * 100

    return {
        "RMSE": float(rmse),
        "MAPE": float(mape)
    }