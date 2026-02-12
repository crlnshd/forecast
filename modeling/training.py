from statsmodels.tsa.statespace.sarimax import SARIMAX

def train_sarimax(y, X, order, seasonal_order):
    model = SARIMAX(
        y,
        exog=X,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    return model.fit()