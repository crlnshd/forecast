import numpy as np
import pandas as pd

def forecast_and_invert(model, steps, exog_future, last_level):

    forecast = model.get_forecast(steps=steps, exog=exog_future)

    mean_diff = forecast.predicted_mean
    ci = forecast.conf_int()

    levels = [last_level]

    for diff in mean_diff:
        levels.append(levels[-1] * np.exp(diff))

    levels = levels[1:]

    lower = [last_level]
    upper = [last_level]

    for lo, up in zip(ci.iloc[:,0], ci.iloc[:,1]):
        lower.append(lower[-1] * np.exp(lo))
        upper.append(upper[-1] * np.exp(up))

    df = pd.DataFrame({
        "forecast": levels,
        "lower_ci": lower[1:],
        "upper_ci": upper[1:]
    }, index=exog_future.index)

    return df
