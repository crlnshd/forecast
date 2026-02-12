import numpy as np
from statsmodels.tsa.stattools import adfuller

def flatten(list_of_lists):
    return [x for row in list_of_lists for x in row]

def cumulative_from_index(index_series, base=100.0):
    current = base
    out = []
    for v in index_series:
        current *= (v/100.0)
        out.append(current)
    return np.array(out)

def make_stationary_logdiff(series, dropna=True):
    s = np.log(series)
    d = s.diff()
    if dropna:
        d = d.dropna()
    return d

def adf_test(series):
    result = adfuller(series.dropna(), autolag='AIC')
    return {"adf_stat": result[0], "pvalue": result[1], "usedlag": result[2], "nobs": result[3]}

def align_after_diff(Y_diff, X_diff):
    X_sync = X_diff.loc[Y_diff.index]
    return Y_diff, X_sync
