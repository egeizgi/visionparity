import numpy as np

def fit_line(x: np.ndarray, y: np.ndarray):
    x = x.astype(np.float64).ravel()
    y = y.astype(np.float64).ravel()
    if(x.min() == x.max() or y.min() == y.max()):
        return None
    scale, offset = np.polyfit(x, y, 1)
    x_predict = x * scale + offset
    error = np.abs(y - x_predict).mean() / y.std()

    return scale, offset, error