
import numpy as np
def moving_average_window_size(data, window_size):
    """Calculate the moving average of a list with a given window size."""

    moving_averages = []
    for i in range(len(data) - window_size + 1):
        window = data[i:i + window_size]
        window_average = sum(window) / window_size
        moving_averages.append(window_average)

    return moving_averages

def cumulative_moving_average(data):
    """Calculate the cumulative moving average of a list."""

    cumulative_averages = []
    cumulative_sum = 0
    for i, value in enumerate(data):
        cumulative_sum += value
        cumulative_averages.append(cumulative_sum / (i + 1))

    return cumulative_averages

def window_relative_improvement(data, window_size):
    """Calculate the relative improvement within the moving average window."""

    relative_improvements = []
    win_rel = np.full(len(data), np.nan)

    for k in range(window_size, len(data)):
        win_rel[k] = abs(data[k] - data[k - window_size]) / abs(data[k - window_size])

    return win_rel[window_size:]