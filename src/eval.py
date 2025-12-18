# src/eval.py
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(y_true, y_pred):
    """
    Обчислює основні метрики якості регресії.
    """
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    # Формуємо зручну таблицю з результатами
    metrics = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "R2"],
        "Value": [mae, rmse, r2]
    })

    return metrics


if __name__ == "__main__":
    # Тест: створимо штучні дані
    true_values = [100, 200, 300]
    predicted_values = [110, 190, 310]

    print("Тестові метрики:")
    print(evaluate(true_values, predicted_values))