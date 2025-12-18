# src/train_rf.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from src.data import load_data
from src.features import preprocess
from src.eval import evaluate


def main():
    # 1. Створюємо папку для звітів
    os.makedirs("reports/tables", exist_ok=True)

    # 2. Завантаження та обробка
    df = load_data()
    df = preprocess(df)

    # 3. Визначаємо ціль (target)
    target = "Selling_Price" if "Selling_Price" in df.columns else "Price"
    X = df.drop(columns=[target])
    y = df[target]

    # 4. Розподіл на навчальну та тестову вибірки
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Навчання моделі
    # n_estimators=300 (кількість дерев), n_jobs=-1 (використовувати всі ядра процесора)
    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # 6. Прогноз
    y_pred = model.predict(X_test)

    # 7. Оцінка та збереження результатів
    metrics = evaluate(y_test, y_pred)
    metrics.to_csv("reports/tables/rf_metrics.csv", index=False)

    forecast = pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred})
    forecast.to_csv("reports/tables/rf_forecast.csv", index=False)

    print("RandomForest trained. Metrics:")
    print(metrics)


if __name__ == "__main__":
    main()