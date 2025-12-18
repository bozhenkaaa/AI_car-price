# src/data.py
import pandas as pd
import os


def load_data():
    """
    Автоматично знаходить шлях до датасету car_data.csv та завантажує його.
    """
    # 1. Визначаємо шлях до поточної папки (src/)
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 2. Піднімаємося на рівень вище до кореня проєкту та заходимо в папку data/
    # Це дозволяє коду працювати, навіть якщо ви запускаєте його з різних папок
    path = os.path.join(current_dir, "..", "data", "car_data.csv")

    # Перевірка, чи файл дійсно існує
    if not os.path.exists(path):
        print(f"Помилка: Файл не знайдено за шляхом: {os.path.abspath(path)}")
        print("Переконайтеся, що ви створили папку 'data' і поклали туди файл 'car_price.csv'.")
        return None

    # 3. Завантаження даних
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    # Тестовий запуск: перевіряємо, чи бачить скрипт наші дані
    data = load_data()
    if data is not None:
        print("Дані успішно завантажено!")
        print(f"Кількість рядків: {data.shape[0]}")
        print(f"Кількість колонок: {data.shape[1]}")
        print("\nПерші 5 записів:")
        print(data.head())