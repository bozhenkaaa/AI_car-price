# src/features.py
import pandas as pd


def preprocess(df: pd.DataFrame):
    df = df.copy()

    # 1. Видаляємо назву авто (вона зазвичай перша і текстова)
    # Якщо колонка називається Car_Name або Name - видаляємо
    cols_to_drop = ['Car_Name', 'name', 'Name']
    for c in cols_to_drop:
        if c in df.columns:
            df.drop(c, axis=1, inplace=True)

    # 2. Перетворюємо Рік на Вік
    for c in ['Year', 'year']:
        if c in df.columns:
            df['Age'] = 2025 - df[c]
            df.drop(c, axis=1, inplace=True)

    # 3. МАГІЯ: Знаходимо ВСІ текстові колонки (Fuel_Type, Seller_Type і т.д.)
    # і перетворюємо їх на числа через get_dummies
    text_cols = df.select_dtypes(include=['object']).columns.tolist()

    # Видаляємо цільову зміну зі списку для обробки, якщо вона раптом там є
    if 'Selling_Price' in text_cols:
        text_cols.remove('Selling_Price')

    df = pd.get_dummies(df, columns=text_cols, drop_first=True)

    # 4. Заповнюємо пропуски нулями
    df = df.fillna(0)

    return df