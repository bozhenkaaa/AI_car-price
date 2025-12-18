from dash import Dash, dcc, html
import plotly.graph_objects as go
import pandas as pd
import os

app = Dash(__name__)


def load_res(name):
    path = f"reports/tables/{name}_forecast.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def create_fig():
    fig = go.Figure()

    # Спробуємо завантажити дані хоча б однієї моделі
    df_baseline = load_res("baseline")
    df_rf = load_res("rf")
    df_xgb = load_res("xgb")

    # Визначаємо "Actual" (реальні ціни) з будь-якого наявного файлу
    actual_data = None
    if df_rf is not None:
        actual_data = df_rf["y_true"]
    elif df_xgb is not None:
        actual_data = df_xgb["y_true"]
    elif df_baseline is not None:
        actual_data = df_baseline["y_true"]

    if actual_data is not None:
        # Малюємо реальні ціни (перші 100 точок для чіткості)
        fig.add_trace(go.Scatter(y=actual_data[:100], name="Actual Price", line=dict(color='black', width=3)))

        # Додаємо лінію для кожної моделі, якщо вона є
        if df_baseline is not None:
            fig.add_trace(go.Scatter(y=df_baseline["y_pred"][:100], name="Baseline (Linear)"))
        if df_rf is not None:
            fig.add_trace(go.Scatter(y=df_rf["y_pred"][:100], name="Random Forest"))
        if df_xgb is not None:
            fig.add_trace(go.Scatter(y=df_xgb["y_pred"][:100], name="XGBoost"))

    fig.update_layout(
        title="Порівняння прогнозів моделей (Car Price Prediction)",
        xaxis_title="Індекс автомобіля (тестова вибірка)",
        yaxis_title="Ціна (Selling_Price)",
        template="plotly_white"
    )
    return fig


app.layout = html.Div([
    html.H1("Прогнозування вартості авто", style={'textAlign': 'center'}),
    html.Div([
        html.P("Цей дашборд порівнює реальні ціни на автомобілі з прогнозами трьох різних моделей ML.")
    ], style={'padding': '20px'}),
    dcc.Graph(figure=create_fig()),
])

if __name__ == "__main__":
    app.run(debug=True)