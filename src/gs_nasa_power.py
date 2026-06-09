from __future__ import annotations

import json
import textwrap
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as PdfImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
REPORT_PATH = ROOT / "outputs" / "relatorio_gs_nasa_power.pdf"

START_DATE = "20190101"
END_DATE = "20241231"
PARAMETERS = [
    "ALLSKY_SFC_SW_DWN",
    "CLRSKY_SFC_SW_DWN",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR",
    "WS10M",
]

CITIES = [
    {"city": "Sao Paulo", "lat": -23.5505, "lon": -46.6333},
    {"city": "Brasilia", "lat": -15.7939, "lon": -47.8828},
    {"city": "Fortaleza", "lat": -3.7319, "lon": -38.5267},
    {"city": "Porto Alegre", "lat": -30.0346, "lon": -51.2177},
]

PARAMETER_NAMES = {
    "ALLSKY_SFC_SW_DWN": "Irradiancia solar diaria em todo ceu (kWh/m2/dia)",
    "CLRSKY_SFC_SW_DWN": "Irradiancia solar diaria em ceu claro (kWh/m2/dia)",
    "T2M": "Temperatura media a 2 metros (C)",
    "T2M_MAX": "Temperatura maxima a 2 metros (C)",
    "T2M_MIN": "Temperatura minima a 2 metros (C)",
    "RH2M": "Umidade relativa a 2 metros (%)",
    "PRECTOTCORR": "Precipitacao corrigida (mm/dia)",
    "WS10M": "Velocidade do vento a 10 metros (m/s)",
}

PALETTE = {
    "navy": (28, 43, 64),
    "teal": (18, 126, 124),
    "green": (87, 150, 89),
    "amber": (229, 161, 50),
    "red": (193, 83, 70),
    "gray": (102, 112, 128),
    "light": (245, 247, 250),
    "grid": (215, 221, 230),
}


def ensure_dirs() -> None:
    for path in (DATA_RAW, DATA_PROCESSED, FIGURES, REPORT_PATH.parent):
        path.mkdir(parents=True, exist_ok=True)


def nasa_power_url(city: dict[str, float | str]) -> str:
    query = {
        "parameters": ",".join(PARAMETERS),
        "community": "RE",
        "longitude": city["lon"],
        "latitude": city["lat"],
        "start": START_DATE,
        "end": END_DATE,
        "format": "JSON",
        "time-standard": "LST",
    }
    return "https://power.larc.nasa.gov/api/temporal/daily/point?" + urllib.parse.urlencode(query)


def fetch_city(city: dict[str, float | str]) -> pd.DataFrame:
    raw_path = DATA_RAW / f"nasa_power_{city['city'].lower().replace(' ', '_')}.json"
    if raw_path.exists():
        content = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        request = urllib.request.Request(
            nasa_power_url(city),
            headers={"User-Agent": "FIAP-GS-NASA-POWER/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            content = json.loads(response.read().decode("utf-8"))
        raw_path.write_text(json.dumps(content, indent=2), encoding="utf-8")

    parameter_data = content["properties"]["parameter"]
    frame = pd.DataFrame(parameter_data)
    frame.index = pd.to_datetime(frame.index, format="%Y%m%d")
    frame.index.name = "date"
    frame = frame.reset_index()
    frame.insert(1, "city", city["city"])
    frame.insert(2, "latitude", city["lat"])
    frame.insert(3, "longitude", city["lon"])
    return frame


def load_dataset() -> pd.DataFrame:
    frames = [fetch_city(city) for city in CITIES]
    df = pd.concat(frames, ignore_index=True)
    for column in PARAMETERS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df.loc[df[column] <= -900, column] = np.nan
    return df


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["year"] = result["date"].dt.year
    result["month"] = result["date"].dt.month
    result["day_of_year"] = result["date"].dt.dayofyear
    result["season_sin"] = np.sin(2 * np.pi * result["day_of_year"] / 365.25)
    result["season_cos"] = np.cos(2 * np.pi * result["day_of_year"] / 365.25)
    result["thermal_range"] = result["T2M_MAX"] - result["T2M_MIN"]
    result["clear_sky_index"] = result["ALLSKY_SFC_SW_DWN"] / result["CLRSKY_SFC_SW_DWN"]
    result["clear_sky_index"] = result["clear_sky_index"].clip(0, 1.4)
    result["estimated_pv_kwh_m2_day"] = result["ALLSKY_SFC_SW_DWN"] * 0.20
    return result.dropna(subset=PARAMETERS + ["clear_sky_index", "thermal_range"])


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    feature_df = df[
        [
            "city",
            "month",
            "day_of_year",
            "season_sin",
            "season_cos",
            "CLRSKY_SFC_SW_DWN",
            "T2M",
            "T2M_MAX",
            "T2M_MIN",
            "RH2M",
            "PRECTOTCORR",
            "WS10M",
        ]
    ].copy()
    feature_df = pd.get_dummies(feature_df, columns=["city"], drop_first=True, dtype=float)
    feature_names = list(feature_df.columns)
    return feature_df.astype(float), feature_names


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


def metric_row(model: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | str]:
    return {
        "modelo": model,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2": r2(y_true, y_pred),
    }


def baseline_predictions(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    lookup = train.groupby(["city", "month"])["ALLSKY_SFC_SW_DWN"].mean()
    global_mean = float(train["ALLSKY_SFC_SW_DWN"].mean())
    predictions = []
    for _, row in test.iterrows():
        predictions.append(float(lookup.get((row["city"], row["month"]), global_mean)))
    return np.array(predictions)


def run_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["year"] <= 2023].copy()
    test = df[df["year"] == 2024].copy()
    x_all, feature_names = prepare_features(df)
    x_train = x_all.loc[train.index].to_numpy()
    x_test = x_all.loc[test.index].to_numpy()
    y_train = train["ALLSKY_SFC_SW_DWN"].to_numpy()
    y_test = test["ALLSKY_SFC_SW_DWN"].to_numpy()

    baseline = baseline_predictions(train, test)
    linear = LinearRegression().fit(x_train, y_train)
    linear_pred = linear.predict(x_test)
    forest = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    ).fit(x_train, y_train)
    forest_pred = forest.predict(x_test)

    metrics = pd.DataFrame(
        [
            metric_row("Baseline media mensal por cidade", y_test, baseline),
            metric_row("Regressao linear", y_test, linear_pred),
            metric_row("Random forest (scikit-learn)", y_test, forest_pred),
        ]
    )
    test_predictions = test[["date", "city", "ALLSKY_SFC_SW_DWN"]].copy()
    test_predictions["baseline"] = baseline
    test_predictions["linear_regression"] = linear_pred
    test_predictions["random_forest"] = forest_pred

    linear_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": linear.coef_,
        }
    )
    forest_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": forest.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importances = forest_importance.merge(
        linear_importance[linear_importance["feature"] != "intercept"], on="feature", how="left"
    )
    return metrics, test_predictions, importances


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def draw_axes(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, y_label: str) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle((0, 0, 1200, 760), fill="white")
    draw.text((60, 36), title, fill=PALETTE["navy"], font=get_font(32, True))
    draw.line((x0, y1, x1, y1), fill=PALETTE["gray"], width=2)
    draw.line((x0, y0, x0, y1), fill=PALETTE["gray"], width=2)
    draw.text((20, y0), y_label, fill=PALETTE["gray"], font=get_font(18))


def save_monthly_line_chart(monthly: pd.DataFrame, path: Path) -> None:
    image = Image.new("RGB", (1200, 760), "white")
    draw = ImageDraw.Draw(image)
    box = (110, 120, 1110, 640)
    draw_axes(draw, box, "Sazonalidade da irradiancia solar por cidade", "kWh/m2/dia")
    x0, y0, x1, y1 = box
    ymin = float(monthly["ALLSKY_SFC_SW_DWN"].min()) * 0.9
    ymax = float(monthly["ALLSKY_SFC_SW_DWN"].max()) * 1.08
    colors_by_city = {
        "Sao Paulo": PALETTE["teal"],
        "Brasilia": PALETTE["amber"],
        "Fortaleza": PALETTE["green"],
        "Porto Alegre": PALETTE["red"],
    }
    for tick in np.linspace(ymin, ymax, 6):
        y = y1 - (tick - ymin) / (ymax - ymin) * (y1 - y0)
        draw.line((x0, y, x1, y), fill=PALETTE["grid"], width=1)
        draw.text((54, y - 10), f"{tick:.1f}", fill=PALETTE["gray"], font=get_font(16))
    for month in range(1, 13):
        x = x0 + (month - 1) / 11 * (x1 - x0)
        draw.text((x - 9, y1 + 12), str(month), fill=PALETTE["gray"], font=get_font(16))
    for city, subset in monthly.groupby("city"):
        subset = subset.sort_values("month")
        points = []
        for _, row in subset.iterrows():
            x = x0 + (row["month"] - 1) / 11 * (x1 - x0)
            y = y1 - (row["ALLSKY_SFC_SW_DWN"] - ymin) / (ymax - ymin) * (y1 - y0)
            points.append((x, y))
        draw.line(points, fill=colors_by_city[city], width=4)
        for point in points:
            draw.ellipse((point[0] - 4, point[1] - 4, point[0] + 4, point[1] + 4), fill=colors_by_city[city])
    legend_x = 780
    for i, (city, color) in enumerate(colors_by_city.items()):
        y = 58 + i * 28
        draw.rectangle((legend_x, y, legend_x + 20, y + 14), fill=color)
        draw.text((legend_x + 28, y - 3), city, fill=PALETTE["navy"], font=get_font(18))
    image.save(path)


def save_bar_chart(summary: pd.DataFrame, value_col: str, title: str, path: Path, y_label: str) -> None:
    image = Image.new("RGB", (1200, 760), "white")
    draw = ImageDraw.Draw(image)
    box = (120, 120, 1110, 640)
    draw_axes(draw, box, title, y_label)
    x0, y0, x1, y1 = box
    values = summary[value_col].to_numpy()
    ymax = float(values.max()) * 1.15
    bar_width = (x1 - x0) / (len(summary) * 1.8)
    colors_list = [PALETTE["teal"], PALETTE["amber"], PALETTE["green"], PALETTE["red"]]
    for i, (_, row) in enumerate(summary.iterrows()):
        center = x0 + (i + 0.5) * (x1 - x0) / len(summary)
        height = row[value_col] / ymax * (y1 - y0)
        color = colors_list[i % len(colors_list)]
        draw.rectangle((center - bar_width / 2, y1 - height, center + bar_width / 2, y1), fill=color)
        draw.text((center - 55, y1 + 14), row["city"], fill=PALETTE["navy"], font=get_font(18))
        draw.text((center - 28, y1 - height - 30), f"{row[value_col]:.2f}", fill=PALETTE["navy"], font=get_font(18, True))
    for tick in np.linspace(0, ymax, 6):
        y = y1 - tick / ymax * (y1 - y0)
        draw.line((x0, y, x1, y), fill=PALETTE["grid"], width=1)
        draw.text((58, y - 10), f"{tick:.1f}", fill=PALETTE["gray"], font=get_font(16))
    image.save(path)


def save_prediction_scatter(predictions: pd.DataFrame, path: Path) -> None:
    image = Image.new("RGB", (1200, 760), "white")
    draw = ImageDraw.Draw(image)
    box = (115, 120, 1080, 640)
    draw_axes(draw, box, "Previsto x observado no teste temporal de 2024", "Previsto")
    x0, y0, x1, y1 = box
    observed = predictions["ALLSKY_SFC_SW_DWN"].to_numpy()
    predicted = predictions["random_forest"].to_numpy()
    lower = min(observed.min(), predicted.min()) * 0.9
    upper = max(observed.max(), predicted.max()) * 1.05
    draw.line((x0, y1, x1, y0), fill=PALETTE["gray"], width=2)
    color_map = {
        "Sao Paulo": PALETTE["teal"],
        "Brasilia": PALETTE["amber"],
        "Fortaleza": PALETTE["green"],
        "Porto Alegre": PALETTE["red"],
    }
    for _, row in predictions.iterrows():
        x = x0 + (row["ALLSKY_SFC_SW_DWN"] - lower) / (upper - lower) * (x1 - x0)
        y = y1 - (row["random_forest"] - lower) / (upper - lower) * (y1 - y0)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color_map[row["city"]])
    for tick in np.linspace(lower, upper, 6):
        x = x0 + (tick - lower) / (upper - lower) * (x1 - x0)
        y = y1 - (tick - lower) / (upper - lower) * (y1 - y0)
        draw.text((x - 14, y1 + 12), f"{tick:.1f}", fill=PALETTE["gray"], font=get_font(16))
        draw.text((58, y - 10), f"{tick:.1f}", fill=PALETTE["gray"], font=get_font(16))
    draw.text((x1 - 95, y1 + 44), "Observado", fill=PALETTE["gray"], font=get_font(18))
    image.save(path)


def save_feature_chart(importances: pd.DataFrame, path: Path) -> None:
    top = importances.head(8).sort_values("importance")
    image = Image.new("RGB", (1200, 760), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1200, 760), fill="white")
    draw.text((60, 36), "Variaveis mais relevantes no random forest", fill=PALETTE["navy"], font=get_font(30, True))
    x0, y0, x1, y1 = 360, 125, 1080, 640
    max_value = float(top["importance"].max()) or 1
    for i, (_, row) in enumerate(top.iterrows()):
        y = y1 - i * 58
        bar_len = row["importance"] / max_value * (x1 - x0)
        label = row["feature"].replace("_", " ")
        draw.text((60, y - 12), label[:30], fill=PALETTE["navy"], font=get_font(18))
        draw.rectangle((x0, y - 18, x0 + bar_len, y + 18), fill=PALETTE["teal"])
        draw.text((x0 + bar_len + 12, y - 10), f"{row['importance']:.3f}", fill=PALETTE["gray"], font=get_font(16))
    image.save(path)


def create_figures(df: pd.DataFrame, metrics: pd.DataFrame, predictions: pd.DataFrame, importances: pd.DataFrame) -> dict[str, Path]:
    monthly = df.groupby(["city", "month"], as_index=False)["ALLSKY_SFC_SW_DWN"].mean()
    city_summary = df.groupby("city", as_index=False).agg(
        irradiancia_media=("ALLSKY_SFC_SW_DWN", "mean"),
        pv_medio=("estimated_pv_kwh_m2_day", "mean"),
    )
    figures = {
        "monthly": FIGURES / "sazonalidade_irradiancia.png",
        "city": FIGURES / "media_por_cidade.png",
        "prediction": FIGURES / "previsto_observado_2024.png",
        "features": FIGURES / "importancia_variaveis.png",
    }
    save_monthly_line_chart(monthly, figures["monthly"])
    save_bar_chart(city_summary, "irradiancia_media", "Irradiancia media diaria por cidade", figures["city"], "kWh/m2/dia")
    save_prediction_scatter(predictions, figures["prediction"])
    save_feature_chart(importances, figures["features"])
    metrics.to_csv(ROOT / "outputs" / "metricas_modelos.csv", index=False)
    predictions.to_csv(ROOT / "outputs" / "predicoes_2024.csv", index=False)
    importances.to_csv(ROOT / "outputs" / "importancia_variaveis.csv", index=False)
    return figures


def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text.replace("\n", "<br/>"), style)


def build_report(
    df: pd.DataFrame,
    metrics: pd.DataFrame,
    importances: pd.DataFrame,
    figures: dict[str, Path],
) -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="BodyJustified",
            parent=styles["BodyText"],
            fontSize=10.5,
            leading=14,
            alignment=4,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#4d5665"),
        )
    )
    doc = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=A4,
        rightMargin=1.7 * cm,
        leftMargin=1.7 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    story = []
    body = styles["BodyJustified"]

    story.append(Paragraph("Global Solution - IA e Machine Learning com Dados Espaciais", styles["Title"]))
    story.append(Paragraph("Estimativa do potencial solar em capitais brasileiras com NASA POWER", styles["Heading2"]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        paragraph(
            "Pergunta investigada: quais fatores meteorologicos ajudam a estimar a irradiancia solar diaria "
            "e o potencial de geracao fotovoltaica em capitais brasileiras com perfis climaticos distintos?",
            body,
        )
    )
    story.append(
        paragraph(
            "O trabalho usa dados diarios do projeto NASA POWER, que disponibiliza series solares e "
            "meteorologicas derivadas de observacoes de satelite e modelos para aplicacoes em energia, "
            "agricultura e infraestrutura. A analise compara Sao Paulo, Brasilia, Fortaleza e Porto Alegre "
            "entre 2019 e 2024.",
            body,
        )
    )

    story.append(Paragraph("1. Dataset e variaveis", styles["Heading2"]))
    variable_rows = [["Variavel", "Interpretacao"]] + [[key, value] for key, value in PARAMETER_NAMES.items()]
    table = Table(variable_rows, colWidths=[5.1 * cm, 11.2 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1c2b40")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d8dee8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        paragraph(
            f"A base consolidada possui {len(df):,} observacoes diarias apos limpeza, "
            f"com {df['city'].nunique()} cidades e periodo de {df['date'].min().date()} a {df['date'].max().date()}. "
            "Valores sentinela ausentes foram convertidos para nulo e removidos quando afetavam variaveis essenciais.",
            body,
        )
    )

    story.append(Paragraph("2. Analise exploratoria", styles["Heading2"]))
    story.append(PdfImage(str(figures["city"]), width=16.2 * cm, height=10.3 * cm))
    story.append(PdfImage(str(figures["monthly"]), width=16.2 * cm, height=10.3 * cm))
    city_summary = df.groupby("city").agg(
        irradiancia_media=("ALLSKY_SFC_SW_DWN", "mean"),
        pv_medio=("estimated_pv_kwh_m2_day", "mean"),
        chuva_media=("PRECTOTCORR", "mean"),
        umidade_media=("RH2M", "mean"),
    ).round(3)
    rows = [["Cidade", "Irradiancia", "PV estimado", "Chuva", "Umidade"]]
    for city, row in city_summary.iterrows():
        rows.append([city, row["irradiancia_media"], row["pv_medio"], row["chuva_media"], row["umidade_media"]])
    table = Table(rows, colWidths=[4.1 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1c2b40")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d8dee8")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ]
        )
    )
    story.append(table)
    story.append(
        paragraph(
            "A comparacao evidencia que a localizacao e a sazonalidade importam: cidades mais proximas do Equador "
            "tendem a ter maior estabilidade anual, enquanto localidades ao sul/sudeste exibem oscilacoes mais fortes. "
            "A estimativa fotovoltaica usa uma eficiencia padrao de 20%, portanto deve ser interpretada como indicador "
            "comparativo por metro quadrado, nao como projeto executivo de usina.",
            body,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("3. Modelagem e avaliacao", styles["Heading2"]))
    story.append(
        paragraph(
            "A divisao foi temporal para simular previsao real: 2019-2023 para treino e 2024 para teste. "
            "Foram comparados tres niveis de complexidade: media mensal por cidade, regressao linear e um "
            "RandomForestRegressor da biblioteca scikit-learn.",
            body,
        )
    )
    metric_rows = [["Modelo", "MAE", "RMSE", "R2"]]
    for _, row in metrics.round(4).iterrows():
        metric_rows.append([row["modelo"], row["MAE"], row["RMSE"], row["R2"]])
    table = Table(metric_rows, colWidths=[7.3 * cm, 3 * cm, 3 * cm, 3 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1c2b40")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d8dee8")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 0.2 * cm))
    story.append(PdfImage(str(figures["prediction"]), width=16.2 * cm, height=10.3 * cm))
    story.append(PdfImage(str(figures["features"]), width=16.2 * cm, height=10.3 * cm))

    best = metrics.sort_values("RMSE").iloc[0]
    top_features = ", ".join(importances.head(5)["feature"].str.replace("_", " ").tolist())
    story.append(
        paragraph(
            f"O melhor desempenho pelo RMSE foi obtido por {best['modelo']}. As variaveis mais importantes "
            f"no modelo de arvore foram: {top_features}. Isso sugere que a irradiancia observada depende tanto "
            "do regime sazonal quanto de condicoes atmosfericas associadas a ceu claro, umidade, chuva e temperatura.",
            body,
        )
    )

    story.append(Paragraph("4. Limitacoes e conclusao", styles["Heading2"]))
    story.append(
        paragraph(
            "A analise usa dados derivados de satelite e modelos, nao medicoes locais de piranometros. "
            "A estimativa de geracao tambem ignora inclinacao dos paineis, perdas eletricas, sombreamento, sujeira, "
            "degradacao e caracteristicas reais de instalacao. Mesmo assim, a abordagem e util para triagem inicial "
            "e comparacao entre regioes.",
            body,
        )
    )
    story.append(
        paragraph(
            "Conclui-se que dados espaciais abertos podem apoiar decisoes energeticas: eles permitem comparar "
            "localidades, identificar sazonalidade, estimar potencial solar e construir modelos preditivos simples "
            "com interpretacao clara. Para aprofundamento, recomenda-se incluir mais cidades, validacao com dados "
            "medidos em solo e simulacao tecnica de sistemas fotovoltaicos reais.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Fonte dos dados: NASA POWER Daily API, comunidade Renewable Energy, parametros diarios por ponto.",
            styles["Small"],
        )
    )

    doc.build(story)


def write_requirements() -> None:
    requirements = """numpy
pandas
Pillow
reportlab
scikit-learn
"""
    (ROOT / "requirements.txt").write_text(requirements, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df = enrich(load_dataset())
    df.to_csv(DATA_PROCESSED / "nasa_power_capitais.csv", index=False)
    metrics, predictions, importances = run_models(df)
    figures = create_figures(df, metrics, predictions, importances)
    build_report(df, metrics, importances, figures)
    write_requirements()
    print(f"Dataset consolidado: {DATA_PROCESSED / 'nasa_power_capitais.csv'}")
    print(f"Relatorio PDF: {REPORT_PATH}")
    print(metrics.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
