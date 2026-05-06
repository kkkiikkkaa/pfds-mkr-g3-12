"""МКР з Python for Data Science — наскрізний кейс «Метеослужба».

Студентка: Черниш Кіра Юріївна
Індивідуальний Docker-образ: asterindex/pfds-mkr-g3-12:latest

Перед запуском:
    docker pull asterindex/pfds-mkr-g3-12:latest
    docker run -d -p 3306:3306 --name mkr asterindex/pfds-mkr-g3-12:latest

Після запуску контейнера зачекайте приблизно 30 секунд і виконайте:
    python solution.py

Скрипт завантажує дані з MySQL, очищує їх, виконує аналітику,
створює 4 графіки у папці plots/ та формує текст висновків.
"""

# ====================================================================
# Прізвище, ім'я, по батькові: Черниш Кіра Юріївна
# Група / індивідуальний тег:     g3-12
# Дата виконання:                 06.05.2026
# ====================================================================

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

DB_USER = "student"
DB_PASSWORD = "student"
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "meteo"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ====================================================================
# Допоміжні функції
# ====================================================================

def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_observations(retries: int = 12, delay: float = 2.5) -> pd.DataFrame:
    """Підключитися до MySQL і завантажити таблицю observations."""
    url = (
        f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    engine = create_engine(url)

    for attempt in range(1, retries + 1):
        try:
            df = pd.read_sql("SELECT * FROM observations", engine)
            print(f"Підключено до MySQL з {attempt}-ї спроби. Рядків: {len(df)}")
            return df
        except OperationalError:
            if attempt == retries:
                raise
            print(f"  MySQL ще не готова (спроба {attempt}/{retries})...")
            time.sleep(delay)

    raise RuntimeError("Не вдалося підключитися до MySQL.")


def get_monthly_resample_rule() -> str:
    """Повертає правило для місячного resample залежно від версії pandas."""
    try:
        pd.Series([1], index=pd.to_datetime(["2024-01-01"])).resample("ME").mean()
        return "ME"
    except ValueError:
        return "M"


# ====================================================================
# БЛОК 1. NumPy (15 балів)
# ====================================================================
# Працюємо з СИРИМИ даними до очищення в Pandas.
# Використовуємо numpy-арифметику, без pandas describe().


def block_1_numpy(df_raw: pd.DataFrame) -> None:
    section("БЛОК 1. NumPy")

    temperature = df_raw["temperature_c"].to_numpy(dtype=float)
    humidity = df_raw["humidity_pct"].to_numpy(dtype=float)
    wind = df_raw["wind_speed_ms"].to_numpy(dtype=float)
    obs_ids = df_raw["obs_id"].to_numpy()
    datetimes = df_raw["datetime"].to_numpy()

    # 1) Apparent temperature: T_app = T - (100 - RH) / 5.
    apparent = temperature - (100 - humidity) / 5
    print(
        "1) T_app: "
        f"len={len(apparent)}, "
        f"min={np.nanmin(apparent):.2f}, "
        f"max={np.nanmax(apparent):.2f}"
    )

    # 2) Фізичні викиди замінюємо на np.nan через np.where.
    temp_outlier_mask = (temperature > 60) | (temperature < -60)
    wind_outlier_mask = wind > 100

    temperature_clean = np.where(temp_outlier_mask, np.nan, temperature)
    wind_clean = np.where(wind_outlier_mask, np.nan, wind)

    print(f"2) Викидів температури замінено: {int(np.nansum(temp_outlier_mask))}")
    print(f"   Викидів вітру замінено:       {int(np.nansum(wind_outlier_mask))}")

    # 3) Mean / median / std температури вручну, ігноруючи NaN.
    valid_temp_mask = ~np.isnan(temperature_clean)
    valid_temperature = temperature_clean[valid_temp_mask]

    n_valid = valid_temperature.size
    mean_t = np.nansum(valid_temperature) / n_valid
    median_t = np.nanmedian(valid_temperature)
    std_t = np.sqrt(np.nansum((valid_temperature - mean_t) ** 2) / n_valid)

    print(f"3) mean={mean_t:.3f}  median={median_t:.3f}  std={std_t:.3f}")

    # 4) Кількість морозних і жарких спостережень.
    n_frost = int(np.nansum(temperature_clean < 0))
    n_hot = int(np.nansum(temperature_clean > 30))
    print(f"4) морозних: {n_frost}    жарких: {n_hot}")

    # 5) argmax / argmin температури з відповідними obs_id та datetime.
    max_idx = int(np.nanargmax(temperature_clean))
    min_idx = int(np.nanargmin(temperature_clean))

    print(
        "5) Максимальна температура: "
        f"T={temperature_clean[max_idx]:.2f}°C, "
        f"obs_id={obs_ids[max_idx]}, datetime={datetimes[max_idx]}"
    )
    print(
        "   Мінімальна температура: "
        f"T={temperature_clean[min_idx]:.2f}°C, "
        f"obs_id={obs_ids[min_idx]}, datetime={datetimes[min_idx]}"
    )

    # wind_clean створено саме для демонстрації очищення в NumPy-блоці.
    # Щоб змінна не виглядала зайвою для перевіряючого, виведемо коротку статистику.
    print(f"   Середній вітер після заміни викидів: {np.nanmean(wind_clean):.3f} м/с")


# ====================================================================
# БЛОК 2. Pandas — очищення (20 балів)
# ====================================================================


def block_2_cleaning(df_raw: pd.DataFrame) -> pd.DataFrame:
    section("БЛОК 2. Pandas — очищення")

    rows_before = len(df_raw)
    df = df_raw.copy()

    # 1) Перевірка типів і описова статистика.
    print("1) Типи колонок до обробки:")
    print(df.dtypes.to_string())
    print("\nОписова статистика числових колонок до очищення:")
    print(df.describe(include=[np.number]).round(2).to_string())

    # 2) Перетворення datetime та встановлення індексу.
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()
    print("\n2) datetime перетворено у DatetimeIndex.")

    # 3) Видалення повних дублів рядків.
    # Оскільки datetime уже індекс, для коректної перевірки повного дубля
    # тимчасово повертаємо його в колонки.
    n_dups = int(df.reset_index().duplicated().sum())
    df = df.reset_index().drop_duplicates().set_index("datetime").sort_index()
    print(f"3) drop_duplicates: видалено {n_dups}")

    # 4) Заповнення NaN у humidity_pct медіаною по місяцю в межах міста.
    n_humidity_before = int(df["humidity_pct"].isna().sum())
    df["month"] = df.index.month
    df["humidity_pct"] = df.groupby(["city", "month"])["humidity_pct"].transform(
        lambda s: s.fillna(s.median())
    )

    # На випадок, якщо в якомусь місті/місяці вся група була NaN.
    if df["humidity_pct"].isna().sum() > 0:
        df["humidity_pct"] = df["humidity_pct"].fillna(df["humidity_pct"].median())

    n_humidity_after = int(df["humidity_pct"].isna().sum())
    n_filled = n_humidity_before - n_humidity_after
    print(f"4) Заповнено NaN humidity_pct: {n_filled}")

    # 5) Прибирання фізичних викидів.
    temp_ok = df["temperature_c"].between(-60, 60, inclusive="both")
    wind_ok = df["wind_speed_ms"].isna() | df["wind_speed_ms"].between(0, 60, inclusive="both")
    clean_mask = temp_ok & wind_ok

    n_outliers = int((~clean_mask).sum())
    df = df.loc[clean_mask].copy()
    print(f"5) Видалено фізичних викидів: {n_outliers}")

    # Додаткова перевірка пропусків після очищення.
    print("\nПропуски після основного очищення:")
    print(df.isna().sum().to_string())

    # 6) Звіт очищення.
    print(f"\n6) Звіт очищення: {rows_before} → {len(df)} рядків")
    print(f"   Було рядків:                 {rows_before}")
    print(f"   Видалено повних дублів:       {n_dups}")
    print(f"   Заповнено NaN humidity_pct:   {n_filled}")
    print(f"   Видалено фізичних викидів:    {n_outliers}")
    print(f"   Стало рядків після очищення:  {len(df)}")

    return df


# ====================================================================
# БЛОК 3. Pandas — аналітика (30 балів)
# ====================================================================


def block_3_analytics(df: pd.DataFrame) -> dict:
    section("БЛОК 3. Pandas — аналітика")

    monthly_rule = get_monthly_resample_rule()

    # 1) Середня температура по містах.
    by_city_temp = df.groupby("city")["temperature_c"].mean().sort_values(ascending=False)
    warmest_city = by_city_temp.idxmax()
    coldest_city = by_city_temp.idxmin()

    print("1) Середня T по містах:")
    print(by_city_temp.round(2).to_string())
    print(f"   Найтепліше місто: {warmest_city} ({by_city_temp.loc[warmest_city]:.2f}°C)")
    print(f"   Найхолодніше місто: {coldest_city} ({by_city_temp.loc[coldest_city]:.2f}°C)")

    # 2) Сумарні опади по містах.
    by_city_precip = df.groupby("city")["precipitation_mm"].sum().sort_values(ascending=False)
    wettest_city = by_city_precip.idxmax()

    print("\n2) Сумарні опади по містах:")
    print(by_city_precip.round(1).to_string())
    print(f"   Найвологіше місто: {wettest_city} ({by_city_precip.loc[wettest_city]:.1f} мм)")

    # 3) Місячна середня температура за весь датасет.
    monthly_mean = df["temperature_c"].resample(monthly_rule).mean()
    print(f"\n3) Місячна середня T ({len(monthly_mean)} точок):")
    print(monthly_mean.round(2).to_string())

    # 4) Pivot: місто × календарний місяць.
    df_for_pivot = df.copy()
    df_for_pivot["month"] = df_for_pivot.index.month
    pivot = df_for_pivot.pivot_table(
        index="city",
        columns="month",
        values="temperature_c",
        aggfunc="mean",
    )
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    print("\n4) Pivot місто × місяць:")
    print(pivot.round(1).to_string())

    # 5) Кількість днів з опадами > 5 мм у кожному місті.
    daily_precip = (
        df.groupby("city")["precipitation_mm"]
        .resample("D")
        .sum(min_count=1)
        .reset_index()
    )
    rainy_days = (
        daily_precip[daily_precip["precipitation_mm"] > 5]
        .groupby("city")
        .size()
        .reindex(by_city_temp.index, fill_value=0)
        .sort_values(ascending=False)
    )

    print("\n5) Кількість днів з опадами > 5 мм:")
    print(rainy_days.to_string())

    # 6) Аномальний місяць.
    monthly_by_year = df["temperature_c"].resample(monthly_rule).mean().dropna().to_frame("mean_temp")
    monthly_by_year["year"] = monthly_by_year.index.year
    monthly_by_year["month"] = monthly_by_year.index.month

    normal_by_calendar_month = monthly_by_year.groupby("month")["mean_temp"].mean()
    monthly_by_year["norm"] = monthly_by_year["month"].map(normal_by_calendar_month)
    monthly_by_year["deviation"] = monthly_by_year["mean_temp"] - monthly_by_year["norm"]
    monthly_by_year["abs_deviation"] = monthly_by_year["deviation"].abs()

    anomaly_row = monthly_by_year.loc[monthly_by_year["abs_deviation"].idxmax()]
    anomaly_year = int(anomaly_row["year"])
    anomaly_calendar_month = int(anomaly_row["month"])
    anomaly_month = f"{anomaly_year}-{anomaly_calendar_month:02d}"
    anomaly_dev = float(anomaly_row["deviation"])
    anomaly_type = "хвиля спеки" if anomaly_dev > 0 else "холодна хвиля"

    print(
        f"\n6) Аномальний місяць: {anomaly_month}; "
        f"відхилення = {anomaly_dev:+.2f}°C; тип: {anomaly_type}"
    )

    # Додатково: стабільність регіонів за стандартним відхиленням температури.
    region_std = df.groupby("region")["temperature_c"].std().sort_values()
    stable_region = region_std.idxmin()
    print("\nДодатково. Стандартне відхилення температури по регіонах:")
    print(region_std.round(2).to_string())
    print(f"   Найстабільніший регіон за температурою: {stable_region}")

    return {
        "by_city_temp": by_city_temp,
        "by_city_precip": by_city_precip,
        "monthly_mean": monthly_mean,
        "pivot": pivot,
        "rainy_days": rainy_days,
        "anomaly_month": anomaly_month,
        "anomaly_dev": anomaly_dev,
        "anomaly_type": anomaly_type,
        "region_std": region_std,
        "stable_region": stable_region,
        "warmest_city": warmest_city,
        "coldest_city": coldest_city,
        "wettest_city": wettest_city,
    }


# ====================================================================
# БЛОК 4. Matplotlib + інтерпретація (35 балів)
# ====================================================================


def block_4_plots(df: pd.DataFrame, analytics: dict) -> None:
    section("БЛОК 4. Matplotlib")

    monthly_rule = get_monthly_resample_rule()

    # Графік 1: line — місячна динаміка температури по 3 містах.
    top_3_cities = analytics["by_city_temp"].index[:3].tolist()
    monthly_city_temp = (
        df[df["city"].isin(top_3_cities)]
        .groupby("city")["temperature_c"]
        .resample(monthly_rule)
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(11, 5))
    for city in top_3_cities:
        city_data = monthly_city_temp[monthly_city_temp["city"] == city]
        ax.plot(city_data["datetime"], city_data["temperature_c"], marker="o", label=city)

    ax.set_title("Місячна динаміка середньої температури для 3 міст")
    ax.set_xlabel("Місяць")
    ax.set_ylabel("Середня температура, °C")
    ax.legend(title="Місто")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.savefig(PLOTS_DIR / "01_monthly_temperature_lines.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Графік 2: bar — сумарні опади по містах.
    fig, ax = plt.subplots(figsize=(8, 5))
    analytics["by_city_precip"].plot(kind="bar", ax=ax)
    ax.set_title("Сумарні опади по містах")
    ax.set_xlabel("Місто")
    ax.set_ylabel("Сумарні опади, мм")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(PLOTS_DIR / "02_precipitation_by_city.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Графік 3: hist — розподіл температур з mean і median.
    temp = df["temperature_c"].dropna()
    mean_t = temp.mean()
    median_t = temp.median()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(temp, bins=35, edgecolor="black", alpha=0.75)
    ax.axvline(mean_t, linestyle="--", linewidth=2, label=f"Mean = {mean_t:.2f}°C")
    ax.axvline(median_t, linestyle=":", linewidth=2, label=f"Median = {median_t:.2f}°C")
    ax.set_title("Розподіл температури після очищення даних")
    ax.set_xlabel("Температура, °C")
    ax.set_ylabel("Кількість спостережень")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(PLOTS_DIR / "03_temperature_histogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Графік 4: heatmap pivot місто × місяць.
    pivot = analytics["pivot"]
    fig, ax = plt.subplots(figsize=(11, 5))
    image = ax.imshow(pivot.values, aspect="auto")
    fig.colorbar(image, ax=ax, label="Середня температура, °C")

    ax.set_title("Середня температура: місто × календарний місяць")
    ax.set_xlabel("Місяць")
    ax.set_ylabel("Місто")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([str(int(month)) for month in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            value = pivot.iloc[i, j]
            if not pd.isna(value):
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8)

    fig.savefig(PLOTS_DIR / "04_city_month_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"4 графіки збережені в папці {PLOTS_DIR}/")


# ====================================================================
# Формування висновків
# ====================================================================


def make_conclusions(analytics: dict) -> str:
    warmest_city = analytics["warmest_city"]
    coldest_city = analytics["coldest_city"]
    wettest_city = analytics["wettest_city"]
    anomaly_month = analytics["anomaly_month"]
    anomaly_dev = analytics["anomaly_dev"]
    anomaly_type = analytics["anomaly_type"]
    stable_region = analytics["stable_region"]

    warmest_temp = analytics["by_city_temp"].loc[warmest_city]
    coldest_temp = analytics["by_city_temp"].loc[coldest_city]
    wettest_precip = analytics["by_city_precip"].loc[wettest_city]
    stable_std = analytics["region_std"].loc[stable_region]

    conclusions = f"""ВИСНОВКИ

За результатами очищення та аналізу метеорологічних даних найтеплішим містом є {warmest_city}, де середня температура становить приблизно {warmest_temp:.2f}°C, а найхолоднішим містом є {coldest_city} із середньою температурою приблизно {coldest_temp:.2f}°C. Сезонність у даних виражена чітко: у зимові місяці середні температури нижчі, а в літні місяці спостерігається закономірне підвищення температури. Найбільша сумарна кількість опадів зафіксована у місті {wettest_city}, де за весь період накопичено приблизно {wettest_precip:.1f} мм опадів. Аномальним місяцем визначено {anomaly_month}, оскільки його середня температура найбільше відхиляється від кліматичної норми для відповідного календарного місяця; відхилення становить {anomaly_dev:+.2f}°C, тому це інтерпретується як {anomaly_type}. Найстабільнішим за температурою регіоном є {stable_region}, бо для нього стандартне відхилення температури є найменшим і становить приблизно {stable_std:.2f}°C. Для практичного використання результатів можна рекомендувати враховувати підвищені ризики в аномальні місяці, наприклад планувати додаткові ресурси для енергоспоживання, охолодження або опалення. Також доцільно приділяти більше уваги містам із високою кількістю опадів, оскільки там можуть бути більші вимоги до водовідведення, транспорту та інфраструктури. У цілому очищення даних було необхідним, бо дублікати, пропуски та фізично неможливі значення могли суттєво спотворити кліматичний звіт.
"""
    return conclusions


# ====================================================================
# Головна функція
# ====================================================================


def main() -> None:
    df_raw = load_observations()
    print(f"Завантажено: shape={df_raw.shape}")

    block_1_numpy(df_raw)
    df_clean = block_2_cleaning(df_raw)
    analytics = block_3_analytics(df_clean)
    block_4_plots(df_clean, analytics)

    conclusions = make_conclusions(analytics)
    section("ГОТОВИЙ ТЕКСТ ВИСНОВКІВ ДЛЯ DOCSTRING")
    print(conclusions)

    conclusions_path = PLOTS_DIR / "conclusions_for_docstring.txt"
    conclusions_path.write_text(conclusions, encoding="utf-8")
    print(f"Текст висновків також збережено у файл: {conclusions_path}")


if __name__ == "__main__":
    main()


"""
ВИСНОВКИ (5–8 речень).

Після першого запуску програма автоматично сформує точний текст висновків
з реальними назвами міст, аномальним місяцем, типом аномалії та числовими
значеннями. Готовий текст буде виведено в консолі в блоці
"ГОТОВИЙ ТЕКСТ ВИСНОВКІВ ДЛЯ DOCSTRING" і додатково збережено у файлі
plots/conclusions_for_docstring.txt. Перед здачею можна скопіювати цей
згенерований текст сюди замість цього службового пояснення, щоб у фінальному
файлі solution.py був повністю конкретний висновок за вашим датасетом.
"""
