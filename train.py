"""
SnowCast 모델 학습
- 입력: data/seoul_asos_hourly.csv (기상청 서울 ASOS 시간자료)
- 출력: models/snowcast_models.joblib
모든 예측기는 회귀 모델이며, 강설 여부는 0/1 회귀로 학습합니다.
"""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

DATA = Path("data/seoul_asos_hourly.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "snowcast_models.joblib"

FEATURES = ["month", "dayofyear", "ta_mean", "ta_min", "ta_max",
            "hm_mean", "rn_sum", "ws_mean", "pa_mean"]

def num(series):
    return pd.to_numeric(series.replace({"": np.nan, "-": np.nan, "": np.nan}), errors="coerce")

def make_daily(raw):
    if "tm" not in raw.columns:
        raise ValueError("CSV에 tm(관측시각) 열이 없습니다. API 원본 CSV를 사용하세요.")

    raw["tm"] = pd.to_datetime(raw["tm"], errors="coerce")
    raw = raw.dropna(subset=["tm"]).copy()
    # ASOS 시간자료의 주요 변수
    for col in ["ta", "hm", "rn", "ws", "pa", "dsnw", "hr3Fhsc"]:
        if col not in raw.columns:
            raw[col] = np.nan
        raw[col] = num(raw[col])

    raw["date"] = raw["tm"].dt.date
    grouped = raw.groupby("date")
    daily = grouped.agg(
        ta_mean=("ta", "mean"),
        ta_min=("ta", "min"),
        ta_max=("ta", "max"),
        hm_mean=("hm", "mean"),
        rn_sum=("rn", "sum"),
        ws_mean=("ws", "mean"),
        pa_mean=("pa", "mean"),
        snow_cm=("dsnw", "max"),
    ).reset_index()

    # 시간별 3시간 신적설이 양수인 첫 시각을 강설 시작 시각의 근사치로 사용
    onset = raw.loc[raw["hr3Fhsc"].fillna(0) > 0].groupby("date")["tm"].min()
    daily["onset_hour"] = daily["date"].map(
        {d: ts.hour for d, ts in onset.items()}
    )
    daily["snow_cm"] = daily["snow_cm"].fillna(0).clip(lower=0)
    daily["snow_event"] = (daily["snow_cm"] > 0).astype(int)

    dates = pd.to_datetime(daily["date"])
    daily["month"] = dates.dt.month
    daily["dayofyear"] = dates.dt.dayofyear
    return daily


def build_model(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", estimator),
    ])


def evaluate(name, model, X_train, X_test, y_train, y_test, binary=False):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    if binary:
        pred = np.clip(pred, 0, 1)
        acc = accuracy_score(y_test, (pred >= 0.5).astype(int))
        print(f"{name:24s} | 정확도(0.5 기준): {acc:.3f}")
        return acc, model
    rmse = mean_squared_error(y_test, pred) ** 0.5
    mae = mean_absolute_error(y_test, pred)
    print(f"{name:24s} | MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2_score(y_test, pred):.3f}")
    return -mae, model


def choose_best(X, y, binary=False):
    # 시간 순서를 고려한 분리: 미래 자료가 학습에 섞이지 않도록 함
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    candidates = {
        "RandomForest": build_model(RandomForestRegressor(
            n_estimators=350, max_depth=12, min_samples_leaf=2,
            random_state=42, n_jobs=-1)),
        "ExtraTrees": build_model(ExtraTreesRegressor(
            n_estimators=350, max_depth=12, min_samples_leaf=2,
            random_state=42, n_jobs=-1)),
        "HistGradientBoosting": build_model(HistGradientBoostingRegressor(
            max_iter=250, max_leaf_nodes=15, learning_rate=0.06,
            l2_regularization=1.0, random_state=42)),
    }
    results = []
    for name, model in candidates.items():
        score, fitted = evaluate(name, model, X_train, X_test, y_train, y_test, binary)
        results.append((score, name, fitted))
    _, name, best = max(results, key=lambda x: x[0])
    print(f"선정 모델: {name}")
    best.fit(X, y)
    return best, name


def main():
    if not DATA.exists():
        raise SystemExit("데이터 파일이 없습니다. 먼저 python fetch_data.py 를 실행하세요.")
    raw = pd.read_csv(DATA)
    daily = make_daily(raw)
    daily = daily.sort_values("date").reset_index(drop=True)

    if len(daily) < 300:
        raise SystemExit(f"학습 데이터가 부족합니다: 일별 {len(daily)}개. 더 긴 기간을 수집하세요.")

    X = daily[FEATURES]
    models = {}

    print("\n[1] 강설 여부/확률 회귀 모델")
    y_snow = daily["snow_event"]
    models["snow_probability"], models["snow_probability_name"] = choose_best(X, y_snow, binary=True)

    print("\n[2] 강설량 회귀 모델 (강설일의 일 신적설 cm)")
    snow_days = daily[daily["snow_event"] == 1]
    if len(snow_days) < 30:
        raise SystemExit("강설량 학습용 강설일이 30일 미만입니다. 더 긴 기간의 자료가 필요합니다.")
    models["snow_amount"], models["snow_amount_name"] = choose_best(
        snow_days[FEATURES], snow_days["snow_cm"], binary=False
    )

    print("\n[3] 강설 시작 시각 회귀 모델 (3시간 신적설 관측 기준)")
    time_days = daily.dropna(subset=["onset_hour"])
    if len(time_days) >= 30:
        models["snow_hour"], models["snow_hour_name"] = choose_best(
            time_days[FEATURES], time_days["onset_hour"], binary=False
        )
    else:
        models["snow_hour"] = None
        models["snow_hour_name"] = "학습자료 부족"
        print(f"강설 시작 시각 학습자료 부족: {len(time_days)}일. 앱에서 시간대 미제공으로 표시합니다.")
        # 유사 기상일 검색을 위한 과거 관측 데이터 저장
    history_columns = [
        "date",
        *FEATURES,
        "snow_event",
        "snow_cm",
        "onset_hour",
    ]

    models["daily_history"] = daily[history_columns].copy()

    print(f"유사 날짜 검색용 과거 데이터 저장: {len(daily)}일")
    print(f"강설 관측일: {int(daily['snow_event'].sum())}일")
    models["features"] = FEATURES
    models["training_rows"] = int(len(daily))
    models["date_min"] = str(daily["date"].min())
    models["date_max"] = str(daily["date"].max())
    models["daily_climatology"] = {
        "hm_mean": float(daily["hm_mean"].median()),
        "ws_mean": float(daily["ws_mean"].median()),
        "pa_mean": float(daily["pa_mean"].median()),
        "rn_sum": float(daily["rn_sum"].median()),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(models, MODEL_PATH)
    print(f"\n모델 저장 완료: {MODEL_PATH}")
    print("주의: 80% 이상 성능은 보장할 수 없습니다. 위 실제 검증 결과를 보고서에 기록하세요.")


if __name__ == "__main__":
    main()
