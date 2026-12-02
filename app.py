"""
SnowCast CLI - 서울 강설 예측
기상청 단기예보와 과거 유사 기상일 검색을 결합합니다.
기존 사용자 날짜 입력 및 기능 A/B/C 메뉴를 유지합니다.
"""

import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

MODEL_PATH = Path("models/snowcast_models.joblib")
URL = (
    "https://apis.data.go.kr/1360000/"
    "VilageFcstInfoService_2.0/getVilageFcst"
)
NX, NY = 60, 127
TOP_K = 15

WEATHER_FEATURES = [
    "ta_mean", "ta_min", "ta_max",
    "hm_mean", "rn_sum", "ws_mean", "pa_mean",
]


# ==================================================
# 1. 공통 유틸리티
# ==================================================

def parse_num(value):
    """기상청 숫자/문자형 예보값을 숫자로 변환합니다."""
    if value is None:
        return np.nan

    s = str(value).strip()
    if s in ("", "-", "강수없음", "적설없음", "없음"):
        return 0.0

    match = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not match:
        return np.nan

    number = float(match.group())
    # '1mm 미만', '1cm 미만' 등은 대표값으로 절반을 사용합니다.
    if "미만" in s:
        number /= 2
    return number


def latest_base_time(now):
    candidates = [23, 20, 17, 14, 11, 8, 5, 2]

    for hour in candidates:
        candidate = now.replace(
            hour=hour, minute=0, second=0, microsecond=0
        )
        if candidate <= now - timedelta(hours=2):
            return candidate

    return (now - timedelta(days=1)).replace(
        hour=23, minute=0, second=0, microsecond=0
    )


# ==================================================
# 2. 기상청 단기예보 API
# ==================================================

def fetch_forecast():
    key = os.getenv("KMA_SERVICE_KEY")
    if not key:
        raise RuntimeError(".env 파일의 KMA_SERVICE_KEY를 확인하세요.")

    now = datetime.now()
    base = latest_base_time(now)
    last_error = None

    for offset in range(5):
        bt = base - timedelta(hours=3 * offset)
        params = {
            "serviceKey": key,
            "pageNo": 1,
            "numOfRows": 1000,
            "dataType": "JSON",
            "base_date": bt.strftime("%Y%m%d"),
            "base_time": bt.strftime("%H%M"),
            "nx": NX,
            "ny": NY,
        }

        try:
            response = requests.get(URL, params=params, timeout=25)
            response.raise_for_status()
            data = response.json().get("response", {})
            header = data.get("header", {})

            if header.get("resultCode") != "00":
                last_error = header.get("resultMsg")
                continue

            items = (
                data.get("body", {})
                .get("items", {})
                .get("item", [])
            )
            if items:
                return pd.DataFrame(items), bt

        except Exception as exc:
            last_error = str(exc)

    raise RuntimeError(f"기상청 단기예보 조회 실패: {last_error}")


# ==================================================
# 3. 날짜 입력 및 예보 데이터 구성
# ==================================================

def input_date():
    while True:
        print("\n" + "=" * 58)
        print("                 SNOWCAST")
        print("                 서울 강설 예측")
        print("=" * 58)

        value = input(
            "\n예측할 날짜를 입력하세요 (YYYY-MM-DD)"
            "\n종료하려면 q 입력: "
        ).strip()

        if value.lower() == "q":
            return None

        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError:
            print("\n잘못된 날짜 형식입니다.\n예시: 2026-12-15")


def prepare_daily_context(df, models, selected_date):
    """
    선택 날짜의 단기예보를 일 단위로 요약하고,
    학습 파일에 저장된 daily_history에서 유사 기상일을 검색합니다.
    """
    data = df.copy()
    data["fcstDate"] = pd.to_datetime(
        data["fcstDate"], format="%Y%m%d"
    )
    data["fcstTime"] = data["fcstTime"].astype(str).str.zfill(4)
    data["value"] = data["fcstValue"].apply(parse_num)
    data = data[data["fcstDate"].dt.date == selected_date]

    if data.empty:
        raise ValueError(
            "선택한 날짜의 기상청 단기예보 데이터가 없습니다."
        )

    wide = data.pivot_table(
        index=["fcstDate", "fcstTime"],
        columns="category",
        values="value",
        aggfunc="first",
    ).reset_index()

    climate = models["daily_climatology"]

    def series_mean(column, fallback):
        if column not in wide:
            return float(fallback)
        values = wide[column].dropna()
        return float(values.mean()) if len(values) else float(fallback)

    def series_min(column, fallback):
        if column not in wide:
            return float(fallback)
        values = wide[column].dropna()
        return float(values.min()) if len(values) else float(fallback)

    def series_max(column, fallback):
        if column not in wide:
            return float(fallback)
        values = wide[column].dropna()
        return float(values.max()) if len(values) else float(fallback)

    tmp = wide["TMP"].dropna() if "TMP" in wide else pd.Series(dtype=float)
    pop = wide["POP"].dropna() if "POP" in wide else pd.Series(dtype=float)
    sno = wide["SNO"].dropna() if "SNO" in wide else pd.Series(dtype=float)
    pcp = wide["PCP"].dropna() if "PCP" in wide else pd.Series(dtype=float)

    pty = (
        wide["PTY"].fillna(0)
        if "PTY" in wide
        else pd.Series(0, index=wide.index)
    )

    temp_mean = float(tmp.mean()) if len(tmp) else 0.0
    row = {
        "month": selected_date.month,
        "dayofyear": selected_date.timetuple().tm_yday,
        "ta_mean": temp_mean,
        "ta_min": float(tmp.min()) if len(tmp) else temp_mean,
        "ta_max": float(tmp.max()) if len(tmp) else temp_mean,
        "hm_mean": series_mean("REH", climate["hm_mean"]),
        "rn_sum": float(pcp.sum()) if len(pcp) else float(climate["rn_sum"]),
        "ws_mean": series_mean("WSD", climate["ws_mean"]),
        # 단기예보 응답에 기압이 없으므로 학습 데이터 중앙값을 사용합니다.
        "pa_mean": float(climate["pa_mean"]),
    }

    features = models["features"]
    X = pd.DataFrame([row], columns=features)

    snow_signal = bool(
        (pty.isin([2, 3])).any() or (sno > 0).any()
    )
    snow_times = wide.loc[
        pty.isin([2, 3]), "fcstTime"
    ].astype(str)

    context = {
        "X": X,
        "POP": pop,
        "SNO": sno,
        "PTY": pty,
        "snow_signal": snow_signal,
        "snow_times": snow_times,
        "forecast_row": row,
    }

    context["similar_days"] = find_similar_days(
        row, selected_date, models
    )
    return context


# ==================================================
# 4. 유사 기상일 검색
# ==================================================

def find_similar_days(target_row, selected_date, models, top_k=TOP_K):
    """
    기온·습도·강수량·풍속·기압을 표준화해 거리 계산.
    계절성(dayofyear)도 별도로 반영하고 가까운 TOP_K일을 반환합니다.
    """
    history = models.get("daily_history")
    if history is None or history.empty:
        raise RuntimeError(
            "유사 날짜 데이터가 없습니다. train.py를 다시 실행하세요."
        )

    history = history.copy()
    required = ["date", *WEATHER_FEATURES, "snow_event", "snow_cm", "onset_hour"]
    missing = [col for col in required if col not in history.columns]
    if missing:
        raise RuntimeError(
            f"daily_history 필수 열이 없습니다: {', '.join(missing)}"
        )

    # 예측 대상일 이후의 관측값은 유사일 후보에서 제외합니다.
    history["date"] = pd.to_datetime(history["date"], errors="coerce")
    target_ts = pd.Timestamp(selected_date)
    history = history[
        history["date"].notna() & (history["date"] < target_ts)
    ].copy()

    if history.empty:
        raise RuntimeError(
            "선택 날짜 이전의 과거 관측 데이터가 없습니다."
        )

    hist_values = history[WEATHER_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )
    target_values = pd.Series(
        {name: target_row.get(name, np.nan) for name in WEATHER_FEATURES}
    )
    target_values = pd.to_numeric(target_values, errors="coerce")

    # 학습 데이터 중앙값으로 결측값을 대체합니다.
    medians = hist_values.median().fillna(0)
    hist_values = hist_values.fillna(medians)
    target_values = target_values.fillna(medians)

    # 각 변수의 단위 차이를 제거합니다.
    scales = hist_values.std(ddof=0).replace(0, np.nan).fillna(1.0)
    z_history = (hist_values - hist_values.mean()) / scales
    z_target = (target_values - hist_values.mean()) / scales

    # 변수별 가중치: 기온·습도·강수·풍속 중심.
    weights = pd.Series({
        "ta_mean": 1.4,
        "ta_min": 0.8,
        "ta_max": 0.8,
        "hm_mean": 1.0,
        "rn_sum": 1.0,
        "ws_mean": 1.0,
        "pa_mean": 0.3,
    })

    differences = z_history.subtract(z_target, axis="columns")
    weather_distance = np.sqrt(
        (differences.pow(2).mul(weights, axis="columns")).sum(axis=1)
        / weights.sum()
    )

    # 연중 날짜 차이는 1월 1일과 12월 31일이 가깝도록 원형 거리로 계산.
    hist_day = history["date"].dt.day_of_year
    target_day = selected_date.timetuple().tm_yday
    day_gap = (hist_day - target_day).abs()
    circular_gap = np.minimum(day_gap, 365 - day_gap)
    seasonal_distance = circular_gap / 30.0

    total_distance = weather_distance + 0.35 * seasonal_distance
    history["distance"] = total_distance
    history = history.sort_values("distance").head(
        min(top_k, len(history))
    ).copy()

    # 거리가 가까울수록 큰 가중치를 부여합니다.
    distances = history["distance"].to_numpy(dtype=float)
    weights_array = 1.0 / np.maximum(distances, 0.05)
    weights_array = weights_array / weights_array.sum()
    history["similarity_weight"] = weights_array

    return history.reset_index(drop=True)


def weighted_average(frame, column):
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = values.notna()
    if not valid.any():
        return np.nan

    weights = frame.loc[valid, "similarity_weight"].to_numpy(dtype=float)
    weights = weights / weights.sum()
    return float(np.average(values.loc[valid], weights=weights))


def print_similar_days(context):
    similar = context["similar_days"]
    print("\n[유사 기상일 검색 결과]")
    print("-" * 58)
    print("순위   과거 날짜       실제 강설   신적설량")
    for index, row in similar.head(5).iterrows():
        snow_text = "강설" if int(row["snow_event"]) == 1 else "없음"
        print(
            f"{index + 1:>2}     "
            f"{row['date'].date()}      "
            f"{snow_text:<5}      "
            f"{float(row['snow_cm']):.1f} cm"
        )
    print(f"검색된 유사 날짜: {len(similar)}일")


# ==================================================
# 5. 기능 A: 강설 가능성 예측
# ==================================================

def predict_snow_probability(context, models):
    similar = context["similar_days"]
    similarity_probability = weighted_average(
        similar, "snow_event"
    )
    return float(np.clip(similarity_probability, 0, 1))


def feature_a(context, models, selected_date):
    print("\n[기능 A] 강설 가능성 예측")
    print("-" * 58)

    probability = predict_snow_probability(context, models)
    print(f"예측 날짜: {selected_date}")
    print(f"강설 가능성 추정: {probability * 100:.1f}%")
    print("산출 기준: 유사 기상일의 실제 강설 비율 및 거리 가중치")

    if context["snow_signal"]:
        print("참고: 기상청 단기예보에 눈/진눈깨비 신호가 있습니다.")

    if probability >= 0.70:
        print("판정: 강설 가능성 높음")
    else:
        print("판정: 강설 가능성 70% 미만")


# ==================================================
# 6. 기능 B: 예상 적설량 예측
# ==================================================

def predict_snow_amount(context, models):
    # 강설이 없었던 유사일도 포함한 가중평균으로 예상 일 신적설량을 계산.
    amount = weighted_average(context["similar_days"], "snow_cm")
    return max(0.0, float(amount)) if np.isfinite(amount) else 0.0


def feature_b(context, models, selected_date):
    print("\n[기능 B] 예상 적설량 예측")
    print("-" * 58)

    amount = predict_snow_amount(context, models)
    print(f"예측 날짜: {selected_date}")
    print(f"예상 신적설량: {amount:.1f} cm")
    print("산출 기준: 유사 기상일의 실제 일 신적설량 가중평균")

    if context["snow_signal"]:
        print("참고: 기상청 단기예보에 눈 관련 신호가 있습니다.")


# ==================================================
# 7. 기능 C: 강설 시작 시각 예측
# ==================================================

def predict_snow_time(context, models):
    similar = context["similar_days"]
    snow_days = similar[
        (pd.to_numeric(similar["snow_event"], errors="coerce") == 1)
        & pd.to_numeric(similar["onset_hour"], errors="coerce").notna()
    ].copy()

    if snow_days.empty:
        return None, "유사 강설일의 시작 시각 자료 부족"

    hour = weighted_average(snow_days, "onset_hour")
    if not np.isfinite(hour):
        return None, "유사 강설일의 시작 시각 자료 부족"

    rounded_hour = int(np.clip(round(hour), 0, 23))
    result = f"{rounded_hour:02d}:00 (유사 강설일 가중평균)"

    # 기상청 예보에 눈/진눈깨비 시각이 명시된 경우 참고 정보로 함께 표시.
    if context["snow_signal"]:
        times = context["snow_times"]
        if len(times):
            first_time = sorted(times.tolist())[0]
            result += f" | 기상청 눈 예보 시각: {first_time[:2]}:{first_time[2:]}"

    return rounded_hour, result


def feature_c(context, models, selected_date):
    print("\n[기능 C] 강설 시작 시각 예측")
    print("-" * 58)

    hour, result = predict_snow_time(context, models)
    print(f"예측 날짜: {selected_date}")
    print(f"예상 시작 시각: {result}")


# ==================================================
# 8. 독립 기능 선택 메뉴
# ==================================================

def feature_menu(context, models, selected_date):
    print_similar_days(context)

    while True:
        print("\n" + "=" * 58)
        print(f"          SNOWCAST | {selected_date}")
        print("=" * 58)
        print("[1] 강설 가능성 예측")
        print("[2] 예상 적설량 예측")
        print("[3] 강설 시작 시각 예측")
        print("[0] 프로그램 종료")

        choice = input("\n실행할 기능을 선택하세요: ").strip()

        try:
            if choice == "1":
                feature_a(context, models, selected_date)
            elif choice == "2":
                feature_b(context, models, selected_date)
            elif choice == "3":
                feature_c(context, models, selected_date)
            elif choice == "0":
                print("\nSnowCast를 종료합니다.")
                return False
            else:
                print("\n잘못된 선택입니다. 0~3 중에서 입력하세요.")
        except Exception as exc:
            print(f"\n기능 실행 중 오류가 발생했습니다: {exc}")

        input("\n계속하려면 Enter를 누르세요.")


# ==================================================
# 9. 메인 프로그램
# ==================================================

def main():
    if not MODEL_PATH.exists():
        raise SystemExit(
            "모델 파일이 없습니다. 먼저 python train.py를 실행하세요."
        )

    try:
        models = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise SystemExit(f"모델 파일을 불러오지 못했습니다: {exc}")

    if "daily_history" not in models:
        raise SystemExit(
            "모델에 유사 날짜 검색용 데이터가 없습니다. "
            "수정된 train.py로 python train.py를 다시 실행하세요."
        )

    print(
        f"\n학습 과거 데이터: {models.get('date_min')} ~ "
        f"{models.get('date_max')}"
    )
    print(f"저장된 일별 관측 자료: {len(models['daily_history'])}일")

    while True:
        selected_date = input_date()
        if selected_date is None:
            print("\nSnowCast를 종료합니다.")
            break

        print("\n기상청 단기예보를 조회하고 있습니다...")

        try:
            raw, base = fetch_forecast()
            print(f"\n예보 발표 기준: {base:%Y-%m-%d %H:%M}")

            context = prepare_daily_context(
                raw, models, selected_date
            )
            print(f"\n선택 날짜 {selected_date}의 예보 조회 완료!")
            print("과거 유사 기상일 검색 완료!")

            if not feature_menu(context, models, selected_date):
                return

        except ValueError as exc:
            print(f"\n날짜 조회 오류: {exc}")
            if "raw" in locals() and "fcstDate" in raw.columns:
                available = sorted(
                    pd.to_datetime(raw["fcstDate"], format="%Y%m%d")
                    .dt.date.unique()
                )
                if available:
                    print(
                        f"현재 제공되는 예보 날짜: "
                        f"{available[0]} ~ {available[-1]}"
                    )
            input("\nEnter를 누르면 날짜를 다시 선택합니다.")

        except Exception as exc:
            print(f"\n예보 처리 오류: {exc}")
            input("\nEnter를 누르면 다시 시도합니다.")


if __name__ == "__main__":
    main()
