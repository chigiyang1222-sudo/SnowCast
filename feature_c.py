import numpy as np
import pandas as pd


def weighted_average(frame, column):
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = values.notna()

    if not valid.any():
        return np.nan

    weights = frame.loc[valid, "similarity_weight"].to_numpy(dtype=float)
    weights = weights / weights.sum()

    return float(np.average(values.loc[valid], weights=weights))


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
