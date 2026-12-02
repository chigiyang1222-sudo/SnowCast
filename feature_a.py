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


def predict_snow_probability(context, models):
    similar = context["similar_days"]
    probability = weighted_average(similar, "snow_event")
    return float(np.clip(probability, 0, 1))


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
