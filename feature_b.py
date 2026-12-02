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


def predict_snow_amount(context, models):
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
