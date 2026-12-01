"""
SnowCast CLI - 서울 주간 강설 예측
기상청 단기예보 + 자체 학습 회귀모델 결합.
기상청 단기예보의 실제 제공 기간까지만 표시합니다(통상 글피 이후까지 확대 제공 여부는 발표 시각에 따라 다름).
"""
import os
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

MODEL_PATH = Path("models/snowcast_models.joblib")
URL = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst"
NX, NY = 60, 127  # 서울 대표 격자

def parse_num(value):
    if value is None:
        return np.nan
    s = str(value).strip()
    if s in ("", "-", "강수없음", "적설없음", "없음"):
        return 0.0
    if "미만" in s:
        import re
        m = re.search(r"[\d.]+", s)
        return float(m.group()) / 2 if m else 0.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def latest_base_time(now):
    # KMA 단기예보 발표시각: 02,05,08,11,14,17,20,23시.
    candidates = [23, 20, 17, 14, 11, 8, 5, 2]
    for h in candidates:
        candidate = now.replace(hour=h, minute=0, second=0, microsecond=0)
        # 발표 직후 API 반영 지연을 고려해 2시간 여유
        if candidate <= now - timedelta(hours=2):
            return candidate
    return (now - timedelta(days=1)).replace(hour=23, minute=0, second=0, microsecond=0)


def fetch_forecast():
    key = os.getenv("KMA_SERVICE_KEY")
    if not key:
        raise RuntimeError(".env의 KMA_SERVICE_KEY에 기상청 공공데이터포털 일반 인증키를 입력하세요.")
    now = datetime.now()
    base = latest_base_time(now)
    last_error = None
    for offset in range(5):
        bt = base - timedelta(hours=3 * offset)
        params = {
            "serviceKey": key, "pageNo": 1, "numOfRows": 1000,
            "dataType": "JSON", "base_date": bt.strftime("%Y%m%d"),
            "base_time": bt.strftime("%H%M"), "nx": NX, "ny": NY,
        }
        try:
            r = requests.get(URL, params=params, timeout=25)
            r.raise_for_status()
            data = r.json().get("response", {})
            if data.get("header", {}).get("resultCode") != "00":
                last_error = data.get("header", {}).get("resultMsg")
                continue
            items = data.get("body", {}).get("items", {}).get("item", [])
            if items:
                return pd.DataFrame(items), bt
        except Exception as exc:
            last_error = str(exc)
    raise RuntimeError(f"기상청 단기예보 조회 실패: {last_error}")


def forecast_daily(df, models):
    df["fcstDate"] = pd.to_datetime(df["fcstDate"], format="%Y%m%d")
    df["value"] = df["fcstValue"].apply(parse_num)
    wide = df.pivot_table(index=["fcstDate", "fcstTime"], columns="category",
                          values="value", aggfunc="first").reset_index()
    climate = models["daily_climatology"]
    rows = []
    for day, g in wide.groupby("fcstDate"):
        # PTY: 0 없음, 1 비, 2 비/눈, 3 눈, 4 소나기
        pty = g["PTY"].fillna(0) if "PTY" in g else pd.Series(0, index=g.index)
        pop = g["POP"].dropna()
        tmp = g["TMP"].dropna()
        sno = g["SNO"].dropna()
        pcp = g["PCP"].dropna()
        snow_signal = bool((pty == 3).any() or (pty == 2).any() or (sno > 0).any())
        # 예보값을 일별 모델 입력으로 집계. 제공되지 않는 변수는 학습자료의 중앙값 사용.
        temp_mean = float(tmp.mean()) if len(tmp) else 0.0
        row = {
            "month": day.month, "dayofyear": day.day_of_year,
            "ta_mean": temp_mean,
            "ta_min": float(tmp.min()) if len(tmp) else temp_mean,
            "ta_max": float(tmp.max()) if len(tmp) else temp_mean,
            "hm_mean": climate["hm_mean"],
            "rn_sum": float(pcp.sum()) if len(pcp) else climate["rn_sum"],
            "ws_mean": climate["ws_mean"],
            "pa_mean": climate["pa_mean"],
        }
        X = pd.DataFrame([row], columns=models["features"])
        ml_prob = float(np.clip(models["snow_probability"].predict(X)[0], 0, 1))
        # 단기예보의 강수형태/신적설은 직접 반영하고, ML 확률은 보조 지표로 결합
        forecast_prob = float(pop.max() / 100) if len(pop) else ml_prob
        if snow_signal:
            prob = max(forecast_prob, ml_prob)
        else:
            prob = 0.7 * ml_prob + 0.3 * forecast_prob

        amount = float(max(0, models["snow_amount"].predict(X)[0]))
        if len(sno):
            amount = max(amount, float(sno.max()))
        hour_text = "시간대 예보 없음"
        if models.get("snow_hour") is not None:
            hour = int(np.clip(round(models["snow_hour"].predict(X)[0]), 0, 23))
            hour_text = f"{hour:02d}:00 전후 (과거 강설 시작 시각 모델 추정)"
        if snow_signal and "fcstTime" in g:
            snow_times = g.loc[(pty == 3) | (pty == 2), "fcstTime"].astype(str)
            if len(snow_times):
                t = sorted(snow_times.tolist())[0]
                hour_text = f"{t[:2]}:{t[2:]} 전후 (기상청 예보)"
        rows.append({
            "date": day.strftime("%Y-%m-%d"),
            "prob": prob,
            "amount": amount,
            "time": hour_text,
            "kma_snow_signal": snow_signal,
        })
    return rows


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("모델 파일이 없습니다. 먼저 python train.py를 실행하세요.")
    models = joblib.load(MODEL_PATH)

    print("\n" + "=" * 58)
    print("                 SNOWCAST | 서울 강설 예측")
    print("=" * 58)

    try:
        raw, base = fetch_forecast()
        results = forecast_daily(raw, models)
    except Exception as exc:
        raise SystemExit(f"\n예보를 가져오지 못했습니다. {exc}")

    print(f"기상청 예보 발표 기준: {base:%Y-%m-%d %H:%M}")
    print(f"자체 모델 학습 기간: {models['date_min']} ~ {models['date_max']}")
    print("-" * 58)

    # 기능 A: 강설 가능성 70% 이상인 날짜 선별
    high_prob_results = [
        item for item in results if item["prob"] >= 0.70
    ]

    print("\n[기능 A] 강설 가능성 70% 이상 날짜")
    print("-" * 58)

    if not high_prob_results:
        print("강설 가능성 추정치가 70% 이상인 날짜가 없습니다.")
    else:
        for item in high_prob_results:
            pct = item["prob"] * 100
            print(f"\n{item['date']} | 강설 가능성 추정: {pct:.1f}%")
            print(f"  예상 적설량: {item['amount']:.1f} cm")
            print(f"  예상 시간: {item['time']}")

            if item["kma_snow_signal"]:
                print("  참고: 기상청 단기예보에 눈 관련 신호가 포함되어 있습니다.")

    print("\n" + "-" * 58)
    print("강설 가능성은 자체 모델과 기상청 단기예보를 결합한 추정값입니다.")
    print("공식 강설확률과 다를 수 있습니다.")
    print("기상청 단기예보가 제공하는 날짜까지만 분석합니다.")
    print("예상 강설 시작 시간은 실제 관측이 아닌 모델 추정일 수 있습니다.")


if __name__ == "__main__":
    main()
