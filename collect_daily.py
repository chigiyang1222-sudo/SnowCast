
import os
import time
import requests
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

SERVICE_KEY = os.getenv("KMA_ASOS_DAILY_KEY")

if not SERVICE_KEY:
    raise ValueError("ASOS 인증키를 .env에서 찾을 수 없습니다.")

URL = (
    "https://apis.data.go.kr/1360000/"
    "AsosDalyInfoService/getWthrDataList"
)

START_DATE = "20210101"
END_DATE = "20251231"
STATION = "108"

NUM_OF_ROWS = 500

all_items = []
page = 1
total_count = None

print("=" * 55)
print("       SNOWCAST - ASOS 일자료 수집")
print("=" * 55)

while True:
    params = {
        "serviceKey": SERVICE_KEY,
        "pageNo": page,
        "numOfRows": NUM_OF_ROWS,
        "dataType": "JSON",
        "dataCd": "ASOS",
        "dateCd": "DAY",
        "startDt": START_DATE,
        "endDt": END_DATE,
        "stnIds": STATION,
    }

    print(f"\n{page}페이지 조회 중...")

    response = requests.get(
        URL,
        params=params,
        timeout=60
    )
    response.raise_for_status()

    data = response.json()
    result = data.get("response", {})
    header = result.get("header", {})

    if header.get("resultCode") != "00":
        raise RuntimeError(
            f"API 오류: {header.get('resultCode')} "
            f"/ {header.get('resultMsg')}"
        )

    body = result.get("body", {})
    items = body.get("items", {}).get("item", [])

    if isinstance(items, dict):
        items = [items]

    if not items:
        break

    all_items.extend(items)

    total_count = int(body.get("totalCount", 0))

    print(
        f"누적 {len(all_items)}건 / "
        f"전체 {total_count}건"
    )

    if len(all_items) >= total_count:
        break

    page += 1
    time.sleep(0.2)

if not all_items:
    raise RuntimeError("조회된 자료가 없습니다.")

df = pd.DataFrame(all_items)

# 날짜순 정렬
df["tm"] = pd.to_datetime(df["tm"])
df = df.sort_values("tm").reset_index(drop=True)

# 원본 결측값은 그대로 보존
Path("data").mkdir(exist_ok=True)

output = Path("data/seoul_asos_daily.csv")
df.to_csv(output, index=False, encoding="utf-8-sig")

print("\n" + "=" * 55)
print("수집 완료!")
print("=" * 55)

print("저장 위치:", output)
print("수집 행 수:", len(df))
print("기간:", df["tm"].min(), "~", df["tm"].max())

snow_columns = [
    "ddMefs",
    "ddMes",
    "sumDpthFhsc",
    "iscs"
]

print("\n[눈 관련 데이터 결측률]")

for col in snow_columns:
    if col in df.columns:
        print(
            col,
            ":",
            round(df[col].isna().mean() * 100, 2),
            "%"
        )

print("\n[눈 관련 데이터 샘플]")
print(
    df[["tm"] + snow_columns]
    .head(15)
    .to_string(index=False)
)

print("\nCSV 저장 성공!")
