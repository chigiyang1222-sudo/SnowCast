"""
SnowCast - 서울 ASOS 시간자료 수집기
기상청 공공데이터포털 '지상(종관, ASOS) 시간자료 조회서비스' 사용.

1) .env 파일 또는 환경변수 KMA_SERVICE_KEY에 일반 인증키(Decoding)를 설정
2) python fetch_data.py --start 2015-01-01 --end 2025-12-31

주의: API 응답 필드/호출량은 계정 승인 상태와 서비스 가이드에 따라 달라질 수 있습니다.
"""
import argparse
import os
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
STATION_ID = "108"  # 서울 ASOS
OUT = Path("data/seoul_asos_hourly.csv")


def daterange_chunks(start: date, end: date, days=7):
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=days - 1), end)
        yield cur, nxt
        cur = nxt + timedelta(days=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    args = parser.parse_args()

    key = os.getenv("KMA_SERVICE_KEY")
    if not key:
        raise SystemExit(
            "KMA_SERVICE_KEY가 없습니다. .env 파일에 KMA_SERVICE_KEY=발급받은_일반인증키 를 설정하세요."
        )

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    frames = []

    for s, e in daterange_chunks(start, end):
        params = {
            "serviceKey": key,
            "pageNo": 1,
            "numOfRows": 200,
            "dataType": "JSON",
            "dataCd": "ASOS",
            "dateCd": "HR",
            "startDt": s.strftime("%Y%m%d"),
            "startHh": "00",
            "endDt": e.strftime("%Y%m%d"),
            "endHh": "23",
            "stnIds": STATION_ID,
        }
        try:
            response = requests.get(URL, params=params, timeout=40)
            response.raise_for_status()
            payload = response.json()
            header = payload.get("response", {}).get("header", {})
            if header.get("resultCode") not in (None, "00"):
                raise RuntimeError(f"기상청 API 오류: {header}")
            items = payload.get("response", {}).get("body", {}).get("items", {}).get("item", [])
            if isinstance(items, dict):
                items = [items]
            if items:
                frames.append(pd.DataFrame(items))
                print(f"{s} ~ {e}: {len(items)}건")
            else:
                print(f"{s} ~ {e}: 데이터 없음")
        except Exception as exc:
            print(f"{s} ~ {e} 수집 실패: {exc}")
        time.sleep(0.15)

    if not frames:
        raise SystemExit(
            "수집된 자료가 없습니다. 인증키, API 활용신청, 호출주소 및 서비스 응답을 확인하세요."
        )

    df = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n저장 완료: {OUT} ({len(df):,}행)")
    print("참고: 결측값과 실제 눈 관측 변수는 train.py에서 추가 점검합니다.")


if __name__ == "__main__":
    main()
