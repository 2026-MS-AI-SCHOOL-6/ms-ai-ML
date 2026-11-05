
import json
import requests

from pathlib import Path
from datetime import date, timedelta

BASE_DIR = Path(__file__).parent

# API 키 읽기
with open(BASE_DIR / "naver_key.txt", encoding="utf-8") as f:
    config = json.load(f)["naver_api_hub"]

HEADERS = {
    "X-NCP-APIGW-API-KEY-ID": config["client_id"],
    "X-NCP-APIGW-API-KEY": config["client_secret"],
}

# 이전 단계에서 정제한 후보 읽기
with open(BASE_DIR / "candidates_review.json", encoding="utf-8") as f:
    candidates = json.load(f)

URL = (
    "https://naverapihub.apigw.ntruss.com"
    "/search-trend/v1/search"
)

# 기존 스타일을 비교 기준으로 사용
ANCHOR = "레이어드컷"

# 완료된 56일을 28일씩 비교
end_date = date.today() - timedelta(days=1)
start_date = end_date - timedelta(days=55)

names = list(dict.fromkeys(
    item["name"] for item in candidates
    if item["name"] != ANCHOR
))

# 공통 기준 1개 + 후보 최대 4개
batches = [
    names[i:i + 4]
    for i in range(0, len(names), 4)
]

validated = []

def average(values):
    return sum(values) / len(values)

for batch in batches:
    keywords = [ANCHOR] + batch

    payload = {
        "startDate": start_date.isoformat(),
        "endDate": end_date.isoformat(),
        "timeUnit": "date",
        "keywordGroups": [
            {"groupName": name, "keywords": [name]}
            for name in keywords
        ]
    }

    response = requests.post(
        URL,
        headers=HEADERS,
        json=payload,
        timeout=30
    )

    print("API 상태:", response.status_code)
    response.raise_for_status()

    data = response.json()
    series = {
        item["title"]: [
            float(point["ratio"])
            for point in item.get("data", [])
        ]
        for item in data.get("results", [])
    }

    anchor_values = series.get(ANCHOR, [])

    if len(anchor_values) != 56:
        print("비교 기준 데이터 부족. 해당 묶음 건너뜀.")
        continue

    anchor_recent = average(anchor_values[28:])

    for name in batch:
        values = series.get(name, [])

        if len(values) != 56:
            validated.append({
                "name": name,
                "trend_signal": "데이터 부족",
                "status": "pending_review"
            })
            continue

        previous = average(values[:28])
        recent = average(values[28:])

        growth = (
            round((recent / previous - 1) * 100, 1)
            if previous > 0 else None
        )

        # 공통 기준 스타일 대비 최근 상대 관심도
        relative = (
            round(recent / anchor_recent * 100, 2)
            if anchor_recent > 0 else None
        )

        # 임시 분석 기준: +/-15%
        if growth is None:
            signal = "판단 보류"
        elif growth >= 15:
            signal = "상승"
        elif growth <= -15:
            signal = "하락"
        else:
            signal = "보합"

        validated.append({
            "name": name,
            "previous_index": round(previous, 2),
            "recent_index": round(recent, 2),
            "growth_pct": growth,
            "relative_to_anchor_pct": relative,
            "trend_signal": signal,
            "status": "pending_review"
        })

# 비교 기준 대비 최근 관심도가 높은 순서
validated.sort(
    key=lambda x: (
        x["relative_to_anchor_pct"]
        if x.get("relative_to_anchor_pct") is not None
        else -1
    ),
    reverse=True
)

output = {
    "analysis_date": date.today().isoformat(),
    "start_date": start_date.isoformat(),
    "end_date": end_date.isoformat(),
    "anchor": ANCHOR,
    "candidates": validated
}

with open(
    BASE_DIR / "validated_trends.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("\n=== 신규 헤어 트렌드 검증 ===")

for item in validated:
    print(
        item["name"],
        "| 변화율:", item.get("growth_pct"),
        "| 기준 대비:", item.get("relative_to_anchor_pct"),
        "|", item["trend_signal"]
    )

print("\n저장 완료: validated_trends.json")
