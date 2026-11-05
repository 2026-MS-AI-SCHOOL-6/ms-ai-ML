
import json
import sqlite3
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

from naver_trends import (
    DATA_DIR, DAY, KST, RANK_DAYS, STYLE_GROUPS, atomic_write, data_coverage, dates,
    observation_series, ranked_summary, style_group, summarize,
)

from style_catalog import (
    ALL_STYLES,
    ANCHOR_STYLE,
    STYLE_CATALOG,
    APPROVED_PRESETS
)

BASE_DIR = Path(__file__).parent

def load_json(filename, default):
    path = BASE_DIR / filename

    if not path.exists():
        return default

    with open(path, encoding="utf-8") as f:
        return json.load(f)

def daily_rankings(observed):
    ranks = {}
    previous = None
    for position, (score, name) in enumerate(sorted(observed, reverse=True), 1):
        if score != previous:
            rank = position
            previous = score
        ranks[name] = rank
    return ranks


def build_history():
    database = DATA_DIR / "trends.sqlite3"
    if not database.is_file():
        return None, None
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        table = db.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'observations'"
        ).fetchone()
        if not table:
            return None, None
        observations = db.execute(
            "SELECT day, keyword, score FROM observations ORDER BY day, keyword"
        ).fetchall()
    if not observations:
        return None, None

    start = date.fromisoformat(observations[0][0])
    end = date.fromisoformat(observations[-1][0])
    periods = dates(start, end)
    series = observation_series(observations)
    summary = summarize(series, end)
    indices = {name: {} for name in series}
    groups = {item["name"]: style_group(item["category"]) for item in ALL_STYLES}
    daily_ranks = {}
    daily_group_ranks = {}
    for day in periods:
        observed = []
        for name, values in series.items():
            score = values.get(day)
            if score is not None:
                score = round(score, 6)
                indices[name][day] = score
                observed.append((score, name))
        daily_ranks[day] = daily_rankings(observed)
        daily_group_ranks[day] = {
            name: rank
            for group in STYLE_GROUPS
            for name, rank in daily_rankings(
                (score, name) for score, name in observed if groups[name] == group
            ).items()
        }

    styles = []
    for row in ranked_summary(summary):
        name = row["style"]
        styles.append({
            "name": name,
            "category": row["category"],
            "rank": row["rank"],
            "group": row["group"],
            "group_rank": row["group_rank"],
            "relative_interest": row["relative_to_anchor_pct"],
            "growth_pct": row["growth_pct"],
            "status": row["status"],
            "recent_days_observed": row["recent_days_observed"],
            "daily_index": [indices[name].get(day) for day in periods],
            "daily_rank": [daily_ranks[day].get(name) for day in periods],
            "daily_group_rank": [daily_group_ranks[day].get(name) for day in periods],
        })

    history = {
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "Asia/Seoul",
        "coverage": data_coverage(observations),
        "groups": STYLE_GROUPS,
        "daily_index_base": {
            "anchor": ANCHOR_STYLE,
            "start_date": start.isoformat(),
            "end_date": (start + (RANK_DAYS - 1) * DAY).isoformat(),
            "anchor_mean": 100,
        },
        "ranking_period": {
            "start_date": (end - (RANK_DAYS - 1) * DAY).isoformat(),
            "end_date": end.isoformat(),
            "anchor_mean": 100,
        },
        "dates": periods,
        "styles": styles,
    }
    return history, summary


# 순위와 추이는 같은 누적 저장소 스냅샷을 사용합니다.
trend_history, trends = build_history()
if trends is None:
    trends = load_json("trend_summary.json", [])

# 신규 스타일 검증 결과
validated = load_json(
    "validated_trends.json",
    {"candidates": []}
)

trend_lookup = {
    item["style"]: item
    for item in trends
}

data_backed = []
defaults = []

# 45개 스타일 모두 추천 대상에 등록
for item in ALL_STYLES:

    name = item["name"]
    category = item["category"]
    trend = trend_lookup.get(name, {})

    interest = trend.get("relative_to_anchor_pct")
    growth = trend.get("growth_pct")

    base = {
        "name": name,
        "category": category,
        "group": style_group(category),
        "available_for_tryon": (
            name in APPROVED_PRESETS
        )
    }

    if (
        trend.get("status") == "ok"
        and isinstance(interest, (int, float))
        and interest > 0
    ):
        data_backed.append({
            **base,
            "relative_interest": interest,
            "growth_pct": growth,
            "source": "naver_trend"
        })
    else:
        defaults.append({
            **base,
            "relative_interest": None,
            "growth_pct": None,
            "source": "default"
        })

# 검색 관심도 기반 정렬
data_backed.sort(
    key=lambda x: x["relative_interest"],
    reverse=True
)

# 검색 데이터가 없는 스타일은 기본 후보로 뒤에 배치
recommended = data_backed + defaults

# 실제 검색 근거가 있는 스타일만 인기 목록에 포함
popular = data_backed

# 최근 상승한 스타일
rising = [
    item for item in data_backed
    if isinstance(item["growth_pct"], (int, float))
    and item["growth_pct"] >= 15
]

rising.sort(
    key=lambda x: x["growth_pct"],
    reverse=True
)

# 카테고리별 추천
by_category = {
    category: [
        item for item in recommended
        if item["category"] == category
    ]
    for category in STYLE_CATALOG
}

# 현재 합성 가능한 스타일
tryon_styles = [
    item for item in recommended
    if item["available_for_tryon"]
]

# 새로운 키워드 검토 후보
catalog_names = {
    item["name"] for item in ALL_STYLES
}

review_candidates = []

for item in validated.get("candidates", []):

    name = item["name"]

    # 이미 정식 목록에 추가한 이름은 제외
    if name in catalog_names:
        continue

    review_candidates.append({
        "name": name,
        "growth_pct": item.get("growth_pct"),
        "relative_interest": item.get(
            "relative_to_anchor_pct"
        ),
        "trend_signal": item.get("trend_signal"),
        "status": "pending_review",
        "available_for_tryon": False
    })

result = {
    "generated_at": datetime.now(KST).isoformat(),
    "source": "NAVER API HUB",
    "anchor": ANCHOR_STYLE,
    "total_styles": len(recommended),
    "fallback_used": len(defaults) > 0,
    "fallback_count": len(defaults),

    # 전체 추천 목록
    "recommended_styles": recommended,

    # 검색 데이터가 있는 스타일
    "popular_styles": popular,

    # 메인 화면 상위 10개
    "featured_styles": recommended[:10],

    # 급상승 스타일
    "rising_styles": rising,

    # 현재 순위와 전체 누적 일별 추이
    "trend_history": trend_history,

    # 합성 가능한 스타일
    "tryon_styles": tryon_styles,

    # 여성/남성/염색 분류
    "by_category": by_category,

    # 아직 검토가 필요한 신규 후보
    "review_candidates": review_candidates,
    "candidate_review_period": {
        field: validated.get(field) for field in ("analysis_date", "start_date", "end_date", "anchor")
    },
}

atomic_write(
    BASE_DIR / "recommendations.json",
    lambda file: json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False),
)

print("\n=== 추천 데이터 생성 결과 ===")
print("전체 추천 목록:", len(recommended))
print("검색 데이터 기반:", len(popular))
print("기본 목록 보충:", len(defaults))
print("급상승 스타일:", len(rising))
print("합성 가능 설정:", len(tryon_styles))
print("신규 검토 후보:", len(review_candidates))

for group, label in STYLE_GROUPS.items():
    print(f"{label}: {sum(item['group'] == group for item in recommended)}개")

print("\n저장 완료: recommendations.json")
