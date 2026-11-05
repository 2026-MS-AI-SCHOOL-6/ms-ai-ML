
import json
import re
import html
import requests

from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
from style_catalog import ALL_STYLES

# ====================================
# 1. 네이버 API 인증 정보
# ====================================

BASE_DIR = Path(__file__).parent

with open(BASE_DIR / "naver_key.txt", encoding="utf-8") as f:
    config = json.load(f)["naver_api_hub"]

HEADERS = {
    "X-NCP-APIGW-API-KEY-ID": config["client_id"],
    "X-NCP-APIGW-API-KEY": config["client_secret"]
}

API_URL = (
    "https://naverapihub.apigw.ntruss.com"
    "/search/v1/blog"
)

# ====================================
# 2. 블로그 검색어
# ====================================

SEARCH_QUERIES = [
    "2026 여자 헤어스타일 트렌드",
    "2026 남자 헤어스타일 트렌드",
    "요즘 유행하는 헤어컷",
    "신상 헤어스타일 펌",
    "2026 염색 트렌드",
    "2026 헤어 컬러 추천",
    "여자 단발 트렌드",
    "남자 펌 트렌드"
]

# 이미 알고 있는 스타일 목록
KNOWN_STYLES = {
    "레이어드컷", "허쉬컷", "히메컷",
    "리프컷", "히피펌", "빌드펌",
    "가르마펌", "애즈펌", "다운펌",
    "쉐도우펌", "시스루펌",
    "보브컷", "픽시컷", "울프컷",
    "태슬컷", "허그컷", "단발컷",
    "애쉬브라운", "초코브라운",
    "밀크브라운", "애쉬그레이",
    "애쉬핑크", "블루블랙"
}
# 정식 스타일 목록을 기존 스타일로 등록
KNOWN_STYLES.update(
    item["name"] for item in ALL_STYLES
)

# ====================================
# 3. 스타일명 추출 규칙
# ====================================

# 새로운 OO컷, OO펌, OO브라운 등 탐색
PATTERN = re.compile(
    r"(?<![가-힣A-Za-z])"
    r"([가-힣]{2,10}"
    r"(?:컷|펌|브라운|베이지|"
    r"그레이|블론드|핑크|레드|블랙))"
)

COLOR_PATTERN = re.compile(
    r"([가-힣]{2,8})\s+"
    r"(브라운|베이지|그레이|블론드|"
    r"핑크|레드|블랙)"
)

PREFIXES = (
    "여자", "남자", "여성", "남성",
    "최신", "요즘", "인기", "추천", "유행"
)

def clean_text(text):
    text = re.sub(r"<[^>]*>", "", text)
    return html.unescape(text)

def extract_styles(text):
    found = set(PATTERN.findall(text))

    for prefix, suffix in COLOR_PATTERN.findall(text):
        found.add(prefix + suffix)

    normalized = set()

    for name in found:
        for prefix in PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix):]
                break

        if len(name) >= 3:
            normalized.add(name)

    return normalized

def category_of(name):
    if name.endswith(("컷",)):
        return "haircut"
    if name.endswith(("펌",)):
        return "perm"
    return "color"

# ====================================
# 4. 최신 블로그 수집
# ====================================

posts = {}
cutoff = datetime.now().date() - timedelta(days=90)

for query in SEARCH_QUERIES:

    response = requests.get(
        API_URL,
        headers=HEADERS,
        params={
            "query": query,
            "display": 50,
            "sort": "date"
        },
        timeout=30
    )

    response.raise_for_status()

    items = response.json().get("items", [])

    print(f"{query}: {len(items)}건 조회")

    for item in items:
        link = item.get("link", "")

        if not link:
            continue

        try:
            published = datetime.strptime(
                item["postdate"], "%Y%m%d"
            ).date()
        except (ValueError, KeyError):
            continue

        if published < cutoff:
            continue

        posts[link] = {
            "title": clean_text(item.get("title", "")),
            "description": clean_text(
                item.get("description", "")
            ),
            "url": link,
            "author": (
                item.get("bloggerlink")
                or item.get("bloggername")
                or link
            ),
            "date": published.isoformat()
        }

# ====================================
# 5. 신규 스타일 후보 분석
# ====================================

candidates = defaultdict(
    lambda: {
        "posts": set(),
        "authors": set(),
        "title_mentions": 0
    }
)

for post in posts.values():

    text = post["title"] + " " + post["description"]
    styles = extract_styles(text)

    for style in styles:

        if style in KNOWN_STYLES:
            continue

        record = candidates[style]
        record["posts"].add(post["url"])
        record["authors"].add(post["author"])

        # 제목에 등장했는지 확인
        title_normalized = re.sub(
            r"\s+", "", post["title"]
        )

        if style in title_normalized:
            record["title_mentions"] += 1

# ====================================
# 6. 결과 생성
# ====================================

results = []

for style, data in candidates.items():

    blog_count = len(data["authors"])
    post_count = len(data["posts"])

    # 여러 블로그에서 언급되고
    # 제목에도 등장한 경우 우선 검토
    priority = (
        blog_count >= 2
        and data["title_mentions"] >= 1
    )

    results.append({
        "name": style,
        "category": category_of(style),
        "post_count": post_count,
        "distinct_blogs": blog_count,
        "title_mentions": data["title_mentions"],
        "priority_review": priority,
        "status": "pending_review",
        "example_urls": sorted(data["posts"])[:3]
    })

results.sort(
    key=lambda x: (
        x["priority_review"],
        x["distinct_blogs"],
        x["title_mentions"],
        x["post_count"]
    ),
    reverse=True
)

output = {
    "collected_at": datetime.now().isoformat(),
    "posts_collected": len(posts),
    "candidate_count": len(results),
    "candidates": results
}

output_path = BASE_DIR / "trend_candidates.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(
        output, f,
        ensure_ascii=False,
        indent=2
    )

# ====================================
# 7. 터미널 출력
# ====================================

print("\n=== 신규 헤어스타일 후보 ===")

for item in results[:20]:
    print(
        f"{item['name']} "
        f"({item['category']}) / "
        f"블로그 {item['distinct_blogs']}곳 / "
        f"우선검토 {item['priority_review']}"
    )

print(f"\n중복 제거된 게시글: {len(posts)}개")
print(f"발견한 후보: {len(results)}개")
print("저장 완료: trend_candidates.json")


# ====================================
# 8. 신규 후보 정제
# ====================================

# 일반적인 표현 (신규 트렌드로 취급하지 않음)
GENERIC_WORDS = {
    "헤어컷",
    "디자인컷",
    "단발펌",
    "긴머리펌",
    "중단발펌"
}

# 이미 알려진 스타일명 추가
EXISTING_STYLES = {
    "레이어드펌",
    "댄디컷",
    "웨이브펌",
    "슬릭컷",
    "아이롱펌",
    "뿌리펌",
    "볼륨펌",
    "셋팅펌"
}

review_candidates = []

for item in results:
    name = item["name"]

    if name in GENERIC_WORDS:
        continue

    if name in KNOWN_STYLES | EXISTING_STYLES:
        continue

    if item["distinct_blogs"] < 2:
        continue

    if item["title_mentions"] < 1:
        continue

    review_candidates.append({
        **item,
        "status": "pending_validation"
    })

with open(
    BASE_DIR / "candidates_review.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        review_candidates,
        f,
        ensure_ascii=False,
        indent=2
    )

print("\n=== 정제된 검토 후보 ===")

for item in review_candidates:
    print(
        item["name"],
        "|",
        item["category"],
        "| 블로그",
        item["distinct_blogs"]
    )

print(
    f"\n검토 대상: {len(review_candidates)}개"
)
