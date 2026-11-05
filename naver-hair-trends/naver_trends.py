import calendar
import csv
import json
import os
import sqlite3
import sys

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from html import escape
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

import requests

from style_catalog import ALL_STYLES, ANCHOR_STYLE

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "trend_data"
URL = "https://naverapihub.apigw.ntruss.com/search-trend/v1/search"
KST = timezone(timedelta(hours=9))
DAY = timedelta(days=1)
RANK_DAYS = 28
REFRESH_DAYS = 7
MIN_OVERLAP = 7
STYLES = {item["name"]: item["category"] for item in ALL_STYLES}
STYLE_GROUPS = {"hair": "컷·펌", "color": "염색"}


def style_group(category):
    return "color" if category == "color" else "hair"


def six_month_start(end):
    year, month = divmod(end.year * 12 + end.month - 1 - 6, 12)
    return date(year, month + 1, min(end.day, calendar.monthrange(year, month + 1)[1])) + DAY


def dates(start, end):
    return [(start + i * DAY).isoformat() for i in range((end - start).days + 1)]


def collect(start, end):
    try:
        config = json.loads((BASE_DIR / "naver_key.txt").read_text(encoding="utf-8-sig"))
        key = config["naver_api_hub"]
        headers = {
            "X-NCP-APIGW-API-KEY-ID": key["client_id"],
            "X-NCP-APIGW-API-KEY": key["client_secret"],
        }
        if not all(isinstance(value, str) and value.strip() for value in headers.values()):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise RuntimeError("naver_key.txt의 naver_api_hub 키 설정을 확인하세요.") from None

    targets = [name for name in STYLES if name != ANCHOR_STYLE]
    groups = [[ANCHOR_STYLE, *targets[i:i + 4]] for i in range(0, len(targets), 4)]
    requested = set(dates(start, end))
    raw, batches = [], []
    with requests.Session() as session:
        for number, names in enumerate(groups, 1):
            payload = {
                "startDate": start.isoformat(),
                "endDate": end.isoformat(),
                "timeUnit": "date",
                "keywordGroups": [{"groupName": name, "keywords": [name]} for name in names],
            }
            try:
                response = session.post(URL, headers=headers, json=payload, timeout=30,
                                        allow_redirects=False)
            except (requests.RequestException, ValueError):
                raise RuntimeError(f"네이버 API 연결 실패 (배치 {number}).") from None
            if response.status_code != 200:
                raise RuntimeError(f"네이버 API 응답 HTTP {response.status_code} (배치 {number}).")
            try:
                result = response.json()
                if any(result[field] != payload[field] for field in ("startDate", "endDate", "timeUnit")):
                    raise ValueError
                series = {}
                for group in result["results"]:
                    name = group["title"]
                    if name not in names or name in series:
                        raise ValueError
                    points = {}
                    for point in group["data"]:
                        period, ratio = point["period"], float(point["ratio"])
                        if period not in requested or period in points or not 0 <= ratio <= 100:
                            raise ValueError
                        points[period] = ratio
                    series[name] = points
                if set(series) != set(names):
                    raise ValueError
            except (ValueError, KeyError, TypeError, OverflowError):
                raise RuntimeError(f"네이버 API 응답 형식을 확인하세요 (배치 {number}).") from None
            raw.append({"batch": number, "keywords": names, "response": result})
            batches.append(series)
            print(f"분석 {number}/{len(groups)}: {response.status_code}", flush=True)
    return raw, batches


def update(db, end):
    last = db.execute("SELECT MAX(day) FROM observations").fetchone()[0]
    if last and last >= end.isoformat():
        print("요청 날짜까지 수집되어 저장된 데이터에서 보고서를 다시 생성합니다.")
        return

    if last:
        # Re-fetch seven days for revisions. Calibrate on the preceding 28 days.
        refresh = date.fromisoformat(last) - (REFRESH_DAYS - 1) * DAY
        start = refresh - RANK_DAYS * DAY
        reference = dict(db.execute(
            "SELECT day, score FROM observations WHERE keyword = ? AND day >= ? AND day < ? AND score > 0",
            (ANCHOR_STYLE, start.isoformat(), refresh.isoformat()),
        ))
    else:
        start = refresh = six_month_start(end)

    print(f"수집 요청 {start} ~ {end} ({len(STYLES)}개 검색어)", flush=True)
    raw, batches = collect(start, end)
    common_anchor_days = set(dates(start, end))
    for batch in batches:
        common_anchor_days.intersection_update(
            day for day, value in batch[ANCHOR_STYLE].items() if value > 0
        )
    latest = max(common_anchor_days, default="")
    if not latest or (last and latest < last):
        raise RuntimeError("배치에 공통으로 집계된 최신 기준일을 확인할 수 없습니다.")

    if not last:
        first_anchor = batches[0][ANCHOR_STYLE]
        baseline = sorted(common_anchor_days & set(dates(start, start + (RANK_DAYS - 1) * DAY)))
        if len(baseline) < MIN_OVERLAP:
            raise RuntimeError("첫 28일의 공통 기준 검색어 데이터가 부족합니다.")
        base_mean = mean(first_anchor[day] for day in baseline)
        reference = {day: first_anchor[day] / base_mean * 100 for day in baseline}

    periods = dates(refresh, date.fromisoformat(latest))
    rows = []
    for number, batch in enumerate(batches, 1):
        anchor = batch[ANCHOR_STYLE]
        factors = [score / anchor[day] for day, score in reference.items()
                   if day in common_anchor_days]
        if len(factors) < MIN_OVERLAP:
            raise RuntimeError(f"기존 데이터와 겹치는 공통 기준일이 부족합니다 (배치 {number}).")
        factor = median(factors)
        for name, values in batch.items():
            if number > 1 and name == ANCHOR_STYLE:
                continue
            rows.extend((day, name, values[day] * factor
                         if day in values and day in common_anchor_days else None)
                        for day in periods)

    db.executemany(
        "INSERT INTO observations VALUES (?, ?, ?) "
        "ON CONFLICT(day, keyword) DO UPDATE SET score = excluded.score", rows
    )
    db.execute("INSERT OR REPLACE INTO metadata VALUES ('raw', ?)", (json.dumps(raw, ensure_ascii=False),))
    print(f"저장 대상 {refresh} ~ {latest}, {len(rows):,}행")
    if latest < end.isoformat():
        print(f"{end}까지의 집계를 기다리는 중입니다. 다음 실행에서 다시 조회합니다.")


def period_average(values, days):
    observed = [values[day] for day in days if values.get(day) is not None]
    return (mean(observed) if len(observed) == len(days) else None, len(observed))


def summarize(series, end):
    recent_days = dates(end - (RANK_DAYS - 1) * DAY, end)
    previous_days = dates(end - (2 * RANK_DAYS - 1) * DAY, end - RANK_DAYS * DAY)
    anchor_recent, _ = period_average(series[ANCHOR_STYLE], recent_days)
    summary = []
    for name, category in STYLES.items():
        previous, _ = period_average(series[name], previous_days)
        recent, coverage = period_average(series[name], recent_days)
        interest = recent / anchor_recent * 100 if recent is not None and anchor_recent else None
        growth = (recent / previous - 1) * 100 if recent is not None and previous else None
        summary.append({
            "style": name,
            "category": category,
            "previous_index": round(previous, 3) if previous is not None else None,
            "recent_index": round(recent, 3) if recent is not None else None,
            "growth_pct": round(growth, 2) if growth is not None else None,
            "relative_to_anchor_pct": round(interest, 3) if interest is not None else None,
            "status": "insufficient_data" if interest is None else ("ok" if recent > 0 else "no_signal"),
            "recent_days_observed": coverage,
        })
    return sorted(summary, key=lambda row: (row["relative_to_anchor_pct"] is not None,
                                           row["relative_to_anchor_pct"]), reverse=True)


def ranked_summary(summary):
    group_counts = dict.fromkeys(STYLE_GROUPS, 0)
    ranks = []
    for position, row in enumerate(summary, 1):
        group = style_group(row["category"])
        has_rank = row["relative_to_anchor_pct"] is not None
        if has_rank:
            group_counts[group] += 1
        ranks.append({
            "rank": position if has_rank else None,
            "group": group,
            "group_rank": group_counts[group] if has_rank else None,
            **row,
        })
    return ranks


def observation_series(observations):
    series = {name: {} for name in STYLES}
    for day, name, score in observations:
        series[name][day] = score
    return series


def data_coverage(observations):
    observed = sum(score is not None for _, _, score in observations)
    return {
        "keyword_count": len({name for _, name, _ in observations}),
        "day_count": len({day for day, _, _ in observations}),
        "total_rows": len(observations),
        "observed_rows": observed,
        "missing_rows": len(observations) - observed,
    }


def atomic_write(path, write, encoding="utf-8"):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding=encoding,
                            newline="", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            write(temp)
            temp.close()
            os.replace(temp_path, path)
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)


def write_csv(path, header, rows):
    def write(file):
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    atomic_write(path, write, encoding="utf-8-sig")


def dashboard_chart(name, values, anchor, days):
    left, right, top, bottom = 69, 855, 20, 263
    final = len(days) - 1
    ceiling = max(1, *(value for line in (values, anchor) for value in line if value is not None))

    def x(index):
        return left + (right - left) * index / max(1, final)

    def y(value):
        return bottom - (bottom - top) * value / ceiling

    parts = [f'<svg viewBox="0 0 880 310" role="img" aria-label="{escape(name)} 일별 검색 관심도">']
    for tick in range(5):
        value = ceiling * tick / 4
        height = y(value)
        parts.append(f'<line x1="{left}" x2="{right}" y1="{height:.2f}" y2="{height:.2f}" />')
        parts.append(f'<text x="{left - 8}" y="{height + 5:.2f}" text-anchor="end">{value:.1f}</text>')
    for index in sorted({0, round(final / 3), round(final * 2 / 3), final}):
        align = "start" if index == 0 else "end" if index == final else "middle"
        parts.append(f'<text x="{x(index):.2f}" y="{bottom + 26}" text-anchor="{align}">{days[index]}</text>')

    lines = [("keyword", values)]
    if name != ANCHOR_STYLE:
        lines.insert(0, ("anchor", anchor))
    for css_class, line in lines:
        path, points = [], []
        for index, value in enumerate(line):
            if value is None:
                continue
            px, py = f"{x(index):.2f}", f"{y(value):.2f}"
            command = "L" if index > 0 and line[index - 1] is not None else "M"
            path.append(f"{command}{px} {py}")
            points.append(f'<circle cx="{px}" cy="{py}" r="2"><title>{days[index]} · {value:.2f}</title></circle>')
        parts.append(f'<g class="{css_class}"><path d="{" ".join(path)}" />{"".join(points)}</g>')
    parts.append("</svg>")
    return "".join(parts)


def render_dashboard(observations, series, days, ranks):
    template = (BASE_DIR / "trend_dashboard.html").read_text(encoding="utf-8")
    coverage = data_coverage(observations)
    anchor = [series[ANCHOR_STYLE].get(day) for day in days]
    sections = []
    charts = []
    for group, label in STYLE_GROUPS.items():
        table_rows = []
        for row in ranks:
            if row["group"] != group:
                continue
            name = row["style"]
            target = f'{group}-{len(table_rows) + 1}'
            growth = row["growth_pct"]
            interest = row["relative_to_anchor_pct"]
            table_rows.append(
                f'<tr><td>{row["group_rank"] or "—"}</td>'
                f'<td><a href="#{target}">{escape(name)}</a></td>'
                f'<td>{f"{growth:+.2f}%" if growth is not None else "—"}</td>'
                f'<td>{row["recent_days_observed"]}/{RANK_DAYS}</td>'
                f'<td>{f"{interest:.3f}" if interest is not None else "—"}</td></tr>'
            )
            values = [series[name].get(day) for day in days]
            observed = sum(value is not None for value in values)
            open_attr = " open" if name == ANCHOR_STYLE else ""
            charts.append(
                f'<details class="keyword-chart"{open_attr}><summary>{escape(name)}</summary>'
                f'<div id="{target}">{dashboard_chart(name, values, anchor, days)}'
                f'<p>표시 기간 관측 {observed}/{len(days)}일</p></div></details>'
            )
        sections.append(
            f'<section><h2>{label} 순위 ({len(table_rows)}개)</h2><div class="table-scroll">'
            '<table><thead><tr><th>순위</th><th>검색어</th><th>변화율</th>'
            '<th>관측일</th><th>상대 관심도</th></tr></thead>'
            f'<tbody>{"".join(table_rows)}</tbody></table></div></section>'
        )
    replacements = {
        "__COVERAGE__": (
            f'누적 관측 {coverage["observed_rows"]:,}건 / 전체 {coverage["total_rows"]:,}개 조합'
            f' · 미관측 {coverage["missing_rows"]:,}건'
            f' · 검색어 {coverage["keyword_count"]}개 · {coverage["day_count"]}일'
        ),
        "__PERIOD__": f"{days[0]} ~ {days[-1]}",
        "__BASELINE__": observations[0][0],
        "__ANCHOR__": escape(ANCHOR_STYLE),
        "__RANKINGS__": "\n".join(sections),
        "__CHARTS__": "\n".join(charts),
    }
    for token, content in replacements.items():
        template = template.replace(token, content)
    return template


def export(db):
    observations = db.execute(
        "SELECT day, keyword, score FROM observations ORDER BY day, keyword"
    ).fetchall()
    series = observation_series(observations)

    end = date.fromisoformat(observations[-1][0])
    chart_days = dates(max(six_month_start(end), date.fromisoformat(observations[0][0])), end)
    summary = summarize(series, end)
    ranks = ranked_summary(summary)

    write_csv(DATA_DIR / "daily.csv", ("date", "keyword", "category", "daily_index"),
              ((day, name, STYLES[name], round(score, 6) if score is not None else None)
               for day, name, score in observations))
    write_csv(DATA_DIR / "ranking.csv", tuple(ranks[0]), (row.values() for row in ranks))
    dashboard = render_dashboard(observations, series, chart_days, ranks)
    atomic_write(DATA_DIR / "dashboard.html", lambda f: f.write(dashboard))
    raw = db.execute("SELECT value FROM metadata WHERE key = 'raw'").fetchone()[0]
    atomic_write(BASE_DIR / "trend_raw.json", lambda f: f.write(raw))
    atomic_write(BASE_DIR / "trend_summary.json", lambda f: json.dump(summary, f, ensure_ascii=False, indent=2))

    print("\n=== 최근 28일 헤어 트렌드 순위 ===")
    for group, label in STYLE_GROUPS.items():
        print(f"\n[{label}]")
        for row in ranks:
            if row["group"] == group:
                print(f"{row['group_rank'] or '—'}. {row['style']} | "
                      f"관심도 {row['relative_to_anchor_pct']} | 관측 {row['recent_days_observed']}/28일")
    print(f"저장 완료: {DATA_DIR}")


def main():
    DATA_DIR.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DATA_DIR / "trends.sqlite3", timeout=600)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS observations (day TEXT NOT NULL, keyword TEXT NOT NULL, "
                "score REAL, PRIMARY KEY (day, keyword))"
            )
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            update(db, datetime.now(KST).date() - DAY)
        # Serialize exports too, reading the latest committed snapshot.
        with db:
            db.execute("BEGIN IMMEDIATE")
            export(db)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, sqlite3.Error) as exc:
        print(f"트렌드 수집/보고서 오류: {exc}", file=sys.stderr)
        sys.exit(1)
