# 네이버 헤어 검색 트렌드

## 실행

VS Code에서 프로젝트 폴더를 열고 PowerShell 터미널에서 실행합니다.

```powershell
python -X utf8 naver_trends.py
Invoke-Item .\trend_data\dashboard.html
```

`requests`가 없는 Python 환경에서는 `python -m pip install requests`로 설치합니다. 기존 `naver_key.txt`의 `naver_api_hub` 설정을 사용합니다. 이 파일과 키 값은 공유 대상에서 제외하세요.

기존 신규 스타일 탐색·검증과 추천 파일까지 갱신하려면 `python -X utf8 run_pipeline.py`를 실행합니다. 이 파이프라인이 사용하는 `trend_summary.json`과 최근 API 조회 배치를 담는 `trend_raw.json`도 생성됩니다.

| 결과 파일 | 내용 |
| --- | --- |
| `trend_data/dashboard.html` | 브라우저에서 바로 보는 최근 6개월 추이와 최근 28일 순위. 검색어를 선택하면 기준어와 함께 날짜별 지수를 표시합니다. |
| `trend_data/daily.csv` | 누적 일별 지수. API에서 관측값을 반환하지 않은 날짜는 빈칸으로 저장합니다. |
| `trend_data/ranking.csv` | 45개 검색어의 최근 28일 상대 관심도, 순위, 변화율, 관측일 수. |
| `trend_data/trends.sqlite3` | 날짜·키워드 조합을 고유 키로 삼는 누적 저장소. |
| `recommendations.json` | 앱에 전달할 파일. 추천 목록, 누적 트렌드, 급상승 스타일, 신규 검토 후보를 포함합니다. |

저장소에는 위 결과 파일의 스냅샷이 포함되어 있습니다. 처음 내려받은 뒤 실행하면 `trend_data/trends.sqlite3`의 최신 저장일에 이어 수집합니다. 네이버 API 키는 실행 환경에 별도로 설정합니다.

## 앱 전달용 JSON

- `trend_history.coverage`는 누적 검색어 수(`keyword_count`), 날짜 수(`day_count`), 전체 날짜·검색어 조합 수(`total_rows`), 값이 있는 행 수(`observed_rows`), 빈 행 수(`missing_rows`)를 제공합니다. 관측 행 수는 네이버 검색 횟수와 구분해 표시하세요.
- `trend_history.styles`는 최근 28일 상대 관심도 순으로 정렬된 전체 키워드 목록입니다. 순위 산정에 필요한 관측일이 부족하면 `rank`가 `null`입니다.
- 순위 화면은 `group`이 `hair`인 컷·펌과 `color`인 염색을 따로 표시하고, 각 분류 안에서 `group_rank`를 사용합니다. 그룹별 일별 순위는 `daily_group_rank[i]`입니다. 그룹 이름은 `trend_history.groups`에 있습니다.
- `trend_history.dates[i]`에 해당하는 값은 각 스타일의 `daily_index[i]`와 `daily_rank[i]`에서 읽습니다. 누적된 전체 날짜가 들어가며, 관측이 없는 날은 두 값이 모두 `null`입니다. 일별 지수가 같은 키워드는 같은 일별 순위를 받습니다.
- `rising_styles`에는 기존 키워드 중 직전 28일 대비 15% 이상 상승한 항목을 담습니다. `review_candidates`는 기존 목록 밖에서 발견한 검토 후보이며, 분석 기간은 `candidate_review_period`에 있습니다.
- 저장한 데이터로 JSON만 다시 만들려면 `python -X utf8 build_recommendations.py`를 실행합니다. 예약 작업에서 추이와 신규 후보까지 갱신하려면 아래 스케줄러의 인수를 `-X utf8 run_pipeline.py`로 지정합니다.

## 수집과 비교 기준

- 최초 실행은 한국 시간 어제까지 달력 기준 6개월을 조회합니다. 기준어인 `레이어드컷`을 매 요청에 포함하고 다른 검색어를 최대 4개씩 묶어 총 11회 조회합니다.
- 일별 지수는 최초 조회의 첫 28일 중 관측된 기준어 평균을 100으로 맞춥니다. 이후 배치별로 같은 날짜에 관측한 기준어 값의 배율을 구하고 중앙값을 적용합니다. 차트에서 기준어 자체의 오르내림도 볼 수 있습니다.
- 갱신은 저장된 최신일을 포함한 7일과 이후 날짜를 다시 조회하고, 그 앞 28일을 척도 연결에 사용합니다. 여러 날 실행을 놓쳤으면 밀린 날짜를 함께 채웁니다. 어제까지 이미 수집했다면 API 호출을 생략합니다. 어제 집계가 지연되면 다음 실행에서 다시 확인합니다. 배치 요청 실패나 공통 기준일 부족 시 이번 갱신을 취소합니다.
- 순위는 최근 28일을 모두 관측한 키워드를 대상으로 같은 기간의 기준어 평균을 100으로 둡니다. 변화율은 앞선 28일도 모두 관측했을 때 계산합니다.
- API 지수는 요청별 최댓값이 100인 상대값입니다. 보정 지수는 검색 건수나 점유율로 환산할 수 없고, 반올림과 네이버 재집계 때문에 척도를 연결할 때 오차가 생길 수 있습니다. [NAVER API HUB 검색어 트렌드 조회](https://api.ncloud-docs.com/docs/naver-api-hub-search-trend)

## Windows 작업 스케줄러 설정

프로젝트 폴더의 PowerShell에서 아래 두 값을 확인합니다.

```powershell
python -c "import sys; print(sys.executable)"
(Get-Location).Path
```

Windows **작업 스케줄러 → 작업 만들기**에서 다음과 같이 설정합니다.

1. **일반**에서 이름을 `NaverHairTrendsDaily`로 지정합니다. PC에 로그인한 동안 실행하려면 **사용자가 로그온할 때만 실행**을 선택합니다.
2. **트리거**에서 **매일 오전 9시**를 지정합니다. Windows 표준 시간대가 한국이면 한국 시간으로 실행됩니다.
3. **동작**에서 **프로그램 시작**을 선택합니다. **프로그램/스크립트**에는 위 첫 명령으로 확인한 Python 실행 파일 경로, **인수 추가**에는 `-X utf8 naver_trends.py`, **시작 위치**에는 두 번째 명령으로 확인한 프로젝트 경로를 입력합니다.
4. **설정**에서 예약된 시작을 놓친 경우 가능한 즉시 실행하도록 켭니다. 작업이 이미 실행 중이면 새 인스턴스를 시작하지 않도록 설정합니다. 필요하면 실패 시 15분 간격으로 최대 3회 다시 시작하도록 설정합니다.
5. 저장한 작업을 우클릭해 **실행**하고, **마지막 실행 결과**와 `trend_data` 파일을 확인합니다. Excel에서 CSV를 열어 둬 파일 교체가 실패하면 CSV를 닫고 다시 실행합니다.
