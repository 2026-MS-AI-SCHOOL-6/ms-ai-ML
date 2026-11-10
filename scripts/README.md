# MIRO API 부하 테스트

스타일·색상 목록 조회와 사진 합성 작업 접수를 각각 최대 100명의 가상 사용자로 시험합니다. 가상 사용자마다 목록 조회 한 차례 또는 합성 작업 한 건을 수행합니다.

## 준비

- Python 3이 필요합니다. 추가 패키지는 설치할 필요가 없습니다.
- SSH 터널을 열어 테스트할 MIRO 백엔드에 연결합니다. 기본 주소는 `http://127.0.0.1:3000`이며, 터널의 로컬 포트가 다르면 `--port`를 지정합니다.
- 합성에는 테스트용 JPG 파일이 필요합니다. 아래 예시는 저장소 루트에 준비한 `source.jpg`를 사용합니다. 목록 API `GET /api/styles`와 `GET /api/colors`에서 유효한 스타일·색상 ID를 확인하세요.

## 실행

저장소 루트에서 실행합니다. 먼저 1명으로 확인한 뒤, 팀에서 부하를 걸어도 되는 환경에서 10명, 30명, 100명 순으로 늘립니다.

### 목록 조회

```powershell
python scripts/miro_load_test.py browse --users 1
python scripts/miro_load_test.py browse --users 100
```

`GET /api/styles`와 `GET /api/colors`의 응답을 확인합니다.

### 사진 합성 및 대기열

```powershell
python scripts/miro_load_test.py jobs --users 1 --submit --image source.jpg --style-id style_13 --color-id color_01 --length medium --style layered --color "#1A1A1A"
```

예시 ID는 미디엄 레이어드와 내추럴 블랙입니다. `--submit`은 서버에 실제 작업을 등록합니다. 스크립트는 `POST /api/jobs`로 접수한 뒤 `GET /api/jobs/{id}`로 상태를 조회합니다. 약 2초마다 이번 실행에서 접수·대기·처리·완료된 건수와, 서버가 제공한 최대 대기 순번 및 예상 대기 시간을 출력합니다.

## 결과 읽기

| 항목 | 의미 |
| --- | --- |
| `passed` | 모든 사용자의 조회 또는 합성이 성공하면 `true`. `--max-p95`를 지정하면 해당 시간 기준도 충족해야 함 |
| `accepted` / `complete` | 접수된 합성 작업 수 / 완료 상태를 확인한 작업 수 |
| `rejected` / `failed` / `unconfirmed` | 접수 실패 / 서버가 실패 상태를 반환 / 제한 시간이나 상태 조회 오류로 완료 여부를 확인하지 못함 |
| `peak_position` / `peak_eta_seconds` | 서버 응답에서 관측한 최대 순번 / 최대 예상 대기 시간(초) |
| `p95_seconds.submit` | 거절을 포함한 제출 응답 시간의 95번째 백분위수 |
| `p95_seconds.complete` | 완료된 작업만의 완료 확인 시간 p95. 상태 조회 간격이 포함됨 |
| `errors` | 오류 메시지별 건수 |

예를 들어 `--max-p95 120`은 모두 성공하고 해당 모드의 p95가 120초 이내일 때 통과합니다. 합성 완료 확인 제한 시간은 기본 900초이며 `--timeout`으로 조정할 수 있습니다.
