# ms-ai-ML 추론 서버 (serving)

사진에서 머리카락을 오려내고(경계 모델), 고른 스타일 태그대로 새 머리를 그려(그리기 모델) 돌려주는 FastAPI 서버입니다. 경계 모델은 SegFormer-B5이고, 그리기 모델은 서버 설정 두 벌로 갈립니다. v2는 선택·염색을 FLUX.2 klein 4B 증류판 + 팀 LoRA(fp16)로, 참고 사진을 HairFastGAN으로 그립니다(3-2). v1은 세 연산 모두 HairFastGAN입니다(3-3). 합성 연산은 세 가지입니다: 선택 모드(`/v1/transform`), 염색 모드(`/v1/dye`, 3-5), 참고 사진 모드(`/v1/reference`, v1·v2 모두 HairFastGAN, 3-4). 처음 요청은 `/v1/{연산}`, 재생성은 `/v1/{연산}/retry`로 보냅니다(3-6). 모델 경로를 넣기 전에는 그 단계가 스텁으로 동작해서, 가중치가 없어도 서버가 뜨고 API 모양은 그대로입니다.

## 1. 경로

| 경로 | 하는 일 | 보내는 것 | 받는 것 |
|---|---|---|---|
| `GET /health` | 헬스체크 | 없음 | `{"status":"ok", "state":"loading\|ready\|error", "ready":..., ...}` |
| `POST /v1/infer` | 연결 테스트 (기존 그대로) | multipart `image` | 가운데에 "ML passed" 도장을 찍은 사진 |
| `POST /v1/transform` | 선택 모드 (BE가 부름) | multipart `image` + `style`, `length`, `curl`, `color` | 새 머리를 그린 512×512 JPEG. 받은 태그는 헤더 `X-Style`·`X-Length`·`X-Curl`·`X-Color`로 그대로, 쓴 씨앗은 `X-Seed` |
| `POST /v1/dye` | 염색 모드: 머리 모양은 그대로, 색만 | multipart `image` + `color` | 색만 바꾼 512×512 JPEG (`X-Color`, `X-Seed`) |
| `POST /v1/reference` | 참고 사진 모드 (FE·BE에는 아직 없음) | multipart `image`(원본: 손님 얼굴) + `reference`(참고: 머리를 가져올 사람) + `color`(`straight` = 참고 사진 색 그대로, 기본 / 컬러 modelTag) + `output`(`jpeg`·`sheet`) + `cutout`(기본 `true`) | 참고 사진의 머리를 옮긴 512×512 JPEG, 또는 단계별 그림 한 장 (`X-Seed`, `X-Cutout`) |
| `POST /v1/transform/retry`, `/v1/dye/retry`, `/v1/reference/retry` | 재생성 (3-6) | 처음 요청과 같은 칸 + `retry`(재시도 횟수, BE가 셈. 비우면 0) | 씨앗 = 42 + `retry`로 다시 그린 결과 (`X-Seed`). 처음 요청과 다른 그림 |
| `POST /v1/test/styles` | 시험: 모든 스타일 · 기장 · 컬 | `image` + `color`(modelTag 하나, 기본 `black hair`) + `output`(`jpeg`·`zip`) | 조합 88개를 그린 표 한 장(JPEG) 또는 ZIP |
| `POST /v1/test/colors` | 시험: 모든 스타일 · 기장 × 컬러 | `image` + `style`(비우면 전부, modelTag 하나) + `output`(`jpeg`·`zip`) | 스타일·기장 49쌍 × 컬러 19개 = 931개 표 한 장 또는 ZIP. 컬은 기본 컬 |

- `/v1/transform`은 `/v1/infer`와 구조가 같습니다. 같은 `image` 필드로 사진을 받고, 태그 네 개만 더 받습니다. 태그 이름은 BE `imageService.js`가 이미 보내는 이름과 같고, 값은 BE DB의 `modelTag`입니다(4장).
  - **FE와 같은 사진으로 처리:** FE는 자르기 창에서 정사각형으로 자른 뒤 512×512 JPEG(품질 0.92)로 보내고(`FE/src/utils/cropImage.js`), BE는 그 파일을 그대로 넘깁니다. 그래서 서버는 512×512 JPEG가 아닌 사진(Swagger·curl로 올린 원본)을 같은 모양으로 바꾼 뒤 처리합니다: 짧은 쪽(세로 사진은 양옆, 가로 사진은 위아래)을 가장자리 픽셀로 채워 정사각형 → 512×512 → JPEG 품질 92. FE와 달리 자르지 않는 것은 시험 사진의 어깨·정수리가 잘려 나오지 않게 하려는 것이고, 그냥 512×512로 늘리지 않는 것은 얼굴이 옆으로 넓어지기 때문입니다(413×531 증명사진이면 29%). FE 코드(`cropImage.js`)를 옮겨 적은 흉내라서 `app/mock.py`에 따로 두었고, FE가 바뀌면 같이 고칩니다. 결과도 512×512 JPEG입니다. FE → BE로 온 사진은 그대로 씁니다. `/v1/infer`(연결 테스트)는 바꾸지 않습니다.
  - **받은 태그 되돌려 주기(로그용):** 응답 본문은 사진 그대로 두고, 받은 값 네 개를 헤더 `X-Style`·`X-Length`·`X-Curl`·`X-Color`로 돌려줍니다(오류 응답 422·400에도 붙음). BE는 `mlResponse.headers['x-style']`처럼 읽어 로그에 남기면 됩니다. 한글·줄바꿈처럼 헤더에 못 쓰는 글자는 `%XX`로 바뀝니다. ML 서버 로그에도 `합성 요청: style=... length=... curl=... color=...`가 남습니다.
  - **Swagger에서 바로 시험:** 태그 네 칸이 DB modelTag 드롭다운이고, **고른 스타일에 있는 기장만, 고른 스타일·기장에 있는 컬만 보입니다**(지금 값이 없어지면 남은 첫 값으로 바뀜). 처음 값은 실제 있는 조합(misty perm · long hair · S-curl · black hair)입니다. 기본 Swagger는 칸끼리 이어진 목록이 없어서 `/docs`가 조합표(`data/prompts.json`의 `shapes`)와 보조 스크립트(`app/static/docs/combos.js`)를 넣어 줍니다. 서버는 글자로 받아 다시 검사하므로 curl·BE가 없는 조합을 보내면 422와 함께 그 스타일에서 고를 수 있는 기장·컬을 알려 줍니다(대소문자·띄어쓰기는 무시).
- **여러 조합을 한 번에 (`/v1/test/styles`, `/v1/test/colors`, Swagger 시험 묶음):** 사진 하나로 여러 조합을 그려 표 한 장으로 돌려줍니다. 사진은 `/v1/transform`과 같이 512×512로 맞춥니다. 맨 위에 보낸 사진과 경계 추출이 나옵니다. 컬러까지 모두 곱하면 1,672개라 둘로 나눴습니다. 태그 칸은 BE가 보내는 값과 같은 modelTag만 받습니다.
  - `styles`: BE DB의 스타일·기장·컬 88개 × 컬러 하나(기본 `black hair`). 표의 한 줄이 스타일, 칸 아래에 기장·컬.
  - `colors`: 스타일·기장 49쌍 × 컬러 19개. 컬은 스타일·기장마다 하나: 스트레이트, 없으면 C컬 → S컬 → J컬(`app/batch.py`의 `DEFAULT_CURLS`). `style`을 비우면(Swagger의 `--`) 모든 스타일, modelTag를 고르면 그 스타일만입니다.
  - 같은 결과는 한 번만 그립니다. HairFastGAN은 기장·컬별 참고 사진이 없으면 스타일 카드 하나로 그려서, 같은 스타일은 기장·컬이 달라도 결과가 같습니다. 그래서 그리는 횟수는 `styles` 29번, `colors` 551번입니다(이 PC CPU 한 번 약 12초: `styles` 약 6분, `colors` 한 스타일 약 4분, 전부는 2시간 가까이).
  - `output`을 ZIP으로 고르면 표 한 장, 보낸 사진·경계, 결과 원본(같은 결과는 한 장), `manifest.csv`(조합마다 어느 파일인지, 엑셀로 열림)가 들어 있습니다.
  - 진행 상황은 `/health`의 `batch`와 서버 로그(`docker logs -f vi-ml`)에 나옵니다. 한 번에 하나만 돌고(409), 브라우저를 닫으면 다음 조합에서 멈춥니다. 한 조합씩 GPU를 잡았다 놓아서 그 사이에 BE 요청이 끼어듭니다.
  - 같은 사진이 다시 오면 경계 추출·얼굴 맞추기를 다시 하지 않습니다(마지막 사진 하나만 기억). 반복 시험도 그만큼 빨라집니다.
- **참고 사진 모드 (`/v1/reference`):** 원본 사진(`image`, 손님 얼굴)과 참고 사진(`reference`, 머리를 가져올 사람)을 받아, 참고 사진의 머리 모양·색을 원본 사진에 옮깁니다(3-4). `color`가 `straight`(기본)면 참고 사진 색 그대로이고, 컬러(modelTag)를 고르면 머리 모양은 참고 사진대로 두고 색만 그 컬러로 바꿉니다. `color`는 꼭 보내야 해서, 색을 바꾸지 않을 때도 빈 값 대신 `straight`를 보냅니다(대소문자·띄어쓰기는 무시). 두 사진 모두 `/v1/transform`처럼 512×512로 맞추고, 참고 사진에도 얼굴이 보여야 합니다. `output=sheet`면 오려낸 참고 사진과 HairFastGAN 입출력을 한 장으로, `cutout=false`면 오려내지 않고 넘깁니다(비교 시험용). 오류는 원본·참고 사진에서 얼굴을 못 찾거나 참고 사진에서 머리카락을 못 찾거나 목록에 없는 컬러면 422, 참고 사진 모드가 없는 설정(klein인데 `HAIRFAST_DIR` 없음)이거나 참고 사진 모델만 불러오지 못했으면 503입니다. `/health`의 `reference`가 `hairfast`면 켜진 것이고, `error`면 이유가 `reference_error`에 있습니다(이때도 태그 모드는 동작). 응답 헤더 `X-Cutout`(`yes`·`no`)으로 실제로 오려냈는지 봅니다.
- **염색 모드 (`/v1/dye`):** 사진과 컬러를 받아 머리 모양은 그대로 두고 색만 바꿉니다(3-5). style·length·curl은 받지 않습니다(보내도 무시). 컬러가 비었거나 목록에 없거나, 사진에서 머리카락을 못 찾으면(사진의 1% 미만) 422입니다. `/health`의 `dye`로 이 모드를 그리는 모델을 봅니다.
- **재생성 (`/v1/{연산}/retry`):** 처음 요청은 `/v1/transform`·`/v1/dye`·`/v1/reference`로, 재시도할 때마다 같은 칸에 재시도 횟수 `retry`(BE가 셈)를 더해 `/retry`로 보냅니다. 처음 요청은 그리는 모델의 기본 씨앗(HairFastGAN 3407, klein `PAINT_SEED` 기본 0), 재생성은 42 + `retry`(없으면 42)라서 둘의 그림이 다릅니다. 쓴 씨앗은 응답 헤더 `X-Seed`로 돌아옵니다. 같은 사진·입력·씨앗이면 언제나 같은 그림입니다(3-6).
- `/health`는 서버가 떠 있으면 항상 200입니다(BE·FE·CI가 `status`를 봅니다). 모델은 서버가 뜬 뒤 백그라운드에서 올리므로, 다 올라왔는지는 `state`가 `ready`인지로 봅니다. 응답에는 단계별 적재 시간, 조합 수, 임베딩 RAM, GPU 메모리, 프로세스 RAM(`ram_mb`), v2의 GPU 자리(`gpu_slot`: 지금 GPU에 있는 그리기 모델, 바꿔 올린 횟수, 5-1), klein 인페인트를 켰는지(`painter.inpaint`, 3-7)도 들어 있습니다.

| `/v1/transform` 응답 | 뜻 |
|---|---|
| 200 | 성공. 헤더 `X-Style`·`X-Length`·`X-Curl`·`X-Color`(받은 태그 그대로), `X-Elapsed-Ms`(처리 시간), `X-Models`(쓴 모델), `X-Seed`(쓴 씨앗), `X-Memory`(그린 직후 GPU·RAM, 5-1), `X-Inpaint`(klein이 다시 그린 곳의 비율, 사진 전체면 `off`, 3-7. `/v1/dye`도 같음) |
| 400 | 이미지 파일을 읽을 수 없음 |
| 422 | 태그가 빠졌거나 비었음, 조합 JSON에 없는 조합, 얼굴을 찾지 못함(HairFastGAN), 참고 사진 없음 |
| 503 | 모델을 불러오는 중(`Retry-After: 30`)이거나 불러오지 못함 (`/health`의 `error`) |
| 500 | 합성 중 오류 (VRAM 부족, 숫자 넘침 등. `detail`에 이유) |

```bash
# 내 PC에서 띄운 서버는 8001, SSH 터널로 붙은 Azure 서버는 8000 (7장)
curl -s localhost:8001/health
curl -o out.jpg -F "image=@face.jpg;type=image/jpeg" -F "style=hush cut" -F "length=long hair" \
     -F "curl=S-curl" -F "color=ash brown hair" localhost:8001/v1/transform
curl -o ref.jpg -F "image=@face.jpg;type=image/jpeg" -F "reference=@style.jpg;type=image/jpeg" localhost:8001/v1/reference
curl -o dye.jpg -F "image=@face.jpg;type=image/jpeg" -F "color=ash brown hair" localhost:8001/v1/dye
# 재생성: 같은 칸 + retry (BE가 센 횟수) → 씨앗 42 + retry
curl -o retry.jpg -F "image=@face.jpg;type=image/jpeg" -F "style=hush cut" -F "length=long hair" \
     -F "curl=S-curl" -F "color=ash brown hair" -F "retry=1" localhost:8001/v1/transform/retry
```

## 2. 처리 순서

**시작할 때 (한 번, `app/engine.py`)**

1. 조합 JSON(`PROMPTS_FILE`, BE DB 카탈로그)을 읽습니다.
2. 그리기 모델을 올립니다(`PAINT_ENGINE`, 기본 `auto`: `PAINT_MODEL`이 있으면 klein, `HAIRFAST_DIR`가 있으면 hairfast, 둘 다 없으면 stub).
   - **klein:** Qwen3-4B(텍스트 인코더)만 먼저 올려 선택 조합 1,672개와 염색 문장 19개를 한 번에 인코딩하고, 결과를 CPU RAM에 fp16으로 얼려 둡니다. 그다음 Qwen을 내리고 klein 4B transformer를 fp16으로 올립니다. 팀 LoRA는 CPU에서 fp16 가중치에 합친 뒤 GPU로 옮깁니다. VAE는 fp32입니다(3-2).
   - **hairfast:** HairFastGAN을 올립니다(3-3). 참고 사진·염색 모드도 이것으로 그립니다.
   - klein이고 `HAIRFAST_DIR`가 있으면 참고 사진 모드용 HairFastGAN을 klein 다음에 올립니다(3-4). 이것만 실패하면 선택·염색 모드는 그대로 쓰고, 참고 사진 모드만 503이 됩니다(`/health`의 `reference_error`).
   - GPU가 있으면 그다음 두 그리기 모델의 원본을 CPU RAM에 복사하고 GPU에는 klein만 남깁니다(GPU 자리, 5-1).
3. 경계 모델(SegFormer-B5)을 `SEG_DEVICE`(auto: GPU가 있으면 GPU, 없으면 CPU)에 올립니다.

**요청마다 (`/v1/transform`)**

- **klein:** 사진 → 작업 크기(긴 변 `PAINT_SIZE`) → 머리카락·얼굴 찾기(좌우 뒤집기 TTA) → 학습과 같은 규칙으로 지우기(최장 길이 틀 ∪ 머리 15px − 눈썹~턱 얼굴 → 회색 128, 3-2) → 태그로 임베딩 찾기 → 지운 사진을 참고 사진으로 새로 그리기 → 그린 512×512를 그대로 돌려주기(`PASTE_BACK=0`). `PAINT_INPAINT=1`이면 새로 그릴 때 회색 자리(지운 곳을 8px 넓힌 곳) 밖을 원본 사진으로 잠그고, 디코딩을 두 번 해서(새 머리 찾기 → 머리만 통계) 나머지를 원본대로 둡니다(3-7).
- **hairfast:** 사진 → 머리카락 찾기 → 얼굴 맞추기(FFHQ 1024) → 태그로 참고 사진 고르기 → HairFastGAN → 원래 자리로 되돌리기 → 원본과 섞기(`HAIRFAST_PASTE`, 기본 `face`: 생성한 정사각형을 통째로 쓰고 얼굴만 원본, 3-3) → 원래 크기로.

**요청마다 (`/v1/reference`)** 얼굴 사진 → 머리카락 찾기 · 참고 사진 → 머리카락·얼굴 찾기 → 머리·얼굴만 남기고 흰색으로 칠하기 → HairFastGAN(얼굴, 오려낸 참고 사진을 모양·색 참고로) → 원래 자리로 되돌려 원본과 섞기(`HAIRFAST_PASTE`) → 원래 크기로.

**요청마다 (`/v1/dye`)** klein(v2): 사진 → 머리카락 찾기(머리가 사진의 1% 미만이면 422) → 원본 사진 그대로 + 염색 문장으로 그리기 → 그린 512×512 그대로(`PAINT_INPAINT=1`이면 선택 모드와 같은 회색 자리만 다시 그림, 얼굴을 못 찾으면 사진 전체, 3-7). HairFastGAN(v1): 사진 → 머리카락 찾기 → 얼굴 맞추기(FFHQ 1024) → HairFastGAN(얼굴, 모양 참고 = 손님 사진 그대로, 색 참고 = 손님 머리를 hexCode로 칠한 사진) → 원래 자리로 되돌려 원본과 섞기(`HAIRFAST_PASTE`) → 원래 크기로.

GPU는 한 번에 한 요청만 씁니다(lock, 모든 모드가 같이 씀). BE 워커도 기본으로 한 건씩 보냅니다(`WORKER_CONCURRENCY=1`). v2는 그리기 직전에 그 모드의 모델이 GPU에 없으면 바꿔 올립니다(선택·염색 = klein, 참고 사진 = HairFastGAN, 5-1).

## 3. 모델이 오면 (이식 방법)

설정은 모두 환경 변수입니다. 키와 설명은 [.env.sample](.env.sample)에 있고, 내 PC에서는 `serving/local.env`, 서버는 `serving/server_v1.env`·`server_v2.env` 중 쓸 쪽에 기록한 값을 레포 Secret `ML_ENV`에 넣습니다(7장, VI의 `T4 추론 서버 가이드.md` 6장). 서버 값을 바꾸면 `ML_ENV`를 고친 뒤 Actions에서 Run workflow로 다시 배포합니다.

서버 설정은 그리기 모델에 따라 두 벌이고, `PAINT_ENGINE` 하나로 갈립니다. 서버는 고른 모델에 필요한 경로가 비었거나 없으면 적재를 멈추고 이유를 `/health`의 `error`에 적습니다(`app/engine.py`의 `pick_engine`). 배포(`ci.yml`)도 같은 값으로 모델 준비와 기다리는 시간을 고릅니다.

| 파일 | `PAINT_ENGINE` | 합성 | 꼭 넣을 값 |
|---|---|---|---|
| `server_v1.env` | `hairfast` | 태그 모드: 원본 사진 → HairFastGAN(스타일 카드·hexCode로 칠한 카드) → 원본과 섞기(3-3). 참고 사진·염색 모드도 같은 HairFastGAN(3-4, 3-5) | `HAIRFAST_DIR`, `HAIRFAST_PASTE=face` |
| `server_v2.env` | `klein` | 선택 모드: 학습 규칙으로 지운 사진 + 조합 글자 임베딩 → klein 4B 증류판 + 팀 LoRA(fp16) → 그린 그림 그대로. 염색 모드: 원본 사진 + 염색 문장 → klein(3-5). 글자는 시작할 때 1,672 + 19개를 RAM에 만들어 둠. 참고 사진 모드는 함께 올린 HairFastGAN(3-4) | `PAINT_MODEL=/models/FLUX.2-klein-4B`, `PAINT_LORA`, `PAINT_STORAGE_DTYPE=float16`, `EMBED_CACHE_DIR`, `PASTE_BACK=0`, `PAINT_INPAINT=1`(3-7), 참고 사진 모드용 `HAIRFAST_DIR`·`HAIRFAST_PASTE` |

- 두 방식 모두 경계 모델(`SEG_CHECKPOINT`), Swagger의 FE 흉내(`app/mock.py`, 512×512), 조합 JSON, 시험 묶음, 참고 사진 모드(HairFastGAN)는 같이 씁니다. 바뀌는 것은 선택·염색 모드의 그리기 모델, 지우는 규칙, 섞는 법입니다.
- v2는 GPU에 그리기 모델을 하나만 둡니다(GPU 자리, 5-1). 세 모델을 함께 두면 참고 사진 요청 중 최대가 15.04GiB(VI의 `HANDOVER_3model_serving.md` 실측)라 T4 한도(ECC 켜짐 약 14.75 / 꺼짐 15.56GiB)에 걸립니다(2026-11-16 T4: ECC가 꺼져 15,929MiB인데도 선택 모드 다음 참고 사진 모드에서 500 "VRAM이 부족합니다"). 그래서 두 모델의 원본을 RAM에 두고, 모드가 바뀔 때만 바꿔 올립니다.
- klein은 첫 시작(또는 글자가 바뀐 뒤)에 글자 1,691개를 Qwen으로 인코딩해서 오래 걸립니다(T4 약 12분 추정: Qwen 약 8분 + klein·LoRA 약 2.5분 + HairFastGAN 1분. 배포는 20분까지 기다림). `EMBED_CACHE_DIR`에 저장해 두면 다음 시작부터는 파일에서 바로 읽습니다.
- v2는 `PASTE_BACK=0`입니다(2026-11-16 결정). klein이 그린 512×512를 그대로 돌려주므로 `PAINT_INPAINT=0`이면 얼굴·옷·배경도 klein이 다시 그린 것이고, 선택 모드에서는 지운 자리(사진의 32~48%)가 회색 스튜디오 배경처럼 그려집니다. `PASTE_BACK=1`이면 바뀐 곳만 원본에 붙입니다. `PAINT_INPAINT=1`(2026-11-18)이면 회색 자리 밖은 그리는 동안 원본으로 잠가서, 합성하지 않고도 얼굴 가운데·배경이 원본대로 남습니다(3-7).

### 3-1. 경계 모델

| 받은 것 | 할 일 |
|---|---|
| 지금 SegFormer-B5 가중치(`segformer-b5_hairseg_ep15_best.pt`, Learn-git 폴더에 있고 깃에서는 빠짐) | 내 PC: `SEG_CHECKPOINT=../../Learn-git/segformer-b5_hairseg_ep15_best.pt` (7장) / 서버: `SEG_CHECKPOINT=/models/hairseg/<파일>.pt` |
| 다시 학습한 SegFormer-B5 | 파일만 바꿉니다 (같은 `state_dict` 형식) |
| 다른 크기(B2 등)나 다른 구조 | `app/segmenter.py`의 `B5` 설정이나 클래스를 바꿉니다. `predict()`가 머리·얼굴 마스크를 돌려주면 나머지는 그대로입니다 |

### 3-2. 그리기 모델

`PAINT_MODEL`에는 diffusers 형식의 FLUX.2 klein 4B **증류판** 폴더(`/models/FLUX.2-klein-4B`)를 둡니다(VAE·스케줄러·Qwen3-4B를 여기서 읽습니다). 팀 LoRA는 기본판(`FLUX.2-klein-base-4B`)으로 학습했지만 평가·서비스는 증류판에 붙여 4단계로 그립니다. 임베딩 크기는 그 폴더의 `text_encoder` 설정에서 읽습니다. 학습 결과는 형태에 따라 하나만 더 넣습니다.

| 받은 것 | 설정 |
|---|---|
| LoRA 파일 (지금: 팀 LoRA step-010000) | `PAINT_LORA=/models/hair-klein-lora.safetensors`, `PAINT_LORA_SCALE=1.0`. 시작할 때 CPU에서 fp16 가중치에 합친(fuse) 뒤 내리고 GPU로 옮깁니다. 파일 metadata의 r 128 · alpha 64로 diffusers가 0.5배로 붙여 학습과 같습니다(시작 로그 `LoRA …: r 128 · alpha 64`) |
| 통째로 학습한 transformer (diffusers 폴더 또는 한 파일) | `PAINT_TRANSFORMER=/models/<폴더 또는 파일>` |
| (9B 때 방식) fp8 저장 | `PAINT_STORAGE_DTYPE=float8_e4m3fn`이면 fp8로 저장하고 층마다 계산 dtype으로 올려 계산합니다. `tools/save_fp8.py`로 fp8 폴더를 만들어 `PAINT_TRANSFORMER`에 넣을 수도 있습니다. 4B는 fp16으로 T4에 들어가서 쓰지 않습니다 |

**학습 담당에게 받아서 맞춘 값** (팀 LoRA의 학습 조건. 다르면 LoRA가 학습한 대로 동작하지 않습니다. A100 `HANDOVER_ml_server_v2plus.md` 1-7)

| 값 | 설정 | 지금 값 |
|---|---|---|
| 선택 모드 입력 (지우기) | `app/service` (학습 키트 `inputs.py` · `erase_zones.npz`를 고치지 않고 그대로 씀) | (최장 길이 틀 ∪ 머리 15px) − 남길 얼굴 → 회색 128. 얼굴 상자는 SegFormer 얼굴을 눈썹~턱으로 보정(높이 ÷1.36, 너비 ÷1.16)하고 이마·귀는 지움 (dlib 안 씀). 얼굴이 사진의 0.5% 미만이면 422 |
| 글자 형식 | 조합 JSON의 `template` | `Give this person this hairstyle: {style}, {length}, {curl}, {color}. Keep the face, clothes and background unchanged.` (modelTag에 이미 `hair`가 붙어 있어 그대로 넣음) |
| 염색 글자 | 조합 JSON의 `dye_template` | `Change this person's hair color to {c}. Keep the hairstyle, face, clothes and background unchanged.` ({c} = 컬러 modelTag에서 끝의 ` hair`를 뗀 것. 예: `ash beige`) |
| 글자 토큰 수 (`max_sequence_length`) | `PROMPT_MAX_TOKENS` | 512 (채팅 형식, Qwen3-4B 9·18·27층) |
| 단계 수·guidance | `PAINT_STEPS`, `PAINT_GUIDANCE` | 4, 1.0 (증류판 klein 4B) |
| 작업 해상도 | `PAINT_SIZE` | 512 |
| 정밀도 | `PAINT_STORAGE_DTYPE`, `PAINT_COMPUTE_DTYPE` | fp16 저장 · fp16 계산 (VAE는 fp32) |
| 되붙이기 | `PASTE_BACK` | 0 (그린 그림 그대로) |
| 회색 자리만 다시 그리기 (A100 인계 v4) | `PAINT_INPAINT` | 1 (`server_v2.env`. 코드 기본값은 0 = 사진 전체를 다시 그림, 3-7) |
| klein 처음 요청의 씨앗 | `PAINT_SEED` | 0, CPU 난수(`torch.Generator("cpu")`, 기기가 달라도 같은 잡음). -1이면 매번 무작위. 재생성은 이 값과 상관없이 42 + `retry`(3-6) |
| (klein 선택 모드는 쓰지 않음) | `HAIR_DILATE_PX`, `HAIR_FILL` | 8, `127,127,127`. 스텁 시험 그림·`PASTE_BACK=1`에만 씀 |

- **기준 그림과 맞춰 보기:** A100 학습 세션이 넘긴 `reference_step-010000/<사진>__<요청>.jpg`와 견줍니다. VI `Learn/example`의 ex1~ex6을 `/v1/transform`(처음 요청, 씨앗 0)에 아래 세 요청으로 보내, 머리 모양·기장·앞머리·배경 톤이 같은지 봅니다(기기가 달라 화소까지 같지는 않음). 크게 다르면 입력 규칙 → 글자 틀 → LoRA 적용(세기·합치는 순서) → 정밀도·잡음 순으로 의심합니다.
  - `very_short` = regular cut · very short hair · straight · black hair
  - `bob` = bob cut · chin-length hair · C-curl · black hair
  - `long` = one-length cut · long hair · straight · black hair
- **저장본 바꾸기:** 학습이 이어서 도는 중이라 더 나은 저장본이 나오면 LoRA 파일만 바꿔 넣고 컨테이너를 다시 띄웁니다(기준 그림은 학습 세션이 다시 만듦).

### 3-3. v1: HairFastGAN (`PAINT_ENGINE=hairfast`)

[HairFastGAN](https://github.com/AIRI-Institute/HairFastGAN)(NeurIPS 2024, MIT)은 글자 대신 참고 사진 두 장(모양·색)을 받아 머리를 옮겨 그리는 모델입니다. 원본은 CUDA 전용이라 `tools/setup_hairfast.py`가 코드를 고정 커밋으로 받아 CPU·GPU 겸용으로 고치고(줄마다 `# [vi-cpu]` 표시), 추론 가중치(약 6.6GB)와 참고 사진을 받습니다. 코드와 가중치는 레포에 넣지 않습니다.

```powershell
.venv\Scripts\python tools\setup_hairfast.py --dir ..\..\models\hairfast --cards ..\..\FE\public\images\styles\cards
```

서버(T4 VM)에서는 배포(`.github/workflows/ci.yml`의 **모델 준비** 단계)가 이 도구를 대신 실행합니다. 처음 배포 때 코드·가중치를 `/opt/vi/models/hairfast`에 받고, 다음부터는 받은 것을 건너뛰고 스타일 카드만 FE(`HAIRFAST_CARDS`)에서 새로 받습니다(`--refresh-cards`). 그래서 FE 카드를 고치면 다음 배포에 따라갑니다. 경계 모델 가중치는 내 PC에만 있어서 처음 한 번 scp로 올리고, 없으면 이 단계가 멈추며 알려 줍니다(VI\T4 추론 서버 가이드.md).

| 태그 | 그리기에 쓰는 것 |
|---|---|
| 스타일 | 모양 참고 사진: `HAIRFAST_DIR/refs/shape/`에서 스타일 id로 찾음 (`<id>__<기장id>__<컬id>` → `<id>__<기장id>` → `<id>`, webp·png·jpg). 기본은 FE의 마네킹 카드(`cards/<스타일 id>.webp`)를 복사한 것 |
| 컬러 | 색 참고 사진: 모양 참고 사진의 머리를 DB `hexCode` 색으로 다시 칠한 것 |
| 기장·컬 | 기장·컬별 참고 사진을 넣기 전까지는 반영되지 않음 (참고 사진의 기장·컬대로 그려짐) |

- 마네킹 카드는 얼굴이 없어서 머리 크기만 맞추고, 얼굴이 있는 참고 사진은 사용자 사진처럼 얼굴을 맞춥니다.

**합성 방식 (`HAIRFAST_PASTE`)** HairFastGAN은 얼굴 기준으로 돌리고 확대한 1024 정사각형(FFHQ 구도)을 그립니다. 이것을 그대로 돌려주면 FE 결과 화면의 전후 비교 슬라이더와 구도가 맞지 않아서(밀 때 얼굴 위치·크기가 바뀜), 원래 자리로 되돌린 뒤 원본과 섞습니다.

| 값 | 섞는 법 | 결과 |
|---|---|---|
| `face` (기본) | 생성한 정사각형을 통째로 쓰고, 원본·생성본 모두 얼굴인 곳만 원본 픽셀 | 머리 경계를 SegFormer가 아니라 HairFastGAN이 정해서, SegFormer가 머리를 놓쳐도 잘리거나 남지 않음. 얼굴(눈·피부)은 원본 그대로 |
| `hair` | SegFormer로 찾은 옛 머리(14px 넓힘) ∪ 새 머리(6px 넓힘)만 생성본 | 얼굴·배경이 원본이지만, SegFormer가 놓친 머리는 원본이 남고 새 머리는 잘림 |
| `full` | 생성한 정사각형 전체 | 경계 문제는 없지만 얼굴도 생성본이라 눈 모양·피부결이 조금 바뀜 |

- 세 방식 모두, 섞기 전에 원본의 옛 머리(SegFormer 결과를 14px 넓힘, 얼굴 제외)를 둘레 색으로 메웁니다(피라미드 채움, `hairfast.erase`). FFHQ 정사각형은 정수리·긴 머리를 다 덮지 못해서, 그 밖의 옛 머리가 떠 있는 띠처럼 남는 것을 막습니다. 메울 때는 가까운 배경을 먼저 쓰고 얼굴은 참고하지 않습니다(피부색이 섞이면 정수리 위에 누런 회색 띠가 남음).
- 정사각형이 사진 밖으로 나가면(증명사진처럼 얼굴이 큰 사진) 얼굴 맞추기가 바깥을 흐린 거울상으로 채우고 테두리 안쪽까지 흐리게 섞습니다(FFHQ 방식). 그 근처 생성본은 뿌옇게 번지므로(어깨가 깎인 것처럼 보임) `face`·`full`은 턱 아래의 배경·옷에 원본을 씁니다(`hairfast.edge_trust`). 머리·얼굴 자리와 턱 위는 그대로 생성본입니다. 위쪽 끝은 머리가 닿는 곳인데 경계 모델이 거기 닿은 머리를 자주 놓쳐서, 그곳까지 원본으로 섞으면 옛 머리가 되살아납니다(FE 자르기 창의 처음 위치 그대로 자른 사진에서 확인). 정사각형 테두리 12px도 원본 쪽으로 서서히 섞습니다.
- **한계:** 정사각형 밖은 HairFastGAN이 그리지 못합니다. 어깨 아래로 내려오는 긴 머리나 아주 큰 머리는 정사각형 밖 부분이 흐리게 메워지고, 새 긴 머리는 정사각형 아래 끝에서 끊깁니다. 사진 전체를 그리는 klein LoRA로 바꾸면 없어지는 한계입니다.
- 실제 사진 28장(LaPa 24장·FFHQ 2장·증명사진 구도 2장)으로 비교한 기록: 증명사진 구도의 떠 있는 머리 띠는 옛 머리 메우기로 없어졌고, `hair`에서 남던 SegFormer가 놓친 머리(FFHQ ex6의 흰 곱슬머리, ex4 정수리)는 `face`·`full`에서 없어짐. `full`은 눈 모양이 바뀌어서 기본은 `face`.
- **주의:** 2026-11-14 기준 FE 카드의 그림이 DB 스타일 이름과 맞지 않습니다(예: `style_17` 댄디컷 카드가 긴 웨이브, `style_21` 리젠트컷 카드가 올림머리). HairFastGAN은 카드 그림대로 그리므로 이 스타일들은 결과가 이름과 다릅니다. 카드를 고친 뒤 `--refresh-cards`로 다시 받거나, 스타일별 참고 사진을 `refs/shape/`에 넣습니다.
- **씨앗:** 원본 HairFastGAN은 부를 때마다 씨앗을 3407로 고정합니다(`utils/seed.py`). 처음 요청은 그대로 3407이고, 재생성만 42 + `retry`를 넘깁니다(3-6).
- CPU에서 한 장에 약 15초(이 PC, Ryzen 7 9700X 8스레드), 적재 약 12초·RAM 약 15GB입니다. T4에서는 1~3초로 예상합니다(재 보지 않음).
- `PAINT_MODEL`(klein)을 넣으면 `PAINT_ENGINE=auto`가 klein을 고릅니다. 참고 사진 모드가 HairFastGAN을 계속 쓰므로, klein으로 바꿔도 HairFastGAN 묶음과 `HAIRFAST_DIR`는 둡니다(참고 사진 모드를 빼려면 `HAIRFAST_DIR`만 비웁니다).

### 3-4. 참고 사진 모드 (`/v1/reference`, `/v1/reference/retry`, HairFastGAN)

손님이 원하는 헤어스타일 사진을 직접 올리는 모드입니다. 태그 대신 참고 사진 한 장을 HairFastGAN의 모양·색 참고로 같이 넘깁니다(`hairfast.run_reference`). FE·BE에는 아직 없어서 Swagger로 먼저 시험합니다.

1. 두 사진을 512×512로 맞춥니다(`app/mock.py`).
2. 참고 사진에서 SegFormer로 머리카락·얼굴을 찾고, 머리 위·옆의 배경만 흰색으로 칠합니다(`engine._cut_reference`). 남기는 곳은 (머리 ∪ 얼굴)의 볼록 껍질, 10px 넓힌 머리, 턱 아래 전부(목·어깨·옷)입니다.
   - 볼록 껍질: 귀와, SegFormer가 놓친 정수리처럼 안쪽으로 파인 곳까지 남깁니다. 머리·얼굴 중 얼굴과 이어진 덩어리만 써서, 떨어진 잡음이나 옆 사람 머리 몇 픽셀에 껍질이 끌려가지 않게 합니다.
   - 넓히기는 머리에만 합니다. 얼굴·턱 둘레까지 넓히거나 목을 지우면, 남은 배경 띠를 HairFastGAN이 머리로 읽어 결과의 턱 옆에 머리 조각을 그렸습니다(FFHQ ex2·ex3·ex5).
3. 참고 사진의 얼굴 점(dlib)은 오려내기 전 사진에서 찾고, 같은 사각형으로 오려낸 사진을 FFHQ 1024로 폅니다.
4. HairFastGAN(손님 얼굴, 참고 사진, 참고 사진) → 원래 자리로 되돌려 원본과 섞습니다(3-3의 `HAIRFAST_PASTE`). `color`가 `straight`가 아니면 세 번째(색 참고)를 참고 사진의 머리(2에서 찾은 곳)를 그 hexCode로 칠한 것으로 바꿉니다(3-3의 컬러와 같은 칠하기). 머리 모양은 참고 사진대로입니다.

- **얼굴을 남기는 이유:** HairFastGAN은 참고 사진의 얼굴 방향을 손님 얼굴에 맞춰 돌린 뒤, 머리 모양을 얼굴 기준으로 읽습니다(`models/Alignment.py`의 `rotate_model`, `get_hair_face_code`). 얼굴까지 지우면 머리 모양을 읽지 못합니다. 그래서 SegFormer가 참고 사진의 얼굴을 못 찾으면(사진의 0.5% 미만) 오려내지 않고 그대로 넘깁니다.
- **거절:** 참고 사진에서 머리카락이 사진의 1% 미만이거나(`cutout=false`여도), 두 사진 중 하나에서 dlib이 얼굴을 못 찾으면 422입니다(얼굴 없는 뒷모습·마네킹 사진은 받지 않음).
- **시험 기록 (2026-11-16, CPU, 사용자 증명사진 × FFHQ 6장):** 배경이 단순한 5장은 오려내든 안 하든 결과가 거의 같았습니다. 흰 곱슬머리(ex6)는 SegFormer가 머리를 대부분 놓쳐서, 오려내면 그 머리가 지워진 채 넘어가 결과가 참고 헤어스타일과 달라집니다. 이런 사진은 `cutout=false`가 낫습니다. 오려내기를 서비스에 쓸지는 실제 참고 사진으로 더 시험한 뒤 정합니다.
- 같은 참고 사진이 다시 오면 경계 찾기·얼굴 맞추기를 다시 하지 않습니다(마지막 참고 사진 하나만 기억).

### 3-5. 염색 모드 (`/v1/dye`, `/v1/dye/retry`)

손님의 머리 모양은 그대로 두고 색만 바꾸는 모드입니다(FE 선택 화면의 "염색만"). 사진과 컬러(DB modelTag) 하나만 받습니다.

- **v1(HairFastGAN):** 손님 사진을 모양 참고로, 손님 머리(SegFormer로 찾은 곳)를 그 컬러의 hexCode로 칠한 사진을 색 참고로 넘깁니다(`hairfast.run_dye`). 얼굴과 모양 참고가 같은 사진이라 HairFastGAN이 그 사진을 한 번만 계산합니다. 섞기는 3-3과 같습니다.
- **v2(klein):** 원본 사진을 그대로 넣고 염색 문장(`dye_template`, 3-2)으로 그린 뒤, 그린 512×512를 그대로 돌려줍니다(`KleinPainter.run_dye`, `PASTE_BACK=0`). 팀 LoRA가 학습의 12%인 염색 쌍으로 배운 방식입니다. 응답 헤더 `X-Models`로 어느 모델이 그렸는지 봅니다. `PAINT_INPAINT=1`이면 선택 모드와 같은 회색 자리만 다시 그리고, 그러려고 얼굴 경계를 씁니다. 얼굴을 못 찾으면 거절하지 않고 사진 전체를 다시 그립니다(`X-Inpaint: off`, 3-7).
- **거절:** 컬러가 비었거나 목록에 없거나, 사진에서 머리카락이 사진의 1% 미만이면 422입니다. 경계 모델(`SEG_CHECKPOINT`)이 없으면 칠할 곳을 찾지 못해 503입니다.
- HairFastGAN은 색 참고의 색감을 옮기는 방식이라 선명한 색일수록 hexCode보다 탁하게 나옵니다(2026-11-15 측정: 오렌지 목표 (210,105,30) → 결과 머리 평균 (167,96,54)).

### 3-6. 재생성과 씨앗 (`/v1/{연산}/retry`)

- 처음 요청은 `/v1/transform`·`/v1/dye`·`/v1/reference`로 보내고, 재시도할 때마다 같은 칸에 재시도 횟수 `retry`(BE가 셈)를 더해 `/v1/{연산}/retry`로 보냅니다. FE의 "동일 스타일 재생성"은 `/v1/transform/retry`입니다.
- **처음 요청 (`/v1/{연산}`):** 그리는 모델의 기본 씨앗을 그대로 씁니다. HairFastGAN은 원본 기본값 3407(`utils/seed.py`), klein은 diffusers 파이프라인에 기본 씨앗이 없어(안 주면 매번 무작위) 서버가 `PAINT_SEED`(기본 0)로 고정합니다. `PAINT_SEED=-1`이면 매번 무작위이고, 그때도 쓴 값이 `X-Seed`에 나옵니다.
- **재생성 (`/v1/{연산}/retry`):** 씨앗 = 42 + `retry`(없으면 0 → 42). 처음 요청과 씨앗이 달라서 그림도 다릅니다. 쓴 씨앗은 응답 헤더 `X-Seed`로 돌아옵니다.
- **klein:** 씨앗이 그리기 잡음을 정해서 씨앗마다 다른 그림이 나옵니다. 잡음은 CPU 난수(`torch.Generator("cpu")`)라 T4·A100·CPU 어디서든 같은 씨앗이면 같은 잡음입니다(학습 키트 평가와 같음).
- **HairFastGAN:** 씨앗은 StyleGAN·SEAN의 잡음에만 쓰여서, 머리 모양·색은 그대로이고 머리결 정도만 달라집니다.
- **멱등:** 같은 사진·입력·씨앗이면 언제나 같은 그림입니다(바이트까지 같음). 같은 사진이 다시 오면 머리카락 찾기 결과를 다시 써서 그리기만 다시 합니다.
- **시험 기록 (2026-11-16, CPU, 사용자 증명사진):** `/v1/infer`·세 연산·`/retry` 모두 같은 요청을 다시 보내면 바이트까지 같았고, 다른 요청을 사이에 끼워도 같았습니다. 처음 요청 `/v1/transform`(씨앗 3407)은 재생성 기능을 넣기 전 결과와 픽셀까지 같았습니다. HairFastGAN에서 처음 요청과 재생성(42)의 차이는 픽셀 평균 3.5(0~255), 10 넘게 다른 픽셀 9%로 머리 모양·색은 같고 머리결만 달랐습니다(염색 2.9·9%, 참고 사진 6.6·17%). 작은 무작위 klein은 씨앗 0과 42의 그림이 완전히 달랐습니다(평균 58.6, 97%).

### 3-7. 회색 자리만 다시 그리기 (`PAINT_INPAINT`, v2 klein)

`PAINT_INPAINT=1`이면 klein이 선택·염색 모두 **회색 자리**만 다시 그리고, 나머지(눈썹~턱 얼굴 가운데, 목·가슴 가운데, 바깥 배경)는 원본 사진대로 둡니다. 회색 자리는 선택 모드에서 지우는 곳(3-2의 선택 모드 입력)을 사각으로 8px 넓힌 곳입니다. 모델 칸이 16px이라, 다시 그릴 곳이 한 화소라도 든 칸은 모두 풀립니다. A100 학습 세션의 인계(`export_ml_v4/HANDOVER_ml_server_inpaint.md`, 2026-11-18)를 옮긴 것이고, 참고 구현 `app/service/inpaint_paint.py`는 고치지 않고 그대로 씁니다(SHA256은 `app/service/__init__.py`).

- **왜:** 예전 방식은 klein이 사진 전체를 다시 그립니다. 그래서 머리가 넓은 사진(`difficult.png`)은 금발 염색에서 얼굴이 하얗게 떴습니다(얼굴 ΔE 10.1). A100 측정(예시 8장 × 요청 9개)에서 얼굴이 눈에 띄게 밝아진 그림은 염색 37/40 → 1/40, 선택 24/32 → 0/32로 줄었습니다. 기장 맞음은 17/32 그대로이고, 염색 3등 안은 36 → 32/40으로 조금 떨어집니다.
- **어떻게 (`KleinPainter._inpaint`):**
  1. **인페인트:** 4단계마다 회색 자리 밖의 잠재값을 원본 사진 값으로 덮어씁니다. 그래서 모델은 회색 자리 안만 바꿀 수 있습니다. 모델이 보는 입력(선택 = 회색 입력, 염색 = 원본)·지시문·LoRA·씨앗·잡음은 예전과 같습니다.
  2. **머리만 통계 디코딩:** VAE 디코더의 GroupNorm 30층은 그림 전체의 평균·분산을 씁니다. 그래서 머리가 밝아지면 잠근 얼굴도 밝아집니다. 이를 막으려고 먼저 예전처럼 디코딩한 그림에서 SegFormer로 새 머리를 찾습니다. 그다음 새 머리 자리만 그 그림의 통계, 나머지는 원본 사진의 통계로 다시 디코딩합니다. 그린 뒤 합성하는 것이 아니라서 `PASTE_BACK=0` 그대로입니다.
  - 원본 사진의 잠재값·통계와 선택 모드의 회색 입력 잠재값은 사진마다 한 번 만들고 CPU RAM에 둡니다(마지막 사진 하나, 약 1MB). 그래서 GPU 자리(5-1)와 반복 요청 검사에 영향이 없습니다.
- **염색:** 회색 자리를 만들려고 얼굴 경계를 씁니다. 얼굴을 못 찾으면 거절하지 않고 예전처럼 사진 전체를 다시 그립니다(`X-Inpaint: off`). 선택 모드는 예전처럼 422입니다.
- **켜고 끄기:** `server_v2.env`의 `PAINT_INPAINT`를 1(켬) 또는 0(끔)으로 두고, 그 내용을 Secret `ML_ENV`에 넣은 뒤 Run workflow로 다시 띄웁니다. 코드 기본값은 0입니다. 결과가 이상하면 0으로 바꿔 다시 띄우면 예전 그림으로 돌아갑니다(코드는 그대로 둠). 끈 상태의 그림은 이 기능을 넣기 전 코드와 바이트까지 같습니다(작은 klein 16장 확인). 1인데 인페인트를 켜지 못하면(예: `app/service/inpaint_paint.py`가 커밋에서 빠짐) 서버는 예전 방식으로 뜹니다. 그때 `/health`의 `painter.inpaint`가 false이고, 이유는 `painter.inpaint_error`에 나옵니다.
- **보는 법:**
  - `/health`의 `painter.inpaint`(true·false)
  - 요청마다 응답 헤더 `X-Inpaint`: 다시 그린 곳이 사진에서 차지한 비율(예: `61%`). 사진 전체를 다시 그렸으면 `off`
  - 서버 로그 `klein 인페인트: 다시 그린 곳 61% · 사진 준비 …ms (새로 만듦: 원본 잠재값·통계, 회색 입력 잠재값) · 그리기 …ms · …` (같은 사진이면 `사진 준비 다시 씀`)
- **비용 (A100에서 T4 흉내):** 요청당 0.72 → 0.88초(+23%)입니다. 디코딩 두 번과 새 머리 찾기가 늘어난 몫입니다. 사진이 바뀐 첫 요청은 약 0.29초 더 걸립니다(원본 잠재값·통계 0.2초, 선택 모드는 회색 입력 인코딩 0.09초까지). 요청 중 최대 VRAM은 10.75GiB(예전 10.03GiB, 둘 다 예약 기준)입니다. T4에서 다시 잽니다.
- **남는 한계:**
  - 회색 자리 안(머리·볼 옆·어깨·옷)은 예전처럼 새로 그립니다(예: ex3 검은 재킷 → 주황 상의).
  - 딥바이올렛 염색이 어둡게 나오는 일이 늘었습니다(3등 안 4 → 1/8).
  - 잠긴 곳도 VAE를 한 번 거쳐서 화소까지 같지는 않습니다(원본만 왕복해도 ΔE 1.2~2.2).
  - 정사각형 그림만 인페인트로 그립니다(API는 늘 512×512로 맞춤. 정사각형이 아니면 사진 전체를 다시 그림).
- **T4 확인:** 배포한 뒤 내 PC에서 SSH 터널로 돌립니다. 기준 그림 8명 × 요청 9개 = 72장을 처음 요청(씨앗 0)으로 보내 세 가지를 봅니다. 실패가 있으면 종료 코드 1이고, T4에서 약 6분(추정)입니다.
  - A100의 `current__`·`proposed__<요청>.jpg`와 한 장에 나란히 놓고, 머리 모양·색·얼굴 톤을 눈으로 봅니다.
  - 잠긴 곳(`mask_repaint.png` 밖)의 색 차 ΔE가 모두 3 미만인지 봅니다(A100 0.73~2.16). 씨앗이 0이 아니거나 `X-Inpaint`가 `off`여도 실패이고, 다시 그린 비율이 A100 마스크와 2%p 넘게 다르면 알립니다.
  - 요청당 시간과 VRAM(`X-Memory`의 최대 할당 `gpu_peak_mb`, 예약 `gpu_reserved_mb`)을 모읍니다. A100의 10.75GiB는 예약 기준이라 `gpu_reserved_mb`와 견줍니다.
  - 인계 6-1(마스크를 전부 켜면 예전 방식과 같은 그림)은 API로 잴 수 없어서 이 PC에서 확인했습니다(아래).

```powershell
.venv\Scripts\python tools\check_inpaint.py --server http://localhost:8000 `
    --ref D:\projects\MS\VI\A100\export_ml_v4\reference_v1-10k --out D:\projects\MS\VI\A100\check_inpaint_t4
```

- **이 PC 확인 (2026-11-18, GPU 없음):**
  - 작은 무작위 klein + 진짜 SegFormer: 끈 상태(`PAINT_INPAINT=0`)의 그림 16장이 기능을 넣기 전 코드와 바이트까지 같았습니다. 다시 그린 곳은 8명 모두 A100의 `mask_repaint.png`와 IoU 1.0이었습니다(difficult 61%).
  - 얼굴을 지운 염색은 8/8 예전 방식과 바이트까지 같은 그림이었습니다(선택은 422). 같은 요청을 다시 보내면 원본 잠재값을 다시 쓸 때도 새로 만들 때도 같은 그림이었습니다.
  - GPU 자리 흉내 서버에 인페인트를 켜고 `check_memory.py` 3묶음 21건을 돌렸습니다. GPU 판정(흉내)·RAM·같은 그림이 모두 통과했습니다(경고 1: 흉내라 GPU 전체 용량 없음).
  - 진짜 klein 4B + 팀 LoRA V1 10k(CPU bf16) 결과는 아래와 같습니다. 그림으로도 A100 제안 방식처럼 얼굴 톤이 원본대로였습니다.

| 사진 · 요청 | 잠긴 곳 ΔE (이 PC) | A100 제안 방식 | 예전 방식 (이 PC / A100) |
|---|---|---|---|
| difficult 금발 | 1.12 | 0.93 | 5.48 / 5.36 |
| difficult 단발 | 1.12 | 0.81 | - / 2.28 |
| ex1 금발 | 1.84 | 1.75 | - / 9.94 |

  - 인계 6-1(마스크를 전부 켬 + 예전 디코딩 vs 예전 방식, difficult 단발)은 화소 차 평균 0.45, 8 넘게 다른 화소 0.61%였습니다. A100 fp16의 0.02~0.05보다 큰 것은 이 PC가 bf16으로 계산해서입니다. bf16은 fp16보다 유효 자릿수가 3비트 적어 반올림 차가 약 8배입니다.

## 4. 조합 JSON (`data/prompts.json`)

BE DB(Azure SQL)의 카탈로그를 옮긴 파일입니다. 2026-11-14에 DB에서 읽기 전용으로 뽑아 넣었습니다: 스타일 29개(비활성 `style_18` 제외)·기장 5·컬 4·컬러 19, 스타일·기장·컬 조합 88개 → 조합 88 × 19 = **1,672개**. 염색 글자는 컬러마다 하나라 19개입니다. `template`·`dye_template`은 DB에 없는 값이라, SQL로 다시 뽑을 때도 이 두 줄을 그대로 넣습니다(팀 LoRA를 학습한 글자).

```json
{
  "template": "Give this person this hairstyle: {style}, {length}, {curl}, {color}. Keep the face, clothes and background unchanged.",
  "dye_template": "Change this person's hair color to {c}. Keep the hairstyle, face, clothes and background unchanged.",
  "styles": [{"id": "style_07", "name": "허쉬컷", "modelTag": "hush cut"}, ...],
  "lengths": [{"id": "LONG", "name": "롱", "modelTag": "long hair"}, ...],
  "curls": [{"id": "S_CURL", "name": "S컬", "modelTag": "S-curl"}, ...],
  "colors": [{"id": "color_06", "name": "애쉬브라운", "modelTag": "ash brown hair", "hexCode": "#B2A496"}, ...],
  "shapes": [["hush cut", "long hair", "S-curl"], ...]
}
```

- 값은 BE DB의 `modelTag`와 글자까지 같아야 합니다(BE가 그 값을 보냅니다. 예: `chin-length hair`는 하이픈). 찾을 때 앞뒤 공백과 대소문자는 무시합니다.
- 가능한 조합 = `shapes`(HairStyleLengthCurl) × `colors`. 목록에 없는 조합이 오면 422로 거절합니다. 조합을 하나씩 적는 `combos` 형식도 읽습니다(`prompt`를 적으면 그 글자를 씀).
- Swagger 드롭다운·시험 묶음의 목록, HairFastGAN의 참고 사진(스타일 id)·색(`hexCode`)도 이 파일에서 옵니다.
- **DB가 바뀌면** 아래 SQL 결과로 각 목록을 바꿉니다(BE의 조합 검사 `catalogService.resolveSelection`과 같은 조건). DB 방화벽에 내 IP가 없으면 포털에서 추가하거나 BE 담당에게 결과를 받습니다.

```sql
SELECT id, name, modelTag FROM HairStyle WHERE isAvailable = 1 ORDER BY sortOrder FOR JSON PATH;   -- styles
SELECT id, name, modelTag FROM HairLength WHERE isAvailable = 1 ORDER BY sortOrder FOR JSON PATH;  -- lengths
SELECT id, name, modelTag FROM HairCurl WHERE isAvailable = 1 ORDER BY sortOrder FOR JSON PATH;    -- curls
SELECT id, name, modelTag, hexCode FROM HairColor WHERE isAvailable = 1 ORDER BY sortOrder FOR JSON PATH;  -- colors
-- shapes: 결과의 [style, length, curl]을 목록으로
SELECT hs.modelTag AS style, hl.modelTag AS length, hc.modelTag AS curl
FROM HairStyleLengthCurl slc
JOIN HairStyleLength sl ON sl.styleId = slc.styleId AND sl.lengthId = slc.lengthId
JOIN HairStyle hs ON hs.id = slc.styleId JOIN HairLength hl ON hl.id = slc.lengthId JOIN HairCurl hc ON hc.id = slc.curlId
WHERE slc.isAvailable = 1 AND sl.isAvailable = 1 AND hs.isAvailable = 1 AND hl.isAvailable = 1 AND hc.isAvailable = 1
ORDER BY hs.sortOrder, hl.sortOrder, hc.sortOrder FOR JSON PATH;
```

klein 4B에서는 글자 하나의 임베딩이 512토큰 × 7,680차원(Qwen3-4B 2,560 × 층 3개) × fp16 = **7.5MB**라서, 선택 1,672 + 염색 19 = 1,691개면 RAM **약 12.4GiB**가 필요합니다. `max_sequence_length`를 줄이면 그만큼 줄지만 학습과 같아야 해서 512로 둡니다. 서버는 시작할 때 필요한 RAM을 계산해서, 모자라면 모델 적재를 멈추고 이유를 `/health`의 `error`에 적습니다(서버는 떠 있고 `/v1/transform`만 503).

`EMBED_CACHE_DIR`를 넣으면 인코딩 결과를 파일로 저장해서, 조합·설정·Qwen이 그대로인 다음 시작부터는 Qwen을 건너뛰고 파일에서 RAM으로 바로 읽습니다. master에 merge할 때마다 다시 배포되므로 켜 두는 것을 권합니다.

## 5. VRAM·RAM 계획 (T4 16GB)

| 부분 | 어디에 | 크기 | 비고 |
|---|---|---|---|
| Qwen3-4B (시작할 때만) | GPU | fp16 약 8GB | 인코딩이 끝나면 내림. 한 번만 하므로 느려도 됨 |
| 글자 임베딩 | CPU RAM | 글자당 7.5MB (1,691개 12.4GiB) | 요청마다 1개만 GPU로 |
| klein 4B transformer (팀 LoRA 합침) | GPU | fp16 7.22GiB | fp16 저장 · fp16 계산 |
| VAE | GPU | fp32 0.31GiB | |
| 계산 중 메모리 (512×512) | GPU | 참고 사진 VAE 인코딩 +0.62 / 그리기 +0.64 / VAE 디코딩 +0.75GiB | 참고 사진 토큰이 더해져 그림 토큰이 2배 |
| SegFormer-B5 | GPU 또는 CPU | GPU 0.32GiB / CPU RAM 1.2GB | 6장 |
| HairFastGAN (참고 사진 모드) | 참고 사진 요청 때만 GPU | 5.13GiB | v2: 그동안 klein은 GPU에서 내림 (5-1) |
| 그리기 모델 원본 (v2 GPU 자리) | CPU RAM | klein 약 7.4 + HairFastGAN 약 5.1GiB | 시작할 때 한 번 복사. 바꿔 올릴 때 여기서 GPU로 |

숫자는 A100에서 T4 조건을 흉내 내 잰 값입니다(VRAM 상한 15.56GiB, flash attention·TF32 끔, A100 `HANDOVER_ml_server_v2plus.md` 2절). HairFastGAN 없이 512×512 요청 중 최대는 8.62GiB(실사용), 캐시 포함 10.03GiB이고, inf/NaN은 306장 중 0장이었습니다. HairFastGAN까지 상주하면 klein 단계 최대가 15.28GiB(VI `HANDOVER_3model_serving.md` 실측)라 ECC가 꺼진 T4에서만 들어가서, v2는 GPU 자리(5-1)로 둘을 번갈아 올립니다. T4에서 다시 잽니다. 서버 적재 중 RAM은 transformer 크기(fp16 7.22GiB)와 LoRA 합치기만큼 잠깐 더 필요합니다.

### 5-1. GPU 자리 (v2: klein ↔ HairFastGAN, `app/gpu_slot.py`)

v2는 klein(선택·염색)과 HairFastGAN(참고 사진)을 같이 쓰지만, GPU에는 한 번에 하나만 둡니다.

1. **시작할 때:** 두 모델을 GPU에 올리는 동안 새로 생긴 GPU 텐서를 모델별로 모두 잡습니다(gc). HairFastGAN은 BiSeNet을 클래스 속성(`FaceParsing.bise_net`)에 두는 등 객체 밖에도 GPU 텐서가 있어서, 객체를 따라가며 찾으면 놓칩니다(CPU 확인: 진짜 HairFastGAN 텐서 5,077개를 잡았고 BiSeNet 191개는 gc로만 찾음). 잡은 텐서를 저장소 단위로 CPU RAM에 원본으로 복사하고, 둘 다 내린 뒤 klein만 원본에서 다시 올립니다.
2. **요청마다:** 그리기 직전에 그 모드의 모델이 GPU에 없으면 바꿔 올립니다. 내리기는 텐서가 RAM 원본을 가리키게 돌리고 GPU 사본을 버리는 것이라 약 0초이고, 올리기는 원본을 GPU로 복사합니다. T4 실측(2026-11-16)으로 바꿔 올리는 데 약 1초입니다(HairFastGAN으로 0.99~1.02초, klein으로 0.97초. 그중 내리기·캐시 비우기 약 0.3초). 같은 모드가 이어지면 옮기지 않습니다.

| | 값 |
|---|---|
| GPU (선택·염색 중) | 8,629MiB(klein + SegFormer), 요청 중 최대 9,399MiB |
| GPU (참고 사진 중) | 6,161MiB(HairFastGAN + SegFormer), 요청 중 최대 7,739MiB. 참고 사진을 새로 오려낼 때는 SegFormer가 klein을 내리기 전에 돌아 9,314MiB |
| RAM | 28.5GB (원본 klein 7,712 + HairFastGAN 5,244MiB 포함, VM 54GB) |
| 시간 | 모드가 바뀌는 첫 요청만 약 1초 늘어남 (참고 사진 1.9 → 2.9초, 염색 4.4 → 5.4초). 시작할 때 GPU 자리 나누기 6.1초 |

숫자는 T4(ECC 꺼짐, 전체 15,929MiB) 실측입니다(2026-11-16, `check_memory.py` 3묶음 21건, 512×512). 같은 숫자로 바꾸기 전(세 모델 상주)을 계산하면 상주 약 13,900MiB + HairFastGAN 계산 1,578MiB ≈ 15,450MiB라 전체 15,929MiB에 거의 닿아서 터졌습니다. 두 상태 모두 그리기 모델 말고 917MiB가 늘 있습니다(SegFormer 약 323MiB, 나머지는 정체를 확인하지 않음: 요청을 처리하는 스레드마다 잡히는 cuBLAS 작업 공간 등으로 추정. 반복해도 늘지 않음).

- **같은 그림:** klein도 시작할 때 원본에서 다시 올려 두므로, 바꿔 올린 적이 있든 없든 같은 요청이면 그림이 바이트까지 같습니다. 불러온 그대로의 가중치와 새 사본은 메모리 주소 정렬이 달라서, CPU에서는 그림이 최대 6(0~255) 달랐습니다.
- **실패:** 올리다 VRAM이 모자라면 그 요청만 500이고 모두 원본으로 되돌린 뒤 다음 요청에서 다시 올립니다. 시작할 때 자리를 나누지 못하면 둘 다 GPU에 둔 채로 계속 쓰고, 이유를 `/health`의 `gpu_slot.error`에 적습니다.
- **보는 법:** `/health`의 `gpu_slot`(`on_gpu`·`swaps`·`last`·`ram_copy_mb`)과 `ram_mb`, 응답 헤더 `X-Memory`를 봅니다. `X-Memory`는 그린 직후 값입니다(MiB): `gpu_mb`(GPU에 있는 텐서), `gpu_peak_mb`(이 요청 중 최대), `gpu_reserved_mb`, `gpu_left_mb`(그리기 전보다 늘어난 양, 0이어야 함), `ram_mb`, `on_gpu`, `swap_ms`. 서버 로그에도 같은 값이 남습니다.
- **반복 요청 검사:** 배포한 뒤 내 PC에서 SSH 터널로 돌립니다. 선택 → 재생성 → 염색 → 참고 사진 → 재생성 → 염색 → 선택을 여러 번 보내고, 같은 모델이 GPU에 있을 때 `gpu_mb`가 늘 같은지, `gpu_left_mb`가 0인지, 요청 중 최대가 GPU 전체보다 512MiB 넘게 적은지, RAM이 늘지 않는지, 같은 요청이면 같은 그림인지 봅니다. 실패가 있으면 종료 코드가 1입니다.

```powershell
.venv\Scripts\python tools\check_memory.py --server http://localhost:8000 `
    --photo D:\projects\MS\VI\Learn\example\ex1.jpeg --reference D:\projects\MS\VI\Learn\example\ex2.jpeg `
    --cycles 3 --out D:\projects\MS\VI\A100\check_mem_t4
```

- **T4 확인 (2026-11-16, 3묶음 21건):** 7개 모두 통과했습니다. 같은 모델이 GPU에 있을 때 `gpu_mb`는 klein 8,629MiB(첫 묶음에 한 번 8,620 → 8,629), HairFastGAN 6,161MiB로 그대로였고 `gpu_left_mb`는 21건 모두 0이었습니다(HairFastGAN도 GPU에 남기는 텐서가 없음). 요청 중 최대 9,399MiB로 여유 6,530MiB, RAM은 28.5GB에서 늘지 않았고, 같은 요청은 바꿔 올린 앞뒤 모두 바이트까지 같은 그림이었습니다.
- 이 PC(GPU 없음)에서는 GPU를 CPU 사본으로 흉내 내서 확인했습니다(2026-11-16). 부품 시험 19개(20번 반복해도 흉내 장치 메모리가 올린 모델 크기와 바이트까지 같음, 올리다 실패해도 사본이 남지 않음)와, 작은 klein + HairFastGAN 흉내(1GiB) + 진짜 SegFormer 서버에 이 도구 4묶음 28건을 돌려 GPU 판정(흉내)·RAM·같은 그림이 모두 통과했습니다. 진짜 GPU 값은 T4에서 확인합니다.

## 6. 경계 모델: GPU 상주 vs CPU 상주

기본값 `SEG_DEVICE=auto`는 CUDA가 있으면 GPU, 없으면 CPU에 올립니다. 그래서 같은 설정이 GPU 없는 내 PC에서는 CPU로, T4에서는 GPU로 돕니다. 정하려면 `cuda` 또는 `cpu`를 씁니다.

| | GPU 상주 (`cuda`) | CPU 상주 (`cpu`) |
|---|---|---|
| VRAM | 약 0.5~1GB (추정, T4의 3~6%) | 0 |
| RAM | 거의 없음 | 약 1.2GB (잰 값, 서버 전체 1.5GB) |
| 사진 1장 (512, TTA 포함) | T4 약 0.05~0.1초 (추정) | 잰 값(Ryzen 7 9700X, 8스레드): 1.2초, 서버 요청 하나 1.2~1.5초 (4스레드 2.1초, TTA 없이 4스레드 1.1초). Azure vCPU(EPYC 7V12)는 코어당 더 느려서 NC4as(4vCPU) 약 4~6초 예상 |
| `PASTE_BACK=1` | 2번 돌려도 0.1~0.2초 | 2배 (8~12초) |
| 그리기 모델 여유 | 약 1GB 적음 | 약 1GB 많음 |

**권장: T4에서는 GPU 상주(`auto`가 고름).** 512 작업 해상도에서는 그리기 모델을 올려도 VRAM이 2GB쯤 남아서 경계 모델 1GB가 들어가고, 요청마다 몇 초를 아낍니다. 해상도를 올리거나 모델이 커져서 VRAM이 모자랄 때(500 "VRAM이 부족합니다") `SEG_DEVICE=cpu`로 바꿉니다. 이때는 vCPU가 많은 VM(NC8as 이상)이 낫습니다.

T4 VM에서 실제 값을 재려면 컨테이너 안에서 실행합니다.

```bash
docker exec -it vi-ml python tools/bench_seg.py --ckpt /models/hairseg/segformer-b5_hairseg_ep15_best.pt
```

## 7. 내 PC에서 실행

BE처럼 내 PC와 서버의 설정 파일과 포트를 나눕니다. 두 파일 모두 깃에 올라가지 않고 내 PC에만 둡니다.

| | 내 PC | Azure 추론 서버 |
|---|---|---|
| 설정 | `serving/local.env` (서버가 시작할 때 저절로 읽음) | `serving/server_v1.env`(HairFastGAN) 또는 `server_v2.env`(klein)에 기록 → 쓸 쪽을 레포 Secret `ML_ENV`에 붙여 넣음 → 배포가 `--env-file`로 넣음 |
| 포트 (`PORT`) | **8001** | 8000 |
| Swagger | http://localhost:8001/docs | SSH 터널을 열면 http://localhost:8000/docs |

- 내 PC의 8000·3000은 SSH 터널이 Azure 추론 서버·BE에 붙을 때 씁니다(BE가 로컬에서 3001을 쓰는 것과 같은 이유).
- `server_v1.env`·`server_v2.env`는 Secret에 넣은 값의 기록입니다. Secret은 저장하면 다시 볼 수 없으므로, 바꿀 때는 파일을 고치고 통째로 다시 붙여 넣습니다. 서버 앱은 이 파일들을 읽지 않습니다.
- 내 PC의 BE를 내 PC의 ML에 붙이려면 BE `local.env`의 `ML_URL`을 `http://127.0.0.1:8001`로 바꿉니다(지금 값 8000은 Azure 추론 서버).

GPU가 없는 PC에서는 경계 모델과 HairFastGAN이 CPU로 돕니다(klein은 CPU로는 너무 느려서 쓰지 않습니다).

PowerShell에서 처음 한 번 (`.venv` 약 1.2GB, HairFastGAN 폴더 약 7GB):

```powershell
cd D:\projects\MS\VI\ML\serving
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-cpu.txt   # GPU PC면 -cpu 대신 -gpu
.venv\Scripts\python -m pip install --no-build-isolation https://github.com/openai/CLIP/archive/a1d071733d7111c9c014f024669f959182114e33.zip
.venv\Scripts\python tools\setup_hairfast.py --dir ..\..\models\hairfast --cards ..\..\FE\public\images\styles\cards
copy .env.sample local.env
```

`local.env`에 포트와 모델 경로를 넣습니다. 상대 경로는 `serving` 폴더 기준입니다.

```
PORT=8001
SEG_CHECKPOINT=../../Learn-git/segformer-b5_hairseg_ep15_best.pt
SEG_DEVICE=auto
PAINT_ENGINE=hairfast
HAIRFAST_DIR=../../models/hairfast
```

실행할 때마다:

```powershell
cd D:\projects\MS\VI\ML\serving
.venv\Scripts\python -m app      # local.env의 PORT로 뜬다 → http://localhost:8001/docs
```

- `python -m app`이 `local.env`의 `HOST`·`PORT`를 읽어 서버를 띄웁니다(Docker 이미지도 같은 명령으로 뜹니다). 이 PC에서만 접속되게 기본 주소는 `127.0.0.1`입니다.
- 20초쯤 뒤 `/health`의 `state`가 `ready`, `painter.model`이 `hairfast`면 됩니다. Swagger(http://localhost:8001/docs)의 `/v1/transform`(드롭다운)·시험 묶음으로 시험합니다(1장).
- HairFastGAN은 RAM을 약 14GB 씁니다. 이 PC에서 서버를 두 개(예: 내가 띄운 것과 시험용) 함께 띄우면 메모리가 모자라 6GB짜리 할당에서 멈춥니다.
- 모델 패키지 없이 API만 띄우려면 `requirements.txt`만 설치하고 `local.env`의 경로와 `PAINT_ENGINE`을 비웁니다.
- 세 서버를 함께 띄우는 `D:\projects\MS\VI\docker-compose.yml`은 ML을 스텁으로 빌드하고 8001(BE는 3001)로 엽니다(`WITH_GPU=0`, `*.env`는 이미지에 들어가지 않음).
- 이미지 빌드: `docker build -t vi-ml serving`(GPU, 약 7GB) / `docker build --build-arg WITH_GPU=0 -t vi-ml serving`(스텁).

## 8. 주의할 점

- **T4에서의 fp16:** T4는 bf16을 하드웨어로 지원하지 않아 fp16으로 계산합니다. bf16으로 학습한 모델은 fp16에서 숫자가 넘칠 수 있어서, 서버가 결과를 검사하고 넘치면 500과 함께 `PAINT_COMPUTE_DTYPE=float32`(또는 Qwen은 `TEXT_COMPUTE_DTYPE=float32`)를 안내합니다. 모델이 오면 먼저 확인합니다.
- **가중치 받기:** `black-forest-labs/FLUX.2-klein-4B`(증류판)를 diffusers 형식으로 VM의 `/opt/vi/models/FLUX.2-klein-4B`에 미리 받아 둡니다. 라이선스와 받기 조건은 Hugging Face 모델 카드에서 확인합니다. 팀 LoRA는 `/opt/vi/models/hair-klein-lora.safetensors`이고, 받은 묶음의 `SHA256SUMS`와 같은지 확인합니다. 컨테이너는 `HF_HUB_OFFLINE=1`이라 VM에 미리 받은 폴더만 읽습니다.
- **BE 연결:** BE의 합성 요청(`BE/src/services/imageService.js`)은 지금 `/v1/infer`(도장)로 갑니다. 실제 합성으로 바꾸려면 그 주소를 `/v1/transform`으로 바꿉니다. 연결 테스트(`/api/upload`)는 `/v1/infer` 그대로 둡니다.
- 가중치와 사진은 Git과 이미지에 넣지 않습니다. VM의 `/opt/vi/models`를 컨테이너의 `/models`로 연결해서 씁니다.
- **HairFastGAN 라이선스:** 코드와 Hugging Face 저장소는 MIT입니다. 함께 받는 StyleGAN2(FFHQ)·ArcFace·SEAN 등의 가중치는 원래 출처의 비상업 조건이 있을 수 있어, 상업 서비스로 바꿀 때는 출처별로 다시 확인합니다.
- **HairFastGAN 안의 작업 폴더:** 원본 코드가 상대 경로(`pretrained_models/...`)를 써서 HairFastGAN을 올릴 때 서버의 작업 폴더를 `HAIRFAST_DIR`로 옮깁니다. 서버의 다른 경로는 모두 절대 경로로 풀어 두어서 영향이 없습니다.
- **경계 모델의 약점:** SegFormer는 흰 곱슬머리, 사진 위 끝에 닿은 머리 등을 놓칩니다. HairFastGAN의 기본 합성(`face`)에서는 정사각형 안이면 결과에 영향이 없고, 정사각형 밖에서는 놓친 머리가 메워지지 않고 남을 수 있습니다. 시험 묶음 표의 ② 경계 추출에서 확인합니다.
