# kits: 팀 공용 키트와 LoRA 학습 키트

학습에 쓴 스크립트 두 묶음에서 코드만 옮겨 둔 폴더다. 데이터와 가중치가 없어 이대로는 실행되지 않으며, 환경을 어떻게 준비하고 학습했는지 보여 주는 기록으로 남긴다.

**Language: 한국어 (아래) · [English](#english)**

## team_kit: 스크립트 두 개로 같은 개발 환경 만들기

팀원이 각자 Azure ML 머신에서 아래 두 줄만 실행하면 같은 데이터, 같은 파이썬 환경, 같은 채점 함수가 갖춰진다. 머신을 껐다 켠 뒤에도 같은 두 줄을 실행하고, 이미 끝난 단계는 건너뛴다.

```bash
bash 1_mount.sh     # Blob Storage를 읽기 전용으로 붙이고 다음 스크립트를 받아 온다
bash 2_unzip.sh     # 데이터셋을 풀고, conda 환경과 채점 모듈을 준비한다 (처음 20~30분, 다음부터 몇 초)
```

| 파일 | 하는 일 |
|---|---|
| `1_mount.sh` | Blob 컨테이너를 지금 폴더에 BlobFuse2로 붙인다. 팀원용 SAS로는 읽기 전용이 된다. 설정은 `local.env`에서 `KEY=VALUE`만 읽고, `--check`로 무엇을 할지만 미리 볼 수 있다 |
| `2_unzip.sh` | 데이터셋 묶음의 SHA256을 확인하고 푼다. conda 환경(Python 3.12, PyTorch CUDA 12.8)과 Jupyter 커널을 만들고, 채점 모듈을 받아 온다 |
| `tools/eval_methods.py` | 팀 공용 채점 모듈. `predict(image) → mask` 함수만 넘기면 시험 1,000장을 J&F로 채점해 요약과 사진별 점수를 돌려준다. 두 실행을 같은 사진끼리 비교하는 기능과 채점 코드 자체 시험이 들어 있다 |
| `requirements.txt` · `requirements.lock.txt` | 팀 환경의 패키지 목록과 실제로 설치된 버전 |
| `local.env.sample` | 설정 키 이름만 적은 견본 (값은 비어 있다) |

## lora_kit: FLUX.2 klein 4B 헤어 LoRA 학습

학습 서버(A100 80GB)에서 LoRA를 학습하고 평가한 코드다. 같은 `1_mount.sh`에 받아 올 스크립트만 바꿔 지정하면 준비 스크립트가 내려오므로, 학습 서버도 두 줄로 시작한다.

```bash
MOUNT_NEXT=dev/a100_lora_kit/2_setup.sh bash 1_mount.sh
bash 2_unzip.sh                                    # = 2_setup.sh. 준비 전체 (약 1시간)
python train.py                                    # 학습 (약 3.3시간)
python eval.py --ckpt ../runs/lora4b/lora/final    # 체크포인트 평가
bash 3_save.sh                                     # 결과 묶기
```

| 파일 | 하는 일 |
|---|---|
| `2_setup.sh` | 디스크, 파이썬 환경, 데이터, 모델, 머리 분할, 프롬프트 임베딩, 염색 학습 쌍, 기준 평가, 12스텝 점검을 순서대로 실행한다. 끝난 단계는 건너뛴다 |
| `hairlora/inputs.py` · `erase_zones.npz` | 마스킹 규칙과 손실 가중치. 추론 서버의 `serving/app/service/`에 있는 것과 같은 파일이다 |
| `hairlora/distract.py` | 덧뚫기. 학습할 때만 다른 사람의 머리 모양을 마스크에 추가로 뚫는다 |
| `hairlora/data.py` · `prep.py` · `seg.py` · `vocab.py` | 학습 쌍 만들기, 준비 단계, SegFormer-B5 분할, 프롬프트 템플릿 |
| `hairlora/train.py` · `model.py` | LoRA 학습과 모델 불러오기 |
| `hairlora/evaluate.py` · `measure.py` | 체크포인트를 서비스 조건(증류판 4스텝)으로 생성해 기장 · 색 · 모양 유지를 측정한다 |
| `tools/` | 염색 학습 쌍 점검, 예시 사진 비교, 체크포인트 모니터링 등 보조 도구 |
| `config.json` · `prompts.json` | 학습 설정과 서비스 메뉴 사본 (스타일 29 · 기장 5 · 컬 4 · 색 19, 조합 88) |

`hairlora/distract.py`의 덧뚫기는 서비스에 배포한 체크포인트(3차 학습 18k)를 학습할 때 마스크를 그린 방법이다. 서비스와 같은 규칙으로 만든 마스크에 다른 학습 사진 세 장의 머리 실루엣을 얼굴 상자에 맞춰 겹쳐 뚫으며, `python train.py --set train.distract_k=3`으로 켠다. 서비스 입력에는 쓰지 않는다.

![덧뚫기: 학습 입력의 마스크에 다른 사람의 머리 실루엣 세 개를 겹친다](../assets/fig7_distractor_holes_ko.png)

## 넣지 않은 것

- **데이터와 가중치.** K-Hairstyle은 AI Hub 이용 조건상 다시 배포할 수 없다. 데이터셋 묶음, 분할 모델 체크포인트, LoRA 가중치는 저장소에 없다.
- **평가 세트 목록.** `lora_kit`의 `eval_set/`과 그것을 만드는 `tools/build_eval_set.py`에는 K-Hairstyle 사진 번호가 들어 있어서 뺐다. 그래서 `eval.py`는 이 폴더만으로는 돌지 않는다.
- **인계용 문서.** 작업을 넘길 때 쓴 내부 문서는 넣지 않았다.

<br/>

---
---

<a id="english"></a>

# kits: the shared team kit and the LoRA training kit

This folder holds only the code of two script bundles used for training. There is no data and there are no weights, so it does not run as it is; it is kept as a record of how the environment was prepared and how training was done.

## team_kit: the same development environment from two scripts

Each teammate runs the two lines below on their own Azure ML machine and gets the same data, the same Python environment and the same scoring function. The same two lines are run again after a reboot, and finished steps are skipped.

```bash
bash 1_mount.sh     # mounts Blob Storage read-only and fetches the next script
bash 2_unzip.sh     # unpacks the dataset, prepares the conda environment and the scoring module (20–30 min the first time, seconds afterwards)
```

| File | What it does |
|---|---|
| `1_mount.sh` | Mounts the Blob container into the current folder with BlobFuse2; a teammate's SAS gives a read-only mount. Settings are read from `local.env` as plain `KEY=VALUE`, and `--check` only shows what would be done |
| `2_unzip.sh` | Verifies the SHA256 of the dataset bundle and unpacks it, creates the conda environment (Python 3.12, PyTorch CUDA 12.8) and a Jupyter kernel, and fetches the scoring module |
| `tools/eval_methods.py` | The shared scoring module. Given a `predict(image) → mask` function it scores the 1,000 test photos by J&F and returns a summary and per-photo scores. It can also compare two runs photo by photo and test itself |
| `requirements.txt` · `requirements.lock.txt` | The package list of the team environment and the versions actually installed |
| `local.env.sample` | A sample with setting names only (no values) |

## lora_kit: training the hair LoRA for FLUX.2 klein 4B

The code that trained and evaluated the LoRA on the training server (A100 80 GB). The same `1_mount.sh` fetches the setup script when told which one to take next, so the training server also starts with two lines.

```bash
MOUNT_NEXT=dev/a100_lora_kit/2_setup.sh bash 1_mount.sh
bash 2_unzip.sh                                    # = 2_setup.sh, all the preparation (about 1 hour)
python train.py                                    # training (about 3.3 hours)
python eval.py --ckpt ../runs/lora4b/lora/final    # evaluate a checkpoint
bash 3_save.sh                                     # bundle the results
```

| File | What it does |
|---|---|
| `2_setup.sh` | Runs disk, Python environment, data, models, hair segmentation, prompt embeddings, dye pairs, baseline evaluation and a 12-step dry run in order. Finished steps are skipped |
| `hairlora/inputs.py` · `erase_zones.npz` | The erase rule and the loss weights. The same files as in `serving/app/service/` of the inference server |
| `hairlora/distract.py` | Distractor holes: other people's hair shapes punched into the gray area, in training only |
| `hairlora/data.py` · `prep.py` · `seg.py` · `vocab.py` | Building training pairs, the preparation steps, SegFormer-B5 segmentation, prompt templates |
| `hairlora/train.py` · `model.py` | LoRA training and model loading |
| `hairlora/evaluate.py` · `measure.py` | Paint with a checkpoint under service conditions (distilled, 4 steps) and measure length, color and shape preservation |
| `tools/` | Helper tools: checking dye pairs, comparing on example photos, watching checkpoints |
| `config.json` · `prompts.json` | Training settings and a copy of the service menu (29 styles · 5 lengths · 4 curls · 19 colors, 88 combinations) |

The distractor holes of `hairlora/distract.py` are how the mask was drawn when the checkpoint deployed to the service (run 3, 18k) was trained. The hair silhouettes of three other training photos are aligned to the face box and punched into the mask made by the same rule as the service; `python train.py --set train.distract_k=3` turns it on. It is not applied to the service input.

![Distractor holes: the hair silhouettes of three other people are laid over the mask of the training input](../assets/fig7_distractor_holes_en.png)

## What is left out

- **Data and weights.** K-Hairstyle may not be redistributed under the AI Hub terms. The dataset bundles, the segmentation checkpoint and the LoRA weights are not in the repository.
- **Evaluation set lists.** `eval_set/` of `lora_kit` and `tools/build_eval_set.py`, which builds it, contain K-Hairstyle photo IDs and were left out. `eval.py` therefore does not run from this folder alone.
- **Hand-off documents.** Internal notes written to hand the work over are not included.
