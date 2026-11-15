FROM python:3.13-slim
WORKDIR /app
# HOST: 컨테이너 밖(-p 8000:8000)에서 들어오게 모든 주소로 연다. PORT는 기본 8000 (서버 값은 Secret ML_ENV)
# HF_HUB_OFFLINE: 모델은 VM에 받아 둔 폴더(/models)에서만 읽는다 (시작할 때 인터넷에 묻지 않음)
# PYTORCH_ALLOC_CONF: 16GB VRAM에서 메모리 조각화로 생기는 OOM 줄이기 (Learn/setup.sh와 같음)
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 \
    HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True

# 1) API 서버 패키지 (가볍다)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) 모델 패키지 (PyTorch CUDA 빌드 등, 약 7GB). CI와 GPU 없는 VM은 WITH_GPU=0으로 건너뛰고 스텁으로 뜬다
#    - CLIP(HairFastGAN): PyPI에 설치 파일이 없고 설치 스크립트가 pkg_resources를 써서 고정 커밋을 따로 설치한다
#    - fonts-nanum: 시험 묶음(/v1/test/styles·colors) 표의 한글
ARG WITH_GPU=1
ARG CLIP_URL=https://github.com/openai/CLIP/archive/a1d071733d7111c9c014f024669f959182114e33.zip
COPY requirements-gpu.txt .
RUN if [ "$WITH_GPU" = "1" ]; then \
      pip install --no-cache-dir -r requirements-gpu.txt \
      && pip install --no-cache-dir --no-build-isolation "$CLIP_URL" \
      && apt-get update && apt-get install -y --no-install-recommends fonts-nanum && rm -rf /var/lib/apt/lists/*; \
    fi

COPY . .
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
# 내 PC와 같은 실행 방법 (app/__main__.py가 HOST·PORT를 읽어 uvicorn을 띄운다)
CMD ["python", "-m", "app"]
