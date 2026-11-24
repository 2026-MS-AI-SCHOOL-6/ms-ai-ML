"""경로 · 설정 · 자료형. 키트 전체가 같이 쓴다

경로는 2_setup.sh가 만든 kit.env(키트 폴더 안, 경로만 들어 있음)에서 스스로 읽는다.
새 터미널에서 source를 빼먹어도 같은 곳을 쓰게 하려는 것이다 (1차 때 빼먹어 엉뚱한 디스크에 쌓인 일이 있었다).
환경 변수에 같은 이름이 있으면 그것이 먼저다 (점검할 때 다른 곳을 가리키려고).
  LORA4B_WORK  큰 작업 폴더 (NVMe). 데이터 · 모델 · 준비물
  LORA4B_DATA  데이터셋 hairstyle-v1           LORA4B_HF    Hugging Face 모델 캐시
  LORA4B_PREP  준비물 (목록 · 분할 · 지시문 값 · 염색 쌍 · 점검 그림)
  LORA4B_RUNS  학습 결과 (LoRA · 이어서 학습할 상태 · 로그 · 평가). 지워지지 않는 OS 디스크
  LORA4B_VENV  파이썬 환경                      LORA4B_SEGFORMER  SegFormer 가중치 파일
"""
import copy
import json
import os
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
ENV_FILE = KIT / "kit.env"
KEYS = ("LORA4B_WORK", "LORA4B_DATA", "LORA4B_HF", "LORA4B_PREP", "LORA4B_RUNS", "LORA4B_VENV", "LORA4B_SEGFORMER", "LORA4B_BLOB")


def kit_env():
    """kit.env(KEY=VALUE, 경로만) + 환경 변수(먼저)"""
    env = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            if k in KEYS:
                env[k] = v.strip().strip('"').strip("'")
    for k in KEYS:
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def _need(key):
    v = kit_env().get(key)
    if not v:
        raise SystemExit(f"{key}가 정해지지 않았습니다. 먼저 bash 2_setup.sh 를 실행하세요 ({ENV_FILE} 없음 또는 비어 있음)")
    return Path(v)


def work_dir():
    return _need("LORA4B_WORK")


def data_root():
    return _need("LORA4B_DATA")


def hf_dir():
    return _need("LORA4B_HF")


def prep_dir():
    return _need("LORA4B_PREP")


def runs_dir():
    return _need("LORA4B_RUNS")


def segformer_ckpt():
    return _need("LORA4B_SEGFORMER")


def eval_set_dir():
    return KIT / "eval_set"


def ensure_venv():
    """train.py · eval.py를 아무 python으로 실행해도 키트 환경(LORA4B_VENV)의 python으로 다시 실행한다"""
    venv = kit_env().get("LORA4B_VENV")
    if not venv or os.environ.get("LORA4B_NO_REEXEC") == "1":
        return
    py = Path(venv) / "bin" / "python"
    if not py.exists():
        raise SystemExit(f"파이썬 환경이 없습니다: {py}. 먼저 bash 2_setup.sh")
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        os.environ["LORA4B_NO_REEXEC"] = "1"
        os.execv(str(py), [str(py)] + sys.argv)


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def load_config(path=None, smoke=False, sets=()):
    """config.json. smoke면 안의 "smoke" 값으로 덮고 이름에 -smoke를 붙인다. sets: ["train.lr=5e-5", ...] (값은 JSON으로 읽는다)"""
    cfg = json.loads(Path(path or KIT / "config.json").read_text(encoding="utf-8"))
    over = cfg.pop("smoke", {})
    cfg.pop("setup_smoke", None)
    if smoke:
        cfg = _merge(cfg, copy.deepcopy(over))
        cfg["name"] += "-smoke"
    for s in sets:
        key, _, raw = s.partition("=")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = val
    cfg["_smoke"] = bool(smoke)
    return cfg


def setup_limits(smoke):
    """2_setup.sh --smoke(점검)일 때 준비할 양을 줄이는 값 (config.json의 setup_smoke)"""
    cfg = json.loads((KIT / "config.json").read_text(encoding="utf-8"))
    return cfg.get("setup_smoke", {}) if smoke else {}


def pick_dtype(name="auto"):
    import torch

    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    # A100(8.0) 이상은 bf16. T4(7.5)는 bf16 가속이 없어 fp16 (키트를 T4에서 점검할 때만 해당)
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def model_dir(repo_or_path):
    """설정의 모델 이름 → 받아 둔 폴더 (인터넷에 묻지 않는다). 폴더 경로를 그대로 줘도 된다"""
    p = Path(repo_or_path)
    if p.is_dir():
        return p
    root = hf_dir() / ("models--" + repo_or_path.replace("/", "--"))
    ref = root / "refs" / "main"
    if ref.exists():
        snap = root / "snapshots" / ref.read_text().strip()
        if (snap / "model_index.json").exists():
            return snap
    snaps = sorted(s for s in (root / "snapshots").glob("*") if (s / "model_index.json").exists()) if (root / "snapshots").is_dir() else []
    if snaps:
        return snaps[-1]
    raise SystemExit(f"모델이 받아져 있지 않습니다: {repo_or_path} ({hf_dir()}). 먼저 bash 2_setup.sh")


def gib(b):
    return round(b / 2**30, 2)


def log(*a):
    print(*a, flush=True)
