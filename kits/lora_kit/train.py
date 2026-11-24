#!/usr/bin/env python3
"""LoRA 학습:  python train.py [--smoke] [--max-steps N] [--fresh] [--no-eval] [--set 키=값]
아무 python으로 실행해도 키트 환경(2_setup.sh가 만든 venv)의 python으로 다시 실행한다. 설정은 config.json, 경로는 kit.env.
오래 걸리므로 tmux 안에서 돌리거나:  nohup python train.py >> ../logs/train.log 2>&1 &   →  tail -f ../logs/train.log
"""
import sys
from pathlib import Path

if __name__ == "__main__":          # 데이터 작업 프로세스(spawn)가 이 파일을 다시 읽을 때는 아무것도 하지 않는다
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hairlora import paths

    paths.ensure_venv()
    from hairlora.train import main

    main()
