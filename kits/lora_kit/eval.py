#!/usr/bin/env python3
"""저장본 평가:  python eval.py --ckpt <저장본 폴더> [--set quick|full|smoke]   ·   기본 모델:  python eval.py --base [--set full]
아무 python으로 실행해도 키트 환경(venv)의 python으로 다시 실행한다. 결과는 runs/<이름>/eval/<저장본>-<세트>/
"""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hairlora import paths

    paths.ensure_venv()
    from hairlora.evaluate import main

    main()
