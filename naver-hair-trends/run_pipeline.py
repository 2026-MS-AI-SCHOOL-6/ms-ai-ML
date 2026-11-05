
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent

scripts = [
    "naver_trends.py",
    "discover_styles.py",
    "validate_candidates.py",
    "build_recommendations.py"
]

for script in scripts:
    print(f"\n=== 실행: {script} ===", flush=True)

    subprocess.run(
        [sys.executable, script],
        cwd=BASE_DIR,
        check=True
    )

print("\n모든 작업 완료!")
print("결과: recommendations.json")
