"""추론 서버 실행: serving 폴더에서 python -m app

주소·포트는 HOST·PORT로 정한다 (BE가 PORT를 읽는 것과 같은 방식).
  내 PC: local.env의 PORT=8001 → http://localhost:8001/docs (8000은 SSH 터널로 Azure 추론 서버에 붙을 때 쓴다)
  서버:  Docker 이미지가 HOST=0.0.0.0을 넣고, 배포가 Secret ML_ENV(server_v1.env 또는 server_v2.env 내용)의 PORT=8000을 넣는다
"""

import uvicorn

from .config import load_settings

settings = load_settings()
uvicorn.run("app.main:app", host=settings.host, port=settings.port)
