"""klein 선택 모드(/v1/transform)의 입력 만들기 — LoRA 학습 키트(A100 lora4b_kit)의 파일을 그대로 가져온 것.

  service_input.py  transform_input(img, hair, face): SegFormer 머리·얼굴 → klein 입력(지운 곳 = 회색 128)과 지운 곳
  inputs.py         학습과 서비스가 같이 쓰는 입력 규칙 (최장 길이 틀 ∪ 머리 15px) − 남길 얼굴
  erase_zones.npz   최장 길이 틀 (얼굴 상자 기준 좌표)
  inpaint_paint.py  회색 자리만 다시 그리기: 인페인트 + 머리만 통계 디코딩 (PAINT_INPAINT=1일 때만 painter가 부른다)

네 파일은 학습 쪽 파일이라 고치지 않는다 (2026-11-16 사용자 확정, A100 HANDOVER_ml_server_v2plus.md 1-3.
inpaint_paint.py는 2026-11-18 A100 반출 묶음 v4, HANDOVER_ml_server_inpaint.md).
학습 쪽이 바꾸면 파일만 바꿔 넣는다. 받은 묶음의 SHA256SUMS와 같은지 확인한다:
  ce7639473f6880f9c27b5899f240e52afac6b0c020571a05520e3404e61271a7  service_input.py
  b2913c94a6e6b767a43ed4be31987bff1ddd802c9998d9766c62da2b5beb3f66  inputs.py
  3aa6afc7e197871de9373e9995b5fca7c7e4c6a485d35fe2c302a5ecd58429fa  erase_zones.npz
  03fc0e44f8dc5d8b6e3f625e37868ac255435b686a8821cd4681f6a3210fea74  inpaint_paint.py
OpenCV가 있어야 한다 (모델 없는 CI 이미지에는 없으므로 엔진이 klein을 쓸 때만 불러온다).
"""
