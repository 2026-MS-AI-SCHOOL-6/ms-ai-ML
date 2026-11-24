#!/usr/bin/env python
"""학습 저장본마다 검증기를 돌려 결과를 쌓고, 이상하면 표시한다 (2026-11-16)

  새 저장본(runs/lora4b/lora/step-XXXXXX · final)이 생기고 학습의 저장 때 평가(eval/<저장본>-quick)가 끝나면
    1) tools/check_photos.py   예시 사진 6장 · T4 조건 · 그린 그대로 (= 서비스 결과)
    2) tools/check_smudge.py   quick 153장 · 기본 모델 대비 뭉개짐 (T4 조건)
  를 차례로 돌리고, 학습 기록(검증 손실 · 빠른 평가)과 함께 저장본마다 한 줄로 모은다.
  가장 최근 저장본부터 하고, 남는 시간에 --from-step 이후 지난 저장본의 빈칸을 채운다 (있는 결과는 다시 돌리지 않음).
  학습 프로세스는 건드리지 않는다. 검증은 GPU를 함께 쓰므로 그동안 학습이 느려진다 (실측 0.40 → 0.72초/스텝).

결과: runs/<이름>/monitor/README.md (표 · 이상 표시 · 최신 그림. VS Code 미리 보기를 열어 두면 저절로 새로 고침)
      rows.json (저장본별 숫자) · latest.json (마지막 사건) · checks.log (검증기 출력)
실행 (키트 venv, 터미널과 떼어):
  cd ~/workspace/lora4b_kit && setsid nohup /nvme/lora4b/venv/bin/python tools/watch_ckpts.py >> ~/workspace/logs/watch.log 2>&1 < /dev/null &
  --no-run: 검증은 돌리지 않고 지금 있는 결과로 README만 다시 만든다
"""
import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))

from hairlora import paths as C  # noqa: E402

WORK = KIT.parent                                   # ~/workspace
TRAIN_LOG = WORK / "logs" / "train.log"
PY = sys.executable
CFG = C.load_config()
RUN = C.runs_dir() / CFG["name"]
MON = RUN / "monitor"
SAVE_EVERY = CFG["train"]["save_every"]

# 기본 모델(LoRA 없음) 값: 빠른 평가는 base-full에서 quick 사람만 골라 계산, 예시 사진은 check_photos의 기본 모델 (2026-11-16)
BASE = {"q_len": "12/36", "q_short": "0/12", "q_long": "6/12", "q_color": "15/19", "q_dye": "33/38", "q_skin": 0.001,
        "q_face_iou": 0.897, "q_gray": 0.88, "p_face": 1.056, "p_skin": 0.017, "p_out": 14.18, "p_dye_tex": 0.773, "p_dye_top3": 15,
        "s_skin": 0.006}

# (열, 설명, 방향, 기준, 근거). 값이 기준을 넘으면 ⚠
RULES = [
    ("val_style_rise", "val 스타일이 그 전 가장 낮은 값보다 오름", ">", 0.005, "0~10k 동안 0.520 → 0.502로 꾸준히 내려감"),
    ("val_dye", "val 염색", ">", 0.14, "0.112~0.126에서 오르내림"),
    ("skipped", "inf/NaN으로 건너뛴 스텝 (누적)", ">", 0, "지금까지 0"),
    ("sps_med", "학습 초/스텝 (저장 사이 중앙값)", ">", 0.8, "평소 0.40, 검증기와 함께 0.72"),
    ("q_len_n", "빠른 평가 기장 정확 (/36)", "<", 24, "기본 12 · 4k 36 · 8k 23 · 10k 30"),
    ("q_short_n", "줄이기 정확 (/12)", "<", 8, "기본 0 · 4k 12 · 8k 6"),
    ("q_color_n", "색 3등 안 (/19)", "<", 7, "기본 15 · 8k 7"),
    ("q_dye_n", "염색 3등 안 (/38)", "<", 31, "기본 33"),
    ("q_skin", "선명 얼굴 새 피부 흐림 (모자이크 신호)", ">", 0.03, "원본 0.005 · 4k 0.004 · 6k 0.064 · 10k 0.013"),
    ("q_face_iou", "선명 얼굴 겹침", "<", 0.88, "0.897~0.936"),
    ("q_gray", "선명 얼굴 회색 남음 (128±8)", ">", 0.05, "10k 0.002"),
    ("p_face", "예시: 얼굴 잔무늬 (원본 = 1)", "<", 0.85, "기본 1.06 · 6k 0.82 · 10k 0.92"),
    ("p_skin", "예시: 새 피부 흐림", ">", 0.07, "기본 0.017 · 6k 0.098 · 10k 0.057"),
    ("p_dye_tex", "예시: 염색 머릿결 (원본 = 1)", "<", 0.55, "기본 0.77 · 6k 0.545 · 10k 0.67"),
    ("p_dye_top3", "예시: 염색 3등 안 (/24)", "<", 15, "기본 15 · 10k 22"),
    ("p_nonfinite", "예시: inf/NaN", ">", 0, "0"),
    ("p_peak", "예시: T4 최대 VRAM (GiB)", ">", 15.56, "10.03"),
    ("s_sharpdye_tex", "뭉개짐: 선명 염색 머릿결 (÷ 기본)", "<", 0.70, "4k 0.75 · 6k 0.76"),
    ("s_face", "뭉개짐: 선명 얼굴 잔무늬 (÷ 기본)", "<", 0.75, "4k 0.80 · 6k 0.75"),
    ("s_skin", "뭉개짐: 선명 새 피부 흐림", ">", 0.05, "기본 0.006 · 4k 0.0095 · 6k 0.0925"),
    ("s_chroma", "뭉개짐: 스타일+색 채도 (÷ 기본)", "<", 0.75, "4k 0.81 · 6k 0.78"),
    ("s_undyed", "뭉개짐: 염색 잔머리 놓침 90%점", ">", 0.005, "지금까지 ≈ 0"),
    ("s_nonfinite", "뭉개짐: inf/NaN", ">", 0, "0"),
]
RULE = {r[0]: r for r in RULES}


def now():
    return time.strftime("%H:%M:%S")


def log(*a):
    print(now(), *a, flush=True)


def load(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cmdlines():
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                yield int(p.name), p.joinpath("cmdline").read_bytes()
            except OSError:
                continue


def training_pids():
    me = os.getpid()
    return [pid for pid, c in cmdlines() if pid != me and b"train.py" in c and b"watch_ckpts" not in c]


def eval_running():
    return any(b"eval.py" in c and b"--ckpt" in c for _, c in cmdlines())


def checks_running():
    """다른 검사가 도는 중인가 (감시를 다시 띄웠을 때 앞 감시가 남긴 검사)"""
    me = os.getpid()
    return any(pid != me and (b"check_photos.py" in c or b"check_smudge.py" in c) for pid, c in cmdlines())


SMUDGE_EVERY = 4000          # main에서 --smudge-every로 바꾼다
FROM_STEP = 10000


def smudge_due(step, d):
    return SMUDGE_EVERY <= 0 or d.name == "final" or step % SMUDGE_EVERY == 0


def checkpoints():
    out = []
    for d in (RUN / "lora").iterdir() if (RUN / "lora").exists() else []:
        if not (d / "pytorch_lora_weights.safetensors").exists():
            continue
        m = re.fullmatch(r"step-(\d{6})", d.name)
        if m:
            out.append((int(m.group(1)), d))
        elif d.name == "final":
            out.append((int((load(d / "info.json") or {}).get("step") or 10**9), d))
    return sorted(out)


def photos_dir(d):
    return RUN / "smudge" / f"photos-{d.name}"


def smudge_dir(d):
    return RUN / "smudge" / f"{d.name}-quick"


def train_log_text():
    try:
        return TRAIN_LOG.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def eval_done(d):
    if (RUN / "eval" / f"{d.name}-quick" / "summary.json").exists():
        return True
    if re.search(rf"평가 실패.*{re.escape(d.name)}", train_log_text()):
        return True
    return time.time() - d.stat().st_mtime > 20 * 60          # 평가가 꺼졌거나 기록이 없을 때


def train_rows():
    try:
        with open(RUN / "train_log.csv", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


# ---------------------------------------------------------------- 한 저장본의 숫자
def collect(step, d, rows_csv):
    info = load(d / "info.json") or {}
    r = {"ckpt": d.name, "step": int(info.get("step") or step), "skipped": info.get("skipped", 0)}
    step = r["step"]
    vr = [x for x in rows_csv if x.get("step") == str(step) and x.get("val_style")]
    if vr:
        r["val_style"], r["val_dye"] = fnum(vr[-1]["val_style"]), fnum(vr[-1]["val_dye"])
    sps = [fnum(x["sec_per_step"]) for x in rows_csv
           if x.get("sec_per_step") and x.get("step", "").isdigit() and step - SAVE_EVERY < int(x["step"]) <= step]
    sps = [x for x in sps if x is not None]
    r["sps_med"] = round(statistics.median(sps), 3) if sps else None
    q = load(RUN / "eval" / f"{d.name}-quick" / "summary.json")
    if q:
        L = q["length"]
        r.update(q_len=f"{L['exact']}/{L['n']}", q_len_n=L["exact"], q_short=f"{L['shorten']['exact']}/{L['shorten']['n']}",
                 q_short_n=L["shorten"]["exact"], q_long=f"{L['lengthen']['exact']}/{L['lengthen']['n']}",
                 q_color=f"{q['color']['top3']}/{q['color']['n']}", q_color_n=q["color"]["top3"],
                 q_dye=f"{q['dye']['top3']}/{q['dye']['n']}", q_dye_n=q["dye"]["top3"],
                 q_skin=g(q, "sharp", "blur_new_skin_raw_median"), q_face_iou=g(q, "sharp", "face_iou_median"),
                 q_gray=g(q, "sharp", "gray_left_median"))
    ph = load(photos_dir(d) / "summary.json")
    if ph:
        t, dy = g(ph, "by_kind", "transform"), g(ph, "by_kind", "dye")
        r.update(p_face=g(t, "face_raw", "lora"), p_skin=g(t, "new_skin_blur_raw", "lora"), p_out=g(t, "raw_change_outside", "lora"),
                 p_dye_tex=g(dy, "hair_vs_orig", "lora"), p_dye_top3=g(dy, "top3", "lora"),
                 p_nonfinite=sum((g(ph, "t4", v, "nonfinite") or 0) for v in ("base", "lora")), p_peak=g(ph, "t4", "t4_total_peak_gib"))
    sm = load(smudge_dir(d) / "summary.json")
    if sm:
        bk = sm.get("by_kind", {})
        r.update(s_sharpdye_tex=g(bk, "sharpdye", "hair_tex", "median"), s_face=g(bk, "sharp", "face_keep", "median"),
                 s_skin=g(bk, "sharp", "blur_skin", "lora_median"), s_chroma=g(bk, "color", "chroma", "median"),
                 s_undyed=g(bk, "dye", "undyed_near", "p90"), s_nonfinite=g(sm, "t4_fp16", "nonfinite_total"))
    return r


def add_rises(rows):
    best = None
    for r in rows:
        v = r.get("val_style")
        if v is not None:
            r["val_style_rise"] = round(v - best, 4) if best is not None else 0.0
            best = v if best is None else min(best, v)
    return rows


def flags_of(r):
    out = []
    for key, _, op, thr, _ in RULES:
        v = r.get(key)
        if isinstance(v, bool) or v is None:
            continue
        if (op == ">" and v > thr) or (op == "<" and v < thr):
            out.append(key)
    return out


# ---------------------------------------------------------------- README
def cell(r, show, key=None, fmt="{}"):
    v = r.get(show)
    if v is None:
        return "·"
    s = fmt.format(v) if not isinstance(v, str) else v
    return f"**{s} ⚠**" if (key or show) in r.get("flags", []) else s


def status_line(state):
    txt = train_log_text()
    m = list(re.finditer(r"step (\d+)/(\d+) .*?남은 시간 ([\d.]+)시간", txt))
    run = "진행 중" if training_pids() else ("끝남" if re.search(r"^끝: ", txt, re.M) else "멈춤")
    s = f"학습 {run}"
    if m:
        st, tot, eta = int(m[-1].group(1)), int(m[-1].group(2)), float(m[-1].group(3))
        nxt = min((st // SAVE_EVERY + 1) * SAVE_EVERY, tot)
        s += f" · step {st:,}/{tot:,} · 남은 약 {eta:.1f}시간 (평가 시간 빼고) · 다음 저장 {nxt:,}"
    return s + f" · 검증기: {state}"


def write_readme(rows, state):
    L = [f"# 학습 감시 · {CFG['name']} · 마지막 갱신 {now()} UTC", "",
         status_line(state), "",
         "저장본마다 학습 평가(A100 bf16) · 예시 사진(T4 조건, 그린 그대로 = 서비스 결과) · 뭉개짐(T4 조건, 기본 모델 대비)을 모읍니다. "
         "⚠ = 4절 기준을 넘은 값. `·` = 아직 없음.", ""]
    bad = [(r["ckpt"], k) for r in rows for k in r.get("flags", [])]
    last = rows[-1] if rows else None
    if last and last.get("flags"):
        L += [f"**가장 최근 {last['ckpt']}의 이상:** " + " · ".join(RULE[k][1] for k in last["flags"]), ""]
    elif not bad:
        L += ["이상 없음.", ""]
    L += ["## 1. 학습 · 빠른 평가 (A100 bf16, 키트 평가 quick)", "",
          "| 저장본 | val 스타일 | val 염색 | 초/스텝 | 기장 | 줄이기 | 늘이기 | 색 3등 | 염색 3등 | 새 피부 흐림 | 얼굴 겹침 | 회색 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|",
          f"| 기본 모델 | – | – | – | {BASE['q_len']} | {BASE['q_short']} | {BASE['q_long']} | {BASE['q_color']} | {BASE['q_dye']} | "
          f"{BASE['q_skin']} | {BASE['q_face_iou']} | {BASE['q_gray']} |"]
    for r in rows:
        L.append(f"| {r['ckpt']} | {cell(r, 'val_style', 'val_style_rise', '{:.4f}')} | {cell(r, 'val_dye', fmt='{:.4f}')} | "
                 f"{cell(r, 'sps_med', fmt='{:.2f}')} | {cell(r, 'q_len', 'q_len_n')} | {cell(r, 'q_short', 'q_short_n')} | "
                 f"{cell(r, 'q_long')} | {cell(r, 'q_color', 'q_color_n')} | {cell(r, 'q_dye', 'q_dye_n')} | "
                 f"{cell(r, 'q_skin', fmt='{:.3f}')} | {cell(r, 'q_face_iou', fmt='{:.3f}')} | {cell(r, 'q_gray', fmt='{:.3f}')} |")
    L += ["", "## 2. 예시 사진 (Ref/example 6장 · T4 조건 · 그린 그대로 = 서비스 결과)", "",
          "| 저장본 | 얼굴 잔무늬 (원본 = 1) | 새 피부 흐림 | 머리 밖 색 변화 ΔE | 염색 머릿결 (원본 = 1) | 염색 3등 안 /24 | inf/NaN | 최대 VRAM GiB |",
          "|---|---|---|---|---|---|---|---|",
          f"| 기본 모델 | {BASE['p_face']} | {BASE['p_skin']} | {BASE['p_out']} | {BASE['p_dye_tex']} | {BASE['p_dye_top3']} | 0 | 10.03 |"]
    for r in rows:
        L.append(f"| {r['ckpt']} | {cell(r, 'p_face', fmt='{:.3f}')} | {cell(r, 'p_skin', fmt='{:.3f}')} | {cell(r, 'p_out', fmt='{:.1f}')} | "
                 f"{cell(r, 'p_dye_tex', fmt='{:.3f}')} | {cell(r, 'p_dye_top3')} | {cell(r, 'p_nonfinite')} | {cell(r, 'p_peak')} |")
    every = f"{SMUDGE_EVERY:,}스텝마다와 final" if SMUDGE_EVERY > 0 else "저장본마다"
    L += ["", f"## 3. 뭉개짐 (quick 153장 · 저장본 ÷ 기본 모델 · T4 조건 · {every})", "",
          "| 저장본 | 선명 염색 머릿결 | 선명 얼굴 잔무늬 | 선명 새 피부 흐림 | 스타일+색 채도 | 염색 잔머리 놓침 90%점 | inf/NaN |",
          "|---|---|---|---|---|---|---|",
          f"| 기본 모델 | 1 | 1 | {BASE['s_skin']} | 1 | 0 | 0 |"]
    for r in rows:
        if r.get("s_face") is None and r["step"] >= FROM_STEP and not smudge_due(r["step"], RUN / "lora" / r["ckpt"]):
            L.append(f"| {r['ckpt']} | 건너뜀 ({every}) | – | – | – | – | – |")
            continue
        L.append(f"| {r['ckpt']} | {cell(r, 's_sharpdye_tex', fmt='{:.3f}')} | {cell(r, 's_face', fmt='{:.3f}')} | "
                 f"{cell(r, 's_skin', fmt='{:.4f}')} | {cell(r, 's_chroma', fmt='{:.3f}')} | {cell(r, 's_undyed', fmt='{:.4f}')} | "
                 f"{cell(r, 's_nonfinite')} |")
    L += ["", "## 4. 이상으로 보는 기준", "", "| 항목 | 이상 | 근거 (지금까지 값) |", "|---|---|---|"]
    L += [f"| {lab} | {op} {thr} | {why} |" for _, lab, op, thr, why in RULES]
    pic = next((r for r in reversed(rows) if (photos_dir(RUN / 'lora' / r['ckpt']) / "sheet_transform.jpg").exists()), None)
    if pic:
        p = f"../smudge/photos-{pic['ckpt']}"
        s = f"../smudge/{pic['ckpt']}-quick"
        e = f"../eval/{pic['ckpt']}-quick"
        L += ["", f"## 5. 최신 그림 ({pic['ckpt']})", "",
              "열: 원본 | 기본 · 그린 그대로 | 저장본 · 그린 그대로 | 기본 · 되붙임 | 저장본 · 되붙임 (서비스는 그린 그대로)", "",
              f"![선택 아주 짧게]({p}/sheet_transform.jpg)", "", f"![염색 애쉬 베이지]({p}/sheet_dye.jpg)", "",
              f"더 보기: [확대 선택]({p}/zoom_transform.jpg) · [확대 염색]({p}/zoom_dye.jpg) · [뭉개짐 선명 얼굴]({s}/sheet_sharp.jpg) · "
              f"[뭉개짐 선명 염색]({s}/sheet_sharpdye.jpg) · [학습 평가 기장]({e}/sheet_length.jpg) · [학습 평가 선명]({e}/sheet_sharp.jpg)"]
    MON.mkdir(parents=True, exist_ok=True)
    tmp = MON / "README.md.tmp"
    tmp.write_text("\n".join(L) + "\n", encoding="utf-8")
    os.replace(tmp, MON / "README.md")


def build_rows():
    rows_csv = train_rows()
    rows = add_rises([collect(st, d, rows_csv) for st, d in checkpoints()])
    for r in rows:
        r["flags"] = flags_of(r)
    (MON / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def event(kind, **kw):
    (MON / "latest.json").write_text(json.dumps({"event": kind, "time": now(), **kw}, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- 검증 돌리기
def run_check(script, extra, tag):
    while eval_running():                                  # 학습의 저장 때 평가와 겹치지 않게
        time.sleep(10)
    cmd = [PY, str(KIT / "tools" / script), *extra]
    t0 = time.time()
    with open(MON / "checks.log", "a", encoding="utf-8") as f:
        f.write(f"\n=== {time.strftime('%F %T')} {tag}: {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.run(cmd, cwd=str(KIT), env=dict(os.environ, HF_HUB_OFFLINE="1"), stdout=f, stderr=subprocess.STDOUT)
    log(f"{tag}: exit {p.returncode} · {time.time() - t0:.0f}초")
    return p.returncode


def pending(tried, from_step):
    """검증할 것이 남은 저장본 [(스텝, 폴더, ["photos" | "smudge" …])]. 두 번 실패한 검사는 다시 하지 않는다"""
    out = []
    for st, d in checkpoints():
        if st < from_step or not eval_done(d):
            continue
        todo = [k for k, path in (("photos", photos_dir(d)), ("smudge", smudge_dir(d)))
                if not (path / "summary.json").exists() and tried.get(f"{d.name}:{k}", 0) < 2
                and (k == "photos" or smudge_due(st, d))]
        if todo:
            out.append((st, d, todo))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-step", type=int, default=10000, help="이 스텝부터의 저장본만 검증한다 (그 앞은 있는 결과만 표에)")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--pause", type=float, default=0.5, help="검증기가 그림 사이에 쉬는 초 (학습 부담 줄이기)")
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--smudge-every", type=int, default=4000, help="뭉개짐 검사를 이 스텝의 배수와 final에서만 (0 = 저장본마다)")
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()
    global SMUDGE_EVERY, FROM_STEP
    SMUDGE_EVERY, FROM_STEP = args.smudge_every, args.from_step
    MON.mkdir(parents=True, exist_ok=True)
    if args.no_run:
        write_readme(build_rows(), "멈춤 (--no-run)")
        return
    os.nice(5)
    tried = load(MON / "tried.json") or {}
    t_end = time.time() + args.max_hours * 3600
    log(f"감시 시작 · {RUN} · from {args.from_step} · 학습 PID {training_pids()}")
    write_readme(build_rows(), "대기")
    while time.time() < t_end:
        while checks_running():                                  # 앞 감시가 남긴 검사가 끝날 때까지
            time.sleep(10)
        pend = pending(tried, args.from_step)
        if pend:
            st, d, todo = max(pend, key=lambda x: x[0])              # 가장 최근 저장본부터
            for k in todo:
                write_readme(build_rows(), f"{d.name} {'예시 사진' if k == 'photos' else '뭉개짐'} 검사 중")
                tried[f"{d.name}:{k}"] = tried.get(f"{d.name}:{k}", 0) + 1
                (MON / "tried.json").write_text(json.dumps(tried, indent=1))
                if k == "photos":
                    rc = run_check("check_photos.py", ["--ckpt", str(d), "--pause", str(args.pause)], f"{d.name} 예시 사진")
                else:
                    rc = run_check("check_smudge.py", ["--ckpt", str(d), "--set", "quick", "--pause", str(args.pause)], f"{d.name} 뭉개짐")
                if rc != 0:
                    event("check_failed", ckpt=d.name, check=k, rc=rc, log=str(MON / "checks.log"))
            rows = build_rows()
            r = next((x for x in rows if x["ckpt"] == d.name), {})
            write_readme(rows, "대기")
            event("checked", ckpt=d.name, step=r.get("step"), flags=r.get("flags", []),
                  flag_text=[RULE[k][1] for k in r.get("flags", [])], row=r)
            log(f"{d.name} 끝 · 이상 {r.get('flags')}")
            continue
        write_readme(build_rows(), "대기")
        if not training_pids():
            txt = train_log_text()
            finished = bool(re.search(r"^끝: ", txt, re.M))
            stopped = bool(re.search(r"^중단: ", txt.rsplit("이어서 학습", 1)[-1], re.M))
            # 학습이 끝났으면 final 평가가 기록될 때까지 조금 기다렸다가 남은 저장본을 처리하고 끝낸다
            time.sleep(60)
            if pending(tried, args.from_step):
                continue
            kind = "done" if finished else ("stopped" if stopped else "training_died")
            rows = build_rows()
            write_readme(rows, f"끝 ({kind})")
            event(kind, last=rows[-1]["ckpt"] if rows else None, flags={r["ckpt"]: r["flags"] for r in rows if r["flags"]})
            log(f"감시 끝: {kind}")
            return
        time.sleep(args.interval)
    event("timeout")
    log("감시 끝: 시간 한도")


if __name__ == "__main__":
    main()
