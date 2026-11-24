"""LoRA 학습 (1차 키트 hairlora/cli.py의 cmd_train을 가져와 고침)

바꾼 것 (plan_LoRA.md 5절)
  1. 데이터: 스텝마다 dye.share(12%) 비율로 염색 쌍, 나머지는 스타일 쌍 (data.epoch_order)
  2. 손실: 칸(16×16px)마다 가중치를 곱한 제곱 오차. 손실 = Σ(가중치 × 오차²) ÷ Σ가중치 (inputs.style_weights · dye_weights)
  3. 저장: save_every(2,000)스텝마다 LoRA, state_every(1,000)스텝마다 이어서 학습할 상태
  4. 평가: 저장할 때마다 eval.py 빠른 세트를 따로 실행 (GPU 40GiB 이상일 때. T4 점검에서는 건너뜀)
그대로인 것: 기본판 4B, LoRA rank 128 · alpha 64, AdamW 1e-4, 준비 100스텝, 배치 1, 멈춘 자리에서 이어 하기, inf/NaN 스텝 건너뛰기,
  Ctrl-C · SIGTERM 때 저장하고 끝내기, LoRA 설정을 파일에 함께 적기
"""
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import deque

import numpy as np
import pandas as pd

from . import data as D
from . import inputs as I
from . import paths as C
from . import vocab as V
from .paths import log


def _settings(cfg):
    """이어서 학습할 때 바뀌면 안 되는 설정 (바뀌면 옛 학습과 새 학습이 섞인다)"""
    tc = cfg["train"]
    s = {"base": cfg["base"], "resolution": cfg["resolution"], "lora": cfg["lora"], "dye_share": cfg["dye"]["share"],
         "limit_train": cfg["data"]["limit_train"],
         "inputs": {k: getattr(I, k) for k in ("DIL", "CORE_ERODE", "FILL", "ZONE", "BLUR_MARGIN", "HAIR_MARGIN", "W_HAIR", "W_HIDDEN", "W_VISIBLE")},
         "train": {k: tc[k] for k in ("lr", "batch_size", "grad_accum", "weighting_scheme", "seed", "warmup_steps", "weight_decay", "max_grad_norm")}}
    if distract_k(cfg):                       # 덧뚫기를 켤 때만 적는다 (끈 옛 런은 저장 상태와 그대로 맞음)
        from . import distract as DX
        s["distract"] = {"k": distract_k(cfg), **{k.lower(): getattr(DX, k) for k in DX.SETTINGS}}
    return s


def distract_k(cfg):
    """train.distract_k: 학습 스타일 쌍에 덧뚫을 다른 사람 머리 개수 (0 = 끔, 키트 원래 동작). 2026-11-18 추가"""
    return int(cfg["train"].get("distract_k") or 0)


def _archive(run):
    old = [p for p in (run / "lora", run / "train_state.pt", run / "train_log.csv", run / "train_setup.json", run / "eval") if p.exists()]
    if not old:
        return None
    dest = run / f"archive-{time.strftime('%Y%m%d-%H%M%S')}"
    dest.mkdir(parents=True)
    for p in old:
        p.rename(dest / p.name)
    return dest


def _val_style(va_ix, root, prep, codec, store, n):
    """검증 스타일 쌍: (x0, c, pe, w, 칸 영역 {hair, hidden, visible})"""
    import torch

    ix = D.evenly(va_ix, n)
    seg = D.SegStore(prep / "seg", "val")
    zones = I.Zones()
    out = []
    for r in ix.itertuples(index=False):
        img, lh, fp = D.load_photo(root, r.image, r.mask, r.label)
        ctrl, w, hole, _ = D.style_example(img, lh, fp, seg.get(r.id), zones)
        hair = I.cells(I.dilate(lh, I.HAIR_MARGIN)) >= 0.5
        hidden = (I.cells(hole) >= 0.5) & ~hair
        live = w > 0
        reg = {"hair": hair & live, "hidden": hidden & live, "visible": ~hair & ~hidden & live}
        out.append((codec.encode(D.to_chw(img)[None]), codec.encode(D.to_chw(ctrl)[None]), store.get(r.key)[None],
                    torch.from_numpy(w)[None], {k: torch.from_numpy(v) for k, v in reg.items()}))
    return out


def _val_dye(dye_val, codec, store, n):
    if dye_val is None or not len(dye_val):
        return []
    out = []
    for i in np.linspace(0, len(dye_val) - 1, min(n, len(dye_val))).round().astype(int):
        b = dye_val[int(i)]
        w = b["weight"]
        out.append((codec.encode(b["target"][None]), codec.encode(b["control"][None]), store.get(b["key"])[None], w[None],
                    {"hair": (w >= 1.5), "rest": (w > 0) & (w < 1.5)}))
    return out


LR_SCHEDULES = ("constant", "cosine", "linear")


def lr_factor(tc, total):
    """학습률 배율 (스텝 → 배율). 설정이 없으면 키트 원래 동작(constant: 웜업 뒤 1)과 같다 (2026-11-17 추가)
      train.lr_schedule  constant | cosine | linear
      train.lr_decay_start  이 스텝까지는 1 (기본: 웜업 끝)   · 그 뒤 train.lr_decay_end(기본: 이번 학습의 끝 스텝)까지 내림
      train.lr_min_ratio    끝의 배율 (기본 0.1 → 1e-4면 1e-5)
    이어서 학습할 때 배율은 전체 스텝 번호로 정해지므로, 같은 설정이면 끊었다 이어도 같은 곡선이다"""
    name = tc.get("lr_schedule", "constant")
    if name not in LR_SCHEDULES:
        raise SystemExit(f"train.lr_schedule은 {', '.join(LR_SCHEDULES)} 중 하나입니다: {name}")
    warm = int(tc["warmup_steps"])
    start = int(tc.get("lr_decay_start") or warm)
    end = int(tc.get("lr_decay_end") or total)
    floor = float(tc.get("lr_min_ratio", 0.1))
    if name != "constant" and not (warm <= start < end):
        raise SystemExit(f"학습률 감쇠 구간이 이상합니다: 웜업 {warm} · 시작 {start} · 끝 {end}")

    def f(s):
        if s < warm:
            return s / max(1.0, warm)
        if name == "constant" or s <= start:
            return 1.0
        p = min(1.0, (s - start) / (end - start))
        k = 0.5 * (1 + math.cos(math.pi * p)) if name == "cosine" else 1 - p
        return floor + (1 - floor) * k
    return f, {"schedule": name, "peak": tc["lr"], "warmup": warm, "decay_start": start, "decay_end": end, "min_ratio": floor}


def train(cfg, args):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers import Flux2KleinPipeline as P
    from diffusers.optimization import get_scheduler
    from diffusers.training_utils import compute_density_for_timestep_sampling
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

    from . import model as M

    tc = cfg["train"]
    dev, dtype = torch.device("cuda"), C.pick_dtype(cfg["dtype"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(tc["seed"])
    root, prep = C.data_root(), C.prep_dir()
    run = C.runs_dir() / cfg["name"]
    if args.fresh:
        moved = _archive(run)
        if moved:
            log(f"처음부터: 옛 학습 결과를 {moved} 로 옮겼습니다")
    (run / "lora").mkdir(parents=True, exist_ok=True)
    tr_ix = pd.read_parquet(prep / "index_train.parquet")
    if cfg["data"]["limit_train"]:
        tr_ix = D.evenly(tr_ix, cfg["data"]["limit_train"])
    va_ix = pd.read_parquet(prep / "index_val.parquet")
    dye_tr = D.DyeDataset(prep / "dye" / "train", root) if (prep / "dye" / "train" / "pairs.parquet").exists() else None
    dye_va = D.DyeDataset(prep / "dye" / "val", root) if (prep / "dye" / "val" / "pairs.parquet").exists() else None
    share = cfg["dye"]["share"]
    if share > 0 and (dye_tr is None or not len(dye_tr)):
        raise SystemExit(f"염색 쌍이 없습니다 ({prep / 'dye' / 'train'}). 2_setup.sh의 염색 쌍 단계를 실행하거나, 염색 없이 하려면 --set dye.share=0")
    store = M.EmbedStore(prep / "embeds")
    need = set(tr_ix["key"]) | set(va_ix["key"]) | (set(dye_tr.t["key"]) if dye_tr is not None else set())
    miss = need - store.keys()
    if miss:
        raise SystemExit(f"미리 계산한 지시문 값 {len(miss)}개가 없습니다. 2_setup.sh의 지시문 값 단계를 다시 실행하세요")
    state_f = run / "train_state.pt"
    st = torch.load(state_f, map_location="cpu", weights_only=False) if state_f.exists() else None
    settings = _settings(cfg)
    if st is not None and st.get("settings") not in (None, settings):
        diff = [k for k in settings if settings[k] != st["settings"].get(k)]
        raise SystemExit(f"이어서 할 학습(train_state.pt)과 지금 설정이 다릅니다: {diff}. 이어서 하려면 설정을 되돌리고, "
                         f"새로 하려면 python train.py --fresh (옛 결과는 archive-<시각>/으로 옮겨짐)")
    base = C.model_dir(cfg["base"])
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
    n_t = sched.config.num_train_timesteps
    ts_table, sig_table = sched.timesteps.clone(), sched.sigmas.clone()
    vae = M.load_vae(base, dtype).to(dev)
    codec = M.LatentCodec(vae, dev, dtype)
    tr = M.load_transformer(base, dtype)
    tr.requires_grad_(False)
    tr.to(dev)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory
    gc_on = tc["gradient_checkpointing"]
    if gc_on == "auto":
        gc_on = gpu_mem < 70 * 2**30
    if gc_on:
        tr.enable_gradient_checkpointing()
    params, lora_info = M.add_lora(tr, **cfg["lora"])
    tr.train()
    opt = torch.optim.AdamW(params, lr=tc["lr"], betas=(0.9, 0.999), weight_decay=tc["weight_decay"], eps=1e-8, fused=True)
    bs, ga = tc["batch_size"], tc["grad_accum"]
    dk, dx_arg, dx_info = distract_k(cfg), None, None
    if dk:
        from . import distract as DX
        pool_f = prep / DX.POOL_NAME
        if not pool_f.exists():
            raise SystemExit(f"덧뚫기 모음이 없습니다: {pool_f} (lab/distract_check.py가 만듦). 끄려면 --set train.distract_k=0")
        dx_arg = (str(pool_f), {"k": dk})
        n_pool = len(DX.Distractor(*dx_arg[:1], **dx_arg[1]))
        dx_info = {"k": dk, "pool": str(pool_f), "pool_n": n_pool, **{k.lower(): getattr(DX, k) for k in DX.SETTINGS}}
        log(f"  덧뚫기 (학습 스타일 쌍만, 검증 · 평가는 지금 규칙 T): K={dk} · 모음 {n_pool}장 · 상한 지운 넓이 {DX.MAX_AREA} · "
            f"늘어난 넓이 {DX.MAX_ADD} · 남는 곳 {DX.MIN_VISIBLE}")
    ds = D.Mixed(D.StyleDataset(tr_ix, root, prep / "seg", "train", distract=dx_arg, seed=tc["seed"]), dye_tr)
    n_dye = len(dye_tr) if dye_tr is not None else 0
    ep_len = len(D.epoch_order(ds.n_style, n_dye, share, tc["seed"], 0))
    per_epoch = ep_len // (bs * ga)
    total = int(tc["max_steps"] or per_epoch * tc["epochs"])
    lr_fn, lr_info = lr_factor(tc, total)
    if lr_info["schedule"] == "constant":       # 키트 원래 동작 그대로
        lrs = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=tc["warmup_steps"], num_training_steps=total)
    else:
        lrs = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)    # fp16(T4 점검)일 때만
    step = epoch = pos = resumes = skipped = 0
    if st is not None:
        res = set_peft_model_state_dict(tr, st["lora"], adapter_name="default")
        if getattr(res, "unexpected_keys", None):
            raise SystemExit(f"train_state.pt의 LoRA가 지금 모델과 맞지 않습니다 (예: {res.unexpected_keys[:2]}). 새로 하려면 --fresh")
        opt.load_state_dict(st["opt"])
        lrs.load_state_dict(st["lrs"])
        scaler.load_state_dict(st["scaler"])
        step, epoch, pos, resumes, skipped = st["step"], st["epoch"], st.get("pos", 0), st.get("resumes", 0) + 1, st.get("skipped", 0)
        log(f"이어서 학습: {step}/{total} 스텝, epoch {epoch}의 {pos}번째부터 (같은 순서). 새로 하려면 --fresh")
        del st

    def flow_err(x0, c, pe, sigma=None, gen=None):
        """칸마다 제곱 오차 (B, 32, 32). 채널 128개 평균"""
        b = x0.shape[0]
        if sigma is None:
            u = compute_density_for_timestep_sampling(weighting_scheme=tc["weighting_scheme"], batch_size=b, logit_mean=0.0, logit_std=1.0, mode_scale=1.29)
            idx = (u * n_t).long().clamp_(0, n_t - 1)
            t, s = ts_table[idx].to(dev), sig_table[idx].to(dev)
        else:
            s = torch.full((b,), float(sigma), device=dev)
            t = s * n_t
        s4 = s.view(b, 1, 1, 1).to(x0.dtype)
        noise = torch.randn(x0.shape, generator=gen, device=dev, dtype=x0.dtype)
        xt = (1 - s4) * x0 + s4 * noise
        ids = P._prepare_latent_ids(x0).to(dev)
        cids = P._prepare_image_ids([c[0:1]]).to(dev).expand(b, -1, -1)
        inp = torch.cat([P._pack_latents(xt), P._pack_latents(c)], dim=1)
        with torch.autocast("cuda", dtype=dtype):
            pred = tr(hidden_states=inp, timestep=(t / 1000).to(dtype), guidance=None, encoder_hidden_states=pe,
                      txt_ids=P._prepare_text_ids(pe).to(dev), img_ids=torch.cat([ids, cids], dim=1), return_dict=False)[0]
        pred = P._unpack_latents_with_ids(pred[:, : ids.shape[1]], ids)
        return ((pred.float() - (noise - x0).float()) ** 2).mean(1)

    def weighted(err, w):
        w = w.to(err.device, torch.float32)
        return (err * w).sum() / w.sum().clamp_min(1e-6)

    # 검증: 같은 쌍 · 같은 잡음 비율(0.25 · 0.5 · 0.75) · 같은 잡음. 영역별로 따로 기록한다
    val_s = _val_style(va_ix, root, prep, codec, store, tc["val_style"])
    val_d = _val_dye(dye_va, codec, store, tc["val_dye"])

    def val_loss():
        tr.eval()
        g = torch.Generator(device=dev).manual_seed(1234)
        acc = {"style": [], "style_hair": [], "style_hidden": [], "style_visible": [], "dye": [], "dye_hair": [], "dye_rest": []}
        with torch.no_grad():
            for s_ in (0.25, 0.5, 0.75):
                for x0, c, pe, w, reg in val_s:
                    e = flow_err(x0, c, pe.to(dev, dtype), sigma=s_, gen=g)
                    acc["style"].append(weighted(e, w).item())
                    for k in ("hair", "hidden", "visible"):
                        m = reg[k].to(dev)
                        if m.any():
                            acc[f"style_{k}"].append(e[0][m].mean().item())
                for x0, c, pe, w, reg in val_d:
                    e = flow_err(x0, c, pe.to(dev, dtype), sigma=s_, gen=g)
                    acc["dye"].append(weighted(e, w).item())
                    for k in ("hair", "rest"):
                        m = reg[k].to(dev)
                        if m.any():
                            acc[f"dye_{k}"].append(e[0][m].mean().item())
        tr.train()
        return {k: (float(np.mean(v)) if v else float("nan")) for k, v in acc.items()}

    def lora_ok():
        return all(bool(torch.isfinite(p).all()) for p in params)

    def save_state():
        if not lora_ok():
            raise SystemExit("LoRA 값에 inf/NaN이 있어 이어서 학습할 파일을 덮어쓰지 않습니다. 마지막 정상 저장(train_state.pt)에서 이어 가세요")
        tmp = run / "train_state.pt.tmp"
        torch.save({"lora": {k: v.detach().cpu() for k, v in get_peft_model_state_dict(tr).items()}, "opt": opt.state_dict(),
                    "lrs": lrs.state_dict(), "scaler": scaler.state_dict(), "step": step, "epoch": epoch, "pos": pos, "resumes": resumes,
                    "skipped": skipped, "settings": settings}, tmp)
        os.replace(tmp, state_f)

    eval_on = cfg["eval"]["every_save"] and not args.no_eval
    if eval_on and gpu_mem < cfg["eval"]["min_gpu_GiB"] * 2**30:
        log(f"  저장 때 평가는 건너뜁니다: GPU {C.gib(gpu_mem)}GiB < {cfg['eval']['min_gpu_GiB']}GiB (학습 모델과 평가 모델을 같이 올릴 수 없음). "
            f"학습 뒤에 python eval.py --ckpt <저장본> 으로 따로 실행하세요")
        eval_on = False

    def run_eval(tag):
        torch.cuda.empty_cache()
        cmd = [sys.executable, str(C.KIT / "eval.py"), "--ckpt", str(run / "lora" / tag), "--set", cfg["eval"]["set"], "--run", cfg["name"]]
        t0 = time.time()
        p = subprocess.run(cmd, env=dict(os.environ, LORA4B_NO_REEXEC="1"), capture_output=True, text=True)
        (run / "eval").mkdir(exist_ok=True)
        with (run / "eval" / "eval_runs.log").open("a", encoding="utf-8") as f:
            f.write(f"=== {tag} · {time.strftime('%F %T')} · exit {p.returncode}\n{p.stdout}\n{p.stderr[-4000:]}\n")
        if p.returncode != 0:
            log(f"  평가 실패 (학습은 계속합니다): {tag} · {run / 'eval' / 'eval_runs.log'}")
            return
        digest = [ln for ln in p.stdout.splitlines() if ln.startswith("요약")]
        log(f"  평가 {tag} ({time.time() - t0:.0f}초): {digest[-1] if digest else '요약 없음'}")

    def save(tag, evaluate=True):
        save_state()
        d = run / "lora" / tag
        M.save_lora(tr, d)
        (d / "info.json").write_text(json.dumps({"step": step, "epoch": epoch, "pos": pos, "skipped": skipped, "lora": lora_info, "config": cfg,
                                                  "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"  저장: {d}")
        if evaluate and eval_on:
            run_eval(tag)

    # 저장할 공간: 남은 LoRA 저장 횟수 × LoRA 크기 + 이어서 학습할 상태 2개 + 여유 2GB. 모자라면 몇 시간 뒤가 아니라 지금 멈춘다
    lora_b = lora_info["MB_fp16"] * 1e6
    state_b = sum(p.numel() for p in params) * 4 * 3
    n_saves = (total - step) // max(1, tc["save_every"]) + 2
    need_b = n_saves * lora_b + 2 * state_b + 2e9
    free = shutil.disk_usage(run).free
    if free < need_b and os.environ.get("LORA4B_SKIP_SPACE_CHECK") != "1":
        raise SystemExit(f"저장할 공간이 모자랍니다: {run} 남음 {free / 1e9:.1f}GB, 필요 약 {need_b / 1e9:.1f}GB. "
                         f"train.save_every를 늘리거나 공간을 비우세요 (확인을 건너뛰려면 LORA4B_SKIP_SPACE_CHECK=1)")

    stop = {"sig": None}

    def on_signal(signum, frame):
        stop["sig"] = signal.Signals(signum).name
        print(f"  {stop['sig']} 받음: 지금 스텝을 마치고 저장한 뒤 끝냅니다 (한 번 더 보내면 저장 없이 바로 끝남)", flush=True)
        signal.signal(signum, signal.SIG_DFL)

    for sg in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sg, on_signal)

    setup = {"model": cfg["name"], "dtype": str(dtype).replace("torch.", ""), "gpu": torch.cuda.get_device_name(0), "gpu_GiB": C.gib(gpu_mem),
             "gradient_checkpointing": bool(gc_on), "style_pairs": ds.n_style, "dye_pairs": n_dye, "dye_share": share, "epoch_len": ep_len,
             "steps_per_epoch": per_epoch, "total_steps": total, "batch": bs, "grad_accum": ga, "lora": lora_info,
             "val_style": len(val_s), "val_dye": len(val_d), "eval_every_save": eval_on, "lr_schedule": lr_info, "distract": dx_info,
             "settings": settings}
    (run / "train_setup.json").write_text(json.dumps({**setup, "config": cfg}, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"train: {setup}")
    csv_f = run / "train_log.csv"
    cols = ["step", "epoch", "loss", "loss_style", "loss_dye", "val_style", "val_style_hair", "val_style_hidden", "val_style_visible",
            "val_dye", "val_dye_hair", "val_dye_rest", "lr", "sec_per_step", "peak_GiB", "time"]
    if not csv_f.exists():
        csv_f.write_text(",".join(cols) + "\n", encoding="utf-8")

    def write_row(vals):
        with csv_f.open("a", encoding="utf-8") as f:
            f.write(",".join("" if vals.get(k) is None else (f"{vals[k]:.5f}" if isinstance(vals[k], float) else str(vals[k])) for k in cols) + "\n")

    if step == 0 and tc["val_every"]:
        v0 = val_loss()
        log("  처음 검증 손실 " + " · ".join(f"{k} {v:.4f}" for k, v in v0.items()))
        write_row({"step": 0, "epoch": 0, **{f"val_{k}": v for k, v in v0.items()}, "time": time.strftime("%H:%M:%S")})
    t_run, s_run = time.time(), step
    win = deque(maxlen=50)
    losses = {0: [], 1: []}
    nw = tc["num_workers"]
    bad_streak = 0
    try:
        while step < total and not stop["sig"]:
            order = D.epoch_order(ds.n_style, n_dye, share, tc["seed"], epoch)[pos:]
            # spawn: 부모가 OpenCV를 이미 쓴 뒤 fork하면 작업 프로세스가 멈춘다 (2026-11-12 T4에서 재현)
            dl = torch.utils.data.DataLoader(ds, batch_size=bs, sampler=order, num_workers=nw, pin_memory=True, drop_last=True,
                                             worker_init_fn=D.worker_init, prefetch_factor=4 if nw else None,
                                             multiprocessing_context="spawn" if nw else None)
            micro, cycle_bad = 0, False
            t_step = time.time()
            for b in dl:
                x0, c = codec.encode(b["target"]), codec.encode(b["control"])
                pe = torch.stack([store.get(k) for k in b["key"]]).to(dev, dtype, non_blocking=True)
                loss = weighted(flow_err(x0, c, pe), b["weight"])
                if torch.isfinite(loss):
                    scaler.scale(loss / ga).backward()
                    losses[int(b["kind"][0])].append(loss.item())
                else:
                    cycle_bad = True
                micro += 1
                if micro % ga:
                    continue
                gn = None
                if not cycle_bad:
                    scaler.unscale_(opt)
                    gn = torch.nn.utils.clip_grad_norm_(params, tc["max_grad_norm"])
                    cycle_bad = not bool(torch.isfinite(gn))
                pos += bs * ga
                if cycle_bad:
                    opt.zero_grad(set_to_none=True)
                    if scaler.is_enabled() and gn is not None:
                        scaler.update()
                    skipped += 1
                    bad_streak += 1
                    cycle_bad = False
                    log(f"  주의: 손실이나 기울기가 inf/NaN이라 이번 스텝을 건너뜁니다 (step {step} · 연속 {bad_streak}번 · 모두 {skipped}번)")
                    if bad_streak >= tc["nan_patience"]:
                        save_state()
                        raise SystemExit(f"inf/NaN이 {bad_streak}번 연속 나와 멈춥니다 (step {step}). 이어서 학습할 상태는 저장했습니다")
                    continue
                bad_streak = 0
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                lrs.step()
                step += 1
                now = time.time()
                win.append(now - t_step)
                t_step = now
                vl = None
                if tc["val_every"] and (step % tc["val_every"] == 0 or step == total):
                    vl = val_loss()
                if step % tc["log_every"] == 0 or step == total or vl is not None:
                    sps = float(np.mean(win)) if win else float("nan")              # 최근 50스텝 평균 (누적 평균이 아님)
                    eta = (total - step) * sps
                    peak = C.gib(torch.cuda.max_memory_allocated())
                    ls, ld = (float(np.mean(losses[k])) if losses[k] else None for k in (0, 1))
                    la = float(np.mean(losses[0] + losses[1])) if (losses[0] or losses[1]) else None
                    log(f"  step {step}/{total} · epoch {epoch} · loss {la if la is not None else float('nan'):.4f}"
                        + (f" (스타일 {ls:.4f}" if ls is not None else " (") + (f" · 염색 {ld:.4f})" if ld is not None else ")")
                        + (f" · val 스타일 {vl['style']:.4f} · 염색 {vl['dye']:.4f}" if vl is not None else "")
                        + (f" · 건너뜀 {skipped}" if skipped else "")
                        + f" · lr {lrs.get_last_lr()[0]:.2e} · {sps:.3f}초/스텝 · 남은 시간 {eta / 3600:.2f}시간 · 최대 {peak}GiB")
                    row = {"step": step, "epoch": epoch, "loss": la, "loss_style": ls, "loss_dye": ld, "lr": f"{lrs.get_last_lr()[0]:.3e}",
                           "sec_per_step": round(sps, 4), "peak_GiB": peak, "time": time.strftime("%H:%M:%S")}
                    if vl is not None:
                        row.update({f"val_{k}": v for k, v in vl.items()})
                    write_row(row)
                    losses = {0: [], 1: []}
                if step % tc["save_every"] == 0 and step != total:
                    save(f"step-{step:06d}")
                    t_step = time.time()                   # 평가 시간은 스텝 시간에 넣지 않는다
                elif tc["state_every"] and step % tc["state_every"] == 0 and step != total:
                    save_state()
                if step >= total or stop["sig"]:
                    break
            else:
                if micro % ga:
                    opt.zero_grad(set_to_none=True)
                epoch, pos = epoch + 1, 0
                continue
            break
    except SystemExit:
        raise
    except BaseException as e:
        log(f"  학습 중 오류: {type(e).__name__}: {e}")
        try:
            save_state()
            log(f"  이어서 학습할 상태를 저장했습니다 (step {step}): {state_f}. 같은 명령으로 이어 갑니다")
        except BaseException as e2:  # noqa: BLE001
            log(f"  상태를 저장하지 못했습니다 ({type(e2).__name__}). 마지막 정상 저장에서 이어 갑니다")
        raise
    if stop["sig"]:
        save(f"step-{step:06d}-stopped", evaluate=False)
        log(f"중단: step {step}에서 저장하고 끝냈습니다. 같은 명령(python train.py)으로 이어 갑니다")
        raise SystemExit(130)
    save("final")
    log(f"끝: {run / 'lora' / 'final'} · {(time.time() - t_run) / 3600:.2f}시간" + (f" · 건너뛴 스텝 {skipped}" if skipped else ""))
    log(f"다음: 후보 저장본 전체 평가  python eval.py --ckpt {run / 'lora' / 'final'} --set full   ·   결과 묶기  bash 3_save.sh")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python train.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="몇 분짜리 점검 (config.json의 smoke 값: 사진 48장 · 12스텝)")
    ap.add_argument("--max-steps", type=int, help="스텝 수 (예: 속도만 재려면 200). 같은 결과 폴더에서 이어 가므로 버려지지 않는다")
    ap.add_argument("--fresh", action="store_true", help="옛 학습 결과를 archive-<시각>/으로 옮기고 처음부터")
    ap.add_argument("--no-eval", action="store_true", help="저장할 때 평가를 하지 않는다")
    ap.add_argument("--set", action="append", default=[], metavar="키=값", help="설정 덮기. 예: --set train.save_every=1000")
    args = ap.parse_args(argv)
    cfg = C.load_config(smoke=args.smoke, sets=args.set)
    if args.max_steps:
        cfg["train"]["max_steps"] = args.max_steps
    train(cfg, args)


if __name__ == "__main__":
    main()
