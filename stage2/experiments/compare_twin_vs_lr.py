"""So sánh twin "sửa phần dư của nền LR + MF" với baseline logistic regression.

    python experiments/compare_twin_vs_lr.py                       # Twin-2K, R1-R6, Ollama qwen2.5:3b
    python experiments/compare_twin_vs_lr.py --dataset gss         # GSS 2000-2024 (tải ~48 MB lần đầu)
    python experiments/compare_twin_vs_lr.py --dataset movielens   # MovieLens-1M
    python experiments/compare_twin_vs_lr.py --quick               # chạy thử nhanh (ít người, ít ô LLM)
    python experiments/compare_twin_vs_lr.py --llm none            # chỉ phần thống kê (LR, T1, T2)
    python experiments/compare_twin_vs_lr.py --regimes R1,R3 --llm-cells 100 --t5 a

Chế độ: R1 dày, R2 câu mới, R3 đợt khuyết (khối câu x năm/quý; Twin-2K không có -> để trống), R4 người
thưa, R5 người mới (chỉ nhân khẩu), R6 câu lạnh (k câu trả lời). Kết quả: result/<thời điểm>_<bộ dữ liệu>[_tag]/
gồm overview.json (số liệu gọn cho bảng tổng hợp nhiều bộ dữ liệu), summary.md (các bảng in ra màn hình), metrics.csv, tests.json,
level2_cells.csv (ô có gọi LLM, kèm D), prompts.jsonl, config.json; --save-predictions ghi thêm dự đoán
từng ô của mọi mô hình.

Hai tầng so sánh, mỗi chế độ một bảng:
* Tầng 1 - mọi ô trong phạm vi chế độ: LR (baseline duy nhất: nhân khẩu + câu trả lời khác của người
  đó), B0, B2 = T1 (LR + MF), B3 = +T2, B4 = +T3 (chỉ R4, cần LLM).
* Tầng 2 - mẫu ô có gọi LLM (--llm-cells mỗi chế độ): thêm T-b (twin đứng riêng), B5 (D thô, stacking không
  cổng), B6 (+D~), B7 (+cổng), B8 (T5b), B9 (super learner + T9).
ΔAUC / Δlog-loss so với LR có CI 95% bootstrap ghép cặp theo người. Kiểm định chính: LR test của β trong
logit p = η_B4 + β·D~ (Holm trên chế độ x biến thể). Ghi công: thêm sau, thêm trước, Shapley 2 nhóm.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import pickle
import shutil
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lrmf_twin import __version__  # noqa: E402
from lrmf_twin.data import DATASETS, load_dataset  # noqa: E402
from lrmf_twin.llm import DEFAULT_LLM, LLMClient, LLMUnavailable  # noqa: E402
from lrmf_twin.metrics import corr_ci, logloss_cells, lr_test, paired_bootstrap, summary  # noqa: E402
from lrmf_twin.pipeline import LEVEL1_MODELS, RunConfig, run_level2, run_regime  # noqa: E402
from lrmf_twin.regimes import REGIMES, supported  # noqa: E402
from lrmf_twin.t1_base import BaseConfig  # noqa: E402
from lrmf_twin.t2_encoder import DEFAULT_EMBEDDER, embed_items  # noqa: E402
from lrmf_twin.combine import fit_super_learner, group_folds  # noqa: E402

REF = "LR"
LEVEL2_MODELS = ("LR", "B0 item mean", "B2", "B3", "B4", "T-b (twin alone)", "B5", "B6", "B7", "B8",
                 "B9 super learner (+T9)")
LEVEL3_MODELS = ("LR", "B0 item mean", "B2 LR+MF (T1)", "B3 +T2", "B4 +T3", "T* twin trung tam (LLM tinh chinh)",
                 "T* + LR (stack)")
LEVEL2_LABEL = {"B2": "B2 LR+MF (T1)", "B3": "B3 +T2", "B4": "B4 +T3 (=B3 ngoai R4/R5)", "B5": "B5 +D tho, khong cong",
                "B6": "B6 +D~ (T6)", "B7": "B7 +cong w(z) (T7)", "B8": "B8 T5b (twin thay nen)"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="twin2k", choices=DATASETS)
    ap.add_argument("--regimes", default="R1,R2,R3,R4,R5,R6", help="danh sách chế độ trong R1..R6")
    ap.add_argument("--llm", default=DEFAULT_LLM, help="ollama:<model> | openai:<model> | mock | none")
    ap.add_argument("--llm-cells", type=int, default=30, help="số ô gọi twin T5 mỗi chế độ")
    ap.add_argument("--t5", default="a", help="biến thể T5: a (độc lập, mặc định), b (thấy nền: ablation), ab")
    ap.add_argument("--no-tune", action="store_true", help="tắt việc học siêu tham số (dùng giá trị mặc định)")
    ap.add_argument("--ft", action="store_true", help="bật twin trung tâm: LLM tinh chỉnh QLoRA (twin_ft.py)")
    ap.add_argument("--ft-model", default="Qwen/Qwen2.5-1.5B-Instruct", help="model HF / đường dẫn, hoặc tiny-random")
    ap.add_argument("--ft-steps", type=int, default=1000, help="số bước tối đa (dừng sớm theo log-loss kiểm định)")
    ap.add_argument("--ft-train", type=int, default=16000, help="số episode huấn luyện mỗi chế độ")
    ap.add_argument("--ft-val", type=int, default=1500)
    ap.add_argument("--ft-eval", type=int, default=2000, help="số ô đánh giá (fold 0) mỗi chế độ")
    ap.add_argument("--ft-batch", type=int, default=16)
    ap.add_argument("--ft-max-len", type=int, default=192)
    ap.add_argument("--ft-accum", type=int, default=2, help="tich luy gradient (batch hieu dung = ft-batch x ft-accum)")
    ap.add_argument("--ft-minutes", type=float, default=18.0, help="gioi han thoi gian huan luyen moi che do (phut)")
    ap.add_argument("--ft-no-stats", action="store_true", help="ablation: twin khong nhan logit LR/B2")
    ap.add_argument("--ft-inproc", action="store_true", help="(test) tinh chinh trong cung tien trinh")
    ap.add_argument("--twin", action="store_true",
                    help="nghien cuu twin ca nhan: moi nguoi mot twin (bo nho, cap nhat, luu), do do trung thanh "
                         "theo tung nguoi, so voi test-retest (Twin-2K dot 4), ca the hoa, meo mo cap mau")
    ap.add_argument("--twin-panel", type=int, default=100, help="so nguoi trong panel twin")
    ap.add_argument("--twin-k", default="0,10,50,all", help="co bo nho cua duong cap nhat (all = toan bo)")
    ap.add_argument("--twin-holdout", type=float, default=0.25,
                    help="ti le cau giu lai moi nguoi panel (GSS/MovieLens; Twin-2K dung cac cau hoi lai o dot 4)")
    ap.add_argument("--state-dir", type=Path, default=None,
                    help="resume: luu checkpoint tung che do (thong ke + twin) o day; chay lai se bo qua phan da xong")
    ap.add_argument("--llm-cache", type=Path, default=None, help="duong dan cache LLM (mac dinh data/cache/...)")
    ap.add_argument("--regime-minutes", type=float, default=45.0,
                    help="khong bat dau phan thong ke cua mot che do neu con it hon so phut nay truoc han gio")
    ap.add_argument("--embedder", default=DEFAULT_EMBEDDER, help="st:<model> | ollama:<model> | hash")
    ap.add_argument("--shuffle-texts", action="store_true", help="ablation C3: xáo văn bản câu hỏi trước khi embed")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-sparse", type=int, default=80, help="số người thưa ở R4 / người mới ở R5")
    ap.add_argument("--n-known", type=int, default=10, help="số câu đã biết của người thưa ở R4")
    ap.add_argument("--k-cold", type=int, default=5, help="số câu trả lời giữ lại của câu lạnh ở R6")
    ap.add_argument("--lr-engine", default="torch", choices=["torch", "sklearn"],
                    help="LR theo từng câu: torch (mọi bộ dữ liệu, GPU nếu có) hoặc sklearn (tham chiếu, dữ liệu nhỏ)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--max-feat-items", type=int, default=800,
                    help="số câu tối đa làm đặc trưng 'câu trả lời khác' (MovieLens: các phim nhiều đánh giá nhất)")
    ap.add_argument("--gss-year-min", type=int, default=2000)
    ap.add_argument("--gss-max-items", type=int, default=600)
    ap.add_argument("--ml-min-ratings", type=int, default=20)
    ap.add_argument("--max-items", type=int, default=0, help="giới hạn số câu (0 = tất cả), giữ câu nhiều trả lời nhất")
    ap.add_argument("--rank", type=int, default=16, help="hạng MF của T1")
    ap.add_argument("--max-iter", type=int, default=1500, help="ngân sách vòng L-BFGS (dừng khi hội tụ)")
    ap.add_argument("--max-persons", type=int, default=0, help="lấy mẫu ngẫu nhiên số người (0 = tất cả)")
    ap.add_argument("--bootstrap", type=int, default=300, help="số lần bootstrap theo người")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--quick", action="store_true",
                    help="chạy thử: 600 người, R4 20 người thưa, 8 ô LLM/chế độ, chỉ T5a, 100 bootstrap")
    ap.add_argument("--out", type=Path, default=ROOT / "result")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save-predictions", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.max_persons = args.max_persons or 600
        args.n_sparse = min(args.n_sparse, 20)
        args.llm_cells = min(args.llm_cells, 8)
        args.t5 = "a"
        args.ft_train, args.ft_val, args.ft_eval, args.ft_steps = (min(args.ft_train, 300), min(args.ft_val, 60),
                                                                   min(args.ft_eval, 120), min(args.ft_steps, 40))
        args.bootstrap = min(args.bootstrap, 100)
        args.max_iter = min(args.max_iter, 200)
    return args


# -- formatting ----------------------------------------------------------------------------------------------
def _f(x, nd=4):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _ci(point, ci, nd=4):
    if point is None:
        return "-"
    return f"{point:+.{nd}f} [{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def table(rows: list[list[str]], header: list[str]) -> tuple[str, str]:
    """(plain aligned text, markdown)"""
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)  # noqa: E731
                               for i, (c, w) in enumerate(zip(r, widths)))
    plain = "\n".join([line(header), "  ".join("-" * w for w in widths)] + [line(r) for r in rows])
    md = "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
                   + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])
    return plain, md


def metric_rows(evals: dict, models: list[str], label=lambda m: m, with_item=True):
    rows = []
    for m in models:
        if m not in evals:
            continue
        s, d = evals[m]["summary"], evals[m].get("vs_ref")
        r = [label(m), str(s["n"]), _f(s["auc"]), _f(s["auc_item"]) if with_item else None, _f(s["logloss"]),
             _f(s["brier"]), _f(s["acc"], 3),
             "-" if d is None else _ci(d["d_auc"], d["d_auc_ci"]),
             "-" if d is None else _ci(d["d_logloss"], d["d_logloss_ci"])]
        if with_item:
            r.append("-" if d is None or "d_auc_item" not in d else _ci(d["d_auc_item"], d["d_auc_item_ci"]))
        rows.append([c for c in r if c is not None])
    header = ["model", "n", "AUC"] + (["AUC_item"] if with_item else []) + ["logloss", "Brier", "acc",
              "dAUC vs LR [95% CI]", "dLogloss vs LR [95% CI]"] + (["dAUC_item vs LR [95% CI]"] if with_item else [])
    return rows, header


# -- evaluation ----------------------------------------------------------------------------------------------
def evaluate_level1(res: dict, data, B: int, seed: int) -> dict:
    scope = res["scope"]
    y = data.Y[scope].astype(np.float64)
    persons = np.broadcast_to(np.arange(data.shape[0])[:, None], data.shape)[scope]
    # AUC_item = mean AUC over (question x fold): predictions of different folds come from different
    # training sets, and pooling them inside a question would mix fold-level shifts into the ranking
    items = (np.broadcast_to(np.arange(data.shape[1])[None, :], data.shape)[scope].astype(np.int64) * 100
             + res["fold_of"][scope])
    ref = res["preds"][REF][scope]
    out = {}
    for m in LEVEL1_MODELS:
        p = res["preds"][m][scope]
        if np.isnan(p).any():
            continue
        if m == "B4 +T3" and res["t3"]["persons"] == 0:
            continue
        out[m] = {"summary": summary(y, p, items)}
        if m != REF:
            out[m]["vs_ref"] = paired_bootstrap(y, p, ref, persons, items, B=B, seed=seed)
    return out


def evaluate_level2(l2: dict, rows: list[dict], regime: str | None, B: int, seed: int) -> dict:
    idx = np.array([i for i, r in enumerate(rows) if regime is None or r["regime"] == regime])
    if idx.size == 0:
        return {}
    y = np.array([rows[i]["y"] for i in idx])
    persons = np.array([rows[i]["pid"] for i in idx])
    preds = {"LR": np.array([rows[i]["p_LR"] for i in idx]),
             "B0 item mean": np.array([rows[i]["p_B0 item mean"] for i in idx])}
    for k, v in l2["pred"].items():
        preds[k] = v[idx]
    out = {}
    for m in LEVEL2_MODELS:
        if m not in preds:
            continue
        out[m] = {"summary": summary(y, preds[m])}
        if m != REF:
            out[m]["vs_ref"] = paired_bootstrap(y, preds[m], preds[REF], persons, None, B=B, seed=seed)
    return out


def twin_tests(l2: dict, rows: list[dict], variants: list[str], regimes: list[str]) -> dict:
    cells = l2["cells"]
    y, eta = cells["y"], np.log(l2["pred"]["_offset (best base)"] / (1 - l2["pred"]["_offset (best base)"]))
    reg = np.array([r["regime"] for r in rows])
    out = {"lr_test": {}, "attribution": {}, "diagnostics": {}}
    tests = []
    for rg in regimes + ["all"]:
        mask = np.ones_like(y, dtype=bool) if rg == "all" else reg == rg
        if mask.sum() < 3:
            continue
        for v in variants:
            Dt = l2["Dt"][v][mask]
            t = lr_test(y[mask], eta[mask], Dt)
            out["lr_test"][f"{rg}/T5{v}"] = t
            if rg != "all":
                tests.append((f"{rg}/T5{v}", t["p_value"]))
            D = cells[f"D_{v}"][mask]
            ok = np.isfinite(D)
            var_ratio = float(np.var(Dt[ok]) / np.var(D[ok])) if ok.sum() > 2 and np.var(D[ok]) > 0 else float("nan")
            resid = y[mask] - 1 / (1 + np.exp(-eta[mask]))
            out["diagnostics"][f"{rg}/T5{v}"] = {
                "parse_ok_rate": float(ok.mean()), "var_Dt_over_var_D": var_ratio,
                "corr_Dt_resid": corr_ci(Dt[ok], resid[ok]), "corr_D_eta": corr_ci(D[ok], eta[mask][ok])}
        if "a" in variants:
            ll = lambda p: float(logloss_cells(y[mask], p[mask]).mean())  # noqa: E731
            p_b4 = l2["pred"]["_offset (best base)"]
            p_b0 = cells["p_B0"]
            after = ll(p_b4) - ll(l2["pred"]["B6"])
            first = ll(p_b0) - ll(l2["pred"]["_B0+twin"])
            out["attribution"][rg] = {"added_after_base_lower": after, "added_first_upper": first,
                                      "shapley_2groups": 0.5 * (after + first), "shared": first - after,
                                      "unit": "giam log-loss trung binh moi o"}
    # Holm over regime x variant
    order = sorted(tests, key=lambda t: t[1])
    m = len(order)
    running = 0.0
    for rank, (name, p) in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p))
        out["lr_test"][name]["p_holm"] = running
    return out


def evaluate_twin_central(ft: dict, B: int, seed: int, n_splits: int) -> tuple[dict, dict]:
    """Twin-central table on the fold-0 evaluation cells: twin vs LR, stack {LR, twin}, LR test, Shapley."""
    rows = ft["rows"]
    y = np.array([r["y"] for r in rows])
    persons = np.array([r["pid"] for r in rows])
    z_twin = np.array([r["z_twin"] for r in rows])
    preds = {m: np.array([r[f"p_{m}"] for r in rows]) for m in ("LR", "B0 item mean", "B2 LR+MF (T1)", "B3 +T2", "B4 +T3")
             if f"p_{m}" in rows[0]}
    preds["T* twin trung tam (LLM tinh chinh)"] = 1 / (1 + np.exp(-z_twin))
    folds = group_folds(persons, n_splits)
    stack = np.zeros_like(y)
    alphas = []
    Pm = np.column_stack([preds["LR"], preds["T* twin trung tam (LLM tinh chinh)"]])
    for tr, te in folds:
        a = fit_super_learner(Pm[tr], y[tr])
        alphas.append(a[1])
        stack[te] = Pm[te] @ a
    preds["T* + LR (stack)"] = stack
    out = {}
    for m in LEVEL3_MODELS:
        if m not in preds:
            continue
        out[m] = {"summary": summary(y, preds[m])}
        if m != REF:
            out[m]["vs_ref"] = paired_bootstrap(y, preds[m], preds[REF], persons, None, B=B, seed=seed)
    ll = lambda p: float(logloss_cells(y, p).mean())  # noqa: E731
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    v0, v_lr, v_tw, v_all = (ll(preds["B0 item mean"]), ll(preds["LR"]), ll(preds["T* twin trung tam (LLM tinh chinh)"]),
                             ll(stack))
    sh_tw = 0.5 * ((v0 - v_tw) + (v_lr - v_all))
    sh_lr = 0.5 * ((v0 - v_lr) + (v_tw - v_all))
    total = v0 - v_all
    share = f"{100 * sh_tw / total:.0f}%" if total > 1e-3 else "khong xac dinh (stack khong hon B0 ro rang)"
    extra = {"lr_test": lr_test(y, lg(preds["LR"]), z_twin - z_twin.mean()),
             "shapley": {"twin": sh_tw, "lr": sh_lr, "total_vs_B0": total, "share_twin": share},
             "alpha_twin": float(np.mean(alphas))}
    return out, extra


# -- main ----------------------------------------------------------------------------------------------------
def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    args = parse_args()
    requested = [r.strip() for r in args.regimes.split(",") if r.strip()]
    for r in requested:
        if r not in REGIMES:
            sys.exit(f"Che do khong hop le: {r}. Chon trong {sorted(REGIMES)}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.state_dir:                                   # resume: one stable folder per dataset
        out_dir = args.out / (args.dataset + (f"_{args.tag}" if args.tag else ""))
        ckpt_dir = args.state_dir / args.dataset
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = args.out / (f"{stamp}_{args.dataset}" + (f"_{args.tag}" if args.tag else ""))
        ckpt_dir = None
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    def log(msg: str) -> None:
        print(msg, flush=True)

    log(f"[1/4] Nap {args.dataset} ...")
    kw = {}
    if args.dataset == "gss":
        kw = {"year_min": args.gss_year_min, "max_items": args.gss_max_items}
    elif args.dataset == "movielens":
        kw = {"min_ratings": args.ml_min_ratings}
    data = load_dataset(args.dataset, ROOT, **kw)
    if args.max_items and args.max_items < data.shape[1]:
        top = np.sort(np.argsort(-(~np.isnan(data.Y)).sum(0), kind="stable")[:args.max_items])
        data = data.subset(items=top)
    if args.max_persons and args.max_persons < data.shape[0]:
        keep = np.sort(np.random.default_rng(args.seed).choice(data.shape[0], args.max_persons, replace=False))
        data = data.subset(persons=keep)
    regimes = [r for r in requested if supported(r, data.wave is not None)]
    skipped = [r for r in requested if r not in regimes]
    log(f"      {data.shape[0]} nguoi x {data.shape[1]} cau, {int((~np.isnan(data.Y)).sum())} o co tra loi"
        + (f"; bo du lieu khong co {', '.join(skipped)} (de trong)" if skipped else ""))

    log(f"[2/4] T2 embedding cau hoi ({args.embedder}) ...")
    E = embed_items([it.text() for it in data.items], args.embedder, cache_dir=ROOT / "data/cache",
                    shuffle_texts=args.shuffle_texts, seed=args.seed)

    llm = LLMClient(args.llm, cache_path=args.llm_cache or (ROOT / "data/cache/lrmf_twin_llm.sqlite"), seed=0)
    if llm.enabled:
        try:
            llm.check()
        except LLMUnavailable as exc:
            sys.exit(f"LOI LLM: {exc}")
    cfg = RunConfig(regimes=tuple(regimes), n_folds=args.folds, seed=args.seed, n_sparse=args.n_sparse,
                    n_known=args.n_known, k_cold=args.k_cold, llm_cells=args.llm_cells, t5_variants=args.t5,
                    n_jobs=args.jobs, lr_engine=args.lr_engine, tune=not args.no_tune,
                    base=BaseConfig(rank=args.rank, max_iter=args.max_iter, lam_W=100.0, lam_theta=200.0,
                                    device=args.device, max_feat_items=args.max_feat_items))
    n_t3 = args.n_sparse * sum(r in regimes for r in ("R4", "R5")) if llm.enabled else 0
    n_t5 = len(regimes) * args.llm_cells * len(args.t5) if llm.enabled else 0
    eta = "" if llm.provider != "ollama" else f", uoc tinh ~{(25 * n_t3 + 17 * n_t5) / 60:.0f} phut neu chua co cache (CPU)"
    log(f"      LLM: {args.llm}; toi da {n_t3} loi goi T3 + {n_t5} loi goi T5{eta}")

    log("[3/4] Chay tung che do (moi o duoc du doan ngoai fold) ...")
    results, all_rows, prompts = {}, [], []
    deadline = float(os.environ.get("LRMF_DEADLINE", "inf"))
    for rg in regimes:
        if ckpt_dir and (ckpt_dir / f"stat_{rg}.pkl").exists():
            results[rg] = load_regime(ckpt_dir / f"stat_{rg}.pkl")
            log(f"  == {rg}: da xong o phien truoc (resume tu checkpoint) ==")
        else:
            if time.time() > deadline - 60 * args.regime_minutes:
                log(f"  == {rg}: BO QUA (khong du thoi gian truoc han gio; se chay o phien resume sau) ==")
                continue
            log(f"  == {rg}: {REGIMES[rg]} ==")
            results[rg] = run_regime(data, E, rg, cfg, llm, log=log)
            if ckpt_dir:
                save_regime(ckpt_dir / f"stat_{rg}.pkl", results[rg])
                log(f"     checkpoint {rg} -> {ckpt_dir / f'stat_{rg}.pkl'}")
        res = results[rg]
        all_rows += res["level2_rows"]
        prompts += res["prompts"]
    all_regimes = list(regimes)
    regimes = [r for r in regimes if r in results]       # regimes cut by the deadline are reported as missing
    variants = [v for v in args.t5 if v in "ab"] if llm.enabled else []
    l2 = run_level2(all_rows, variants, n_splits=args.folds)

    ft_results: dict = {}
    report, metric_records = {}, []
    overview = {"dataset": args.dataset, "dataset_name": data.source.get("dataset", args.dataset),
                "shape": list(data.shape), "llm": args.llm, "skipped": skipped, "regimes": {},
                "ft_model": args.ft_model if args.ft else None}
    ev_cache: dict = {}

    def emit(stage: str) -> None:
        """Evaluate what exists so far and (re)write every output file: a later crash loses nothing."""
        md_parts = [f"# Twin LR+MF so voi Logistic Regression - {data.source.get('dataset', args.dataset)}\n\n"
                    f"Run `{out_dir.name}` ({stage}), LLM `{args.llm}`, twin `{args.ft_model if args.ft else '-'}`, "
                    f"{data.shape[0]} nguoi x {data.shape[1]} cau.\n"]
        metric_records.clear()
        for rg in skipped:
            md_parts.append(f"## {rg} - {REGIMES[rg]}: khong co tren bo du lieu nay (de trong)\n")
        for rg in regimes:
            res = results[rg]
            if ("l1", rg) not in ev_cache:
                ev_cache[("l1", rg)] = evaluate_level1(res, data, args.bootstrap, args.seed)
                for m in list(res["preds"]):             # keep only what the twin still needs
                    if m not in ("LR", "B0 item mean", "B2 LR+MF (T1)", "B3 +T2", "B4 +T3"):
                        del res["preds"][m]
            ev1 = ev_cache[("l1", rg)]
            ov = overview["regimes"].setdefault(rg, {})
            ov.update({"cells": int(res["scope"].sum()), "level1": {
                m: {**{k: e["summary"].get(k) for k in ("auc", "auc_item", "logloss")},
                    **{k: v for k, v in (e.get("vs_ref") or {}).items()}} for m, e in ev1.items()}})
            rows, header = metric_rows(ev1, list(LEVEL1_MODELS))
            plain, md = table(rows, header)
            title = f"{rg} - {REGIMES[rg]}: tang 1, moi o trong pham vi ({int(res['scope'].sum())} o)"
            if stage == "stat":
                print("\n" + title + "\n" + plain)
            md_parts.append(f"## {title}\n\n{md}\n")
            report.setdefault(rg, {}).update({"level1": ev1, "folds": res["folds"], "t3": res["t3"],
                                              "seconds": res["seconds"], "selection": res["selection"]})
            sel = res["selection"]
            tun = sel["tuning"]
            sel_line = (f"Hoc tren metric ({rg}): LR C={tun['lr_C']}"
                        + (f", MF lambda={tun['mf']['lam']} rank={tun['mf']['rank']}" if tun.get("mf") else ", MF bi loai (B2 = LR)")
                        + (f"; kappa (T2) theo fold {sel['kappa_by_fold']}" if rg != "R2" else "; kappa: khong ap dung (n_j = 0)")
                        + (f"; omega (T3) theo fold {sel['omega_by_fold']}" if sel["omega_by_fold"] else ""))
            if stage == "stat":
                print(sel_line)
            md_parts.append(sel_line + "\n")
            ov["selection"] = {"lr_C": tun["lr_C"], "mf": tun.get("mf"), "kappa_by_fold": sel["kappa_by_fold"],
                               "omega_by_fold": sel["omega_by_fold"]}
            for m, e in ev1.items():
                metric_records.append({"regime": rg, "level": 1, "model": m, **e["summary"],
                                       **{k: v for k, v in (e.get("vs_ref") or {}).items() if not k.endswith("_ci")}})
            if l2 is not None:
                if ("l2", rg) not in ev_cache:
                    ev_cache[("l2", rg)] = evaluate_level2(l2, all_rows, rg, args.bootstrap, args.seed)
                ev2 = ev_cache[("l2", rg)]
                if ev2:
                    rows, header = metric_rows(ev2, list(LEVEL2_MODELS), label=lambda m: LEVEL2_LABEL.get(m, m),
                                               with_item=False)
                    plain, md = table(rows, header)
                    title = f"{rg}: tang 2, twin T5 zero-shot tren mau o co goi LLM ({ev2['LR']['summary']['n']} o)"
                    if stage == "stat":
                        print("\n" + title + "\n" + plain)
                    md_parts.append(f"## {title}\n\n{md}\n")
                    report[rg]["level2"] = ev2
                    ov["level2"] = {m: {**{k: e["summary"].get(k) for k in ("n", "auc", "logloss")},
                                        **{k: v for k, v in (e.get("vs_ref") or {}).items()}} for m, e in ev2.items()}
                    for m, e in ev2.items():
                        metric_records.append({"regime": rg, "level": 2, "model": m, **e["summary"],
                                               **{k: v for k, v in (e.get("vs_ref") or {}).items() if not k.endswith("_ci")}})
            if rg in ft_results:
                ft = ft_results[rg]
                if ("l3", rg) not in ev_cache:
                    ev_cache[("l3", rg)] = evaluate_twin_central(ft, args.bootstrap, args.seed, args.folds)
                ev3, extra = ev_cache[("l3", rg)]
                rows, header = metric_rows(ev3, list(LEVEL3_MODELS), with_item=False)
                plain, md = table(rows, header)
                fit = ft["fit"]
                title = (f"{rg}: tang 3, TWIN TRUNG TAM (LLM tinh chinh, {len(ft['rows'])} o fold 0; buoc tot nhat "
                         f"{fit['best_step']} [{fit['stop']}], log-loss kiem dinh {fit['val_logloss_at_lr']:.4f} (LR) -> "
                         f"{fit['best_val_logloss']:.4f})")
                lt, sh = extra["lr_test"], extra["shapley"]
                note = (f"LR test cua phan twin them vao LR: beta={lt['beta']:+.3f}, chi2={lt['chi2']:.2f}, "
                        f"p={lt['p_value']:.4g}. Dong gop (Shapley 2 nhom {{LR, twin}}, giam log-loss so voi B0): "
                        f"twin {sh['twin']:+.4f}, LR {sh['lr']:+.4f} -> twin chiem {sh['share_twin']}. "
                        f"Trong so stack: twin {extra['alpha_twin']:.2f}.")
                if stage.startswith("twin"):
                    print("\n" + title + "\n" + plain + "\n" + note)
                md_parts.append(f"## {title}\n\n{md}\n\n{note}\n")
                report[rg]["twin_central"] = {"metrics": ev3, **extra, "fit": fit}
                ov["twin_central"] = {"n": len(ft["rows"]), **{m: {**{k: e["summary"].get(k) for k in ("auc", "logloss")},
                                      **{k: v for k, v in (e.get("vs_ref") or {}).items()}} for m, e in ev3.items()},
                                      "lr_test": lt, "shapley": sh, "alpha_twin": extra["alpha_twin"],
                                      "best_step": fit["best_step"], "stop": fit["stop"],
                                      "val_logloss_at_lr": fit["val_logloss_at_lr"],
                                      "best_val_logloss": fit["best_val_logloss"]}
                for m, e in ev3.items():
                    metric_records.append({"regime": rg, "level": 3, "model": m, **e["summary"],
                                           **{k: v for k, v in (e.get("vs_ref") or {}).items() if not k.endswith("_ci")}})
            elif rg in ft_failed:
                md_parts.append(f"## {rg}: tang 3, twin trung tam: {ft_failed[rg]}\n")
                ov["twin_central"] = {"error": ft_failed[rg]}
        if l2 is not None:
            if "tests" not in ev_cache:
                ev_cache["tests"] = twin_tests(l2, all_rows, variants, regimes)
            tests = ev_cache["tests"]
            report["twin_tests"] = tests
            overview["lr_test"] = tests["lr_test"]
            overview["attribution"] = tests["attribution"]
            report["super_learner"] = {"candidates": l2["sl_candidates"], "alpha_mean": l2["sl_alpha_mean"]}
            rows = []
            for name, t in tests["lr_test"].items():
                dg = tests["diagnostics"].get(name, {})
                c = dg.get("corr_Dt_resid", {})
                rows.append([name, str(t["n"]), f"{t['beta']:+.3f}", f"{t['chi2']:.2f}", f"{t['p_value']:.4f}",
                             f"{t.get('p_holm', float('nan')):.4f}" if "p_holm" in t else "-",
                             _f(dg.get("var_Dt_over_var_D"), 3),
                             "-" if not c else f"{_f(c.get('r'), 3)} [{_f(c['ci'][0], 2)}, {_f(c['ci'][1], 2)}]",
                             _f(dg.get("parse_ok_rate"), 2)])
            plain, md = table(rows, ["test", "n", "beta", "chi2", "p", "p_Holm", "Var(D~)/Var(D)",
                                     "Corr(D~, Y-p_offset) [95%]", "parse ok"])
            title = "Tang 2: LR test cua beta trong logit p = offset tot nhat + beta * D~ (twin T5 zero-shot)"
            if stage == "stat":
                print("\n" + title + "\n" + plain)
            md_parts.append(f"## {title}\n\n{md}\n")
        md_parts.append("\nGhi chu: dAUC/dLogloss = mo hinh - LR; CI 95% bootstrap ghep cap theo nguoi. dLogloss < 0 "
                        "la thang LR. Tang 3 = twin trung tam, danh gia tren o fold-0 test.\n")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.md").write_text("\n".join(md_parts), encoding="utf-8")
        with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            keys = sorted({k for r in metric_records for k in r}, key=lambda k: (k not in ("regime", "level", "model"), k))
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(metric_records)
        (out_dir / "tests.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
        overview["llm_stats"] = llm.stats.as_dict()
        overview["stage"] = stage
        (out_dir / "overview.json").write_text(json.dumps(overview, indent=2, default=float), encoding="utf-8")
        config = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                  "run_config": cfg.as_dict(), "lrmf_twin_version": __version__, "data": data.source,
                  "llm": llm.describe(), "llm_stats": llm.stats.as_dict(), "python": platform.python_version(),
                  "started": stamp, "stage": stage, "seconds": round(time.time() - t_all, 1)}
        (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
        log(f"  [ghi ket qua: {stage}] -> {out_dir}")

    if all_rows:
        keys = list(dict.fromkeys(k for r in all_rows for k in r))
        with (out_dir / "level2_cells.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(all_rows)
    if prompts:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as fh:
            for p in prompts:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    if args.save_predictions:
        for rg, res in results.items():
            idx = np.argwhere(res["scope"])
            with gzip.open(out_dir / f"predictions_{rg}.csv.gz", "wt", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["pid", "item_id", "y"] + list(LEVEL1_MODELS))
                for p, j in idx:
                    w.writerow([int(data.pids[p]), data.items[j].item_id, int(data.Y[p, j])]
                               + [f"{res['preds'][m][p, j]:.5f}" for m in LEVEL1_MODELS])

    ft_failed: dict = {}
    log("[4/4] Danh gia tang 1-2 (bootstrap theo nguoi) va ghi ket qua ...")
    emit("stat")

    if args.ft:
        from lrmf_twin.twin_ft import FTConfig, run_twin_ft
        llm.unload()                                   # free the generation model before fine-tuning
        ftc = FTConfig(model=args.ft_model, max_steps=args.ft_steps, n_train=args.ft_train, n_val=args.ft_val,
                       n_eval=args.ft_eval, batch_size=args.ft_batch, accum=args.ft_accum, max_len=args.ft_max_len,
                       max_minutes=args.ft_minutes, stat_tokens=not args.ft_no_stats, seed=args.seed)
        log(f"[5] Twin trung tam: {args.ft_model} tinh chinh LoRA cho tung che do (moi lan mot tien trinh con) ...")
        for rg in regimes:
            if ckpt_dir and (ckpt_dir / f"twin_{rg}.pkl").exists():
                with open(ckpt_dir / f"twin_{rg}.pkl", "rb") as fh:
                    ft_results[rg] = pickle.load(fh)
                results[rg]["ft_context"] = None
                log(f"    twin-FT {rg}: da xong o phien truoc (resume tu checkpoint)")
                emit(f"twin {rg}")
                continue
            ctx = results[rg].get("ft_context")
            if ctx is None:
                continue
            if time.time() > deadline - 60 * (args.ft_minutes + 8):
                ft_failed[rg] = "bo qua (khong du thoi gian truoc han LRMF_DEADLINE)"
                log(f"    twin-FT {rg}: {ft_failed[rg]}")
                continue
            try:
                out = run_twin_ft(data, E, rg, ctx, results[rg]["selection"]["tuning"], cfg.base, ftc,
                                  args.n_sparse, args.n_known, args.k_cold, args.seed, log,
                                  workdir=None if args.ft_model == "tiny-random" and args.ft_inproc else out_dir / "ft_tmp")
            except Exception as exc:  # noqa: BLE001  (one regime failing must not lose the others)
                out = None
                log(f"    twin-FT {rg}: loi {type(exc).__name__}: {exc}")
            if out is None:
                ft_failed.setdefault(rg, "loi khi tinh chinh (xem log)")
            else:
                ft_results[rg] = out
                if ckpt_dir:
                    with open(ckpt_dir / f"twin_{rg}.pkl", "wb") as fh:
                        pickle.dump(out, fh)
            results[rg]["ft_context"] = None             # free the fold-0 arrays
            emit(f"twin {rg}")
        if (out_dir / "ft_tmp").exists():
            shutil.rmtree(out_dir / "ft_tmp", ignore_errors=True)
        if ft_results:
            print_twin_summary(ft_results, ev_cache)
    twin_study = None
    if args.twin:
        twin_study = run_twin_part(args, data, E, results, cfg, ckpt_dir, out_dir, deadline, log)
    missing_stat = [r for r in all_regimes if r not in results]
    missing_ft = [r for r in all_regimes if args.ft and r not in ft_results]
    overview["complete"] = not missing_stat and not missing_ft and (not args.twin or twin_study is not None)
    if twin_study is not None:
        overview["twin_study"] = twin_overview(twin_study)
    overview["missing"] = {"stat": missing_stat, "twin": missing_ft}
    emit("done" if overview["complete"] else "cho resume")
    if not overview["complete"]:
        print(f"\nCHUA XONG {args.dataset}: thieu thong ke {missing_stat}, thieu twin {missing_ft}. "
              f"Chay lai (phien moi, gan output phien nay lam input) de tiep tuc tu checkpoint.")
    print(f"\nDa luu ket qua vao {out_dir}  ({time.time() - t_all:.0f}s; LLM {llm.stats.as_dict()})")
    if llm.stats.failures:
        print(f"CANH BAO: {llm.stats.failures} loi goi LLM that bai (D = NaN o cac o do). Cac loi goi thanh cong "
              f"da duoc cache: chay lai dung lenh nay de chi goi lai cac o loi.")


def run_twin_part(args, data, E, results, cfg, ckpt_dir, out_dir, deadline, log):
    """Person-level twins (twin_study.py): checkpointed like a regime; None if skipped or failed."""
    from lrmf_twin.data.twin2k import load_retest
    from lrmf_twin.twin_study import ALL, TwinStudyConfig, run_twin_study
    ck = ckpt_dir / "twin_study.pkl" if ckpt_dir else None
    if ck is not None and ck.exists():
        with open(ck, "rb") as fh:
            out = pickle.load(fh)
        log("[6] Twin ca nhan: da xong o phien truoc (resume tu checkpoint)")
    else:
        if time.time() > deadline - 60 * ((args.ft_minutes if args.ft else 0) + 20):
            log("[6] Twin ca nhan: BO QUA (khong du thoi gian truoc han gio; se chay o phien resume sau)")
            return None
        tuned = next((results[r]["selection"]["tuning"] for r in ("R1", "R4", "R5", "R6", "R3", "R2") if r in results),
                     {"lr_C": 0.005, "mf": None})
        Y4 = load_retest(data, ROOT / "data/raw/twin2k") if args.dataset == "twin2k" else None
        ks = tuple(ALL if k.strip() == "all" else int(k) for k in args.twin_k.split(",") if k.strip())
        scfg = TwinStudyConfig(n_panel=args.twin_panel, holdout_frac=args.twin_holdout, k_grid=ks,
                               bootstrap=args.bootstrap, seed=args.seed)
        ftc = None
        if args.ft:
            from lrmf_twin.twin_ft import FTConfig
            ftc = FTConfig(model=args.ft_model, max_steps=args.ft_steps, n_train=args.ft_train, n_val=args.ft_val,
                           batch_size=args.ft_batch, accum=args.ft_accum, max_len=max(args.ft_max_len, 256),
                           max_minutes=args.ft_minutes, stat_tokens=not args.ft_no_stats, seed=args.seed, top_k=8)
        log(f"[6] Twin ca nhan: panel {args.twin_panel} nguoi, duong cap nhat k = {args.twin_k}, engine "
            f"{args.ft_model if args.ft else 'thong ke (khong --ft)'}"
            + ("; tran test-retest = dot 4 Twin-2K" if Y4 is not None else "; khong co du lieu hoi lai (khong co tran)"))
        try:
            out = run_twin_study(data, E, tuned, cfg.base, ftc, scfg, Y4, out_dir, log,
                                 workdir=None if (args.ft_inproc or not args.ft) else out_dir / "ft_tmp")
        except Exception as exc:  # noqa: BLE001
            log(f"[6] Twin ca nhan: loi {type(exc).__name__}: {exc}")
            return None
        if (out_dir / "ft_tmp").exists():
            shutil.rmtree(out_dir / "ft_tmp", ignore_errors=True)
        if ck is not None:
            with open(ck, "wb") as fh:
                pickle.dump(out, fh)
    write_twin_outputs(out, out_dir)
    print_twin_study(out)
    return out


def write_twin_outputs(out: dict, out_dir: Path) -> None:
    (out_dir / "twin_study.json").write_text(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2,
                                                        default=float), encoding="utf-8")
    with gzip.open(out_dir / "twin_study_cells.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        keys = list(dict.fromkeys(k for r in out["rows"] for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out["rows"])


def _full_k(by_k: dict):
    return max(by_k, key=lambda k: (int(k) < 0, int(k)))


def twin_overview(out: dict) -> dict:
    f = out["fidelity"]
    full = f["by_k"][_full_k(f["by_k"])]
    return {"engines": out["engines"], "retest": out["retest"],
            "full_memory": {e: {m: full[e].get(m) for m in ("accuracy", "normalized_accuracy", "logloss",
                                                             "between_person_r", "dispersion_ratio_median")}
                            for e in out["engines"]},
            "twin_minus_LR_accuracy": f.get("twin_minus_LR_accuracy")}


def _f(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def print_twin_study(out: dict) -> None:
    f = out["fidelity"]
    engines = out["engines"]
    rows = []
    for k, by_e in f["by_k"].items():
        for e in engines:
            m = by_e[e]
            rows.append(["all" if int(k) < 0 else str(k), e, _f(m.get("accuracy")), _f(m.get("normalized_accuracy")),
                         _f(m.get("logloss")), _f(m.get("person_auc")), _f(m.get("between_person_r")),
                         _f(m.get("dispersion_ratio_median"), 2), _f(m.get("rho2_mean"))])
    plain, _ = table(rows, ["k bo nho", "engine", "acc", "acc/test-retest", "logloss", "AUC/nguoi",
                            "r giua nguoi", "dispersion", "rho^2"])
    print("\n======== TWIN CA NHAN: DO TRUNG THANH THEO BO NHO ========\n" + plain)
    rows = []
    for e in engines:
        a = f["at_full_memory"][e]
        d, rb, sc = a["distortions"], a["representation_bias"], a["self_consistency"]
        st = (f.get("stereotyping") or {}).get(e, {})
        rows.append([e, _f(d.get("mean_abs_item_bias")), _f(d.get("corr_matrix_fidelity")),
                     _f(d.get("over_correlation_ratio"), 2),
                     f"{_f(d.get('pc1_share_twin'))}/{_f(d.get('pc1_share_human'))}", _f(d.get("normative_rate_gap")),
                     _f(rb.get("mean_gap")), _f(st.get("mad_full_vs_demographics_only")),
                     _f(sc.get("twin_sample_retest"))])
    plain, _ = table(rows, ["engine", "|lech TB cau|", "khop ma tran tuong quan", "qua tuong quan", "PC1 twin/nguoi",
                            "lech dap an chuan", "chenh lech nhom", "MAD vs chi nhan khau", "tu nhat quan"])
    print("\n======== TWIN CA NHAN: MEO MO CAP MAU, THIEN LECH, KHUON MAU (bo nho day du) ========\n" + plain)
    if f.get("twin_minus_LR_accuracy"):
        t = f["twin_minus_LR_accuracy"]
        print(f"acc twin - acc LR theo nguoi: {t['mean']:+.4f} [{t['ci'][0]:+.4f}; {t['ci'][1]:+.4f}]")
    full = f["by_k"][_full_k(f["by_k"])]
    if "retest_accuracy" in full[engines[0]]:
        print(f"tran test-retest cua con nguoi: {full[engines[0]]['retest_accuracy']:.3f} "
              f"(acc/test-retest = 1: twin dung bang muc nguoi do tu lap lai cau tra loi sau 2 tuan)")
    print(f"registry twin (tai lai, cap nhat, hoi tiep duoc): {out['registry']}")


KEEP_PREDS = ("LR", "B0 item mean", "B2 LR+MF (T1)", "B3 +T2", "B4 +T3")


def save_regime(path: Path, res: dict) -> None:
    """Checkpoint of one regime: predictions stored on the scope cells only, fold-0 context without copies."""
    scope = res["scope"]
    out = {k: v for k, v in res.items() if k not in ("preds", "ft_context")}
    out["preds_scope"] = {m: v[scope] for m, v in res["preds"].items()}
    ctx = res.get("ft_context")
    if ctx is not None:
        out["ft_context"] = {k: ctx[k] for k in ("train", "test", "U", "V", "regime")}
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)                                     # atomic: a session killed mid-write leaves no half file


def load_regime(path: Path) -> dict:
    with open(path, "rb") as fh:
        res = pickle.load(fh)
    scope = res["scope"]
    preds = {}
    for m, v in res.pop("preds_scope").items():
        arr = np.full(scope.shape, np.nan, dtype=np.float32)
        arr[scope] = v
        preds[m] = arr
    res["preds"] = preds
    ctx = res.get("ft_context")
    if ctx is not None:
        ctx["preds"] = {m: preds[m] for m in KEEP_PREDS if m in preds}
    return res


def print_twin_summary(ft_results: dict, ev_cache: dict) -> None:
    rows = []
    for rg in ft_results:
        ev3, extra = ev_cache[("l3", rg)]
        tw = ev3.get("T* twin trung tam (LLM tinh chinh)", {}).get("vs_ref", {})
        rows.append([rg, _ci(tw.get("d_auc"), tw.get("d_auc_ci", [0, 0])) if tw else "-",
                     _ci(tw.get("d_logloss"), tw.get("d_logloss_ci", [0, 0])) if tw else "-",
                     f"{extra['shapley']['twin']:+.4f}", f"{extra['shapley']['lr']:+.4f}",
                     str(extra["shapley"]["share_twin"]), f"{extra['lr_test']['p_value']:.3g}"])
    plain, _ = table(rows, ["regime", "dAUC twin vs LR", "dLogloss twin vs LR", "Shapley twin", "Shapley LR",
                            "twin chiem", "LR test p"])
    print("\n======== DONG GOP CUA TWIN TRUNG TAM (tang 3) ========\n" + plain)

if __name__ == "__main__":
    main()
