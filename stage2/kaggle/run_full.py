"""Chạy FULL so sánh twin "sửa phần dư của nền LR + MF" với logistic regression (Kaggle hoặc máy có GPU).

Một tài khoản, một notebook (kaggle/twin_lrmf_kaggle.ipynb), có RESUME: cấu hình không phải thu nhỏ cho vừa 12 giờ.
1. Kaggle Notebook -> Settings: Accelerator = GPU T4 x2, Internet = On (tải dữ liệu + mô hình).
2. (Tuỳ chọn) Add Input -> Models -> "Qwen2.5" transformers 14b-instruct và 7b-instruct (tự tìm trong /kaggle/input).
3. `!git clone https://github.com/kn1827/twin-matching.git` rồi `!python twin-matching/stage2/kaggle/run_full.py`.
4. Mỗi chế độ (phần thống kê, rồi phần twin trung tâm) được lưu checkpoint ngay khi xong vào
   /kaggle/working/result/lrmf_state/ (kèm cache LLM). Khi gần hết TIME_BUDGET_H, script dừng gọn, ghi kết quả
   tới đó và in "CHUA XONG".
5. Phiên tiếp theo: mở notebook -> Add Input -> chọn output của phiên trước (Notebook Output Files của chính notebook
   này) -> Save & Run All. Script tự tìm /kaggle/input/**/lrmf_state, chép về và chạy tiếp phần còn thiếu; lặp lại
   tới khi in "XONG TOAN BO". Có thể chỉ định thư mục bằng LRMF_RESUME_FROM.
Kết quả: /kaggle/working/result/<bộ dữ liệu>_kaggle/ (summary.md, overview.json, ...) + overall_*.md|csv +
/kaggle/working/result_bundle.zip.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path

# ============================== CẤU HÌNH ==============================
# Một tài khoản Kaggle; chạy bao nhiêu phiên 12 giờ cũng được nhờ resume (checkpoint từng chế độ).
DATASETS = ["twin2k", "gss", "movielens"]          # thứ tự chạy
REGIMES = "R2,R4,R6"                               # v0.6: chỉ các chế độ twin có thể đóng góp (R1 ≈ 0 ở v0.4); đủ để thử phương án
LLM_MODEL = "Qwen/Qwen2.5-14B-Instruct"            # T3 / T5 zero-shot (4-bit tự bật); tự dùng Kaggle Model nếu có
FT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"            # v0.6: 7B chỉ được ~100 bước/90 phút trên T4; 1.5B học được vài trăm bước
T5_VARIANTS = "a"                                  # a = twin zero-shot độc lập; "ab" thêm ablation twin thấy nền
FT = True                                          # twin trung tâm (twin_ft.py)
FT_STEPS = 400                                     # bước tối ưu tối đa; dừng sớm theo log-loss kiểm định
FT_TRAIN = 6000                                    # episode huấn luyện mỗi chế độ
FT_EVAL = 2000                                     # ô đánh giá (fold 0) mỗi chế độ
FT_BATCH = 8                                       # micro batch; batch hiệu dụng = FT_BATCH x FT_ACCUM
FT_ACCUM = 2                                       # batch hiệu dụng 16
FT_MINUTES = 35                                    # giới hạn huấn luyện mỗi chế độ
LLM_CELLS = 300                                    # số ô gọi twin T5 zero-shot mỗi chế độ (tầng 2)
N_SPARSE = 200                                     # số người thưa (R4) / người mới (R5)
BOOTSTRAP = 300                                    # bootstrap theo người cho CI
HF_BATCH = 8                                       # số prompt mỗi lô generate
TIME_BUDGET_H = 11.3                               # một phiên: quá mốc này thì dừng gọn, chờ resume
TWIN = True                                        # twin cá nhân: mỗi người một twin, đo độ trung thành (twin_study.py)
TWIN_PANEL = 80                                    # số người panel twin mỗi bộ dữ liệu
TWIN_K = "0,10,all"                                # đường cập nhật: cỡ bộ nhớ twin
EXTRA_ARGS = {                                     # tham số riêng từng bộ dữ liệu
    "twin2k": [],
    "gss": ["--gss-year-min", "2000", "--gss-max-items", "600", "--max-persons", "8000"],
    "movielens": ["--ml-min-ratings", "20", "--max-feat-items", "800", "--max-persons", "3000"],
}
# Biến môi trường ghi đè (notebook đặt các biến này): LRMF_DATASETS, LRMF_REGIMES, LRMF_LLM_MODEL, LRMF_FT_MODEL,
# LRMF_T5, LRMF_LLM_CELLS, LRMF_N_SPARSE, LRMF_BOOTSTRAP, LRMF_HF_BATCH_SIZE, LRMF_FT, LRMF_FT_STEPS, LRMF_FT_TRAIN,
# LRMF_FT_EVAL, LRMF_FT_BATCH, LRMF_FT_ACCUM, LRMF_FT_MINUTES, LRMF_TIME_BUDGET_H, LRMF_RESUME_FROM, LRMF_TWIN,
# LRMF_TWIN_PANEL, LRMF_TWIN_K.
_env = os.environ.get
DATASETS = [d.strip() for d in _env("LRMF_DATASETS", ",".join(DATASETS)).split(",") if d.strip()]
REGIMES = _env("LRMF_REGIMES", REGIMES)
LLM_MODEL = _env("LRMF_LLM_MODEL", LLM_MODEL)
FT_MODEL = _env("LRMF_FT_MODEL", FT_MODEL)
T5_VARIANTS = _env("LRMF_T5", T5_VARIANTS)
LLM_CELLS = int(_env("LRMF_LLM_CELLS", LLM_CELLS))
N_SPARSE = int(_env("LRMF_N_SPARSE", N_SPARSE))
BOOTSTRAP = int(_env("LRMF_BOOTSTRAP", BOOTSTRAP))
HF_BATCH = int(_env("LRMF_HF_BATCH_SIZE", HF_BATCH))
FT = _env("LRMF_FT", "1" if FT else "0") == "1"
FT_STEPS = int(_env("LRMF_FT_STEPS", FT_STEPS))
FT_TRAIN = int(_env("LRMF_FT_TRAIN", FT_TRAIN))
FT_EVAL = int(_env("LRMF_FT_EVAL", FT_EVAL))
FT_BATCH = int(_env("LRMF_FT_BATCH", FT_BATCH))
FT_ACCUM = int(_env("LRMF_FT_ACCUM", FT_ACCUM))
FT_MINUTES = float(_env("LRMF_FT_MINUTES", FT_MINUTES))
TIME_BUDGET_H = float(_env("LRMF_TIME_BUDGET_H", TIME_BUDGET_H))
TWIN = _env("LRMF_TWIN", "1" if TWIN else "0") == "1"
TWIN_PANEL = int(_env("LRMF_TWIN_PANEL", TWIN_PANEL))
TWIN_K = _env("LRMF_TWIN_K", TWIN_K)
# =======================================================================

# LRMF_KAGGLE_DRYRUN=1: kiểm tra cơ chế của script (chạy, tổng hợp) với LLM mock và dữ liệu nhỏ
DRY_RUN = os.environ.get("LRMF_KAGGLE_DRYRUN") == "1"
DRY_ARGS = ["--max-persons", "200", "--max-items", "80", "--bootstrap", "10", "--max-iter", "30",
            "--llm-cells", "6", "--n-sparse", "20", "--ft-model", "tiny-random", "--ft-steps", "6",
            "--ft-train", "60", "--ft-val", "20", "--ft-eval", "40", "--ft-minutes", "2", "--regime-minutes", "1", "--twin-panel", "12", "--twin-k", "0,10,all"]

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
if os.environ.get("LRMF_KAGGLE_WORK"):
    WORK = Path(os.environ["LRMF_KAGGLE_WORK"])
CODE = Path(__file__).resolve().parents[1]                 # gốc stage2/ (chứa src/ và experiments/)
RESULT = WORK / "result"
STATE = RESULT / "lrmf_state"                              # checkpoint tung che do + cache LLM (resume)


def restore_state() -> None:
    """Copy the checkpoints of a previous session (Kaggle: its output attached as input) into STATE."""
    if (STATE / "state.json").exists():
        return
    cands = [Path(p).parent for p in glob.glob("/kaggle/input/**/lrmf_state/state.json", recursive=True)]
    if os.environ.get("LRMF_RESUME_FROM"):
        src = Path(os.environ["LRMF_RESUME_FROM"])
        cands = [src if (src / "state.json").exists() else src / "lrmf_state"] + cands
    for c in cands:
        if (c / "state.json").exists():
            shutil.copytree(c.parent, RESULT, dirs_exist_ok=True)     # checkpoints + finished result folders + logs
            print(f"RESUME: checkpoint cua phien truoc tu {c}", flush=True)
            print(Path(STATE / "state.json").read_text(encoding="utf-8"), flush=True)
            return
    print("Phien dau (khong thay checkpoint cu): chay tu dau", flush=True)


def write_state(status: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "state.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


def sh(cmd: list[str], log_path: Path | None = None, env: dict | None = None) -> int:
    """Run a command, stream its output live and keep a copy in log_path."""
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            cwd=str(CODE), env=env)
    fh = open(log_path, "a", encoding="utf-8") if log_path else None
    for line in proc.stdout:
        if "Loading weights" in line or "Loading checkpoint shards" in line:
            continue
        print(line, end="", flush=True)
        if fh:
            fh.write(line)
    proc.wait()
    if fh:
        fh.close()
    return proc.returncode


def ensure_packages() -> None:
    need = []
    for mod, pkg in (("sentence_transformers", "sentence-transformers"), ("accelerate", "accelerate"),
                     ("transformers", "transformers"), ("sklearn", "scikit-learn"), ("scipy", "scipy"),
                     ("peft", "peft"), ("bitsandbytes", "bitsandbytes")):
        try:
            __import__(mod)
        except ImportError:
            need.append(pkg)
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=False)


def gpu_info() -> tuple[int, float]:
    try:
        import torch
        if not torch.cuda.is_available():
            return 0, 0.0
        n = torch.cuda.device_count()
        total = sum(torch.cuda.get_device_properties(i).total_memory for i in range(n)) / 2**30
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {p.name} {p.total_memory / 2**30:.1f} GB", flush=True)
        return n, total
    except Exception as exc:  # noqa: BLE001
        print("torch/GPU check failed:", exc)
        return 0, 0.0


def find_model(name: str | None = None) -> str:
    """A Kaggle Model input of the same checkpoint if attached, else the Hugging Face id."""
    name = name or LLM_MODEL
    want = name.split("/")[-1].lower()                          # qwen2.5-7b-instruct
    m = re.search(r"(\d+(?:\.\d+)?)b", want.replace("2.5", ""))
    size = f"{m.group(1)}b" if m else ""
    for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(cfg).lower()
        if ("qwen" in d and re.search(rf"(^|[^0-9.]){re.escape(size)}", d) and "instruct" in d
                and os.path.exists(os.path.join(os.path.dirname(cfg), "tokenizer_config.json"))):
            return os.path.dirname(cfg)
    return name


def model_size_b(name: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)b", name.lower().replace("2.5", "").replace("qwen2", "qwen"))
    return float(m.group(1)) if m else 0.0


def fmt(x, nd=4, sign=False):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ci(d, key):
    if not d or key not in d:
        return "-"
    lo, hi = d.get(key + "_ci", [None, None])
    return f"{fmt(d[key], 4, True)} [{fmt(lo, 3, True)}, {fmt(hi, 3, True)}]"


def _central(tc):
    if not tc:
        return ["-"] * 5
    tw = tc.get("T* twin trung tam (LLM tinh chinh)", {})
    st = tc.get("T* + LR (stack)", {})
    return [str(tc.get("n", "-")), ci(tw, "d_auc"), ci(tw, "d_logloss"), ci(st, "d_auc"),
            str(tc.get("shapley", {}).get("share_twin", "-"))]


def merge_overviews(paths: list[Path]) -> dict[str, dict]:
    """dataset -> one overview merged from several runs (notebooks that split the regimes of a dataset)."""
    merged: dict[str, dict] = {}
    for f in sorted(paths):
        ov = json.loads(Path(f).read_text(encoding="utf-8"))
        cur = merged.setdefault(ov["dataset"], {"dataset": ov["dataset"], "regimes": {}, "lr_test": {},
                                                "skipped": set(ov.get("skipped", []))})
        cur["regimes"].update(ov.get("regimes", {}))
        cur["lr_test"].update(ov.get("lr_test", {}))
        cur["skipped"] &= set(ov.get("skipped", [])) if cur["regimes"] else set(ov.get("skipped", []))
        cur["skipped"] |= set(ov.get("skipped", []))
    for ov in merged.values():
        ov["skipped"] = sorted(ov["skipped"])
    return merged


def overall_table(runs: dict[str, Path], overviews: dict[str, dict] | None = None,
                  datasets: list[str] | None = None, regimes_csv: str | None = None) -> None:
    regimes = [r.strip() for r in (regimes_csv or REGIMES).split(",")]
    header = ["dataset", "regime", "cells", "LR AUC", "dAUC B2 (LR+MF) vs LR", "dAUC B3 (+T2)", "dAUC B4 (+T3)",
              "LLM cells", "dAUC B9 (twin final)", "dLogloss B9", "twin alone AUC", "LR-test p T5a", "p T5b",
              "T* cells", "dAUC T* (twin trung tam) vs LR", "dLogloss T*", "dAUC T*+LR", "twin share (Shapley)"]
    rows = []
    for ds in (datasets or DATASETS):
        ov = (overviews or {}).get(ds)
        if ov is None and ds in runs and (runs[ds] / "overview.json").exists():
            ov = json.loads((runs[ds] / "overview.json").read_text(encoding="utf-8"))
        for rg in regimes:
            if ov is None:
                rows.append([ds, rg, "(chua chay)"] + ["-"] * (len(header) - 3))
                continue
            if rg in ov.get("skipped", []):
                rows.append([ds, rg, "khong co"] + [""] * (len(header) - 3))
                continue
            r = ov["regimes"].get(rg)
            if r is None:
                rows.append([ds, rg, "-"] + ["-"] * (len(header) - 3))
                continue
            l1, l2 = r.get("level1", {}), r.get("level2", {})
            lt = ov.get("lr_test", {})
            rows.append([ds, rg, str(r["cells"]), fmt(l1.get("LR", {}).get("auc")),
                         ci(l1.get("B2 LR+MF (T1)"), "d_auc"), ci(l1.get("B3 +T2"), "d_auc"), ci(l1.get("B4 +T3"), "d_auc"),
                         str(l2.get("LR", {}).get("n", "-")), ci(l2.get("B9 super learner (+T9)"), "d_auc"),
                         ci(l2.get("B9 super learner (+T9)"), "d_logloss"), fmt(l2.get("T-b (twin alone)", {}).get("auc")),
                         fmt(lt.get(f"{rg}/T5a", {}).get("p_value")), fmt(lt.get(f"{rg}/T5b", {}).get("p_value")),
                         *_central(r.get("twin_central"))])
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths))  # noqa: E731
    text = "\n".join([line(header), "  ".join("-" * w for w in widths)] + [line(r) for r in rows])
    md = "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
                   + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    note = ("dAUC = mo hinh - LR, CI 95% bootstrap theo nguoi. Tang 1 (B2-B4): moi o cua che do. Tang 2 (B9, twin): "
            "mau o co goi LLM. 'khong co' = bo du lieu khong co che do nay (Twin-2K khong co dot -> R3 trong).")
    (RESULT / f"overall_{stamp}.md").write_text(f"# Bang tong hop\n\n{md}\n\n{note}\n", encoding="utf-8")
    with open(RESULT / f"overall_{stamp}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print("\n================ BANG TONG HOP (moi bo du lieu x che do) ================")
    print(text)
    print(note)


def main() -> None:
    t0 = time.time()
    print(f"code -> {CODE}", flush=True)
    ensure_packages()
    n_gpu, vram = gpu_info()
    model = find_model(LLM_MODEL)
    ft_model = find_model(FT_MODEL)
    env = dict(os.environ, LRMF_HF_BATCH=str(HF_BATCH), TOKENIZERS_PARALLELISM="false",
               PYTHONUNBUFFERED="1")
    size = model_size_b(model)
    if n_gpu and (size >= 13 or (vram < 24 and size >= 7)):
        # fp16 weights of a 14B model (~29 GB) do not fit 2 x T4 next to the fits: generate in 4-bit NF4
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
        env["LRMF_HF_QUANT"] = "4bit"
        print(f"{size:g}B model, {vram:.0f} GB VRAM: generation in 4-bit (LRMF_HF_QUANT=4bit)", flush=True)
    t_end = t0 + TIME_BUDGET_H * 3600               # hard stop a bit before Kaggle's 12 h limit
    RESULT.mkdir(parents=True, exist_ok=True)
    restore_state()
    status = json.loads((STATE / "state.json").read_text(encoding="utf-8")) if (STATE / "state.json").exists() else {}
    status.setdefault("sessions", 0)
    status["sessions"] += 1
    write_state(status)
    if not n_gpu:
        print("CANH BAO: khong co GPU - chay full se rat cham. Bat Accelerator GPU T4 x2.", flush=True)
    print(f"LLM (T3/T5): hf:{model} | twin trung tam: {ft_model} | ngan sach {TIME_BUDGET_H} h", flush=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    runs: dict[str, Path] = {}
    env["LRMF_DEADLINE"] = str(t_end)
    for ds in DATASETS:
        if status.get(ds) == "complete":
            print(f"\n######## {ds}: da xong o phien truoc ########", flush=True)
            runs[ds] = RESULT / f"{ds}_kaggle"
            continue
        if time.time() > t_end - (60 if DRY_RUN else 1800):
            print(f"Het ngan sach thoi gian ({TIME_BUDGET_H} h): bo qua {ds}", flush=True)
            continue
        cmd = [sys.executable, "experiments/compare_twin_vs_lr.py", "--dataset", ds, "--regimes", REGIMES,
               "--llm", "mock" if DRY_RUN else f"hf:{model}", "--llm-cells", str(LLM_CELLS), "--t5", T5_VARIANTS,
               "--n-sparse", str(N_SPARSE), "--bootstrap", str(BOOTSTRAP), "--out", str(RESULT), "--tag", "kaggle",
               "--state-dir", str(STATE), "--llm-cache", str(STATE / "llm_cache.sqlite"),
               *(["--ft", "--ft-model", ft_model, "--ft-steps", str(FT_STEPS), "--ft-train", str(FT_TRAIN),
                  "--ft-eval", str(FT_EVAL), "--ft-batch", str(FT_BATCH), "--ft-accum", str(FT_ACCUM),
                  "--ft-minutes", str(FT_MINUTES)] if FT else []),
               *(["--twin", "--twin-panel", str(TWIN_PANEL), "--twin-k", TWIN_K] if TWIN else []),
               *EXTRA_ARGS.get(ds, []), *(DRY_ARGS if DRY_RUN else [])]
        print(f"\n######## {ds} ########  (da chay {(time.time() - t0) / 60:.0f} phut)", flush=True)
        code = sh(cmd, RESULT / f"log_{ds}.txt", env)
        runs[ds] = RESULT / f"{ds}_kaggle"
        ov_path = runs[ds] / "overview.json"
        done = ov_path.exists() and json.loads(ov_path.read_text(encoding="utf-8")).get("complete")
        status[ds] = "complete" if done else "partial"
        write_state(status)
        if code != 0:
            print(f"CANH BAO: {ds} ket thuc voi ma {code}; xem {RESULT / f'log_{ds}.txt'}", flush=True)
    overall_table(runs)
    left = [d for d in DATASETS if status.get(d) != "complete"]
    print("\n" + ("XONG TOAN BO" if not left else
                  f"CHUA XONG: {left}. Phien tiep theo: Add Input -> output cua phien nay -> Save & Run All (resume)."))
    with zipfile.ZipFile(WORK / "result_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:    # results only, no checkpoints
        for f in RESULT.rglob("*"):
            if f.is_file() and STATE not in f.parents:
                z.write(f, f.relative_to(RESULT))
    print(f"\nXong sau {(time.time() - t0) / 3600:.2f} h. Ket qua: {RESULT}  |  tai ve: {WORK / 'result_bundle.zip'}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--merge":
        # python kaggle/run_full.py --merge <thu muc ket qua tai ve 1> <thu muc 2> ...  (gop cac notebook)
        files = [f for d in sys.argv[2:] for f in Path(d).rglob("overview.json")]
        ovs = merge_overviews(files)
        RESULT = Path(sys.argv[2]).parent / "merged"
        RESULT.mkdir(parents=True, exist_ok=True)
        print(f"{len(files)} overview.json -> {sorted(ovs)}")
        overall_table({}, ovs, datasets=[d for d in ("twin2k", "gss", "movielens") if d in ovs],
                      regimes_csv="R1,R2,R3,R4,R5,R6")
    else:
        main()
