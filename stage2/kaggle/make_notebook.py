"""Sinh MỘT notebook Kaggle (một tài khoản, một phiên 12 giờ, cả 3 bộ dữ liệu): git clone repo rồi chạy full.

    python kaggle/make_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = "https://github.com/kn1827/twin-matching.git"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Twin LR + MF (twin trung tâm là LLM tinh chỉnh) so với Logistic Regression — chạy full có RESUME

Ba bộ dữ liệu (Twin-2K-500, GSS 2000–2024, MovieLens-1M) × sáu chế độ R1–R6, một tài khoản Kaggle.
Twin trung tâm: Qwen2.5-7B-Instruct tinh chỉnh QLoRA (token thống kê LR/MF + token người/câu + văn bản);
T3/T5 zero-shot: Qwen2.5-14B-Instruct (4-bit).

**Trước khi chạy**: Settings → Accelerator = **GPU T4 x2**, Internet = **On**. Tuỳ chọn: Add Input → Models →
Qwen2.5 (transformers) 14b-instruct và 7b-instruct.

**Resume (cấu hình đầy đủ cần nhiều hơn một phiên 12 giờ):**
1. Phiên 1: **Save & Run All (Commit)**. Mỗi chế độ được lưu checkpoint ngay khi xong vào
   `/kaggle/working/result/lrmf_state/`; gần hết giờ script dừng gọn và in `CHUA XONG`.
2. Phiên tiếp: **Add Input → Notebook Output Files → chọn output phiên trước của chính notebook này** → Save & Run
   All. Script tự tìm `lrmf_state` trong `/kaggle/input`, chép về, bỏ qua phần đã xong và chạy tiếp.
3. Lặp lại tới khi in `XONG TOAN BO`. Mỗi phiên đều có kết quả tới thời điểm đó (`result/<bộ dữ liệu>_kaggle/`,
   `overall_*.md`, `result_bundle.zip`).
"""),
    code(f"""
# 1. Lấy mã nguồn (repo public; không hỏi mật khẩu nên lỗi mạng là dừng ngay, không treo)
!rm -rf /kaggle/working/twin-matching
!GIT_TERMINAL_PROMPT=0 git clone --depth 1 {REPO} /kaggle/working/twin-matching && cd /kaggle/working/twin-matching && git log -1 --oneline
"""),
    code("""
# 2. Thư viện (Kaggle đã có torch / transformers / sklearn; bổ sung phần thiếu)
!pip install -q sentence-transformers accelerate peft bitsandbytes
"""),
    code("""
# 3. Cấu hình (để nguyên = giá trị mặc định trong kaggle/run_full.py)
import os
os.environ["LRMF_DATASETS"] = "twin2k,gss,movielens"
os.environ["LRMF_REGIMES"] = "R1,R2,R3,R4,R5,R6"
os.environ["LRMF_LLM_MODEL"] = "Qwen/Qwen2.5-14B-Instruct"    # T3 / T5 zero-shot (4-bit)
os.environ["LRMF_FT_MODEL"] = "Qwen/Qwen2.5-7B-Instruct"      # twin trung tâm (QLoRA)
os.environ["LRMF_FT_TRAIN"] = "20000"   # episode huấn luyện mỗi chế độ (mô phỏng chế độ trên fold 0)
os.environ["LRMF_FT_EVAL"] = "3000"     # ô đánh giá mỗi chế độ
os.environ["LRMF_FT_MINUTES"] = "90"    # giới hạn huấn luyện mỗi chế độ
os.environ["LRMF_LLM_CELLS"] = "500"    # ô gọi twin zero-shot mỗi chế độ (tầng 2)
os.environ["LRMF_N_SPARSE"] = "400"     # người thưa (R4) / người mới (R5)
os.environ["LRMF_BOOTSTRAP"] = "1000"
os.environ["LRMF_TIME_BUDGET_H"] = "11.3"   # mỗi phiên; phần chưa xong chạy tiếp ở phiên resume
os.environ["LRMF_TWIN"] = "1"           # twin cá nhân: mỗi người một twin, độ trung thành so với test-retest
os.environ["LRMF_TWIN_PANEL"] = "150"   # số người panel twin mỗi bộ dữ liệu
os.environ["LRMF_TWIN_K"] = "0,10,50,all"   # đường cập nhật theo cỡ bộ nhớ
# os.environ["LRMF_RESUME_FROM"] = "/kaggle/input/<output phien truoc>/result"   # nếu không tự tìm thấy
# os.environ["LRMF_KAGGLE_DRYRUN"] = "1"   # bật để thử nhanh cơ chế (LLM mock, mô hình tí hon, vài phút)
"""),
    code("""
# 4. Chạy full (log in trực tiếp; bảng tổng hợp ở cuối)
!python /kaggle/working/twin-matching/stage2/kaggle/run_full.py
"""),
    code("""
# 5. Xem bảng tổng hợp
import glob
from IPython.display import Markdown, display
for f in sorted(glob.glob("/kaggle/working/result/overall_*.md"))[-1:]:
    display(Markdown(open(f, encoding="utf-8").read()))
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for old in here.glob("twin_lrmf_acc*.ipynb"):
        old.unlink()
    out = here / "twin_lrmf_kaggle.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out.name)
