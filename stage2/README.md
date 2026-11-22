# Stage 2: twin trung tâm trên nền LR + MF

> Chuyển từ gốc repo vào `stage2/` (19/11/2026). Chạy mọi lệnh dưới đây từ `stage2/` (dữ liệu, cache và kết quả
> nằm ở `stage2/data/` và `stage2/result/`). Stage 1 ở `../stage1/`.

Twin là một LLM tinh chỉnh (LoRA / QLoRA) và là **bộ dự đoán chính** cho mỗi ô người × câu. LR và MF không còn
là nền để twin sửa phần dư. Chúng là đầu vào của twin: logit LR và logit LR + MF đi vào dưới dạng token mềm kèm
kết nối tắt, nhân tử MF đi vào dưới dạng token người / câu, cùng với văn bản (nhân khẩu, top-k câu trả lời của
chính người, câu hỏi). Đường "twin zero-shot + kết hợp T5–T9" của đề cương gốc được giữ làm ablation. Kiến trúc,
cách đo % đóng góp, lịch sử thực nghiệm, thay đổi so với đề cương: [reports/lrmf_twin_vai_tro.md](reports/lrmf_twin_vai_tro.md).

```
 văn bản (nhân khẩu, top-k câu trả lời T4, câu hỏi) ─┐
 logit LR, logit B2 = LR + MF (T1)  ── token + tắt ──┼──► LLM_LoRA ──► head ──► z = w_s·s + head(...) ──► Platt ──► p̂
 nhân tử MF u_p, v_j (câu mới: T2 sinh v_j)  ─ token ┘     w_s khởi tạo (1, 0), head khởi tạo 0: bước 0 = LR
```

Ba bộ dữ liệu, cùng giao diện (người × câu + văn bản câu hỏi) và cùng sáu chế độ:

| Chế độ | Twin-2K-500 | GSS 2000–2024 | MovieLens-1M |
|---|---|---|---|
| R1 dày (ô ngẫu nhiên) | có | có | có |
| R2 câu mới (không câu trả lời nào) | có | có | có (phim mới) |
| R3 đợt khuyết (khối câu × đợt) | **trống** (không có đợt) | có (câu × năm) | có (phim × quý) |
| R4 người thưa (10 câu đã biết) | có | có | có |
| R5 người mới (chỉ nhân khẩu) | có | có | có |
| R6 câu lạnh (5 câu trả lời) | có | có | có |

```
twin_ft.py                      TWIN TRUNG TÂM: LLM LoRA/QLoRA, token thống kê (logit LR, B2) + kết nối tắt,
                                token MF, episode mô phỏng chế độ, dừng sớm + Platt trên kiểm định, tiến trình con
data/twin2k.py, gss.py,         T0 tải + nhị phân hoá + cache (Twin-2K: HF; GSS: NORC Stata, 36.055 người ×
data/movielens.py               380 câu; MovieLens-1M: 6.040 user × 3.043 phim); regimes.py: fold R1–R6
t1_base.py, tuning.py           T1 LR theo câu + MF (L-BFGS, GPU nếu có): đầu vào của twin và baseline LR;
                                C, λ, hạng học trên kiểm định lồng; MF chỉ nhận khi thắng LR
t2_encoder.py                   T2 embedding câu hỏi → kernel ridge → tham số câu (câu mới/lạnh), co Bühlmann κ
t3_prior.py, t4_retrieval.py    T3 tiền nghiệm LLM cho người thưa (ω cross-fit); T4 truy hồi top-k câu của người
t5_twin.py, llm.py              twin zero-shot T5a/T5b (ablation); client transformers (hf:) / Ollama / OpenAI / mock
combine.py                      T6 trực giao hoá, T7 cổng, T8 super learner, T9 Platt (đường đề cương gốc, B5–B9)
metrics.py                      AUC, log-loss, Brier, bootstrap theo người, LR test, Shapley
baselines.py                    LR theo câu, LR văn bản cho câu mới, trung bình câu
kaggle/                         run_full.py (ba bộ dữ liệu, resume), twin_lrmf_kaggle.ipynb, make_notebook.py
```

## Cài đặt và chạy local

```bash
pip install -e ".[dev,hf]"
```

```bash
python experiments/compare_twin_vs_lr.py --quick --llm mock --ft --ft-model tiny-random
```

Lệnh trên là chạy khô không cần GPU (tiny-random không phải LLM thật, chỉ để kiểm đường chạy). Lượt thật:

```bash
python experiments/compare_twin_vs_lr.py --dataset gss --llm hf:Qwen/Qwen2.5-7B-Instruct --ft --ft-model Qwen/Qwen2.5-7B-Instruct
```

- `--dataset twin2k|gss|movielens`, `--regimes R1,...`; `--llm none` bỏ T3/T5 zero-shot; `--llm ollama:<model>`,
  `--llm openai:<model>` (`LRMF_LLM_BASE_URL`, `LRMF_LLM_API_KEY`).
- Twin trung tâm: `--ft`, `--ft-model`, `--ft-steps`, `--ft-train`, `--ft-val`, `--ft-eval`, `--ft-batch`,
  `--ft-accum`, `--ft-minutes`; `--ft-no-stats` là ablation twin không thấy logit LR/B2.
- Resume: `--state-dir <thư mục>` lưu checkpoint từng chế độ (phần thống kê và phần twin), chạy lại sẽ bỏ qua phần
  đã xong; `--llm-cache` đặt nơi cache LLM.
- Kết quả: `result/<thời điểm>_<bộ dữ liệu>/` (hoặc `result/<bộ dữ liệu>_<tag>/` khi resume) gồm `summary.md`,
  `overview.json`, `tests.json`; bảng in ra màn hình, trong đó bảng "DONG GOP CUA TWIN TRUNG TAM" cho mỗi chế độ:
  twin vs LR, stack {LR, twin}, LR test, Shapley % đóng góp (50% = twin chỉ chép LR; > 50% = twin thêm thông tin).
- Mọi hệ số (C, λ, hạng, κ, ω, hiệu chuẩn, offset, số bước tinh chỉnh) học trên log-loss kiểm định; giá trị đã chọn
  in ra màn hình và ghi trong `tests.json` / `overview.json`.

## Twin cá nhân (`--twin`)

Mỗi người có một `PersonTwin` ([src/lrmf_twin/twin_person.py](src/lrmf_twin/twin_person.py)) gồm danh tính, bộ
nhớ câu trả lời, trạng thái (a_p, c_p, u_p) và nhật ký cập nhật. Phần dùng chung `TwinPopulation` được đóng băng,
cùng với engine LLM. `observe()` + `refresh()` cập nhật twin mà không huấn luyện lại. `ask()` / `sample()` trả lời.
Registry lưu được và nạp lại được.

```python
from lrmf_twin.twin_person import load_registry
from lrmf_twin.twin_ft import TwinEngine
pop, twins = load_registry(run_dir / "twins", data)
engine = TwinEngine(run_dir / "twins" / "engine.pt")
t = twins[0]
t.ask(pop, [12, 40], engine)                # P(câu trả lời đích) của người này
t.observe(12, value=3, item=data.items[12])  # người trả lời thêm một câu
pop.refresh([t])                             # twin cập nhật, không mô hình nào được khớp lại
```

`--twin` chạy nghiên cứu twin ([src/lrmf_twin/twin_study.py](src/lrmf_twin/twin_study.py)). Trên Twin-2K, panel
người được giữ lại đúng các câu lặp lại ở đợt 4. Đường cập nhật đi qua `--twin-k 0,10,50,all`. Độ trung thành
([src/lrmf_twin/twin_fidelity.py](src/lrmf_twin/twin_fidelity.py)) gồm:

- accuracy theo người, và accuracy chia cho trần test-retest của chính người đó;
- tương quan giữa người, tỉ lệ phân tán, mức khuôn mẫu;
- méo mó cấp mẫu, chênh lệch giữa các nhóm nhân khẩu, tự nhất quán, ρ².

Kết quả nằm ở `twin_study.json`, `twin_study_cells.csv.gz` và `twins/`. Hai bảng "TWIN CA NHAN" được in ra màn
hình. Không có `--ft` thì chỉ chạy các engine thống kê (B0, LR, B2).

## Chạy full trên Kaggle (một tài khoản, resume)

1. Import [kaggle/twin_lrmf_kaggle.ipynb](kaggle/twin_lrmf_kaggle.ipynb) (File → Import Notebook), bật GPU T4 x2 và
   Internet On, Save & Run All. Notebook clone repo và chạy [kaggle/run_full.py](kaggle/run_full.py): ba bộ dữ liệu
   × R1–R6; T3/T5 zero-shot Qwen2.5-14B-Instruct (4-bit), twin trung tâm Qwen2.5-7B-Instruct (QLoRA).
2. Mỗi chế độ được checkpoint ngay khi xong vào `/kaggle/working/result/lrmf_state/`. Gần hết 11,3 giờ, script dừng
   gọn, ghi kết quả tới đó và in `CHUA XONG`.
3. Phiên sau: Add Input → output của phiên trước → Save & Run All. Script tự tìm `/kaggle/input/**/lrmf_state` và
   chạy tiếp; lặp tới khi in `XONG TOAN BO`. Kết quả: `/kaggle/working/result/` (`overall_*.md|csv`) và
   `result_bundle.zip`.

Cấu hình nằm ở đầu `run_full.py` và ghi đè được bằng biến môi trường `LRMF_*`. Sau khi sửa
`kaggle/make_notebook.py`, sinh lại notebook bằng `python kaggle/make_notebook.py`.

## Kiểm thử

```bash
python -m pytest
```

Lịch sử thay đổi: [CHANGELOG.md](CHANGELOG.md).
