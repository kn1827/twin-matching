# GNWT-TM: Twin-Matching tương hỗ 1-n và n-n

Mã nguồn và hạ tầng thực nghiệm của đề tài GNWT-TM, viết theo tab "Proposal ý tưởng (19/11)" của đề cương.

## Tóm tắt

**Vấn đề.** Hồ sơ tĩnh dự báo được *ai dễ thích người khác* và *ai dễ được thích*, nhưng gần như không dự báo được
*A hợp đúng với B* (Joel, Eastwick & Finkel 2017). Các hệ twin hiện có chỉ chấm một điểm cuối phiên và chưa thắng
được hồi quy logistic khi hai bên có cùng lượng thông tin.

**Ý tưởng.** Mỗi người có một twin. Twin là một phần riêng, làm trước: được thiết kế và kiểm chứng cho đến khi dự
đoán đúng câu trả lời của người gốc (nhờ nền thống kê LR + MF). Khi twin đã chạy hiệu quả mới được đưa vào mô hình,
nơi nó trò chuyện thử với twin của người khác: tiết lộ thông tin, hỏi đáp, thảo luận, suy luận về đối phương và
phản ứng. Thiện cảm thay đổi theo từng lượt, xuất phát từ thiện cảm ban đầu tính từ hồ sơ.

**Câu hỏi chính.** Cuộc trao đổi giữa các twin thêm được bao nhiêu giá trị dự báo so với chỉ dùng hồ sơ, và giá
trị đó nằm ở đâu?

## Kiến trúc tổng thể

| Khối | Đầu vào | Đầu ra | Trạng thái | Thư mục |
|---|---|---|---|---|
| Stage 1: Thiện cảm ban đầu | Hồ sơ hai người, câu ngữ cảnh | a⁰(i→j), a⁰(j→i), m⁰ | Đã hiện thực | [`stage1/`](stage1/README.md) |
| Twin (phần riêng, làm trước) | Câu trả lời và hồ sơ của một người | Twin dự đoán được câu trả lời của người gốc | Đã hiện thực (v0.5) | [`stage2/`](stage2/README.md) |
| Stage 2: Trao đổi giữa twin | Hai twin, a⁰ hai chiều | Quỹ đạo thiện cảm, suy luận và phản ứng mới | Đã thiết kế ý tưởng | chưa có |
| Matching (gộp Stage 3 và 4) | — | — | Chưa thực hiện | chưa có |

> **Lưu ý tên thư mục.** Thư mục `stage2/` chứa **khối Twin** (LR + MF twin), không phải Stage 2 "trao đổi giữa
> twin" của đề cương. Khi Stage 2 trao đổi được hiện thực, nó sẽ có thư mục riêng.

Mỗi thư mục là một dự án độc lập (có `pyproject.toml`, `tests/`, `data/`, `result/` riêng); chạy lệnh từ chính thư
mục đó. Ở gốc chỉ còn hạ tầng GNWT dùng chung: `config/params.yaml` và `src/gnwt/` (`Params`, `config_hash`,
schema CSDL).

## Stage 1: Thiện cảm ban đầu ([`stage1/`](stage1/README.md))

Chỉ dùng hồ sơ và một câu ngữ cảnh do người dùng tự nhập. Chạy hoàn toàn bằng mã, **không gọi LLM** ở bất kỳ bước
nào, kể cả khi ước lượng offline.

- **Lõi**: hồi quy quan hệ xã hội dạng probit (SRRM) của Hoff (2021), dựng trên Social Relations Model (Warner,
  Kenny & Stoto 1979). Thiện cảm có hướng i→j tách thành phần dự báo từ hồ sơ, mức "dễ nói có" của i và mức "được
  chọn" của j; suy ra a⁰(i→j) = Φ(η_ij / s) và m⁰ = Φ₂(η_ij / s, η_ji / s; r).
- **Đọc ngữ cảnh** (tiếng Anh): từ khoá có luật phủ định, tăng cường, cấm; hồ sơ mặc định cho ngữ cảnh cơ bản; gộp
  hai nguồn theo credibility Bühlmann; kết quả là mức yêu cầu trên 12 tính chất O\*NET Work Styles, ánh xạ sang Big
  Five.
- **Độ hợp nét–ngữ cảnh** theo Trait Activation Theory: fit(j, c_i) = Σ_d D̃_d(c_i) P̃_j,d, độ dốc γ_P học từ dữ
  liệu.
- **Dữ liệu khuyết**: biến chỉ báo thiếu theo khối, che ngẫu nhiên khối khi khớp.
- **Thủ tục khoá trước**: độ rộng tiên nghiệm và tỉ lệ che chọn bằng log-loss leave-one-wave-out lồng (quy tắc
  1-SE), khớp bằng Gibbs, cross-fit; artifact lưu kèm hash.
- **So sánh baseline** (`experiments/compare_baselines.py`): LR, cosine hồ sơ, RECON, random forest, XGBoost,
  CatBoost, EBM, FM, DeepFM, tuỳ chọn TabPFN v2; cùng giao thức leave-one-wave-out, bootstrap cụm và TOST.

```
stage1/
  config/stage1.yaml                 thủ tục, lưới, tiên nghiệm (không có hệ số)
  data/lexicon/, data/catalog/       từ điển yêu cầu, danh mục ngữ cảnh cơ bản
  src/stage1/
    context/                         đọc ngữ cảnh: styles, text, lexicon, catalog, demand
    fit.py features.py srrm.py       đặc trưng, khối + MIM, a0 / m0 / LockedSRRM
    static.py schema.sql             chấm điểm lúc chạy -> bảng SQLite
    data/speed_dating.py             OpenML 40536 và CSV Columbia
    offline/                         probit, gibbs, estimate, reader (không import lúc chạy)
    metrics.py runner.py             đánh giá, bootstrap cụm
  experiments/run_stage1.py          cross-fit + đánh giá (--lock, --db)
  experiments/compare_baselines.py   Stage 1 vs baseline ghép hồ sơ
  tests/                             U1–U12 và kiểm thử bộ ước lượng
```

Chưa ước lượng được: Speed Dating không có Big Five (khối Big Five để khuyết); hồ sơ danh mục và nhãn bộ đọc cần
người chấm. Chi tiết: [stage1/README.md](stage1/README.md).

## Twin: phần thiết kế riêng ([`stage2/`](stage2/README.md))

Twin độc lập với mô hình: thiết kế và kiểm chứng trước, với mục tiêu thắng hồi quy logistic trên các bộ dữ liệu
thông dụng. Chỉ khi twin chạy hiệu quả mới đưa vào Stage 2.

**Căn cứ.** Twin chỉ dùng prompt thua LR trên GSS và WVS vì câu trả lời co về trung bình và nghiêng về chuẩn mực;
những bài tiệm cận hoặc vượt baseline đều thêm giám sát bằng nhãn thật của từng người (Park et al. 2024;
Twin-2K-500).

**Thiết kế hiện tại (v0.5).** Twin là một LLM tinh chỉnh (LoRA / QLoRA) và là **bộ dự đoán chính** cho mỗi ô người ×
câu. LR và MF là đầu vào của twin: logit LR và logit LR + MF đi vào dưới dạng token mềm kèm kết nối tắt, nhân tử
MF đi vào dưới dạng token người / câu, cùng với văn bản (nhân khẩu, top-k câu trả lời của chính người, câu hỏi).
Kết nối tắt khởi tạo sao cho bước 0 đúng bằng LR, nên twin chỉ được giữ khi hạ log-loss kiểm định dưới LR. Đường
"twin zero-shot sửa phần dư + cổng + super learner" (T5–T9) của đề cương được giữ làm ablation.

```
 văn bản (nhân khẩu, top-k câu trả lời T4, câu hỏi) ─┐
 logit LR, logit B2 = LR + MF (T1)  ── token + tắt ──┼──► LLM_LoRA ──► head ──► z = w_s·s + head(...) ──► Platt ──► p̂
 nhân tử MF u_p, v_j (câu mới: T2 sinh v_j)  ─ token ┘     w_s khởi tạo (1, 0), head khởi tạo 0: bước 0 = LR
```

| Khối | Vai trò | Gọi LLM |
|---|---|---|
| T1 Nền LR + MF | LR theo câu + MF; đầu vào của twin và baseline; MF chỉ nhận khi thắng LR | Không |
| T2 Mã hoá câu hỏi | Embedding câu hỏi → kernel ridge → tham số câu cho câu mới / lạnh, co Bühlmann κ | Embedding, offline |
| T3 Tiền nghiệm người thưa | Điểm xuất phát cho người ít câu trả lời, trọng số ω cross-fit | 1 lần mỗi người |
| T4 Truy hồi bằng chứng | Top-k câu trả lời liên quan của chính người đó | Không |
| Twin trung tâm | LLM LoRA đọc token thống kê, token MF và bằng chứng; Platt trên kiểm định | Tinh chỉnh |
| T5–T9 (ablation) | Twin zero-shot, trực giao hoá, cổng, super learner, Platt | T5 |

**Twin cá nhân.** Mỗi người có một `PersonTwin` (danh tính, bộ nhớ câu trả lời, trạng thái a_p, c_p, u_p, nhật ký
cập nhật); phần dùng chung `TwinPopulation` và engine LLM được đóng băng. `observe()` + `refresh()` cập nhật twin
không huấn luyện lại; `ask()` / `sample()` trả lời. Độ trung thành đo theo người: accuracy so với trần test-retest
(đợt 4 Twin-2K), tương quan giữa người, tỉ lệ phân tán, mức khuôn mẫu, méo mó cấp mẫu, chênh lệch nhóm nhân khẩu,
tự nhất quán.

**Chế độ dữ liệu.** Báo cáo riêng từng vùng thay vì một con số gộp:

| Chế độ | Twin-2K-500 | GSS 2000–2024 | MovieLens-1M |
|---|---|---|---|
| R1 dày (ô ngẫu nhiên) | có | có | có |
| R2 câu mới (không câu trả lời nào) | có | có | có (phim mới) |
| R3 đợt khuyết (khối câu × đợt) | trống (không có đợt) | có (câu × năm) | có (phim × quý) |
| R4 người thưa (10 câu đã biết) | có | có | có |
| R5 người mới (chỉ nhân khẩu) | có | có | có |
| R6 câu lạnh (5 câu trả lời) | có | có | có |

**Cấu trúc thư mục**

```
stage2/
  pyproject.toml, CHANGELOG.md, README.md
  src/lrmf_twin/
    data/fetch.py                  T0 tải Twin-2K-500 (HF, kèm sha256 manifest)
    data/twin2k.py, gss.py,        T0 nạp + nhị phân hoá + cache (Twin-2K; GSS: NORC Stata, 36.055 người × 380 câu;
      movielens.py                   MovieLens-1M: 6.040 user × 3.043 phim); load_retest cho đợt 4
    regimes.py                     fold R1–R6
    features.py                    đặc trưng câu trả lời của người, chỉ từ ô huấn luyện
    t1_base.py, tuning.py          T1 LR theo câu + MF (L-BFGS, GPU nếu có); C, λ, hạng học trên kiểm định lồng
    t2_encoder.py                  T2 embedding câu hỏi → tham số câu, co Bühlmann κ
    t3_prior.py                    T3 tiền nghiệm LLM cho người thưa (ω cross-fit)
    t4_retrieval.py                T4 truy hồi top-k câu của người
    t5_twin.py                     twin zero-shot T5a/T5b (ablation)
    combine.py                     T6 trực giao hoá, T7 cổng, T8 super learner, T9 Platt (ablation)
    twin_ft.py                     TWIN TRUNG TÂM: LoRA/QLoRA, token thống kê + kết nối tắt, token MF, episode
                                     mô phỏng chế độ, dừng sớm + Platt, tiến trình con, TwinEngine
    twin_person.py                 PersonTwin, TwinPopulation, save_registry / load_registry
    twin_study.py                  nghiên cứu twin (--twin): panel giữ lại, đường cập nhật k = 0,10,50,all
    twin_fidelity.py               các thước đo độ trung thành
    pipeline.py                    chạy một chế độ, mọi thứ ngoài fold
    llm.py                         client transformers (hf:) / Ollama / OpenAI / mock
    metrics.py                     AUC, log-loss, Brier, bootstrap theo người, LR test, Shapley
    baselines.py                   LR theo câu, LR văn bản cho câu mới, trung bình câu
  experiments/compare_twin_vs_lr.py  điểm vào chính: twin vs LR trên một bộ dữ liệu
  kaggle/                          run_full.py (ba bộ dữ liệu, resume), twin_lrmf_kaggle.ipynb, make_notebook.py
  reports/                         lrmf_twin_vai_tro.md (kiến trúc, cách đo, lịch sử), twin_architecture.html
  tests/unit/test_lrmf_twin.py
  data/  raw/ processed/ cache/    (không commit)
  result/                          kết quả các lượt (v0.2_20261120, v0.3_20261121, ...)
```

Lệnh chạy, cờ dòng lệnh, chạy trên Kaggle và cách đọc kết quả: [stage2/README.md](stage2/README.md). Lịch sử thay
đổi và chỗ lệch đề cương: [stage2/CHANGELOG.md](stage2/CHANGELOG.md),
[stage2/reports/lrmf_twin_vai_tro.md](stage2/reports/lrmf_twin_vai_tro.md).

## Stage 2: Trao đổi giữa các twin (chưa hiện thực)

Hai twin trò chuyện theo lượt; thiện cảm của mỗi twin bắt đầu từ a⁰ của Stage 1 và được cập nhật sau mỗi lượt.
Mỗi phiên gồm năm hoạt động:

| Hoạt động | Twin làm gì | Thông tin mới sinh ra |
|---|---|---|
| Tiết lộ thông tin | Chia sẻ dần theo chính sách phụ thuộc tính cách (Social Penetration Theory) | Tốc độ và độ sâu tiết lộ |
| Hỏi đáp | Hỏi để lấp chỗ thiếu; trả lời bám theo dự đoán của twin đã kiểm chứng | Câu trả lời dự đoán, có độ tin |
| Thảo luận, trao đổi | Bàn chủ đề có thể đồng ý hoặc bất đồng | Mức đồng thuận, xung đột |
| Suy luận về đối phương | Giả thuyết về tính cách, mục tiêu, độ hợp, kèm độ tin | Ước lượng đối chiếu được với hồ sơ thật |
| Phản ứng | Ghi riêng suy nghĩ (thought) và câu nói ra (response) | Thẩm định lượt, dùng cập nhật thiện cảm |

Edge case bắt buộc kiểm thử: một twin vừa vào đã đưa hết thông tin (Collins & Miller 1994). Đầu ra: thiện cảm cuối
phiên, quỹ đạo theo lượt và phần thay đổi so với a⁰.

## Matching

Trạng thái: **chưa thực hiện.**

## Dữ liệu, baseline và đánh giá

| Khối | Dữ liệu | Baseline | Thước đo |
|---|---|---|---|
| Stage 1 | Speed Dating (Fisman et al. 2006), quyết định có hướng `dec`, chia theo trọn đợt | LR, RF, XGBoost, CatBoost, EBM, FM, DeepFM, RECON, TabPFN | AUC pooled / within-chooser, match AUC, log-loss, Brier, ECE, TOST |
| Twin | Twin-2K-500, GSS 2000–2024, MovieLens-1M | LR theo câu, LR + MF, trung bình câu | AUC, log-loss, Brier theo chế độ R1–R6; LR test, Shapley % đóng góp, bootstrap theo người; độ trung thành |
| Stage 2 | Hội thoại có nhãn theo lượt (ví dụ CANDOR), thí điểm sinh viên | a⁰ của Stage 1 | Phần thêm so với a⁰; độ chính xác suy luận về đối phương |

## Cài đặt và kiểm thử

Mỗi stage cài và chạy trong thư mục của nó (Python ≥ 3.10):

```bash
cd stage1
```

```bash
pip install -e ".[dev,baselines]"
```

```bash
cd stage2
```

```bash
pip install -e ".[dev,hf]"
```

Kiểm thử, chạy trong từng thư mục:

```bash
python -m pytest
```

Mã nguồn, chú thích và thông báo lỗi viết bằng tiếng Anh; tài liệu viết bằng tiếng Việt. Lịch sử thay đổi:
[CHANGELOG.md](CHANGELOG.md), [stage1/CHANGELOG.md](stage1/CHANGELOG.md), [stage2/CHANGELOG.md](stage2/CHANGELOG.md).

## Tài liệu chính

- Hoff 2021, *Additive and Multiplicative Effects Network Models*, Statistical Science.
- Warner, Kenny & Stoto 1979, JPSP.
- Joel, Eastwick & Finkel 2017, Psychological Science.
- Tett & Burnett 2003, JAP; Judge & Zapata 2015, AMJ.
- O\*NET Work Styles (bản 2025).
- Park et al. 2024, *Generative agent simulations of 1,000 people*.
- Toubia et al. 2025, Twin-2K-500.
- Kim et al. 2024, A-LLMRec (KDD).
- Chernozhukov et al. 2018, Double/debiased ML.
- Altman & Taylor 1973, Social Penetration Theory; Collins & Miller 1994, Psychological Bulletin.
- Fisman et al. 2006, QJE (Speed Dating).
