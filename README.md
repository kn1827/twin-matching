# GNWT-TM: Twin-Matching tương hỗ 1-n và n-n

Mã nguồn và hạ tầng thực nghiệm của đề tài GNWT-TM, viết theo tab "Proposal ý tưởng (19/11)" của đề cương.

## Tóm tắt

**Vấn đề.** Hồ sơ tĩnh dự báo được *ai dễ thích người khác* và *ai dễ được thích*, nhưng gần như không dự báo được
*A hợp đúng với B* (Joel, Eastwick & Finkel 2017). Các hệ twin hiện có chỉ chấm một điểm cuối phiên và chưa thắng
được hồi quy logistic khi hai bên có cùng lượng thông tin.

**Ý tưởng.** Mỗi người có một twin. Hai twin trò chuyện thử trong một buổi hẹn mô phỏng: hỏi đáp, tiết lộ, thảo
luận, rồi thẩm định đối phương. Lúc đầu mỗi twin chỉ biết thông tin cơ bản của đối phương (tuổi, chủng tộc, ngành);
mọi thứ khác phải đến qua trao đổi. Thiện cảm thay đổi theo từng vòng, xuất phát từ thiện cảm ban đầu a⁰ tính từ hồ
sơ ở Stage 1.

**Câu hỏi chính.** Cuộc trao đổi giữa các twin thêm được bao nhiêu giá trị dự báo so với chỉ dùng hồ sơ, và giá
trị đó nằm ở đâu?

## Kiến trúc tổng thể

![Kiến trúc GNWT-TM](stage2/reports/img/gnwt_architecture.svg)

| Khối | Đầu vào | Đầu ra | Trạng thái | Thư mục |
|---|---|---|---|---|
| Stage 1: Thiện cảm ban đầu | Hồ sơ hai người, câu ngữ cảnh | a⁰(i→j), a⁰(j→i), m⁰ | Đã hiện thực | [`stage1/`](stage1/README.md) |
| Stage 2: Hai bộ xử lý quanh twin bất kỳ + hội thoại | Hồ sơ hai người, a⁰ hai chiều, twin bất kỳ | Quỹ đạo thiện cảm a_t, thẩm định cuối buổi, P(dec), P(match) | Đã hiện thực (twinconv 0.7), chưa chạy LLM thật | [`stage2/`](stage2/README.md) |
| Stage 3: Matching | P(match) của mọi cặp | Ghép đôi 1-n, n-n | Mới là khung, chưa chọn thuật toán | chưa có |

Mỗi thư mục là một dự án độc lập (có `pyproject.toml`, `tests/`, `result/` riêng); chạy lệnh từ chính thư mục đó.
Hạ tầng GNWT dùng chung ở gốc: `config/params.yaml` (số vòng T, κ⁺, κ⁻ của thiện cảm) và `src/gnwt/`.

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

## Stage 2: Hội thoại giữa các twin ([`stage2/`](stage2/README.md))

Stage 2 gồm hai phần: **hai bộ xử lý quanh twin bất kỳ** và **hội thoại** giữa hai twin.

### 2.1 Hai bộ xử lý quanh twin bất kỳ (`src/twinconv/adapter.py`)

Twin của người khác giữ nguyên mã; dữ liệu được làm khớp với twin, không phải twin bị sửa cho khớp dữ liệu.
Twin chỉ cần một hàm `answer(x, options)` (L0); `appraise` (L1, tự thẩm định), `speak` (L2, tự chọn lượt),
`observe`, `reset` là tuỳ chọn. Mỗi twin khai báo một `TwinSpec`: định dạng vào, định dạng ra, thang đo gốc, năng lực.

| Bộ xử lý | Việc làm |
|---|---|
| Vào (`InputProcessor`) | 1. Cổng thông tin: chỉ cho qua mục public và mục đối phương đã nói; không bao giờ mục thẩm định hay nhãn. 2. Ánh xạ Item sang câu hỏi + options, ứng viên lượt sang mô tả. 3. Đưa về định dạng gốc: `prompt` (văn bản) hoặc `record` (dict JSON). |
| Ra (`OutputProcessor`) | Đọc mọi kiểu kết quả (vector xác suất, chữ cái, số trên thang gốc, JSON, văn bản trùng option), đưa về options của Item, chuẩn hoá Σp = 1. Không đọc được thì phân phối đều + gắn cờ (ghi trong `manifest.json`). |
| `AdaptedTwin` | Ghép twin gốc + `TwinSpec` thành `Twin` mà kênh hội thoại dùng; mục người thật đã trả lời luôn lấy giá trị thật. |

Hai twin có sẵn, khác mức nhất, chọn bằng `--twin persona|agent|both`:
- `persona` (Argyle et al. 2023, *Political Analysis*): prompt backstory từ câu trả lời của chính người đó, xác suất
  lấy từ token đáp án; không nhớ, không học (L0).
- `agent` (Park et al. 2023, UIST, Generative Agents): memory stream, truy hồi recency + importance + relevance,
  phản tư, lập kế hoạch (L0, L1, L2).

### 2.2 Hội thoại (`src/twinconv/engine.py`)

- **Hai twin chỉ gặp nhau qua kênh hội thoại chung**, không gọi nhau, không đọc hồ sơ của nhau. Mỗi bên có hồ sơ
  riêng, niềm tin riêng về đối phương (lúc đầu chỉ biết tuổi, chủng tộc, ngành; Gaussian theo hiệp phương sai quần
  thể) và thiện cảm a_t riêng.
- **Lượt nói** là `Act`: ASK (hỏi, đối phương ANSWER), DISCLOSE (tự kể), DISCUSS (cùng kể). Chính sách mặc định chọn
  mục giảm bất định nhiều nhất trong tầng đang mở; `--policy twin` để twin có L2 tự chọn. Mọi `Act` phát tới cả hai twin.
- **Giá trị thật thắng**: mục người thật đã trả lời thì kênh lấy thẳng từ hồ sơ; twin chỉ đoán mục thiếu.
- **Cuối mỗi vòng** mỗi twin thẩm định đối phương chỉ với những gì đã nghe; P(dec) cập nhật thiện cảm neo a⁰:
  l_t = l_{t−1} + κ·(logit P_t(dec) − l_{t−1}), κ⁻ > κ⁺. a_t không giảm thì vòng sau được hỏi mục sâu hơn
  (Social Penetration). Sau T vòng, bộ đọc ra cho P(dec) hai chiều và P(match) cho Stage 3.
- **Đánh giá**: A0 (a⁰), A1 (mô hình hồ sơ cặp), A2a / A2b (twin thẩm định một lần, chỉ biết public / thấy hết),
  A3 (hội thoại), A4 (giả dược), A3 + A1; cross-fit leave-one-wave-out, bootstrap theo người chọn.

```
stage2/
  src/twinconv/   contract, adapter (2 bộ xử lý), itembank, llm, engine, readout, twins/persona.py, twins/agent.py
  experiments/run_conversation.py   --twin persona|agent|both  --llm mock|hf:|openai:|ollama:  --policy
  reports/        make_architecture.py, gnwt_architecture.html, img/gnwt_architecture.svg
  tests/test_twinconv.py
```

Lệnh chạy và chi tiết: [stage2/README.md](stage2/README.md).

## Stage 3: Matching

Trạng thái: **mới là khung.** Nhận P(match) của mọi cặp từ bộ đọc ra của Stage 2; chưa chọn thuật toán ghép đôi.

## Dữ liệu, baseline và đánh giá

| Khối | Dữ liệu | Baseline | Thước đo |
|---|---|---|---|
| Stage 1 | Speed Dating (Fisman et al. 2006), quyết định có hướng `dec`, chia theo trọn đợt | LR, RF, XGBoost, CatBoost, EBM, FM, DeepFM, RECON, TabPFN | AUC pooled / within-chooser, match AUC, log-loss, Brier, ECE, TOST |
| Stage 2 | Speed Dating (cùng đợt, cùng a⁰ cross-fit của Stage 1) | A0 a⁰, A1 hồ sơ cặp, A2a / A2b twin không hội thoại, A4 giả dược | AUC, within-chooser AUC, match AUC, log-loss, Brier, bootstrap theo người chọn; sai số niềm tin về đối phương trước / sau buổi hẹn |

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
pip install -e ".[dev]"            # thêm ".[hf]" cho --llm hf:..., ".[st]" cho --embed st:...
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
- Argyle et al. 2023, *Out of One, Many*, Political Analysis.
- Park et al. 2023, *Generative Agents*, UIST.
- Altman & Taylor 1973, Social Penetration Theory; Collins & Miller 1994, Psychological Bulletin.
- Fisman et al. 2006, QJE (Speed Dating).
