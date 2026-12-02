# Twin như một người tham gia speed dating

Mã nguồn và hạ tầng thực nghiệm của đề tài, viết theo proposal "Twin như một người tham gia speed dating: từ buổi hẹn
mô phỏng đến ghép đôi 1-1" (01/12/2026). README này mô tả đúng những gì repo đang có; phần proposal chưa hiện thực
được ghi rõ ở từng stage.

## Tóm tắt

**Vấn đề.** Hồ sơ tĩnh dự báo được *ai dễ thích người khác* và *ai dễ được thích*, nhưng gần như không dự báo được
*A hợp với B* (Joel, Eastwick & Finkel 2017). Để LLM đọc hồ sơ rồi chấm điểm cũng không giải được bài toán này.

**Ý tưởng.** Mỗi người có một twin. Twin không làm giám khảo mà đóng vai một người tham gia speed dating, theo đúng
giao thức Columbia (Fisman et al. 2006): lúc gặp chỉ biết những gì nhìn thấy được về nhau, trao đổi có giới hạn,
hết buổi điền đúng phiếu đánh giá người thật đã điền. Thiện cảm xuất phát từ a⁰ của Stage 1 và được cập nhật mỗi vòng.

**Hai cơ chế chính, ngang nhau:**

1. Twin đóng vai người tham gia speed dating (bất đối xứng thông tin, giá trị thật thắng, thẩm định bằng phiếu Columbia).
2. **Big Five** điều khiển lời nói và thiện cảm: tự kể hay hỏi, chủ đề cụ thể hay trừu tượng, và tốc độ thiện cảm tăng,
   giảm (κ⁺, κ⁻) theo năm chiều O, C, E, A, N. Không có Big Five thì twin chạy ở mức chung của quần thể.

## Kiến trúc

![Kiến trúc tổng thể](reports/img/architecture.png)

Mỗi mũi tên là một biến, màu theo nơi sinh ra nó; nhãn ×2 là thành phần mỗi người có một bản. Nguồn sơ đồ:
[reports/architecture.html](reports/architecture.html).

## Trạng thái

| Khối | Đầu vào | Đầu ra | Trạng thái | Thư mục |
|---|---|---|---|---|
| Stage 1: thiện cảm ban đầu | Hồ sơ hai người, câu ngữ cảnh | a⁰(i→j), a⁰(j→i), m⁰ | Đã hiện thực, có cross-fit trên Columbia | [`stage1/`](stage1/README.md) |
| Big Five proxy | Hồ sơ trước buổi hẹn | Điểm O, C, E, A, N kèm độ tin | Đã chạy cho iid 1–100 (48 người dùng được) | [`datavastage1/`](datavastage1/) |
| Stage 2: buổi hẹn mô phỏng | Hồ sơ, a⁰ hai chiều, Big Five | Quỹ đạo thiện cảm, phiếu cuối buổi, P(dec), P(match) | Đã hiện thực (`twinconv` 0.8), mới chạy thử | [`stage2/`](stage2/README.md) |
| Stage 3: ghép đôi 1-1 trong đợt | P(dec) hai chiều của mọi cặp đã gặp | Ghép đôi; cặp chặn, match thật, phúc lợi trên sở thích thật | Đã hiện thực (`twinmatch` 0.1), đã chạy với a⁰ trên 21 đợt | [`stage3/`](stage3/README.md) |

Mỗi thư mục stage là một dự án độc lập (`pyproject.toml`, `tests/`, `result/` riêng); chạy lệnh từ chính thư mục đó.
Tham số dùng chung ở `config/params.yaml` (số vòng T, κ⁺, κ⁻, mục `personality` cho Big Five).

## Stage 1: thiện cảm ban đầu ([`stage1/`](stage1/README.md))

Chỉ dùng hồ sơ và một câu ngữ cảnh. Chạy hoàn toàn bằng mã, **không gọi LLM**.

- **Lõi**: hồi quy quan hệ xã hội dạng probit (SRRM) của Hoff (2021), dựng trên Social Relations Model (Warner,
  Kenny & Stoto 1979): a⁰(i→j) = Φ(η_ij / s), m⁰ = Φ₂(η_ij / s, η_ji / s; r).
- **Đọc ngữ cảnh** (tiếng Anh): từ khoá có luật phủ định, tăng cường, cấm; gộp với hồ sơ ngữ cảnh mặc định theo
  credibility Bühlmann; ra mức yêu cầu trên 12 tính chất O\*NET Work Styles, ánh xạ sang Big Five.
- **Thủ tục khoá trước**: chọn tiên nghiệm bằng log-loss leave-one-wave-out lồng (quy tắc 1-SE), khớp bằng Gibbs,
  cross-fit; artifact lưu kèm hash. Stage 2 đọc a⁰ từ `stage1/result/cache/crossfit_columbia_*.csv`.
- **So sánh baseline** (`experiments/compare_baselines.py`): LR, cosine hồ sơ, RECON, RF, XGBoost, CatBoost, EBM,
  FM, DeepFM, tuỳ chọn TabPFN v2.

Dữ liệu Columbia đặt ở `stage1/data/raw/speed_dating/columbia_speed_dating.csv` (thư mục `data/` không đưa lên Git).

## Stage 2: buổi hẹn mô phỏng ([`stage2/`](stage2/README.md))

- **Twin**: một `PersonaTwin` duy nhất, LLM mở prompt bằng hồ sơ của chính người đó cộng một dòng mô tả Big Five.
  Mục người thật đã trả lời luôn lấy giá trị thật; twin chỉ đoán mục thiếu. Về đối phương, twin chỉ thấy mục public
  và mục đã nghe, không bao giờ thấy rating, `dec`, `match`.
- **Lượt nói**: GREET, ASK → ANSWER, DISCLOSE, DISCUSS. Chính sách mặc định chọn mục giảm bất định nhiều nhất trong
  tầng đang mở (Social Penetration); Big Five nghiêng tỉ lệ hành động (E kể nhiều hơn hỏi, O chọn chủ đề trừu tượng,
  C thấp chạy theo chủ đề đối phương).
- **Thiện cảm**: l_t = l_{t−1} + κ_t (logit P_t(dec) − l_{t−1}), l_0 = logit a⁰, với
  κ±_{i,t} = κ± · exp(β±·b_i − β^δ · b_i^C · t/T); b_i = 0 khi không có Big Five.
- **Nhánh đánh giá trong mã**: A0, A1, A2a, A2b, A3 (ba chế độ: không Big Five / A3-B Big Five của chính chủ /
  A3-Bx Big Five xáo trộn), A4, A3+A1; cross-fit leave-one-wave-out, bootstrap theo người chọn.

## Stage 3: ghép đôi 1-1 trong từng đợt ([`stage3/`](stage3/README.md))

- **Thuật toán**: ghép trọng số cực đại (Hungarian) trên P(match), để trống cặp dưới ngưỡng τ; chấp nhận trì hoãn
  (Gale–Shapley) trên P(dec), chạy cả hai phía đề nghị. P(match) tính từ P(dec) hai chiều và r của Stage 1, nên với
  a⁰ nó trùng m⁰.
- **Chấm bằng sở thích thật**: chấp nhận = đã nói có, xếp hạng theo mức thích sau buổi hẹn; số cặp chặn, match thật,
  phúc lợi, thứ hạng, chênh lệch hai phía; mốc oracle (cùng thuật toán trên sở thích thật) và ngẫu nhiên.
- **Nguồn dự báo**: a⁰ của Stage 1 cho mọi đợt, hoặc các nhánh của một lần chạy Stage 2 (A0–A4, A3+A1) trên cùng tập cặp.
- **Kết quả hiện có** (chỉ a⁰, 21 đợt): ghép từ hồ sơ được 54–55 match thật so với 45,5 khi ghép ngẫu nhiên và 204
  của oracle, tức mới lấp khoảng 6% khoảng cách; khoảng tin cậy theo đợt còn chứa 0.

## Big Five proxy ([`datavastage1/`](datavastage1/))

Columbia không có Big Five. `datavastage1/GNWT-TM/03_generate_bigfive_proxy.py` cho một LLM (qwen3.5:9b, 3 lần chạy)
đọc hồ sơ trước buổi hẹn và trả điểm 0–1 kèm độ tin cho từng chiều; kết quả ở
`datavastage1/bigfive_think_false_runs (1).jsonl`. Stage 2 chỉ dùng những người có điểm (48 người, đợt 1–4).

## Dữ liệu, baseline và đánh giá

| Khối | Dữ liệu | Baseline đã có | Thước đo |
|---|---|---|---|
| Stage 1 | Speed Dating Columbia (Fisman et al. 2006), `dec` có hướng, chia theo trọn đợt | LR, RF, XGBoost, CatBoost, EBM, FM, DeepFM, RECON, TabPFN | AUC pooled / trong từng người chọn, match AUC, log-loss, Brier, ECE, TOST |
| Stage 2 | Cùng đợt, cùng a⁰ cross-fit của Stage 1; Big Five proxy | A0, A1, A2a / A2b, A4, A3-Bx | AUC, AUC trong từng người chọn, match AUC, log-loss, Brier; sai số niềm tin về đối phương; kiểm tra thao tác Big Five |

Proposal còn các nhánh chưa hiện thực: tái hiện bài liên quan (RW-*), giám khảo LLM (J0, J1), A3-omni, trần phiếu,
bậc thang ngoại hình V0/V1/V2 và các thước đo độ trung thực.

### Các nhánh so sánh của Stage 2 và Stage 3

Mọi nhánh dự báo cùng một nhãn: `dec` có hướng (i có nói "có" với j không), trên cùng tập buổi hẹn. Trừ A0, mỗi nhánh
là một hồi quy logistic khớp cross-fit leave-one-wave-out (khớp trên các đợt khác, dự báo đợt bị bỏ ra), nên khác biệt
giữa các nhánh chỉ nằm ở **đặc trưng đầu vào**. Mã: `stage2/src/twinconv/readout.py` (`arm_scores`).

| Nhánh | Đầu vào | Gọi LLM | Trả lời câu hỏi gì khi so với A3 |
|---|---|---|---|
| A0 | a⁰(i→j) của Stage 1, dùng nguyên, không khớp lại | Không | Buổi hẹn có thêm gì so với mô hình SRRM trên hồ sơ (mốc sàn) |
| A1 | Hồ sơ số của i, của j, \|i − j\|, logit a⁰ (LR có phạt, C = 0,1) | Không | Twin có hơn một mô hình học máy dùng đủ hồ sơ không (baseline hồ sơ mạnh) |
| A2a | logit a⁰ + `dec`, `like` do twin chấm **một lần, trước khi nói chuyện**, chỉ biết mục public của đối phương | Có | Tách hiệu ứng "LLM đọc hồ sơ" khỏi hiệu ứng hội thoại |
| A2b | Như A2a nhưng twin thấy **mọi mục có thể kể** của đối phương cùng lúc | Có | Hội thoại có hơn việc đưa hết thông tin một lần không (bỏ được bằng `--no-a2b`) |
| A3 | logit a⁰ + logit a_T (thiện cảm cuối buổi), logit `dec`, `like` trên phiếu cuối buổi | Có | Nhánh chính: twin đóng vai người tham gia buổi hẹn |
| A4 | Như A3 nhưng đặc trưng hội thoại bị **xáo trộn giữa các cặp cùng đợt** | Có | Giả dược: nếu A3 ≈ A4 thì lợi ích không đến từ đúng cuộc trò chuyện của cặp đó |
| A3+A1 | Điểm A1 + logit a⁰ + đặc trưng hội thoại của A3 | Có | Hội thoại có bổ sung thông tin cho baseline hồ sơ mạnh không |

A3 chạy ở ba chế độ Big Five (`--personality`), cùng buổi hẹn, cùng LLM: **A3** = không Big Five (b = 0), **A3-B** =
Big Five của chính người đó, **A3-Bx** = Big Five của người khác cùng đợt, cùng giới (giả dược). A3-B − A3-Bx đo tác
dụng của Big Five *đúng người*; A3-B − A3 đo tác dụng của việc có Big Five nói chung.

Các đối chiếu in trong `report.md` (bootstrap theo người chọn): A3 − A2a, A3 − A2b, A3 − A1, A3+A1 − A1, A3 − A4,
A3 − A0. dAUC dương và dLogloss âm nghĩa là nhánh đứng trước tốt hơn.

Stage 3 dùng thêm hai mốc ghép đôi (không phải bộ dự báo): **random** = trung bình các ghép đôi cực đại ngẫu nhiên;
**oracle** = cùng thuật toán chạy trên sở thích thật (`dec`, `like` sau buổi hẹn). Cột random→oracle quy về thang
0 = random, 1 = oracle.

## Cài đặt và kiểm thử

Mỗi stage cài và chạy trong thư mục của nó (Python ≥ 3.10):

```powershell
cd stage1; pip install -e ".[dev,baselines]"; python -m pytest
```

```powershell
cd stage2; pip install -e ".[dev]"; python -m pytest
```

```powershell
cd stage3; pip install -e ".[dev]"; python -m pytest
```

Mã nguồn, chú thích và thông báo lỗi viết bằng tiếng Anh; tài liệu viết bằng tiếng Việt. Lịch sử thay đổi:
[CHANGELOG.md](CHANGELOG.md), [stage1/CHANGELOG.md](stage1/CHANGELOG.md), [stage2/CHANGELOG.md](stage2/CHANGELOG.md); Stage 3 ghi trong [stage3/README.md](stage3/README.md).

## Tài liệu chính

- Fisman, Iyengar, Kamenica & Simonson 2006, QJE (Speed Dating).
- Joel, Eastwick & Finkel 2017, Psychological Science.
- Hoff 2021, *Additive and Multiplicative Effects Network Models*, Statistical Science; Warner, Kenny & Stoto 1979, JPSP.
- Kuhn 1955 (Hungarian); Gale & Shapley 1962 (chấp nhận trì hoãn).
- Altman & Taylor 1973, Social Penetration Theory; Baumeister et al. 2001, *Bad Is Stronger Than Good*.
- John & Srivastava 1999, *The Big Five Trait Taxonomy*; Peters & Matz 2024, PNAS Nexus.
- Ye et al. 2026a, 2026b (twin dự báo kết cục xã hội; xem proposal).
