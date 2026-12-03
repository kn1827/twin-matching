# Twin như một người tham gia speed dating

Mã nguồn và hạ tầng thực nghiệm của đề tài, viết theo proposal "Twin như một người tham gia speed dating: từ buổi hẹn
mô phỏng đến ghép đôi 1-1". README này mô tả đúng những gì repo đang có; phần proposal chưa hiện thực được ghi rõ ở
từng stage.

## Tóm tắt

**Vấn đề.** Hồ sơ tĩnh dự báo được *ai dễ thích người khác* và *ai dễ được thích*, nhưng gần như không dự báo được
*A hợp với B* (Joel, Eastwick & Finkel 2017). Để LLM đọc hồ sơ rồi chấm điểm cũng không giải được bài toán này.

**Ý tưởng.** Mỗi người có một twin. Twin không làm giám khảo mà đóng vai một người tham gia speed dating, theo đúng
giao thức Columbia (Fisman et al. 2006): lúc gặp chỉ biết những gì nhìn thấy được về nhau, cộng với những gì đã có
trước buổi hẹn đó trong cùng đêm; trao đổi 6 vòng (≈ 4 phút), nói theo điểm tự chấm của chính người đó; sau mỗi vòng
twin chấm đối phương trên sáu khía cạnh của phiếu Columbia từ cả cuộc hội thoại. Twin không tự quyết: một thuật toán
trọng số, khớp trên dữ liệu thật của các đợt khác, suy ra có/không từ sáu khía cạnh đó.

**Big Five đã bị bỏ.** Lần chạy đầy đủ (Qwen2.5-3B, 100 buổi hẹn, đợt 1–4) cho Big Five của chính chủ không hơn Big
Five xáo trộn (A3-B − A3-Bx: dAUC −0,026 [−0,080; 0,027]), giống kết luận của Ye et al. (2026) rằng thông tin tính
cách không giúp twin dự báo kết cục xã hội. Toàn bộ mã, dữ liệu và tham số Big Five đã được xoá, kể cả bộ đọc ngữ cảnh
O\*NET của Stage 1 (đầu ra duy nhất của nó là mức yêu cầu theo Big Five).

## Kiến trúc

![Kiến trúc tổng thể](reports/img/architecture.png)

Mỗi mũi tên là một biến, màu theo nơi sinh ra nó; nhãn ×2 là thành phần mỗi người có một bản. Nguồn sơ đồ:
[reports/architecture.html](reports/architecture.html).

## Dữ liệu

Một bộ dữ liệu duy nhất cho cả ba stage: **Speed Dating Columbia** (Fisman et al. 2006; 8.378 dòng, 551 người,
21 đợt), đặt ở `data/speed_dating/columbia_speed_dating.csv` tại gốc repo (thư mục `data/` không đưa lên Git; Stage 1
tự tải về nếu thiếu). Mọi stage đọc file này qua `stage1.data.load()`, nên chỉ số người giống nhau ở cả ba stage.

## Trạng thái

| Khối | Đầu vào | Đầu ra | Trạng thái | Thư mục |
|---|---|---|---|---|
| Stage 1: thiện cảm ban đầu | Hồ sơ trước buổi hẹn của hai người | a⁰(i→j), a⁰(j→i), m⁰, r | Đã chạy cross-fit trên 21 đợt | [`stage1/`](stage1/README.md) |
| Stage 2: buổi hẹn mô phỏng | Hồ sơ, a⁰ hai chiều, lịch sử các buổi trước trong đêm | điểm 6 khía cạnh twin chấm sau mỗi vòng, P(dec) từ thuật toán trọng số; AUC theo vòng, theo khía cạnh, tổng | Đã hiện thực (`twinconv` 0.10), mới chạy với LLM giả | [`stage2/`](stage2/README.md) |
| Stage 3: ghép đôi 1-1 trong đợt | P(dec) hai chiều của mọi cặp đã gặp, r | Ghép đôi; cặp chặn, match thật, phúc lợi trên sở thích thật | Đã chạy với a⁰ trên 21 đợt | [`stage3/`](stage3/README.md) |

Mỗi thư mục stage là một dự án độc lập (`pyproject.toml`, `tests/`, `result/` riêng); chạy lệnh từ chính thư mục đó.
Tham số dùng chung ở `config/params.yaml` (số vòng, κ⁺, κ⁻, τ, θ); Stage 1 có `stage1/config/stage1.yaml`.

## Stage 1: thiện cảm ban đầu ([`stage1/`](stage1/README.md))

Chỉ dùng hồ sơ trước buổi hẹn, chạy hoàn toàn bằng mã, **không gọi LLM**.

- **Lõi**: hồi quy quan hệ xã hội dạng probit (SRRM) của Hoff (2021), dựng trên Social Relations Model (Warner,
  Kenny & Stoto 1979): a⁰(i→j) = Φ(η_ij / s), m⁰ = Φ₂(η_ij / s, η_ji / s; r). η = η₀ (hồ sơ) + η_G (mục tiêu, sở thích chung).
- **Thủ tục khoá trước**: chọn tiên nghiệm bằng log-loss leave-one-wave-out lồng (quy tắc 1-SE), khớp bằng Gibbs,
  cross-fit; artifact lưu kèm hash. Stage 2 đọc a⁰ từ `stage1/result/cache/crossfit_columbia_*.csv`.
- **Kết quả** (21 đợt, cross-fit): AUC 0,566 [0,545; 0,585], AUC trong từng người chọn 0,564, match AUC 0,558,
  log-loss 0,674.

## Stage 2: buổi hẹn mô phỏng ([`stage2/`](stage2/README.md))

- **Twin**: `PersonaTwin`, LLM mở prompt bằng hồ sơ của chính người đó. Mục người thật đã trả lời luôn lấy giá trị
  thật; twin chỉ đoán mục thiếu.
- **Đầu vào lịch sử, không rò rỉ**: với buổi hẹn ở lượt `order` = o trong đêm, chỉ dùng điểm i đã chấm những người gặp
  *trước* o (trung bình, độ phân tán của 6 khía cạnh và `like`), điểm tự chấm của j (`attr3_1`, hoặc `attr3_s` sau điểm
  giữa; chỉ thuật toán dùng, twin không được biết) và trọng số của i. Điểm i chấm j ở buổi này chỉ là nhãn.
- **Twin nói theo điểm tự chấm** của chính người đó (`attr3_1`…, không nói ra con số); nội dung từng lượt (GREET, ASK →
  ANSWER, DISCLOSE, DISCUSS) do chính sách Social Penetration chọn, twin diễn đạt bằng lời của mình.
- **Twin chấm đối phương, không tự quyết**: vòng 0 và sau mỗi vòng twin chấm đối phương trên 6 khía cạnh (attr, sinc,
  intel, fun, amb, shar; 1–10) dựa vào toàn bộ hội thoại từ đầu. Không có `like`, không có có/không.
- **Thuật toán quyết định**: logistic trên logit a⁰ + lịch sử + điểm khía cạnh (trên thang của chính người chọn) và
  trọng số × khía cạnh, khớp trên cặp thật của các đợt khác bằng điểm người thật đã chấm; lúc dự đoán thay bằng điểm
  twin chấm.
- **Đầu ra**: AUC theo vòng (vòng tối ưu), AUC từng khía cạnh, AUC tổng của Stage 2 (A3).

### Các nhánh so sánh

| Nhánh | Đầu vào | Gọi LLM | Vai trò |
|---|---|---|---|
| A0 | a⁰ của Stage 1, dùng nguyên | Không | Mốc sàn: chỉ hồ sơ |
| A1 | Thuật toán, chỉ a⁰ + lịch sử | Không | Cùng thông tin, không có buổi hẹn |
| A2 | Thuật toán với điểm twin chấm ở vòng 0 | Có | Tách hiệu ứng "LLM đọc hồ sơ" khỏi hội thoại |
| A3 | Thuật toán với điểm twin chấm sau 6 vòng | Có | Stage 2 |
| ceiling | Thuật toán với điểm người thật đã chấm | Không | Trần: người cảm nhận hoàn hảo |

Đối chiếu in trong `report.md` (bootstrap theo người chọn): A3 − A0, A3 − A1, A3 − A2, ceiling − A3. Trên **mọi** cặp có
hướng (không cần LLM, `experiments/history_baseline.py`): A1 − A0 = +0,033 AUC [0,013; 0,053] (0,599 so với 0,566), nhưng
AUC trong từng người chọn giảm (0,535 so với 0,564): lịch sử chủ yếu cho biết *người chọn dễ dãi đến đâu*, chưa cho biết
họ thích ai hơn.

## Stage 3: ghép đôi 1-1 trong từng đợt ([`stage3/`](stage3/README.md))

- **Thuật toán**: ghép trọng số cực đại (Hungarian) trên P(match), để trống cặp dưới ngưỡng τ; chấp nhận trì hoãn
  (Gale–Shapley) trên P(dec), chạy cả hai phía đề nghị. P(match) tính từ P(dec) hai chiều và r của Stage 1.
- **Chấm bằng sở thích thật**: chấp nhận = đã nói có, xếp hạng theo `like` sau buổi hẹn; cặp chặn, match thật,
  phúc lợi, thứ hạng, chênh lệch hai phía; mốc oracle (cùng thuật toán trên sở thích thật) và ngẫu nhiên.
- **Nguồn dự báo**: a⁰ cho mọi đợt, hoặc các nhánh A0–A3 và ceiling của một lần chạy Stage 2 trên cùng tập cặp.
- **Kết quả** (a⁰, 21 đợt): 54 (Hungarian) / 55 (chấp nhận trì hoãn) match thật, so với 45,5 khi ghép ngẫu nhiên và
  204 của oracle: mới lấp khoảng 6% khoảng cách; khoảng tin cậy theo đợt còn chứa 0.

## Cài đặt và kiểm thử

Mỗi stage cài và chạy trong thư mục của nó (Python ≥ 3.10):

```powershell
cd stage1; pip install -e ".[dev]"; python -m pytest
```

```powershell
cd stage2; pip install -e ".[dev]"; python -m pytest
```

```powershell
cd stage3; pip install -e ".[dev]"; python -m pytest
```

Mã nguồn, chú thích và thông báo lỗi viết bằng tiếng Anh; tài liệu viết bằng tiếng Việt. Lịch sử thay đổi:
[CHANGELOG.md](CHANGELOG.md), [stage1/CHANGELOG.md](stage1/CHANGELOG.md), [stage2/CHANGELOG.md](stage2/CHANGELOG.md); Stage 3 ghi trong [stage3/README.md](stage3/README.md).

## Hướng tiếp theo

- **Điểm hồ sơ cập nhật qua từng buổi hẹn** (chưa hiện thực): sau mỗi buổi, điểm hồ sơ của một người trên mỗi khía
  cạnh = trung bình của điểm họ tự chấm và điểm những người đã gặp chấm họ, rồi dùng điểm này thay cho điểm tự chấm ở
  các buổi sau.
- Chạy Stage 2 với LLM thật trên nhiều đợt để có AUC theo vòng và theo khía cạnh.

## Tài liệu chính

- Fisman, Iyengar, Kamenica & Simonson 2006, QJE (Speed Dating).
- Joel, Eastwick & Finkel 2017, Psychological Science.
- Hoff 2021, *Additive and Multiplicative Effects Network Models*, Statistical Science; Warner, Kenny & Stoto 1979, JPSP.
- Kuhn 1955 (Hungarian); Gale & Shapley 1962 (chấp nhận trì hoãn).
- Altman & Taylor 1973, Social Penetration Theory; Baumeister et al. 2001, *Bad Is Stronger Than Good*.
- Ye et al. 2026a, 2026b (twin dự báo kết cục xã hội; xem proposal).
