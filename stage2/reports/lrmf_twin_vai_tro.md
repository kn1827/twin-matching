# Twin trung tâm trên nền LR + MF: kiến trúc, cách đo đóng góp, lịch sử thực nghiệm

> Bản kiến trúc từ v0.4 (22/11/2026). Đề cương gốc ("twin sửa phần dư của nền LR + MF đóng băng") được giữ lại
> như các bậc so sánh và ablation; mục 4 ghi những gì đã đổi so với đề cương và vì sao.

## 1. Kiến trúc: twin là bộ dự đoán chính

Twin là một LLM được tinh chỉnh (LoRA / QLoRA) và **chấm điểm cho mọi ô đánh giá**. LR và MF không còn là "nền
mà twin sửa phần dư"; chúng là **nguồn tín hiệu đưa vào twin** (token mềm + kết nối tắt) và là baseline / phương
án dự phòng.

```
                    ┌──────────────────────── ĐẦU VÀO CỦA TWIN (mỗi ô người p × câu j) ────────────────────────┐
 Tầng 0  T0 dữ liệu │  văn bản: nhân khẩu của p, top-k câu trả lời liên quan của chính p (T4), câu j + đáp án   │
 + fold R1–R6       │  token thống kê s_pj = (logit LR, logit B2)    ◄── LR theo câu, B2 = LR + MF (T1)        │
 (không LLM)        │  token người u_p, token câu v_j                ◄── nhân tử MF (T1); câu mới: T2 sinh v_j │
                    └──────────────────────────────────────────────┬──────────────────────────────────────────┘
                                                                   ▼
 Tầng 1  TWIN TRUNG TÂM (twin_ft.py)
         z_pj = w_s · s_pj  +  head( LLM_LoRA( [proj_s(s_pj), proj_u(u_p), proj_v(v_j), tokens(text_pj)] ) )
         • w_s khởi tạo (1, 0), head khởi tạo 0  →  bước 0 twin = đúng LR; mọi bước huấn luyện đưa twin rời LR
           theo những gì LLM đọc được trong văn bản và nhân tử MF
         • huấn luyện trên episode mô phỏng chế độ (DropoutNet): ô đích giấu đúng như R2/R3/R4/R5/R6 giấu
         • số bước (dừng sớm) và hiệu chuẩn Platt học trên log-loss kiểm định
                                                                   ▼
         Dự đoán twin  p̂_pj = σ(a · z_pj + b)
                                                                   ▼
 Tầng 2  ĐÁNH GIÁ (không thay đổi dự đoán): twin vs LR, stack {LR, twin}, LR test β, Shapley % đóng góp,
         ablation twin không token thống kê (--ft-no-stats)

 Phụ trợ (đề cương gốc, giữ làm bậc so sánh):
   B2 = LR + MF (T1) │ B3 = + T2 tham số câu từ văn bản │ B4 = + T3 tiền nghiệm LLM cho người thưa
   T5 twin zero-shot (LLM không tinh chỉnh, T = 0) → T6 trực giao hoá → T7 cổng → T8 super learner → T9 → B9
```

### Vai trò từng mô-đun trong kiến trúc mới

| Mô-đun | Vai trò | Gọi LLM? |
|---|---|---|
| T0 dữ liệu, `regimes.py` | Ba bộ dữ liệu, fold R1–R6, cờ chế độ | Không |
| T1 LR, B2 = LR + MF (`t1_base.py`, `tuning.py`) | **Đầu vào của twin**: logit LR, logit B2, nhân tử u_p, v_j. Đồng thời là baseline LR mà mọi so sánh dùng | Không |
| T2 bộ sinh tham số câu (`t2_encoder.py`) | Câu mới / câu lạnh: sinh v_j từ embedding văn bản để twin vẫn có token câu | Embedder |
| T3 tiền nghiệm người thưa (`t3_prior.py`) | Bậc so sánh B4; ω học bằng cross-fit (ω = 0 tức là tắt) | Có |
| T4 truy hồi (`t4_retrieval.py`) | Chọn top-k câu trả lời của chính người để đưa vào văn bản của twin | Không |
| **Twin trung tâm (`twin_ft.py`)** | **Bộ dự đoán chính** | **Có (tinh chỉnh)** |
| T5 twin zero-shot, T6–T9 (`t5_twin.py`, `combine.py`) | Ablation "twin không tinh chỉnh" + đường kết hợp của đề cương gốc (B5–B9) | Có |

### Vì sao twin vẫn không thể kém LR quá mức nhiễu

1. Khởi tạo: bước 0 cho đúng logit LR (kết nối tắt w_s = (1, 0), head = 0; cùng ý tưởng với zero-init của
   ReZero / ControlNet).
2. Dừng sớm trên log-loss kiểm định: nếu tinh chỉnh không giúp, checkpoint tốt nhất là gần bước 0, tức gần LR.
3. Platt học trên kiểm định; stack {LR, twin} được báo cáo song song.

### Cách đo twin đóng góp bao nhiêu

- **Shapley % đóng góp** của twin trong cặp {LR, twin}, tính trên mức giảm log-loss so với dự đoán hằng số.
  Twin chỉ chép lại LR thì được 50%; **trên 50% nghĩa là twin thêm thông tin mà LR không có**.
- **LR test β**: hồi quy logistic Y ~ offset(logit LR) + β · logit twin. β > 0 và p nhỏ thì twin mang tín hiệu
  ngoài LR.
- **Ablation** `--ft-no-stats`: twin không thấy logit LR/B2, để tách phần do LLM tự đọc từ văn bản và nhân tử MF.

## 1b. Twin cá nhân (v0.5): mỗi người một twin, có trạng thái, cập nhật và đo độ trung thành

Một LLM tinh chỉnh chấm điểm ô người × câu mới là **bộ dự đoán**. Một **twin** là mô hình của MỘT người cụ thể:
hỏi nó câu nào, nó trả lời như người đó (Park et al. 2024; Toubia et al. 2025). Vì vậy từ v0.5 mỗi người có một
đối tượng twin riêng, và twin được đánh giá theo từng người chứ không chỉ gộp trên mọi ô.

```
 TwinPopulation (dùng chung, đóng băng)          PersonTwin (một đối tượng / người, lưu được)
 ├ hệ số LR, tham số câu B2 (b, W, Θ, V)          ├ danh tính: pid, nhân khẩu
 ├ chuẩn hoá đặc trưng, embedding câu            ├ bộ nhớ: mọi câu trả lời + đợt + thứ tự quan sát
 └ engine LLM tinh chỉnh (twins/engine.pt)       ├ trạng thái: a_p (đặc trưng LR), c_p, u_p (refit từ bộ nhớ)
                                                 └ nhật ký cập nhật, phiên bản
 observe(câu, trả lời) → refresh() → ask() / sample()     (không huấn luyện lại mô hình nào)
```

| Tính chất của twin | Hiện thực | Cách đo | Nguồn |
|---|---|---|---|
| Gắn với một cá nhân, có danh tính và trạng thái bền vững | `PersonTwin`, `save_registry` / `load_registry`, `TwinEngine` | Nạp lại registry cho đúng câu trả lời cũ (test) | Park et al. 2024 (agent có bộ nhớ của người) |
| Trả lời mọi câu, kể cả câu chưa ai trả lời | Câu hỏi là văn bản; T2 sinh v_j | R2 / R6 ở tầng chế độ | Toubia et al. 2025 |
| Cập nhật theo dữ liệu mới, không huấn luyện lại | `observe` + `refresh` (refit c_p, u_p, phía câu cố định) | Đường cập nhật k = 0 → 10 → 50 → toàn bộ | Generative agents (bộ nhớ + truy hồi) |
| Trung thành ở cấp từng người | Panel giữ lại; Twin-2K: các câu lặp lại ở đợt 4 | Accuracy theo người, **accuracy / test-retest** của chính người đó, AUC theo người | Toubia et al. 2025 ("relative accuracy"); Park et al. 2024 |
| Phân biệt được người này với người kia (không khuôn mẫu) | Bộ nhớ riêng, u_p riêng | Tương quan giữa người theo câu (Fisher z), tỉ lệ phân tán SD_twin/SD_người, MAD so với twin chỉ nhân khẩu (k = 0) | Peng et al. 2025 ("insufficient individuation", "stereotyping") |
| Một mẫu twin cư xử như một mẫu người | `sample()` cho cả panel | Lệch trung bình câu, khớp ma trận tương quan, quá tương quan, sụp về một chiều (PC1), tỉ lệ đáp án chuẩn | Park et al. 2024 v4 (tám méo mó cấp mẫu); Peng et al. 2025 (hyper-rationality) |
| Không thiên lệch theo nhóm | — | Chênh lệch accuracy giữa các nhóm của từng biến nhân khẩu | Park et al. 2024; Peng et al. 2025 (representation bias) |
| Là mô hình sinh, tự nhất quán | `sample()` | Hai lần lấy mẫu của twin khớp nhau bao nhiêu, so với test-retest của người | Toubia et al. 2025 |
| Dùng được để giảm đo lường người thật | — | ρ² = Corr(y, p)² theo câu: trần giảm phương sai của ước lượng có hỗ trợ dự đoán | Wang et al. 2026 |

Giao thức (`twin_study.py`, `--twin`):

1. Panel người giữ lại. Trên Twin-2K, câu đánh giá là đúng những câu lặp lại ở đợt 4 (119 câu sau nhị phân hoá).
   Sự thật là câu trả lời đợt 1–3; câu trả lời đợt 4 chỉ dùng làm trần test-retest. Trên GSS / MovieLens: 25% câu
   trả lời của mỗi người panel, và không có trần.
2. Phần quần thể (LR, B2) khớp một lần, không thấy câu giữ lại của panel và câu đích của episode.
3. Engine LLM huấn luyện một lần trên episode của người ngoài panel, với cỡ bộ nhớ ngẫu nhiên trong {0, 10, 50,
   toàn bộ}, để cùng một engine trả lời được với bất kỳ lượng bộ nhớ nào.
4. Mỗi twin của panel bắt đầu với bộ nhớ rỗng (k = 0, chỉ nhân khẩu), rồi `observe` dần chính câu trả lời của
   người đó và được hỏi lại ở mỗi k. Giữa hai k không có mô hình nào được khớp lại.

Kết quả sơ bộ, chỉ engine thống kê (Twin-2K đầy đủ, panel 60 người, 5.540 ô giữ lại, embedder hash, chạy local
22/11; **chưa có engine LLM**):

| Engine | k = 0 acc | k = 0 acc / test-retest | Bộ nhớ đầy đủ acc | acc / test-retest | r giữa người |
|---|---|---|---|---|---|
| B0 trung bình câu | 0,591 | 0,752 | 0,591 | 0,752 | — |
| LR | 0,600 | 0,764 | 0,589 | 0,749 | 0,10 |
| B2 = LR + MF | 0,601 | 0,765 | 0,586 | 0,746 | 0,10 |

Trần test-retest của con người trên các ô này là 0,786. Các câu lặp lại ở đợt 4 là thí nghiệm heuristics và biases
cùng câu hỏi định giá. Câu trả lời khác của cùng người hầu như không dự đoán được chúng: bộ nhớ không làm LR/B2 tốt
hơn trung bình câu, và tương quan giữa người chỉ khoảng 0,10. Đây là phần mà engine LLM phải chứng minh là thêm
được tín hiệu. Toubia et al. báo cáo twin GPT-4.1-mini đạt khoảng 88% test-retest, nhưng với thang đo accuracy cho
cả câu không nhị phân, nên không so trực tiếp được với bảng này.

## 2. Thang so sánh

| Bậc | Nội dung | Tầng |
|---|---|---|
| LR (baseline duy nhất) | Hồi quy logistic L2 theo từng câu: nhân khẩu + câu trả lời khác; R2 dùng LR văn bản. C học trên kiểm định lồng | — |
| B0 | Trung bình câu | — |
| B2 | LR + MF, khởi động từ LR; MF chỉ nhận khi thắng LR trên kiểm định | Đầu vào twin |
| B3 | + T2 (kernel ridge từ embedding + co Bühlmann ρ = n_j/(n_j + κ), κ cross-fit) | Đầu vào twin |
| B4 | + T3 (trọng số tiền nghiệm ω · n0/(n0 + n_p), ω ∈ {0; 0,1; 0,3; 1} cross-fit) | So sánh |
| B5–B9 | Twin zero-shot T5 + T6–T9 (đường đề cương gốc) | Ablation |
| **Twin trung tâm** | LLM tinh chỉnh nhận LR/B2/MF/văn bản | **Chính** |

## 3. Lịch sử thực nghiệm

### v0.1 — chạy thử local (19/11/2026), `result/20261119-000631_quick_demo` (đã dọn)

Twin-2K-500, 600 người, Ollama qwen2.5:3b trên CPU, 8 ô LLM mỗi chế độ. Kiến trúc lúc đó: twin zero-shot sửa phần dư.

- R1: B2 ΔAUC +0,0025 so với LR; văn bản câu hỏi không thêm gì.
- R2: không có văn bản câu, B2 chỉ AUC 0,558; có T2 lên 0,651, nhưng chưa hơn LR văn bản (0,657).
- R4 (20 người): B2 ΔAUC +0,0059; T2 và T3 (qwen 3B) không giúp.
- Twin zero-shot: β âm (−0,33, p = 0,061); D thô đưa vào stacking không cổng làm hại nặng (Δlog-loss +0,74 ở R1).
- Kết luận khi đó: ở vị trí "sửa phần dư", twin gần như không được ghi công.

### v0.2 — Kaggle, ba bộ dữ liệu (20/11/2026), `result/v0.2_20261120/`

Qwen2.5-7B zero-shot, 300 ô LLM / chế độ. ΔAUC so với LR (CI 95% bootstrap theo người):

| Bộ | Chế độ | LR AUC | B2 (LR+MF) | B3 (+T2) | B4 (+T3) | B9 (đường twin) | Twin zero-shot đứng riêng |
|---|---|---|---|---|---|---|---|
| Twin-2K | R1 | 0,870 | −0,0004 | −0,0006 | — | +0,001 [−0,008; +0,010] | 0,556 |
| Twin-2K | R2 | 0,656 | −0,104 | −0,010 | — | +0,023 [−0,036; +0,084] | 0,538 |
| Twin-2K | R4 | 0,709 | +0,004 | −0,033 | −0,028 | +0,001 | 0,518 |
| Twin-2K | R5 | 0,702 | +0,001 | +0,000 | −0,054 | +0,001 | 0,457 |
| Twin-2K | R6 | 0,645 | +0,017 | +0,023 | — | +0,048 [−0,015; +0,101] | 0,553 |
| GSS | R1 | 0,871 | −0,028 | −0,018 | — | −0,009 | 0,695 |
| GSS | R2 | 0,553 | −0,032 | −0,007 | — | +0,055 [−0,032; +0,143] | **0,710** |
| GSS | R3 | 0,858 | −0,030 | −0,033 | — | −0,020 | 0,715 |
| GSS | R4 | 0,805 | −0,023 | −0,050 | −0,067 | −0,024 | 0,605 |
| GSS | R5 | 0,791 | −0,002 | +0,001 | −0,078 | −0,012 | 0,623 |
| GSS | R6 | 0,689 | +0,017 | **−0,120** | — | −0,009 | 0,626 |
| MovieLens | R1 | 0,803 | +0,015 | +0,011 | — | −0,002 | 0,625 |
| MovieLens | R2 | 0,673 | −0,005 | +0,037 | — | +0,043 | 0,613 |
| MovieLens | R3 | 0,791 | +0,020 | +0,015 | — | +0,005 | 0,645 |
| MovieLens | R4 | 0,728 | +0,020 | +0,012 | +0,023 | **+0,038 [+0,008; +0,066]** | 0,660 |
| MovieLens | R5 | 0,724 | +0,000 | −0,001 | −0,033 | +0,003 | 0,555 |
| MovieLens | R6 | 0,671 | +0,064 | +0,057 | — | +0,042 | 0,634 |

Đọc ra: twin zero-shot chỉ có tín hiệu riêng rõ ở GSS R2 (AUC 0,71 so với LR 0,553; LR test p < 0,001, Shapley
khoảng 13% mức giảm log-loss của LR) và MovieLens R4; trên Twin-2K gần như bằng 0. Vấn đề đi kèm: B2 kém LR trên
GSS (MF quá khớp, λ chốt tay), T2 MLP lệch hiệu chuẩn (GSS R6 −0,12), T3 hại người mới (R5 cả ba bộ).

### v0.3 — Kaggle, hệ số học + twin tinh chỉnh lần đầu (21/11/2026), `result/v0.3_20261121/`

- Phần thống kê chạy được: λ, hạng, C học trên kiểm định lồng; MF trên GSS gần như vô ích (Δ log-loss ≈ −0,0001);
  ω của T3 phần lớn chọn 0 (ML R5 chọn 1); κ của R6 = 10; một số giá trị chọn rơi ở biên lưới.
- Twin tinh chỉnh (Qwen2.5-14B QLoRA) **không cho kết quả**: hết bộ nhớ GPU khi nạp mô hình thứ hai trong cùng
  tiến trình (cả 6 notebook); những lượt huấn luyện kịp chạy có log-loss kiểm định ≈ mức ngẫu nhiên và NaN.
  Kết quả chỉ ghi ở cuối nên không còn bảng tổng hợp.

### v0.4 — sửa và chạy thử (22/11/2026)

- Twin trung tâm nhận logit LR/B2 (token + kết nối tắt) nên xuất phát từ LR thay vì từ ngẫu nhiên; mỗi lần tinh
  chỉnh chạy trong tiến trình con; fp32 master ≤ 3,5B, 4-bit trên đó; tích luỹ gradient, warmup, bỏ bước NaN,
  giới hạn phút.
- Ghi kết quả sau từng giai đoạn; checkpoint từng chế độ và resume qua nhiều phiên Kaggle 12 giờ.
- Đã kiểm: 29 unit test; chạy khô local một notebook (mock LLM, tiny-random) và chạy hai phiên có resume tới
  "XONG TOAN BO". **Chưa có kết quả twin trung tâm trên GPU thật**: con số "twin đóng góp bao nhiêu %" của kiến
  trúc mới sẽ có sau lượt Kaggle v0.4.

## 4. Thay đổi so với đề cương gốc

| # | Đề cương gốc | Hiện tại | Nguyên nhân |
|---|---|---|---|
| 1 | Twin = LLM zero-shot sửa phần dư của nền LR + MF đóng băng | Twin = LLM tinh chỉnh là bộ dự đoán chính; LR/MF là đầu vào (token + kết nối tắt) | v0.1–v0.2: ở vị trí phần dư twin gần như không được ghi công (Twin-2K ≈ 0); yêu cầu twin là thành phần trọng tâm; CoLLM, Kim & Lee cho thấy đưa tín hiệu cộng tác vào LLM tinh chỉnh hơn hẳn zero-shot |
| 2 | Có baseline LR-demo | Chỉ so với LR | Các công trình cùng hướng chỉ so với LR; LR-demo thừa |
| 3 | Chỉ Twin-2K-500 | Thêm GSS 2000–2024 và MovieLens-1M | Twin-2K không có đợt (R3 trống) và chỉ 2.058 người; GSS (năm) và MovieLens (quý) phủ đủ R1–R6 |
| 4 | λ, hạng, C, κ, ω chốt số | Học trên metric: kiểm định lồng mô phỏng chế độ (`tuning.py`), cross-fit cho κ, ω, hiệu chuẩn, offset, stacking | Yêu cầu mọi hệ số phải học và đánh giá trên metric; v0.2 cho thấy λ chốt tay làm B2 kém LR trên GSS |
| 5 | B2 luôn dùng MF | MF chỉ được nhận khi thắng LR trên kiểm định; không thì B2 = LR | GSS v0.2: B2 kém LR −0,028 AUC ở R1 |
| 6 | T2: MLP embedding → (b_j, v_j) | Kernel ridge từ embedding + co Bühlmann về tham số học được, κ cross-fit | MLP quá khớp, lệch hiệu chuẩn (GSS R6 −0,12 AUC) |
| 7 | T3 tiền nghiệm LLM với trọng số cố định | ω · n0/(n0 + n_p), ω cross-fit, ω = 0 là tắt | T3 hại người mới ở cả ba bộ (R5 −0,03 tới −0,08) |
| 8 | Offset tầng kết hợp là B2; super learner trên B2–B8 | Offset = bậc tốt nhất trong {LR, B2, B3, B4} theo cross-fit; super learner gồm cả LR | Tránh lấy offset kém hơn baseline |
| 9 | T5a và T5b | Mặc định T5a (twin không thấy nền); T5b là ablation | T5b tốn gấp đôi lời gọi, không hơn rõ trong v0.2 |
| 10 | Platt trên mọi nhóm | Platt co về đồng nhất theo cỡ mẫu (prior_n/n) | Nhóm nhỏ làm Platt quá khớp |
| 11 | Chạy Ollama local | Kaggle transformers; một notebook, checkpoint + resume; tiến trình con cho mỗi lần tinh chỉnh | OOM và mất kết quả ở v0.3; một tài khoản Kaggle |
| 12 | Đánh giá tầng 2: LR test, Shapley trên B9 | Thêm tầng đánh giá twin trung tâm: twin vs LR, stack {LR, twin}, Shapley, ablation không token thống kê | Đo trực tiếp phần đóng góp của twin trong kiến trúc mới |
| 13 | "Twin" là một bộ dự đoán ô, đánh giá bằng AUC gộp | Mỗi người một `PersonTwin` (danh tính, bộ nhớ, trạng thái, cập nhật không huấn luyện lại, lưu / nạp, lấy mẫu); đánh giá theo người, so với test-retest, cá thể hoá, méo mó cấp mẫu, thiên lệch nhóm | Một bộ dự đoán tốt trên AUC gộp chưa phải là twin của một người (Peng et al. 2025; Wang et al. 2026) |

## 5. Tài liệu tham khảo

Twin cá nhân và độ trung thành
- Park, J. S., Zou, C. Q., Kamphorst, J., Egan, N., Shaw, A., Hill, B. M., Cai, C., Morris, M. R., Liang, P., Willer, R., & Bernstein, M. S. (2024). *Generative Agent Simulations of 1,000 People* (bản v4 trên arXiv đổi tên: *AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion*). https://arxiv.org/abs/2411.10109 — accuracy chuẩn hoá theo test-retest hai tuần; tám méo mó cấp mẫu.
- Toubia, O., Gui, G. Z., Peng, T., Merlau, D. J., Li, A., & Chen, H. (2025). *Twin-2K-500.* Marketing Science 44(6). https://doi.org/10.1287/mksc.2025.0262 — đợt 4 lặp lại 88 câu; relative accuracy = accuracy twin / accuracy test-retest.
- Peng, T., Gui, G., Brucks, M., … Toubia, O. (2025). *Digital Twins as Funhouse Mirrors: Five Key Distortions.* https://arxiv.org/abs/2509.19088 — insufficient individuation (tỉ lệ phân tán), stereotyping, representation bias, ideological bias, hyper-rationality.
- Wang, S., Hunt, K., Tang, S., & Joseph, K. (2026). *When Can LLM Digital Twins Reduce Human Measurement? From Behavioral Fidelity to Statistical Substitutability.* https://arxiv.org/abs/2609.07987 — trần giảm phương sai ρ².

Twin, LLM và khuyến nghị
- Zhang et al. (2023). *CoLLM: Integrating Collaborative Embeddings into LLMs for Recommendation.* https://arxiv.org/abs/2310.19488 — token mềm từ nhân tử MF đưa vào LLM tinh chỉnh (proj_u, proj_v).
- Kim & Lee (2023). *AI-Augmented Surveys: Leveraging LLMs and Surveys for Opinion Prediction.* https://arxiv.org/abs/2305.09620 — tinh chỉnh LLM trên GSS với embedding người/câu/đợt; chế độ câu mới, đợt khuyết.
- Bao et al. (2023). *TALLRec: Tuning LLMs for Recommendation with LoRA.* https://arxiv.org/abs/2305.00447
- Xi et al. (2023). *KAR: Open-World Recommendation with Knowledge Augmentation from LLMs.* https://arxiv.org/abs/2306.10933 — tri thức LLM là đặc trưng cho mô hình, không thay mô hình.
- Argyle et al. (2023). *Out of One, Many: Using LLMs to Simulate Human Samples.* Political Analysis. https://doi.org/10.1017/pan.2023.2 — twin zero-shot (T5).

Tinh chỉnh và ổn định
- Hu et al. (2021). *LoRA.* https://arxiv.org/abs/2106.09685
- Dettmers et al. (2023). *QLoRA.* https://arxiv.org/abs/2305.14314
- Micikevicius et al. (2018). *Mixed Precision Training.* https://arxiv.org/abs/1710.03740 — fp32 master weights.
- Bachlechner et al. (2020). *ReZero.* https://arxiv.org/abs/2003.04887; Zhang et al. (2023). *ControlNet* (zero convolution). https://arxiv.org/abs/2302.05543 — khởi tạo để bước 0 = mô hình nền.
- Volkovs, Yu & Poutanen (2017). *DropoutNet: Addressing Cold Start in Recommender Systems.* NeurIPS. https://papers.nips.cc/paper/7081-dropoutnet-addressing-cold-start-in-recommender-systems — episode mô phỏng chế độ lạnh.

Chọn hệ số, kết hợp, hiệu chuẩn
- Varma & Simon (2006). *Bias in error estimation when using cross-validation for model selection.* BMC Bioinformatics 7:91. https://doi.org/10.1186/1471-2105-7-91 — kiểm định lồng.
- Chernozhukov et al. (2018). *Double/Debiased Machine Learning.* https://arxiv.org/abs/1608.00060 — cross-fit, trực giao hoá (T6).
- van der Laan, Polley & Hubbard (2007). *Super Learner.* Stat. Appl. Genet. Mol. Biol. https://doi.org/10.2202/1544-6115.1309
- Wolpert (1992). *Stacked Generalization.* Neural Networks 5(2).
- Bühlmann (1967). *Experience Rating and Credibility.* ASTIN Bulletin. https://doi.org/10.1017/S0515036100008989 — co ρ = n/(n + κ).
- Platt (1999). *Probabilistic Outputs for SVMs.*; Guo et al. (2017). *On Calibration of Modern Neural Networks.* https://arxiv.org/abs/1706.04599
- Shapley (1953). *A Value for n-Person Games.*; Holm (1979). *A Simple Sequentially Rejective Multiple Test Procedure.*

Dữ liệu
- GSS: NORC, https://gss.norc.org
- Harper & Konstan (2015). *The MovieLens Datasets.* ACM TiiS. https://doi.org/10.1145/2827872
