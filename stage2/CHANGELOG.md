# CHANGELOG

Ghi mọi chỗ bản hiện thực lệch khỏi thiết kế, kèm lý do. Nhãn **[đề xuất]**,
**[quy ước]** dùng như trong đặc tả.

## twinconv 0.10.0 — twin nói theo điểm tự chấm, chấm đối phương, không tự quyết (03/12/2026)

- **Twin không tự quyết**: bỏ `app_like`, `app_dec`, thiện cảm a_t và cập nhật κ (mục `affinity` của
  `config/params.yaml`). Lần chạy 0.9.0 (Qwen2.5-3B) cho thấy twin dễ dãi (P(dec) ≈ 0,88), κ kéo a_t từ 0,43 lên 0,75
  và AUC giảm dần theo vòng; `like` của twin tương quan ≈ 0,04 với `like` thật.
- **Nói theo điểm tự chấm**: `self_attr`…`self_amb` thành mục `style` — không bao giờ là chủ đề, không đưa cho twin đối
  phương; chúng định cách twin nói (`PersonaTwin.say`, dòng `style`). Mọi lượt có lời do twin nói, mẫu câu chỉ còn là
  nội dung. Bỏ việc đưa điểm tự chấm của j cho twin của i từ đầu.
- **Chấm đối phương**: vòng 0 và sau mỗi vòng twin trả 6 mục `app_attr`…`app_shar` (1–10), prompt có toàn bộ hội
  thoại từ đầu. Bỏ `AspectModel`, `Calib`, `interest_sim`.
- **Thuật toán quyết định** (`readout.decision_scores`): logistic trên logit a⁰ + lịch sử + z_a, w_a·z_a, khớp trên
  cặp thật của các đợt khác với điểm thật; lúc chấm thay bằng điểm twin. A1 giờ cũng khớp trên các đợt khác (không
  cross-fit trên chính các cặp mô phỏng). Thêm nhánh `ceiling` (điểm thật). Stage 3 đọc thẳng cột `p_*`.
- Tầng sâu hơn mở khi w·s_t ≥ w·s_0. **[đề xuất]** Khảo sát (mô phỏng độ chính xác cảm nhận ρ, không LLM): lịch sử
  0,70 AUC, ρ = 0,3 → 0,75, ρ = 0,5 → 0,78, ceiling 0,82.

## twinconv 0.9.0 — bỏ Big Five, đầu vào lịch sử, điểm khía cạnh tính bằng thuật toán (02/12/2026)

- **Bỏ Big Five** (`personality.py`, κ theo tính cách, nghiêng phong cách lượt, chế độ `--personality`, `--bigfive`):
  lần chạy đầy đủ (Qwen2.5-3B, 100 buổi hẹn, đợt 1–4) cho A3-B − A3-Bx = −0,026 AUC [−0,080; 0,027], tức Big Five
  đúng người không hơn giả dược, khớp với Ye et al. (2026). κ giờ là hằng số quần thể (κ⁺ = 0,25, κ⁻ = 0,35).
- **Đầu vào lịch sử** (`history.py`): điểm i đã chấm những người gặp trước trong đêm (`order` nhỏ hơn) và điểm tự chấm
  của đối phương (`attr3_1`, hoặc `attr3_s` sau điểm giữa). Không gì đo tại hoặc sau buổi hẹn hiện tại được dùng.
- **6 vòng** (≈ 4 phút) thay cho 4; sau mỗi vòng twin chỉ trả `like` và P(dec); bỏ phiếu đầy đủ cuối buổi.
- **Điểm 6 khía cạnh** tính bằng thuật toán (`AspectModel`): suy luận về đối phương kéo về phía thiện cảm a_t theo
  trọng số `attr1_1`…`shar1_1` của chính người đó, quy về thang chấm quen từ các buổi trước. **[đề xuất]** Hệ số co về
  quần thể = 3 buổi, đặt trước.
- **Nhánh gọn lại**: A0 (a⁰), A1 (a⁰ + lịch sử, cross-fit), A2 (twin vòng 0), A3 (a_6). Bỏ A2a/A2b, A4, A3+A1.
  Đầu ra mới: AUC theo vòng (vòng tối ưu), AUC theo khía cạnh, AUC tổng.
- `experiments/history_baseline.py`: A0 so với A1 trên mọi cặp có hướng (không cần LLM).

## twinconv 0.8.0 — một twin, cơ chế Big Five (01/12/2026)

- Theo proposal 01/12: bỏ hai bộ xử lý (`adapter.py`) và hai twin `persona` / `agent` (`twins/`). Đề tài tự dựng
  twin như các bài gần nhất, nên không còn lớp "twin bất kỳ". Thay bằng một `PersonaTwin` (`twin.py`); `gate`,
  `describe` chuyển vào đó. Giao diện `Twin` trong `contract.py` bỏ mức L0/L1/L2 và `check_twin`.
- `personality.py`: Big Five (O, C, E, A, N) điều khiển phong cách lượt (`style_weight`) và tốc độ thiện cảm
  (`kappa`: κ± · exp(β±·b − β^δ · b_C · t/T)); b = 0 trả về đúng mức quần thể. Hệ số ở mục `personality` của
  `config/params.yaml`, **đặt trước, chưa ước lượng**.
- Dữ liệu Big Five: điểm LLM suy ra trong `datavastage1/`; chỉ dùng người có ≥ 2 lần chạy hợp lệ cho một chiều.
  Runner mặc định chỉ chạy buổi hẹn mà cả hai người có điểm, với ba chế độ `none` / `own` / `shuffled` (A3, A3-B,
  A3-Bx) và kiểm tra thao tác bằng tương quan Spearman.
- `--policy twin` chỉ đưa 8 ứng viên điểm cao nhất cho twin chọn (danh sách dài làm lỗi nhãn chữ cái).
- `itembank`: đánh dấu `a0_imputed` khi Stage 1 thiếu a⁰; báo cáo ghi số chiều phải điền bù.
- Bỏ `--twin`, `--embed`, extra `st`; thêm `scipy`.

## twinconv 0.7.2 — một sơ đồ kiến trúc, dọn mã (28/11/2026)

- Gộp toàn bộ kiến trúc vào một sơ đồ (`reports/img/gnwt_architecture.svg`): Stage 1, hai bên A | kênh chung | B
  (hồ sơ, niềm tin, thiện cảm riêng; mỗi twin kẹp giữa bộ xử lý vào và ra), bộ đọc ra, Stage 3, đánh giá.
- Bỏ phần không dùng: `Ctx.partner_text` (bộ xử lý đầu vào tự viết mô tả đối phương), `Side.known_text`, act `EXIT`
  (engine không bao giờ phát ra). Sửa nhãn sơ đồ còn ghi `TwinRequest`.

## twinconv 0.7.1 — hai bộ xử lý quanh twin (28/11/2026)

- `adapter.py`: `TwinSpec` (định dạng vào prompt | record, ra probs | letter | number | json, thang gốc, năng lực),
  `InputProcessor` (cổng thông tin, ánh xạ, định dạng gốc), `OutputProcessor` (phân tích, ánh xạ ngược, chuẩn hoá,
  cờ lỗi), `AdaptedTwin`. Twin không còn phải cài giao kèo của framework.
- `persona`, `agent` thành twin gốc với giao diện riêng (văn bản vào, xác suất / {choice, text} ra).
- Sơ đồ kiến trúc trong README (`reports/make_architecture.py`).

## twinconv 0.7.0 — Stage 2 thành framework hội thoại giữa twin (25/11/2026)

- Gói mới `twinconv`: giao kèo twin L0/L1/L2, ItemBank Speed Dating, engine hội thoại (thông tin bất đối xứng:
  chỉ biết mục public của đối phương), cập nhật thiện cảm neo a⁰ của Stage 1, các nhánh A0–A4.
- Hai twin chọn theo mức khác nhau nhất: `persona` (Argyle et al. 2023, Political Analysis) và `agent` (Park et al.
  2023, UIST); chọn bằng `--twin persona|agent|both`, LLM bằng `--llm`.
- Lệch khỏi bài gốc của `agent` (ghi rõ trong docstring): đồng hồ = lượt hội thoại; hồ sơ nạp thành ký ức; ngưỡng
  phản tư 25 thay 150; hành động chọn trong danh sách ứng viên của engine (rút gọn còn 8 theo độ liên quan).
