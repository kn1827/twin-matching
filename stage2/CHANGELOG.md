# CHANGELOG

Ghi mọi chỗ bản hiện thực lệch khỏi thiết kế, kèm lý do. Nhãn **[đề xuất]**,
**[quy ước]** dùng như trong đặc tả.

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
