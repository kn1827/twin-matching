# CHANGELOG

Ghi mọi chỗ bản hiện thực lệch khỏi thiết kế, kèm lý do. Nhãn **[đề xuất]**,
**[quy ước]** dùng như trong đặc tả.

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
