# GNWT-TM — Bước 2: LLM-inferred Big Five proxy

## Cảnh báo phương pháp

Dữ liệu Speed Dating không có câu trả lời BFI-10 do người tham gia tự điền. Vì vậy đầu ra ở bước này chỉ là **LLM-inferred Big Five proxy**, không phải BFI-10 thật, không phải phép đo tâm lý đã được xác thực.

Prompt chỉ cung cấp các sở thích và phân bố ưu tiên đối tác. Prompt không cung cấp tuổi, giới tính, chủng tộc, ngành/nghề, các mã khảo sát chưa giải nghĩa, hoặc self-rating về attractiveness/sincerity/intelligence/fun/ambition để tránh suy luận dựa trên thông tin không phù hợp.

Ba lần chạy đo độ dao động của đầu ra LLM, không chứng minh độ tin cậy tâm lý trắc nghiệm.

## 1. Cài thư viện

```bash
pip install pandas numpy requests
```

## 2. Kiểm tra trước khi gọi LLM

```bash
python 03_generate_bigfive_proxy.py --input artifacts/02_personas/personas.csv --out-dir artifacts/03_bigfive_pilot --prompt-config bigfive_prompt_v1.json --limit 10 --runs 3 --dry-run
```

Lệnh này không gọi API. Nó tạo 30 request xem trước tại `bigfive_requests_preview.jsonl`.

## 3. Cấu hình endpoint

Script cần một endpoint tương thích OpenAI Chat Completions. Chọn một mô hình khác họ với mô hình GNWT twin và ghi lại chính xác model/version trong nhật ký.

PowerShell:

```powershell
$env:LLM_API_KEY = "YOUR_API_KEY"
$env:LLM_MODEL = "YOUR_INDEPENDENT_MODEL_ID"
$env:LLM_BASE_URL = "https://api.openai.com/v1"
```

`LLM_BASE_URL` tùy nhà cung cấp. Nếu nhà cung cấp không có endpoint OpenAI-compatible, cần adapter riêng cho API đó; không dùng script này nguyên trạng.

Không ghi API key vào file Python, notebook, JSON hay Git.

## 4. Pilot 10 người × 3 lần

```bash
python 03_generate_bigfive_proxy.py --input artifacts/02_personas/personas.csv --out-dir artifacts/03_bigfive_pilot --prompt-config bigfive_prompt_v1.json --limit 10 --runs 3 --temperature 0.4 --resume
```

Kiểm tra response JSON, score nằm trong [0,1], confidence nằm trong [0,1], evidence chỉ lặp lại thông tin có trong input. Xem xét thủ công mọi kết quả có điểm quá cực đoan hoặc evidence không có căn cứ.

## 5. Chạy toàn bộ 551 người

Sau khi duyệt pilot, dùng thư mục đầu ra mới để lưu bản chạy chính thức:

```bash
python 03_generate_bigfive_proxy.py --input artifacts/02_personas/personas.csv --out-dir artifacts/03_bigfive_final --prompt-config bigfive_prompt_v1.json --runs 3 --temperature 0.4 --resume
```

Tổng số lời gọi dự kiến: 551 × 3 = 1.653. Script ghi checkpoint từng lần gọi; có thể chạy lại với `--resume` nếu bị gián đoạn. Không đổi model, prompt, temperature giữa một lần chạy chính thức.

## 6. Đầu ra

- `bigfive_run_details.jsonl`: kết quả gốc, một bản ghi cho mỗi iid/run, model và thời điểm gọi.
- `bigfive_run_scores.csv`: điểm, độ tin cậy và evidence từng lần chạy.
- `bigfive_proxy.csv`: trung bình O/C/E/A/N, độ lệch chuẩn, số lần hợp lệ và trạng thái.
- `bigfive_generation_report.json`: cấu hình và thống kê chạy.

Điểm tổng hợp được ghi khi có ít nhất 2/3 lần chạy hợp lệ cho từng trait. Nếu thiếu, để NA; không tự điền 0.

## 7. Quy tắc dùng trong mô hình

- Không dùng `bigfive_proxy.csv` để đánh giá độ chính xác của chính nó.
- Không xem độ lệch chuẩn giữa ba lần gọi là độ tin cậy BFI-10.
- Trong feature engineering, học cách xử lý NA chỉ từ phần train của mỗi fold (ví dụ median imputation + missingness indicator).
- Báo cáo phân tích độ nhạy: (a) dùng proxy; (b) bỏ OCEAN/κ hằng; (c) perturb proxy ±0.1 như đề cương.
- Không dùng nhãn `dec`, `dec_o`, `match` để tạo proxy.
