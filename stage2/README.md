# Stage 2: hội thoại giữa các twin (twin conversation framework)

> Chạy mọi lệnh từ `stage2/`. Stage 1 ở `../stage1/` (bộ đọc Speed Dating và a⁰).

Mục tiêu: chứng minh việc hai twin trao đổi thông tin trong một buổi hẹn mô phỏng làm tăng độ chính xác dự đoán
quyết định `dec` và ghép đôi `match` trên Speed Dating. Framework không gắn với một thiết kế twin: twin nào đáp ứng
giao kèo trong [src/twinconv/contract.py](src/twinconv/contract.py) cũng chạy được.

## Kiến trúc

Sơ đồ sinh bằng `python reports/make_architecture.py` (ghi `reports/img/gnwt_architecture.svg` và
[reports/gnwt_architecture.html](reports/gnwt_architecture.html)).

![Kiến trúc GNWT-TM](reports/img/gnwt_architecture.svg)

- **Stage 1** tạo a⁰(i→j), a⁰(j→i); **Stage 3** mới là khung, nhận P(match) từ bộ đọc ra, chưa chọn thuật toán.
  Nhãn thật (dec, match, rating sau hẹn) chỉ đi tới khâu đánh giá.
- **Hai twin không gọi nhau** và không đọc hồ sơ của nhau. Mỗi bên có hồ sơ riêng, niềm tin riêng về đối phương
  (lúc đầu chỉ biết tuổi, chủng tộc, ngành) và thiện cảm a_t riêng. Thứ duy nhất đi qua giữa hai bên là các `Act`
  (GREET, ASK, ANSWER, DISCLOSE, DISCUSS) trong kênh hội thoại của engine; mọi `Act` được phát tới cả hai twin.
- **Giá trị thật thắng**: mục người thật đã trả lời thì kênh đọc thẳng từ hồ sơ, không gọi twin. Twin chỉ đoán mục
  thiếu, chọn lượt (khi có L2 và `--policy twin`) và thẩm định đối phương cuối mỗi vòng. Thẩm định cho P(dec), kéo
  a_t từ a⁰ (κ⁺ / κ⁻); a_t không giảm thì vòng sau được hỏi mục sâu hơn.
- **Hai bộ xử lý quanh mỗi twin** ([src/twinconv/adapter.py](src/twinconv/adapter.py)); twin của người khác giữ nguyên:
  - `InputProcessor`: chỉ cho qua mục public và mục đã nghe (không bao giờ mục thẩm định hay nhãn), ánh xạ Item
    sang câu hỏi và options, rồi đưa về định dạng gốc của twin: `prompt` (văn bản) hoặc `record` (dict JSON).
  - `OutputProcessor`: đọc vector xác suất, chữ cái, số trên thang gốc, JSON hoặc văn bản trùng một option, đưa về
    options của Item và chuẩn hoá Σp = 1. Đầu ra không đọc được thì thành phân phối đều và gắn cờ (ghi trong
    `manifest.json`).
  - `AdaptedTwin` ghép twin gốc với `TwinSpec` của nó thành `Twin` mà engine dùng.

## Hai twin có sẵn (khác mức nhất)

| `--twin` | Bài báo | Kiến trúc | Năng lực | Chi phí LLM mỗi buổi hẹn |
|---|---|---|---|---|
| `persona` | Argyle et al. 2023, *Political Analysis* (Q1), "Out of One, Many" | prompt backstory ngôi thứ nhất dựng từ câu trả lời của chính người đó; mỗi câu hỏi là một prompt độc lập; xác suất lấy từ token chữ cái của đáp án; không học, không nhớ | L0 | thấp (chỉ các câu thẩm định) |
| `agent` | Park et al. 2023, UIST '23, "Generative Agents" | memory stream (hồ sơ + mọi lượt + phản tư), truy hồi = recency + importance + relevance, phản tư khi tổng importance vượt ngưỡng, lập kế hoạch đầu buổi hẹn | L0, L1, L2 | cao (chấm importance mỗi ký ức, phản tư, kế hoạch, chọn lượt) |
| `both` | chạy lần lượt cả hai với cùng LLM, cùng buổi hẹn, cùng chính sách | | | |

Thêm thiết kế mới không cần sửa twin:

1. Giữ twin như nó đang có. Nó chỉ cần một hàm `answer(x, options)`; các hàm `appraise`, `speak`, `observe`,
   `reset` là tuỳ chọn.
2. Khai báo một `TwinSpec`: định dạng vào, định dạng ra, thang đo gốc, năng lực L0/L1/L2.
3. Đăng ký trong [src/twinconv/twins/__init__.py](src/twinconv/twins/__init__.py).

Ví dụ một twin lạ (đọc dict, trả `{"score": 4}` trên thang 1–5) là `ScoreTwin` trong
[tests/test_twinconv.py](tests/test_twinconv.py).

## Quy tắc thông tin

- Twin biết toàn bộ hồ sơ trước buổi hẹn của **chính người mình**. Về đối phương, lúc đầu chỉ biết mục `public`
  (tuổi, chủng tộc, ngành học); mọi mục khác chỉ đến qua hội thoại khi đối phương nói ra.
- Mục người thật đã trả lời thì nói đúng giá trị thật (`source = observed`); mục chưa có thì twin suy ra.
- Rating sau buổi hẹn, `dec`, `match` không bao giờ đi vào twin; twin tự trả lời các mục thẩm định (`app_*`).
- Mục sâu (tiêu chí chọn bạn đời) chỉ được nói khi tầng Social Penetration cho phép (tầng tăng khi thiện cảm không giảm).

## Chạy

```powershell
pip install -e ".[dev]"            # thêm ".[hf]" cho --llm hf:..., ".[st]" cho --embed st:...
python -m pytest
python experiments/run_conversation.py --twin both --llm mock --waves 1,2,3 --max-dyads 6
python experiments/run_conversation.py --twin persona --llm hf:Qwen/Qwen2.5-7B-Instruct --waves all --max-dyads 0
python experiments/run_conversation.py --twin agent --llm openai:gpt-4o-mini --policy twin
```

| Tuỳ chọn | Giá trị |
|---|---|
| `--twin` | `persona`, `agent`, `both` |
| `--llm` | `mock` (không phải LLM, chỉ kiểm đường chạy), `hf:<model>`, `openai:<model>` (TWINCONV_LLM_BASE_URL, TWINCONV_LLM_API_KEY / OPENAI_API_KEY), `ollama:<model>` |
| `--policy` | `penetration` (mặc định, giống nhau cho mọi twin: chọn hỏi / kể / bàn về mục giảm bất định nhiều nhất trong tầng hiện tại), `random`, `twin` (twin có L2 tự chọn lượt) |
| `--rounds` | số vòng (mặc định `session.rounds_T` trong `config/params.yaml`) |
| `--waves`, `--max-dyads` | đợt cần chạy, số buổi hẹn mỗi đợt (0 = tất cả) |
| `--embed` | bộ nhúng ký ức của `agent`: `hash` (mặc định, không cần thư viện) hoặc `st:<model>` |
| `--no-a2b` | bỏ nhánh A2b để tiết kiệm |
| `--a0` | file cross-fit của Stage 1 (mặc định: file mới nhất trong `stage1/result/cache`) |

Kết quả ở `result/conv_<thời gian>_<twin>/`: `sessions.jsonl` (từng lượt, quỹ đạo thiện cảm), `directed_pairs.csv`,
`report.md`, `manifest.json` (tham số, thống kê gọi LLM).

## Nhánh đánh giá

| Nhánh | Nội dung |
|---|---|
| A0 | a⁰ của Stage 1 |
| A1 | mô hình hồ sơ cặp: hồi quy logistic trên hồ sơ hai người + logit a⁰ |
| A2a | twin thẩm định một lần, chỉ biết mục public của đối phương |
| A2b | twin thẩm định một lần, thấy toàn bộ mục public + disclosable ("đổ hết") |
| A3 | hội thoại: logit a⁰ + logit a_T + dec và like cuối buổi |
| A4 | giả dược: đặc trưng hội thoại xáo trộn giữa các cặp cùng đợt |
| A3+A1 | A1 cộng đặc trưng hội thoại |

Giả thuyết: H1 A3 > A2a; H2 A3 ≥ A2b; H3 A3+A1 > A1. Cross-fit leave-one-wave-out (≥ 3 đợt), bootstrap theo người chọn.
Báo cáo thêm sai số niềm tin về hồ sơ đối phương trước và sau buổi hẹn.

## Mã nguồn

```
src/twinconv/contract.py      Item, AnswerDist, Act, Ctx, giao kèo Twin (L0/L1/L2), check_twin
src/twinconv/adapter.py       TwinSpec, InputProcessor, OutputProcessor, AdaptedTwin (hai bộ xử lý quanh twin)
src/twinconv/text.py          backstory, mô tả đối phương, câu chữ mẫu của người kể (dùng chung)
src/twinconv/itembank.py      Speed Dating (Columbia, qua bộ đọc Stage 1) → ItemBank + PersonRecord, a⁰, tiên nghiệm quần thể
src/twinconv/llm.py           một client cho mọi twin: choice_probs (xác suất đáp án) + generate, cache sqlite
src/twinconv/twins/           twin gốc: persona.py (Argyle 2023), agent.py (Park 2023), mỗi lớp kèm SPEC
src/twinconv/engine.py        niềm tin về đối phương, chính sách lượt, cập nhật thiện cảm neo a⁰, một buổi hẹn
src/twinconv/readout.py       các nhánh A0–A4, cross-fit, AUC / log-loss / match AUC, bootstrap
experiments/run_conversation.py
tests/test_twinconv.py        bộ xử lý vào/ra, giao kèo cho ba twin (kể cả ScoreTwin lạ), quy tắc thông tin, một buổi hẹn
reports/make_architecture.py  sinh sơ đồ kiến trúc (HTML + img/gnwt_architecture.svg)
```

## Giới hạn hiện tại

- Chưa chạy với LLM thật; số liệu với `--llm mock` chỉ chứng minh đường chạy.
- A1 là hồi quy logistic đơn giản; các baseline mạnh hơn (XGBoost, CatBoost, TabPFN) nằm ở `stage1/experiments/compare_baselines.py`.
- Kết quả ghi ra JSONL/CSV, chưa ghi vào CSDL `src/gnwt/db/schema.sql`.
- Cập nhật thiện cảm là bản rút gọn (κ⁺, κ⁻ từ `config/params.yaml`), chưa phải đủ công thức (15)–(19) của đề cương.
