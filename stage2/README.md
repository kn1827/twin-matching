# Stage 2: buổi hẹn mô phỏng giữa hai twin (`twinconv`)

> Chạy mọi lệnh từ `stage2/`. Stage 1 ở `../stage1/` (bộ đọc Speed Dating Columbia và a⁰).

Mỗi người có một twin. Twin không làm giám khảo mà đóng vai một người tham gia speed dating: lúc gặp chỉ biết những
gì nhìn thấy được về đối phương, trao đổi trong một số vòng giới hạn, cuối mỗi vòng điền đúng phiếu đánh giá Columbia.
Thiện cảm xuất phát từ a⁰ của Stage 1 và được cập nhật theo từng vòng. Cơ chế thứ hai, quan trọng ngang với việc đóng
vai: **Big Five** của người đó (nếu có) điều khiển cách twin nói và tốc độ thiện cảm thay đổi. Thiết kế đầy đủ nằm
trong proposal "Twin như một người tham gia speed dating" (mục 4.2).

## Twin

Một twin duy nhất, [src/twinconv/twin.py](src/twinconv/twin.py) (`PersonaTwin`): LLM mở được prompt bằng hồ sơ
trước buổi hẹn của chính người đó, cộng một dòng mô tả Big Five nếu có. Không LoRA, không steering, không bộ nhớ.
Mọi câu trả lời là một phân phối đọc từ xác suất của các lựa chọn (`llm.choice_probs`).

- **Giá trị thật thắng**: mục người thật đã trả lời thì trả đúng giá trị đó (`source = observed`), không gọi LLM.
  Twin chỉ đoán mục còn thiếu.
- **Cổng thông tin** (`gate`): về đối phương, twin chỉ thấy mục public (tuổi, chủng tộc, ngành) và mục đã nghe trong
  buổi hẹn; không bao giờ thấy mục thẩm định, rating, `dec` hay `match`.
- Hai twin không gọi nhau, không đọc hồ sơ của nhau. Thứ duy nhất đi qua giữa hai bên là các `Act` (GREET, ASK,
  ANSWER, DISCLOSE, DISCUSS) trong kênh hội thoại của engine.

## Big Five ([src/twinconv/personality.py](src/twinconv/personality.py))

Điểm b ∈ [−1, 1]⁵ theo thứ tự O, C, E, A, N; b = 0 nghĩa là không biết, khi đó twin chạy đúng mức quần thể.

| Chiều | Phong cách thoại (chính sách lượt) | Thiện cảm |
|---|---|---|
| O | O cao chọn chủ đề trừu tượng (bản thân, tiêu chí chọn bạn) hơn chủ đề cụ thể | không đổi κ |
| C | C thấp chạy theo nhóm chủ đề đối phương vừa nói | C cao chốt ấn tượng sớm: κ giảm dần theo t (β^δ) |
| E | E cao tự kể (DISCLOSE) nhiều hơn hỏi (ASK) | κ⁺ lớn hơn |
| A | chỉ qua dòng mô tả trong prompt | κ⁺ lớn hơn, κ⁻ nhỏ hơn |
| N | chỉ qua dòng mô tả trong prompt | κ⁻ lớn hơn |

Tốc độ thiện cảm: κ±_{i,t} = κ± · exp(β±·b_i − β^δ · b_i^C · t/T), chặn trong `affinity.kappa_clip`.
Phong cách: điểm của mỗi hành động ứng viên nhân với exp(γ·w), w lấy từ E (kể hay hỏi), O (nhóm trừu tượng) và
C (cùng nhóm với lượt trước của đối phương). Các hệ số nằm ở mục `personality` của `config/params.yaml`; dấu là
hướng đã đăng ký trước, **độ lớn hiện là giá trị đặt trước, chưa ước lượng trên tập huấn luyện**.

**Nguồn dữ liệu.** Columbia không có Big Five. Dùng điểm do LLM suy ra từ hồ sơ:
`../datavastage1/bigfive_think_false_runs (1).jsonl` (qwen3.5:9b, 3 lần chạy cho iid 1–100). Mỗi chiều giữ khi có
≥ 2 lần chạy hợp lệ; b = (2 · điểm trung bình − 1) · độ tin trung bình. Có 48 người với ≥ 1 chiều hợp lệ, tất cả ở
đợt 1–4. Mặc định runner **chỉ chạy những buổi hẹn mà cả hai người đều có điểm** (`--all-persons` để bỏ lọc).

Ba chế độ (`--personality`), cùng buổi hẹn, cùng LLM:

| Chế độ | Nhánh trong proposal | Ý nghĩa |
|---|---|---|
| `none` | A3 | không Big Five (b = 0) |
| `own` | A3-B | Big Five của chính người đó |
| `shuffled` | A3-Bx | Big Five của người khác cùng đợt, cùng giới (giả dược) |

Báo cáo có kiểm tra thao tác (Spearman giữa điểm dùng trong buổi hẹn và hành vi: E với tỉ lệ kể/hỏi, O với tỉ lệ chủ
đề trừu tượng, A, N, C với κ trung bình) và đối chiếu A3-B so với A3-Bx, A3-B so với A3.

## Buổi hẹn ([src/twinconv/engine.py](src/twinconv/engine.py))

- Mỗi bên có niềm tin Gaussian riêng về hồ sơ đối phương (hiệp phương sai quần thể, có điều kiện trên mục public),
  cập nhật mỗi khi nghe một mục.
- Chính sách lượt mặc định (`penetration`) chọn mục giảm bất định nhiều nhất trong tầng đang mở; tầng sâu hơn chỉ mở
  khi thiện cảm không giảm (Social Penetration). `random` và `twin` (twin tự chọn trong 8 ứng viên tốt nhất) là ablation.
- Cuối mỗi vòng twin điền phiếu thẩm định; thiện cảm ở thang logit neo a⁰:
  l_t = l_{t−1} + κ_t (logit P_t(dec) − l_{t−1}).

## Chạy

```powershell
pip install -e ".[dev]"            # thêm ".[hf]" cho --llm hf:...
```

```powershell
python -m pytest
```

```powershell
python experiments/run_conversation.py --llm mock --bootstrap 100
```

```powershell
python experiments/run_conversation.py --llm ollama:qwen2.5:3b --max-dyads 3 --no-a2b
```

| Tuỳ chọn | Giá trị |
|---|---|
| `--llm` | `mock` (băm, không phải LLM, chỉ kiểm đường chạy), `ollama:<model>`, `hf:<model>`, `openai:<model>` (TWINCONV_LLM_BASE_URL, TWINCONV_LLM_API_KEY / OPENAI_API_KEY; không ghi key vào file) |
| `--personality` | danh sách `none,own,shuffled` (mặc định cả ba) |
| `--bigfive` | file điểm Big Five (mặc định file trong `datavastage1/`) |
| `--all-persons` | chạy cả buổi hẹn có người không có điểm Big Five |
| `--policy` | `penetration` (mặc định), `random`, `twin` |
| `--rounds` | số vòng (mặc định `session.rounds_T` = 4) |
| `--waves`, `--max-dyads` | đợt cần chạy (mặc định `all`), số buổi hẹn mỗi đợt (0 = tất cả) |
| `--no-a2b` | bỏ nhánh A2b để tiết kiệm |
| `--a0` | file cross-fit của Stage 1 (mặc định file mới nhất trong `stage1/result/cache`) |

Kết quả ở `result/conv_<thời gian>/` (hoặc `--out`): `sessions.jsonl` (từng lượt, quỹ đạo thiện cảm, κ, điểm Big Five),
`directed_pairs.csv`, `report.md`, `manifest.json`. Báo cáo ghi số chiều a⁰ phải điền bù khi Stage 1 thiếu.

## Nhánh đánh giá có trong mã

Định nghĩa đầy đủ từng nhánh (đầu vào, có gọi LLM không, mỗi đối chiếu trả lời câu hỏi gì):
[README gốc, mục "Các nhánh so sánh"](../README.md#các-nhánh-so-sánh-của-stage-2-và-stage-3). Tóm tắt:

| Nhánh | Nội dung |
|---|---|
| A0 | a⁰ của Stage 1, dùng nguyên (mốc sàn, không LLM) |
| A1 | hồi quy logistic trên hồ sơ hai người, \|i − j\| và logit a⁰ (baseline hồ sơ mạnh, không LLM) |
| A2a / A2b | twin thẩm định một lần, không nói chuyện: chỉ biết mục public / thấy mọi mục có thể kể |
| A3 (A3-B, A3-Bx) | buổi hẹn mô phỏng; đặc trưng logit a⁰, logit a_T, dec và like cuối buổi |
| A4 | giả dược: đặc trưng hội thoại xáo trộn giữa các cặp cùng đợt |
| A3+A1 | A1 cộng đặc trưng hội thoại |

Cross-fit leave-one-wave-out, bootstrap theo người chọn. Thước đo: AUC, AUC trong từng người chọn, log-loss, Brier,
match AUC, sai số niềm tin về đối phương trước và sau buổi hẹn.

## Mã nguồn

```
src/twinconv/contract.py      Item, AnswerDist, Act, Ctx, giao diện Twin
src/twinconv/twin.py          PersonaTwin, gate, describe
src/twinconv/personality.py   Personality, load_bigfive_proxy, kappa, style_weight
src/twinconv/text.py          backstory, mô tả những gì đã biết về đối phương
src/twinconv/itembank.py      Speed Dating (qua bộ đọc Stage 1) -> ItemBank + PersonRecord, a⁰, tiên nghiệm quần thể
src/twinconv/llm.py           client cho mock / ollama / hf / openai: choice_probs, cache sqlite
src/twinconv/engine.py        niềm tin, chính sách lượt (có Big Five), cập nhật thiện cảm, một buổi hẹn
src/twinconv/readout.py       các nhánh, cross-fit, thước đo, bootstrap
experiments/run_conversation.py
tests/test_twinconv.py
```

## Chưa làm so với proposal

- Hệ số κ±, β±, β^δ, γ chưa ước lượng trên tập huấn luyện; đang dùng giá trị đặt trước trong `config/params.yaml`.
- Ngân sách tính theo số vòng, chưa theo số từ (500–650 từ cho 4 phút).
- Chưa có: các nhánh tái hiện bài liên quan (RW-*), giám khảo LLM (J0, J1), A3-omni, B0 / B-hist mạnh, trần phiếu,
  bậc thang ngoại hình V0/V1/V2 và các thước đo độ trung thực (lời kể, tự mâu thuẫn, bịa, lặp câu). Ghép đôi nằm ở `../stage3/`.
- Điểm Big Five chỉ có cho 48 người ở đợt 1–4, nên mọi kết quả Big Five hiện là thăm dò.
- `reports/make_architecture.py` và sơ đồ trong `reports/img/` của Stage 2 là kiến trúc cũ (hai bộ xử lý), giữ để
  tham khảo; sơ đồ hiện hành ở [../reports/architecture.html](../reports/architecture.html).
