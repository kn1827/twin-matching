# Stage 2: buổi hẹn mô phỏng giữa hai twin (`twinconv`)

> Chạy mọi lệnh từ `stage2/`. Dữ liệu và a⁰ lấy qua `../stage1/` (file `../data/speed_dating/columbia_speed_dating.csv`).

Mỗi người có một twin. Twin không làm giám khảo và **không tự quyết**: nó đóng vai một người tham gia speed dating,
lúc gặp chỉ biết những gì nhìn thấy được về đối phương và những gì đã có trước buổi hẹn đó trong cùng đêm, trao đổi
6 vòng (≈ buổi hẹn 4 phút). Twin **nói theo điểm tự chấm** của chính người đó (không nói ra con số) và sau mỗi vòng
**chấm đối phương** trên 6 khía cạnh của phiếu Columbia dựa vào cách đối phương thể hiện trong cả cuộc hội thoại. Twin
không trả `like`, không trả có/không; quyết định do **thuật toán trọng số** đưa ra từ 6 khía cạnh đó.

## Đầu vào ([src/twinconv/history.py](src/twinconv/history.py))

| Nguồn | Ai dùng | Khi nào |
|---|---|---|
| Hồ sơ của i | twin của i: mọi câu trả lời trước sự kiện (backstory, giá trị thật thắng) | luôn |
| Điểm tự chấm của i (`attr3_1`…`amb3_1`) | twin của i: cách nói chuyện (mục `style`, không bao giờ nói ra) | luôn |
| Hồ sơ của j | twin của i: mục public (tuổi, chủng tộc, ngành) | lúc ngồi xuống |
| Lịch sử chấm của i | twin của i (một câu) và thuật toán: số buổi, trung bình, độ phân tán của 6 khía cạnh và `like` i đã chấm | chỉ các buổi có `order` nhỏ hơn buổi hiện tại |
| Điểm tự chấm của j | **chỉ thuật toán** (A1): `attr3_1`…, thay bằng `attr3_s`… sau điểm giữa (`order` > `round`/2) nếu j có trả lời | luôn |
| Trọng số của i | thuật toán: `attr1_1`…`shar1_1`, chuẩn hoá tổng = 1; engine dùng để mở tầng | luôn (trước sự kiện) |

**Không rò rỉ**: không gì đo tại hoặc sau buổi hẹn hiện tại vào twin hay vào đặc trưng; điểm i chấm j ở buổi này chỉ là
nhãn (và là dữ liệu huấn luyện của thuật toán trên **các đợt khác**). Twin của i không bao giờ được đưa điểm tự chấm
của j: j thể hiện chúng qua lời nói, i chỉ cảm nhận được qua hội thoại.

## Twin ([src/twinconv/twin.py](src/twinconv/twin.py))

`PersonaTwin`: LLM mở prompt bằng hồ sơ trước buổi hẹn của chính người đó. Không LoRA, không steering, không bộ nhớ.
Mọi phán đoán là một phân phối đọc từ xác suất các lựa chọn (`llm.choice_probs`).

- **Nói** (`say`): engine định nội dung của lượt (giá trị thật trước buổi hẹn); twin diễn đạt nó bằng lời của mình,
  1–2 câu, theo dòng phong cách "How you see yourself, out of 10: attractive 7, sincere 9, … Let this show in how you
  talk; never state these numbers." (`style`). Mọi lượt, kể cả GREET và ANSWER, đi qua `say`.
- **Chấm** (`appraise`): vòng 0 (chưa nói gì) và sau mỗi vòng, 6 câu "From the conversation so far, how attractive /
  sincere / intelligent / fun / ambitious does your date seem (1-10)?" và "… share interests"; prompt có dòng lịch sử
  của mình, những gì đã biết về đối phương và **toàn bộ hội thoại từ đầu** (không chỉ vòng trước). Điểm = kỳ vọng 1–10.
- **Giá trị thật thắng**: mục người thật đã trả lời trả đúng giá trị đó (`source = observed`), không gọi LLM.
- **Cổng thông tin** (`gate`): về đối phương twin chỉ thấy mục public và mục đã nghe; không bao giờ thấy điểm tự chấm
  (`style`), mục appraisal, rating, `dec` hay `match` của đối phương.
- Hai twin không đọc hồ sơ của nhau; thứ duy nhất đi qua giữa hai bên là các `Act` (GREET, ASK, ANSWER, DISCLOSE,
  DISCUSS) trong kênh hội thoại, kèm lời twin nói.

## Buổi hẹn ([src/twinconv/engine.py](src/twinconv/engine.py))

- 6 vòng, mỗi vòng mỗi bên nói một lượt. Niềm tin Gaussian về hồ sơ đối phương (hiệp phương sai quần thể), cập nhật
  mỗi khi nghe một mục. Mục `style` và `appraisal` không bao giờ là chủ đề.
- Chính sách lượt (`penetration`) chọn mục giảm bất định nhiều nhất trong tầng đang mở; tầng sâu hơn mở khi tổng có
  trọng số w·s_t (w: trọng số của chính người đó) không thấp hơn ở vòng 0 (Social Penetration). `random` và `twin`
  (twin tự chọn trong 8 ứng viên) là ablation.

## Thuật toán quyết định ([src/twinconv/readout.py](src/twinconv/readout.py))

Với mỗi đợt đang chạy, hồi quy logistic khớp trên **các cặp thật của mọi đợt khác** (21 đợt Columbia):

- **base**: logit a⁰ + đầu vào lịch sử (thói quen chấm, điểm tự chấm của j, trọng số);
- **khía cạnh**: z_a = (điểm khía cạnh a − μ_a) / σ_a trên thang của chính người chọn ((μ, σ) là thói quen chấm từ các
  buổi trước, co về quần thể với trọng số 3 buổi, `history.habit`), và w_a · z_a.

Lúc khớp, z_a là điểm người thật đã chấm; lúc dự đoán, thay bằng điểm twin chấm sau vòng t. Không tham số nào khớp
trên đợt đang chấm.

## Đầu ra và các nhánh

- **AUC theo vòng**: AUC của thuật toán với điểm twin sau vòng t, t = 0…6, khoảng tin cậy bootstrap theo người chọn;
  vòng có AUC cao nhất là vòng tối ưu.
- **AUC từng khía cạnh**: điểm twin chấm s_a,t so với nhãn "i chấm j trên khía cạnh a cao hơn trung bình của chính i";
  cột t6 là buổi hẹn 4 phút cố định.
- **AUC tổng của Stage 2** = A3.

| Nhánh | Đầu vào | Gọi LLM |
|---|---|---|
| A0 | a⁰ của Stage 1, dùng nguyên | Không |
| A1 | thuật toán, chỉ phần base (không khía cạnh) | Không |
| A2 | thuật toán với điểm twin chấm ở vòng 0 (chưa nói gì) | Có |
| A3 | thuật toán với điểm twin chấm sau 6 vòng | Có |
| ceiling | thuật toán với điểm người thật đã chấm (người cảm nhận hoàn hảo) | Không |

Đối chiếu (bootstrap theo người chọn): A3 − A0, A3 − A1, A3 − A2, ceiling − A3. Khảo sát trên dữ liệu sẵn có (không
LLM, mô phỏng twin cảm nhận với độ chính xác ρ): chỉ lịch sử ≈ 0,70 AUC, ρ = 0,3 → 0,75, ρ = 0,5 → 0,78, ceiling 0,82;
hội thoại có ích khi ρ vượt khoảng 0,15.

**Kết quả không cần LLM** (`experiments/history_baseline.py`, 8.368 cặp có hướng, 21 đợt): A0 AUC 0,566, A1 0,599;
A1 − A0 = +0,033 [0,013; 0,053], log-loss −0,007 [−0,013; −0,001]. AUC trong từng người chọn lại giảm (0,535 so với
0,564): lịch sử chủ yếu cho biết người chọn dễ dãi đến đâu, chưa cho biết họ thích ai hơn. 6,7% số dòng là buổi đầu
tiên trong đêm (chưa có lịch sử).

## Chạy

```powershell
pip install -e ".[dev]"            # thêm ".[hf]" cho --llm hf:...
```

```powershell
python -m pytest
```

```powershell
python experiments/run_conversation.py --llm mock --waves 1,2,3,4 --max-dyads 25
```

```powershell
python experiments/run_conversation.py --llm ollama:qwen2.5:3b --waves 1,2,3,4 --max-dyads 25
```

```powershell
python experiments/history_baseline.py
```

| Tuỳ chọn | Giá trị |
|---|---|
| `--llm` | `mock` (băm, không phải LLM, chỉ kiểm đường chạy), `ollama:<model>`, `hf:<model>`, `openai:<model>` (TWINCONV_LLM_BASE_URL, TWINCONV_LLM_API_KEY / OPENAI_API_KEY; không ghi key vào file) |
| `--policy` | `penetration` (mặc định), `random`, `twin` |
| `--rounds` | số vòng (mặc định `session.rounds_T` = 6) |
| `--waves`, `--max-dyads` | đợt cần chạy (mặc định `all`), số buổi hẹn mỗi đợt (0 = tất cả) |
| `--a0` | file cross-fit của Stage 1 (mặc định file mới nhất trong `stage1/result/cache`) |

Kết quả ở `result/conv_<thời gian>/` (hoặc `--out`): `sessions.jsonl` (từng lượt với lời twin nói, điểm khía cạnh
mỗi vòng), `directed_pairs.csv` (một dòng mỗi chiều: đầu vào lịch sử, nhãn, điểm thật r_a, điểm twin s_a,t, P(dec) của
các nhánh `p_A0` … `p_A3`, `p_A3_t<t>`, `p_ceiling`), `report.md`, `manifest.json`. Mỗi buổi hẹn ≈ 110 lần gọi LLM
(84 lần chấm, ≈ 25 câu nói). Stage 3 đọc `directed_pairs.csv` (`--stage2`).

## Mã nguồn

```
src/twinconv/contract.py      Item, AnswerDist, Act, Ctx (có dòng lịch sử), giao diện Twin
src/twinconv/twin.py          PersonaTwin (say, appraise), gate, style
src/twinconv/text.py          backstory, mô tả những gì đã biết về đối phương
src/twinconv/itembank.py      Speed Dating (qua bộ đọc Stage 1) -> ItemBank + PersonRecord, a⁰, đầu vào lịch sử
src/twinconv/history.py       đầu vào lịch sử không rò rỉ, nhãn khía cạnh, thói quen chấm (habit)
src/twinconv/llm.py           client cho mock / ollama / hf / openai: choice_probs, generate, cache sqlite
src/twinconv/engine.py        niềm tin, chính sách lượt, twin chấm 6 khía cạnh mỗi vòng, một buổi hẹn
src/twinconv/readout.py       thuật toán quyết định, A0–A3 + ceiling, AUC theo vòng / khía cạnh, bootstrap
experiments/run_conversation.py, experiments/history_baseline.py
tests/test_twinconv.py
```

## Chưa làm

- Chưa chạy với LLM thật sau khi bỏ Big Five; mới chạy `mock` (đợt 1–4, 100 buổi hẹn) để kiểm đường chạy.
- κ⁺, κ⁻ và hệ số co (3 buổi) là giá trị đặt trước, chưa ước lượng.
- Ngân sách tính theo số vòng, chưa theo số từ.
- Điểm hồ sơ cập nhật qua từng buổi (trung bình điểm tự chấm và điểm người khác chấm) là hướng tiếp theo, chưa code.
- `reports/make_architecture.py` và sơ đồ trong `reports/img/` của Stage 2 là kiến trúc cũ, giữ để tham khảo; sơ đồ
  hiện hành ở [../reports/architecture.html](../reports/architecture.html).
