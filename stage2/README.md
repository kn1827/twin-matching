# Stage 2: buổi hẹn mô phỏng giữa hai twin (`twinconv`)

> Chạy mọi lệnh từ `stage2/`. Dữ liệu và a⁰ lấy qua `../stage1/` (file `../data/speed_dating/columbia_speed_dating.csv`).

Mỗi người có một twin. Twin không làm giám khảo mà đóng vai một người tham gia speed dating: lúc gặp chỉ biết những
gì nhìn thấy được về đối phương và những gì đã có trước buổi hẹn đó trong cùng đêm, trao đổi 6 vòng (≈ buổi hẹn
4 phút), sau mỗi vòng cho biết thiện cảm. Điểm sáu khía cạnh của phiếu Columbia không hỏi LLM mà được **tính** từ thiện
cảm, suy luận về đối phương và trọng số chính người đó đã đặt.

## Đầu vào ([src/twinconv/history.py](src/twinconv/history.py))

| Nguồn | Twin của i được biết | Khi nào |
|---|---|---|
| Hồ sơ của i | mọi câu trả lời trước sự kiện (backstory, giá trị thật thắng) | luôn |
| Hồ sơ của j | mục public: tuổi, chủng tộc, ngành | lúc ngồi xuống |
| Điểm tự chấm của j | `attr3_1`…`amb3_1` (trước sự kiện) | luôn |
| | `attr3_s`…`amb3_s` (giữa sự kiện) thay cho bản trên | buổi hẹn sau điểm giữa (`order` > `round`/2) và j có trả lời |
| Lịch sử chấm của i | số buổi, trung bình, độ phân tán của 6 khía cạnh và `like` i đã chấm | chỉ các buổi có `order` nhỏ hơn buổi hiện tại |
| Trọng số của i | `attr1_1`…`shar1_1`, chuẩn hoá tổng = 1 | luôn (trước sự kiện) |

**Không rò rỉ**: không gì đo tại hoặc sau buổi hẹn hiện tại được dùng; điểm i chấm j ở buổi này chỉ là nhãn. Twin
được nói về lịch sử bằng một câu ("Earlier tonight you met 3 other people; on average you rated them …"), điểm tự chấm
của j vào niềm tin như mục đã biết từ đầu (không bị kể lại). Hằng số quần thể của thuật toán khía cạnh (ρ, trung bình,
độ lệch chuẩn) chỉ ước lượng trên các đợt khác (đợt đang chạy bị bỏ ra).

## Twin ([src/twinconv/twin.py](src/twinconv/twin.py))

`PersonaTwin`: LLM mở prompt bằng hồ sơ trước buổi hẹn của chính người đó. Không LoRA, không steering, không bộ nhớ.
Mọi câu trả lời là một phân phối đọc từ xác suất các lựa chọn (`llm.choice_probs`).

- **Giá trị thật thắng**: mục người thật đã trả lời trả đúng giá trị đó (`source = observed`), không gọi LLM.
- **Cổng thông tin** (`gate`): về đối phương twin chỉ thấy mục public, điểm tự chấm và mục đã nghe; không bao giờ thấy
  rating, `dec` hay `match` của buổi hẹn.
- Hai twin không đọc hồ sơ của nhau; thứ duy nhất đi qua giữa hai bên là các `Act` (GREET, ASK, ANSWER, DISCLOSE,
  DISCUSS) trong kênh hội thoại.

## Buổi hẹn ([src/twinconv/engine.py](src/twinconv/engine.py))

- 6 vòng, mỗi vòng mỗi bên nói một lượt. Niềm tin Gaussian về hồ sơ đối phương (hiệp phương sai quần thể), cập nhật
  mỗi khi nghe một mục.
- Chính sách lượt (`penetration`) chọn mục giảm bất định nhiều nhất trong tầng đang mở; tầng sâu hơn mở khi thiện cảm
  không giảm (Social Penetration). `random` và `twin` (twin tự chọn trong 8 ứng viên) là ablation.
- Vòng 0 (chưa nói gì) và sau mỗi vòng, twin trả `like` (1–10) và P(dec). Thiện cảm ở thang logit, neo a⁰:
  l_t = l_{t−1} + κ (logit P_t(dec) − l_{t−1}), κ⁺ = 0,25 khi tăng, κ⁻ = 0,35 khi giảm (`config/params.yaml`).

## Điểm 6 khía cạnh: thuật toán

Sau mỗi vòng t, với khía cạnh a ∈ {attr, sinc, intel, fun, amb, shar} (`AspectModel.scores`):

1. **Suy luận** q⁰_a (đơn vị độ lệch chuẩn): ρ_a · z(điểm tự chấm của j) cho attr…amb; ρ_shar · z(độ giống sở thích
   giữa i và niềm tin hiện tại của twin về sở thích của j) cho shar. ρ_a là tương quan giữa bằng chứng đó và điểm
   người ta thật sự chấm (đã trừ trung bình của người chấm), ước lượng trên các đợt khác, chặn về [0, 1].
2. **Thiện cảm** z_t = (logit a_t − trung bình logit a⁰) / độ lệch chuẩn logit a⁰.
3. **Trọng số**: q là vectơ gần q⁰ nhất sao cho Σ_a w_a q_a = z_t, với w là trọng số của chính i:
   q = q⁰ + w (z_t − w·q⁰) / ‖w‖². Trọng số đều thì mọi khía cạnh dịch như nhau; người đặt 50 điểm cho attr thì khi
   thích đối phương hơn, điểm attr tăng nhiều nhất.
4. **Thang của chính người đó**: s_a = μ_a + σ_a q_a, (μ, σ) là thói quen chấm của i từ các buổi trước, co về quần
   thể với trọng số 3 buổi, chặn trong [0, 10].

## Đầu ra và các nhánh ([src/twinconv/readout.py](src/twinconv/readout.py))

- **AUC theo vòng**: AUC của a_t với `dec` cho t = 0…6, khoảng tin cậy bootstrap theo người chọn; vòng có AUC cao nhất
  là vòng tối ưu (vòng 0 = a⁰). Kèm AUC của chính P(dec) twin trả ở từng vòng.
- **AUC từng khía cạnh**: điểm s_a,t so với nhãn "i chấm j trên khía cạnh a cao hơn trung bình của chính i"; cột t6 là
  buổi hẹn 4 phút cố định.
- **AUC tổng của Stage 2** = AUC của a_6 (nhánh A3).

| Nhánh | Đầu vào | Gọi LLM |
|---|---|---|
| A0 | a⁰ của Stage 1, dùng nguyên | Không |
| A1 | hồi quy logistic trên logit a⁰ + đầu vào lịch sử (thói quen chấm, điểm tự chấm của j, trọng số), cross-fit leave-one-wave-out (5 fold theo người chọn khi < 3 đợt) | Không |
| A2 | P(dec) twin trả ở vòng 0, cùng đầu vào, chưa nói chuyện | Có |
| A3 | a_6, thiện cảm sau 6 vòng | Có |

A0, A2, A3 đọc thẳng, không khớp gì. Đối chiếu (bootstrap theo người chọn): A3 − A0, A3 − A1, A3 − A2.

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

Kết quả ở `result/conv_<thời gian>/` (hoặc `--out`): `sessions.jsonl` (từng lượt, quỹ đạo thiện cảm, điểm khía cạnh
mỗi vòng), `directed_pairs.csv` (một dòng mỗi chiều: đầu vào lịch sử, nhãn, a_t, P(dec)_t, like_t, s_a,t), `report.md`,
`manifest.json`. Stage 3 đọc `directed_pairs.csv` (`--stage2`).

## Mã nguồn

```
src/twinconv/contract.py      Item, AnswerDist, Act, Ctx (có dòng lịch sử), giao diện Twin
src/twinconv/twin.py          PersonaTwin, gate
src/twinconv/text.py          backstory, mô tả những gì đã biết về đối phương
src/twinconv/itembank.py      Speed Dating (qua bộ đọc Stage 1) -> ItemBank + PersonRecord, a⁰, đầu vào lịch sử
src/twinconv/history.py       đầu vào lịch sử không rò rỉ, nhãn khía cạnh, Calib, AspectModel
src/twinconv/llm.py           client cho mock / ollama / hf / openai: choice_probs, cache sqlite
src/twinconv/engine.py        niềm tin, chính sách lượt, cập nhật thiện cảm, điểm khía cạnh mỗi vòng, một buổi hẹn
src/twinconv/readout.py       A0–A3, AUC theo vòng / khía cạnh, cross-fit, bootstrap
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
