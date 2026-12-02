# Stage 3: ghép đôi 1-1 trong từng đợt (`twinmatch`)

> Chạy mọi lệnh từ `stage3/`. Đọc dữ liệu thật qua bộ đọc của `../stage1/`, a⁰ và r từ cache cross-fit của Stage 1,
> và (tuỳ chọn) điểm các nhánh từ một lần chạy của `../stage2/`.

Mỗi đợt Columbia là một thị trường hai phía (nam, nữ). Stage 3 nhận dự báo P(dec) hai chiều của mọi cặp đã gặp
nhau, ghép 1-1, rồi chấm kết quả ghép bằng sở thích thật của từng người (proposal mục 4.5 và 5.5).

## Thuật toán ([src/twinmatch/match.py](src/twinmatch/match.py))

| Phương pháp | Đầu vào | Cách làm |
|---|---|---|
| `hungarian` | P(match) | Ghép trọng số cực đại (Kuhn 1955); cặp có P(match) < τ để trống |
| `da_men`, `da_women` | P(dec) của mỗi người theo hướng của họ | Chấp nhận trì hoãn (Gale & Shapley 1962), nam đề nghị / nữ đề nghị; một người chỉ đưa vào danh sách đối phương có P(dec) ≥ θ |

P(match) của cặp (i, j) = Φ₂(Φ⁻¹ P(dec i→j), Φ⁻¹ P(dec j→i); r), với r của Stage 1 theo từng đợt. Với a⁰ công thức
này cho đúng m⁰ của Stage 1 (có test kiểm). τ = 0,10 và θ = 0 (danh sách đầy đủ) nằm ở mục `matching` của
`config/params.yaml`; đây là giá trị mặc định, chưa chỉnh.

## Chấm bằng sở thích thật

- Một người **chấp nhận** đối phương khi đã nói có (`dec` = 1), và **xếp hạng** các đối phương theo mức thích
  (`like`) chấm sau buổi hẹn.
- **Cặp chặn**: hai người không được ghép với nhau, cả hai đã nói có với nhau, và mỗi người thích người kia hơn người
  được ghép (hoặc đang không được ghép). Báo cáo số cặp chặn và tỉ lệ người nằm trong ít nhất một cặp chặn.
- **Match thật**: cặp được ghép mà ngoài đời cả hai đã nói có. **Phúc lợi**: tổng mức thích hai chiều của các cặp được
  ghép, chia theo số người; tách theo hai phía (nam trừ nữ). **Thứ hạng**: vị trí của người được ghép trong danh sách
  mức thích của mỗi người (1 = thích nhất).
- **Mốc**: `oracle` = cùng thuật toán chạy trên sở thích thật (Hungarian oracle tối đa số match thật rồi mức thích);
  `random` = trung bình các ghép ngẫu nhiên đủ số cặp. Cột `random->oracle` = phần khoảng cách ngẫu nhiên → oracle
  Hungarian mà phương pháp lấp được (0 = ngẫu nhiên, 1 = oracle).
- **Đối chiếu** (H6): chênh lệch tổng số cặp chặn và số match thật giữa hai nguồn dự báo, khoảng tin cậy 95% bằng
  lấy mẫu lại theo đợt: A3+A1 so với A1, mỗi nhánh so với A0, A0 so với ngẫu nhiên.

## Chạy

```powershell
python -m pytest
```

```powershell
python experiments/run_matching.py
```

```powershell
python experiments/run_matching.py --stage2 ../stage2/result/pilot_qwen3b --mode own
```

| Tuỳ chọn | Giá trị |
|---|---|
| `--a0` | file cross-fit của Stage 1 (mặc định file mới nhất trong `stage1/result/cache`) |
| `--stage2`, `--mode` | thư mục một lần chạy Stage 2 và chế độ Big Five (`none`, `own`, `shuffled`); điểm các nhánh A0–A4, A3+A1 được tính lại (cross-fit) từ `directed_pairs.csv`, và mọi nguồn chạy trên cùng tập cặp |
| `--tau`, `--theta` | ghi đè `matching.tau`, `matching.theta` |
| `--random`, `--bootstrap`, `--seed` | số ghép ngẫu nhiên mỗi đợt, số lần lấy mẫu lại, hạt giống |

Kết quả ở `result/match_<thời gian>/` (hoặc `--out`): `per_wave.csv`, `summary.csv`, `matchings.csv`, `report.md`,
`manifest.json`.

## Kết quả hiện có

Chỉ dùng a⁰ của Stage 1 (`result/a0_all_waves/`), 21 đợt, 268 cặp được ghép mỗi phương pháp:

| Nguồn | Phương pháp | Match thật | Cặp chặn | Người trong cặp chặn | random→oracle (match) |
|---|---|---|---|---|---|
| A0 | Hungarian | 54 | 238 | 47% | 0,05 |
| A0 | Chấp nhận trì hoãn | 55 | 230 | 45% | 0,06 |
| Ngẫu nhiên | | 45,5 | 251 | 48% | 0 |
| Oracle | Hungarian | 204 | 52 | 14% | 1 |

Ghép từ hồ sơ hơn ngẫu nhiên khoảng 9 match thật và ít hơn 13–21 cặp chặn, nhưng khoảng tin cậy theo đợt còn chứa
0, và mới lấp được khoảng 6% khoảng cách tới oracle. Hai phía đề nghị cho cùng một kết quả vì a⁰ xếp hạng gần như
chung cho mọi người (hiệu ứng "dễ được chọn" của SRRM), nên ghép ổn định gần như duy nhất. Kết quả với Stage 2 cần
chạy LLM thật trên các thị trường đủ lớn; `result/dry_mock_own/` chỉ kiểm đường chạy (LLM giả, 13 cặp).

## Mã nguồn

```
src/twinmatch/match.py     hungarian, deferred_acceptance (da_men, da_women), random_matching, oracle, evaluate
src/twinmatch/market.py    sở thích thật (dec, like), a0 và r của Stage 1, điểm các nhánh Stage 2, P(match), thị trường mỗi đợt
experiments/run_matching.py
tests/test_matching.py     ổn định của chấp nhận trì hoãn, ngưỡng τ, đếm cặp chặn, P(match) = m0 của Stage 1
```

## Chưa làm

- τ, θ chưa chọn trên tập huấn luyện; chưa có phân tích độ nhạy theo τ, θ.
- Ghép 1-n và ghép nhóm theo bối cảnh chỉ làm sau cổng G1 (proposal mục 7).
