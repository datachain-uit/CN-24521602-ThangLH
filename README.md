# KLTN – Phát hiện hoạt động phối hợp theo thời gian (Iannucci et al., 2026)

Mã nguồn tái lập và mở rộng bài báo *Detecting Coordinated Activities Through Temporal, Multiplex, and Collaborative Analysis* (ICWSM 2026): tái lập Bảng 2 trên dữ liệu mô phỏng (T6, T6b), khung đánh giá theo mốc trên DS2 và các chiến dịch Seckin (T7, T9, T12), biến thể P6 + VC, bộ sinh DS2-v2 (T13) và kiểm tra tệp thử Russia_5 (T11b).

## 1. Cài đặt

Python 3.13 (các lần chạy đã ghi dùng 3.13.15 trên Windows 11). Chạy tại thư mục gốc dự án:

```powershell
python -m venv .venv-kltn
.\.venv-kltn\Scripts\python.exe -m pip install -r requirements-dev.txt
```

| Tệp | Nội dung |
|---|---|
| `requirements.txt` | Thư viện chạy mã dự án |
| `requirements-dev.txt` | `requirements.txt` + mã tham chiếu của tác giả, ghim commit `bae7b15` (cần cho test và các script T6b, T7) |
| `requirements-lock-windows.txt` | Môi trường đầy đủ đã dùng cho các lần chạy trong `reports/` (Windows) |

Muốn tái lập đúng phiên bản thư viện của các lần chạy đã ghi, cài `requirements-lock-windows.txt` thay cho `requirements-dev.txt`.

## 2. Mã tham chiếu của tác giả

Mã gốc: <https://github.com/letiziaia/time-aware-collaboration>, ghim tại commit `bae7b15b9e29e2c00dde585c5eaf210c10092730` (MIT License).

**Cách 1 – cài như gói Python** (đủ cho test và phần lớn script). Đã có trong `requirements-dev.txt`:

```text
time-aware-collaboration @ git+https://github.com/letiziaia/time-aware-collaboration@bae7b15b9e29e2c00dde585c5eaf210c10092730
```

**Cách 2 – clone vào `references/`** (cần thêm cho `scripts/diagnose_t6b.py`, script này so mã đang import với bản clone và ghi `git rev-parse HEAD` của nó; cũng cần nếu muốn chạy test của tác giả). Đường dẫn khai báo ở `reference_dir` trong `configs/paths.json`:

```powershell
git clone https://github.com/letiziaia/time-aware-collaboration references/time-aware-collaboration
git -C references/time-aware-collaboration checkout bae7b15b9e29e2c00dde585c5eaf210c10092730
```

Thư mục `references/` không được đưa vào repo.

## 3. Dữ liệu

Thư mục `data/` bị `.gitignore` chặn và không có trong repo. Các đường dẫn dữ liệu và thư mục kết quả khai báo ở `configs/paths.json`:

| Khóa | Đường dẫn | Dùng cho |
|---|---|---|
| `seckin_dir` | `data/Seckin` | T7, T9, T11b, T12, P6 + VC |
| `pote_dir` | `data/Coordinated_Reply_Attacks_dataset` | T4 |
| `german_dir` | `data/CooRTweet_dataset` | T4 |
| `partitions_dir` | `data/partitions` | Phân hoạch lưu bằng `--save-partitions` |

T6, T6b và T13 dùng dữ liệu mô phỏng sinh trong mã, không cần `data/`.

## 4. Chạy test

```powershell
$env:PYTHONHASHSEED = '0'
.\.venv-kltn\Scripts\python.exe -m pytest -p no:cacheprovider tests
```

Test không cần `data/`. Các tệp `tests/test_t7.py` và `tests/test_delta_t.py` import `time_aware_collaboration`, nên phải cài `requirements-dev.txt` trước.

Chạy kèm test của tác giả (cần clone theo Cách 2 ở Mục 2):

```powershell
.\.venv-kltn\Scripts\python.exe -m pytest -p no:cacheprovider tests references/time-aware-collaboration/tests
```

## 5. Chạy lại các nhiệm vụ

Mọi lệnh chạy tại thư mục gốc dự án. Tham số mặc định (seed, chiến dịch, mốc, ngưỡng) đọc từ `configs/*.json`. Các script có `--output-dir` hoặc `--output-root` cho phép chạy thử ra thư mục khác mà không ghi đè `reports/`.

Khuyến nghị đặt trước khi chạy:

```powershell
$env:PYTHONHASHSEED = '0'
$env:TQDM_DISABLE = '1'
```

### 5.1. T6 – Tái lập Bảng 2 (Phụ lục B)

```powershell
.\.venv-kltn\Scripts\python.exe -m src.eval.reproduce_table2
```

Ra: `reports/t6_*.csv` (lưới β của ba mô phỏng, β tối ưu, Bảng 2 tái lập cho 7 cấu hình).

### 5.2. T6b – Phân phối 30 × 5 và chẩn đoán cấu hình 3

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_t6b_experiment            # thêm --pilot để chạy 1 data seed
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_t6b
.\.venv-kltn\Scripts\python.exe -m scripts.diagnose_t6b --output-dir reports/t6b/diagnostics-repeat
```

Cấu hình: `configs/t6b.json`. Ra: `reports/t6b/full/`, thư mục chẩn đoán do `--output-dir` chỉ định (dùng thư mục mới cho mỗi lần). `diagnose_t6b` cần clone mã tham chiếu theo Cách 2.

### 5.3. T7 – Khung đánh giá theo mốc (DS2, Iran_5, Catalonia)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_t7
```

Cấu hình: `configs/t7.json`. Ra: `reports/T7/t7_results.csv` (ghi nối, chạy tiếp theo khóa) và `reports/T7/run.json`. Tùy chọn: `--campaigns`, `--max-checkpoints`, `--seeds`, `--save-partitions`, `--output-dir`.

### 5.4. T9 – EDA và giao thức theo đợt cho 7 chiến dịch Seckin

Chạy notebook `notebooks/T9_EDA_Seckin.ipynb` từ kernel sạch. Cấu hình: `configs/t9.json`. Ra: `reports/T9_EDA_Seckin/`.

### 5.5. T12 – Giao thức đánh giá v3 trên kết quả T7

Cần `reports/T7/t7_results.csv` có sẵn (không chạy lại B0/B1).

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.t12_protocol_v3
.\.venv-kltn\Scripts\python.exe -m scripts.t12_tiebreak_checks
```

Cấu hình: `configs/t12.json`. Ra: `reports/T12/*.csv`, `run.json`, `run_tiebreak.json`.

### 5.6. P6 + VC – Biến thể P6 và VC (P5b)

Mỗi tiến trình chạy một nhóm chiến dịch và ghi shard riêng; lần chạy trong `reports/` dùng 3 tiến trình song song, mỗi tiến trình một luồng BLAS:

```powershell
$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'
.\.venv-kltn\Scripts\python.exe -m scripts.run_p6_vc --campaigns Catalonia --n-processes 3
.\.venv-kltn\Scripts\python.exe -m scripts.run_p6_vc --campaigns Thailand Spain Armenia --n-processes 3
.\.venv-kltn\Scripts\python.exe -m scripts.run_p6_vc --campaigns Iran_5 Ghana_Nigeria Bangladesh --n-processes 3
```

Ba lệnh chạy ở ba cửa sổ PowerShell riêng. Bị dừng giữa chừng thì chạy lại với `--resume`; `--check` chỉ đối chiếu khóa với shard. Sau khi cả ba xong:

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.analyze_p6_vc
```

Cấu hình: `configs/p6.json`, `configs/vc.json`. Ra: `reports/P6/`, `reports/VC/` (shard `results_<chiến dịch>.csv`, bảng tổng hợp, `run.json`). `run_p6_vc` từ chối chạy khi `src/`, `scripts/`, `configs/` hoặc `tests/` có thay đổi chưa commit hay tệp chưa track (`code_dirty`); `--allow-dirty` chỉ dùng được kèm `--output-root` khi chạy thử.

### 5.7. T13 – DS2-v2 (bộ sinh có ngụy trang)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_t13
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_t13
```

Cấu hình: `configs/t13.json` (30 data seed, kịch bản sim0–sim3; sim0 không có phối hợp). Lần chạy bị ngắt thì chạy lại cùng lệnh, dòng đã có được bỏ qua. Chọn phần chạy bằng `--parts table2 modes grid`.

Chạy thử khói 2 data seed, thư mục riêng (không commit, không dùng để chấm tiêu chí):

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_t13 --n-data-seeds 2 --output-dir reports/T13_smoke
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_t13 --input-dir reports/T13_smoke --n-data-seeds 2
```

Ra: `reports/T13/`

| Tệp | Nội dung |
|---|---|
| `t13_results.csv` | Một dòng mỗi thế giới × mode × p1_methods × mốc × phương pháp; F1* của TRIV là trung bình 20 hoán vị, `f1_seed42` để đối chiếu |
| `table2_v2.csv` | Bảng 2 v2, có `n_io_clusters` và `pattern_ok` |
| `t13_meta.csv` | Metadata thế giới và cơ chế lấy mẫu từng mode |
| `run.json` | Git hash, `code_dirty`, cấu hình, runtime theo phần, `invocations` (từng lần chạy `--parts`), `deviations` |
| `criteria.json` | S3a–c, H1, H1c |
| `summary/` | `table2_v2_vs_v1.csv`, `auc_by_mode.csv`, `models_by_mode_mark.csv`, `paired_diffs.csv`, `raised_shares.csv`, `shape_sensitivity.csv`, `leiden_check.csv`, `full_7d_dropped.csv`, `mark_collisions.csv`, `ds2_v2_mechanism.csv`, `ds2_v2_params.json` |

### 5.7b. W1-sim – S4 của giao thức cửa sổ cùng ngày trên DS2-v2 (Review-2026-12-05 §6.2, §6.3)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_w1_sim
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_w1_sim
```

Cấu hình: `configs/w1.json` (khóa `s4_w1`, tag `w1-v1`); thế giới và mode dùng đúng tham số `configs/t13.json` (30 data seed, `world_mean` = 8). Mỗi lượt là (kịch bản, mode, p1, ngày): sim0 ngày chỉ số 6 ở clean, seckin_u0 (S4(i)) và seckin_h0 (mô tả); sim1, sim2 ngày chỉ số 1 ở clean, p1 = on (S4(ii)) và p1 = off (báo kèm). Tại τend, mọi phương pháp chỉ nhận dữ liệu của chính ngày đó (DW1); B0/B1 Leiden seed 42–44, TRIV 5 điểm × 2 chiều (20 hoán vị), null hoán vị G 1.000 lần cho B1_chuan, B0_K2, B0_K3. Phân hoạch chỉ giữ trong bộ nhớ. Lần chạy bị ngắt thì chạy lại cùng lệnh.

Chạy thử khói (thư mục tạm ngoài `reports/`, không commit):

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_w1_sim --n-data-seeds 2 --output-dir <thư mục tạm>
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_w1_sim --input-dir <thư mục tạm>
```

Ra: `reports/W1/`

| Tệp | Nội dung |
|---|---|
| `w1_sim_per_seed.csv` | Một dòng mỗi lượt × data seed × phương pháp × Leiden seed: τend, n_io, n_ctrl, F1*, mức sàn, G, `g_null_mean`, NMI, số cụm, AUC (TRIV) |
| `w1_null_g.csv` | G quan sát, trung bình và p95 của null hoán vị, cờ vượt p95 (`dataset` = DS2-v2; W1-real ghi thêm dòng `real`) |
| `w1_s4.json` | S4(i), S4(ii), mô tả kèm (`i.descriptive.floor_check`) và `conclusion` (`proceed_w1_real`) |
| `run.json` | Chung cho W1, khóa `parts.w1_sim`: tag, commit, `code_dirty`, cấu hình, runtime theo lượt, `deviations` |

### 5.7c. W1-real – W1 trên Catalonia, Iran_5, Russia_5, Thailand, GOC và VC (Review-2026-12-05 §6.2, §6.3, §6.6)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_w1_real count
.\.venv-kltn\Scripts\python.exe -m scripts.run_w1_real estimate
.\.venv-kltn\Scripts\python.exe -m scripts.run_w1_real run --mark tau_end
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_w1_real
# thăm dò, chỉ khi SV đồng ý: run --mark tau_q50 rồi summarize_w1_real lại
```

Cấu hình: `configs/w1.json` (tag `w1-v1`). Luồng D′ dựng bằng `load_campaign` với `configs/t9c/paths.json` (thư mục của `data_source.stream_config`); VC là `vc_stream` với `k_c` của `configs/t9c/vc.json` (kiểm lại `k_c` = ceil(P90), lệch thì dừng). Đơn vị là ngày phủ c = 1 của đợt đạt; tại τ, mọi phương pháp chỉ nhận DW1(τ) (history = current = các hành động của chính ngày đó, t ≤ τ). B1_chuan (Leiden 42–44), B0_K2/K3, TRIV 5 điểm × 2 chiều (20 hoán vị, assert AUC `days_*` = 0,5); tại τend thêm null hoán vị G (1.000 lần), `ttd_hit`, tỷ lệ cạnh IO–control lớp hashtag. Ghi vào `reports/W1/` chỉ khi code sạch và HEAD có tag `w1-real-v1`. Lần chạy bị ngắt thì chạy lại cùng lệnh: đơn vị chạy tiếp là đợt, đợt dở dang bị xóa rồi chạy lại. `count` ghi khóa `f` của `w1_f_r3.json`; F không đạt thì ghi luôn R3 = "không áp dụng" và dừng (không chạy B1). `estimate` không ghi tệp.

Chạy khói (thư mục tạm ngoài `reports/`, không commit):

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_w1_real count --output-dir <thư mục tạm>
.\.venv-kltn\Scripts\python.exe -m scripts.run_w1_real run --mark tau_end --campaign Iran_5 --episodes <đợt> --output-dir <thư mục tạm>
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_w1_real --output-dir <thư mục tạm>
```

Ra: `reports/W1/`

| Tệp | Nội dung |
|---|---|
| `w1_valid_days.csv` | Mỗi (chiến dịch, giao thức, đợt, ngày phủ): τend, n_io, n_ctrl, số hành động, ngày hợp lệ, mức sàn |
| `w1_real_per_day.csv` | Mỗi (chiến dịch, giao thức, mốc, đợt, ngày, phương pháp, chiều, Leiden seed): F1*, mức sàn, G, null (g_null_mean, p95, vượt p95), NMI, số cụm, `ttd_hit`, AUC và F1 20 hoán vị (TRIV), β, tỷ lệ cạnh hashtag, `runtime_s`, `day_wall_s`; ngày không hợp lệ ghi `eligible = False`, chỉ số trống |
| `w1_real_per_episode.csv` | Theo đợt: `row_kind` = seed (theo Leiden seed, kèm null cấp đợt), seed_mean (B1/B0, trung bình 3 seed), triv (TRIV_LOCO_W1, TRIV_best); F1, G, mức sàn, `io_actions_valid_days`, TTD |
| `w1_loco_choice.csv` | (điểm, chiều) TRIV_LOCO-W1 theo chiến dịch × giao thức, số ngày của pool, lựa chọn trọng số đều theo chiến dịch (chỉ mô tả), lựa chọn v4 |
| `w1_compare.csv` | B1_chuan − TRIV_LOCO_W1 theo đợt (bootstrap 2.000, δ = 0,03), trọng số đều và `io_actions_valid_days`; cạnh hiệu v4 (q = 25%) |
| `w1_auc.csv` | AUC 5 điểm × 2 chiều trong W1 (trung vị, trung bình theo ngày và theo đợt), cạnh AUC v4 ở q = 25% |
| `w1_f_r3.json` | `f`, `r3`, `sensitivity`, `descriptive` (Thailand, null G, TTD, tỷ lệ cạnh hashtag, τq50), `conclusion` |
| `w1_null_g.csv` | Thêm dòng `dataset` = real (cấp ngày; cột `episode`, `day` ở cuối, trống ở dòng DS2-v2) |
| `run.json` | Khóa `parts.w1_real`: tag, commit, `code_dirty`, `k_c`, runtime, `sv_decisions_post_tag`, `deviations` |

### 5.7d. NULL – Null hoán vị nhãn của G cho S3b và H1(c) của T13 (Review-2026-12-05 §6.3, §4 QT17)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_null_t13
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_null_t13
```

Cấu hình: `configs/null.json` (tag `null-v1`, chốt trước khi tính); thế giới, mode, mốc và B0/B1 dùng đúng tham số `configs/t13.json` (tag `t13-v2b`, 30 data seed, `world_mean` = 8). Phân hoạch của T13 không được lưu nên B0_K2, B0_K3, B1_chuan (Leiden 42–44) được chạy lại ở các mốc: S3b = sim1–sim3, `day1`, `pre1440m`, `pre60m`, p1 = off (clean; seckin_h0 mô tả); H1(c) = sim0, `day7` (clean, seckin_u0; seckin_h0 mô tả) và `day3` (mô tả), p1 = on. Mỗi phân hoạch: G quan sát phải khớp F1* của dòng, rồi null hoán vị nhãn IO trong tập đánh giá 1.000 lần (`g_permutation_null` của `src/eval/w1.py`, seed 0). Seed hợp lệ = mốc eligible hoặc mốc pre_t0, như T13. Câu đọc S3b chỉ dùng B1_chuan, Leiden 42, clean: ô "trong dải" khi hơn 50% seed có G ≤ p95 của null (tối thiểu 20 seed), gộp cả 9 ô. S3b của T13 vẫn "không đạt". `summarize_null_t13` so từng dòng với `reports/T13/t13_results.csv` (tệp cục bộ); không tái lập được thì không ghi câu đọc. Phân hoạch chỉ giữ trong bộ nhớ. Lần chạy bị ngắt thì chạy lại cùng lệnh.

Chạy khói (thư mục tạm ngoài `reports/`, không commit):

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_null_t13 --n-data-seeds 2 --output-dir <thư mục tạm>
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_null_t13 --input-dir <thư mục tạm>
```

Ra: `reports/NULL/`

| Tệp | Nội dung |
|---|---|
| `null_t13_per_unit.csv` | Một dòng mỗi (scenario, mode, p1, mốc, data seed, phương pháp, Leiden seed): `role`, τ, `eligible`, `pre_t0`, n_io, n_ctrl, F1*, mức sàn, G quan sát, trung bình và p95 của null, `above_p95`, `in_band`, `g_excess`, mô tả cụm (cụm tốt nhất, số cụm ≥ 2, cụm đơn chứa IO), số hành động phối hợp trong D(τ) |
| `null_s3b_h1c.json` | `t13_reproduction`; `s3b` (9 ô, `eligible_only`, `cluster_content`, `reading`, báo kèm seckin_h0, Leiden 43–44, B0); `h1c` (mô tả, hiệu ghép G_excess cạnh hiệu G của T13, `floor_differs`); `b0_calibration` |
| `run.json` | Khóa `parts.null_t13`: tag, commit, `code_dirty`, interpreter, cấu hình, `config_t13_matches_tag`, runtime theo lượt, `deviations` |

### 5.7e. QT19 – Tổng hợp G vượt null (Review-2026-12-07 §3.1, §3.2, §4 QT19, §6.1, §6.4)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_qt19
```

Chỉ đọc kết quả đã commit (`reports/W1`, `reports/NULL`, `reports/T13/criteria.json`); không chạy lại B1, B0, TRIV hay null. G vượt null (G_excess) = G − trung bình G của null hoán vị nhãn; chỉ đọc so với 0; so các phương pháp bằng F1\*, vì trần 1 − G_null khác nhau giữa phương pháp và giữa ô; G thô và mức sàn báo kèm. Tham số bootstrap đọc từ `configs/w1.json` → `comparison` (2.000 lần, seed 42). S4(i) báo với cả G thô và G_excess; quy tắc đã chốt (`s4_w1.i`: mean < 0,10 HOẶC CI 95% chứa 0) là quy tắc một phía, `passes_locked_rule` áp đủ hai vế; các cờ khác chỉ mô tả. Không đổi kết luận S4(i), S4(ii), F, R3, S3b, H1(c). Script dừng nếu không tái lập được số của Review-2026-12-07 §3.1, §3.2 tới 3 chữ số, hoặc nếu SHA-256 tệp nguồn đổi.

Phạm vi null: `w1_null_g.csv` chỉ có sim0–sim2 (không có sim3); sim0 chỉ có p1 = on; B1_goc không có null (`null_available = false`). Gộp Leiden 42–44 trên DS2-v2 = trung vị trên mọi cặp (data seed, Leiden seed). Cột G vượt null của §3.2 được tái lập theo (ngày hợp lệ × Leiden 42–44); `qt19_w1_real.csv` ghi thêm theo ngày L42, theo đợt L42 và theo đợt (trung bình 3 seed).

Chạy khói: thêm `--output-dir <thư mục tạm>`.

Ra: `reports/QT19/`

| Tệp | Nội dung |
|---|---|
| `qt19_ds2_table.csv` | Bảng như §3.1 theo (scenario, mode, p1, phương pháp, nhóm Leiden): số seed, n_eval, n_io, n_ctrl, mức sàn, G thô, G null trung bình, G_excess, tỷ lệ > P95; `role = main` cho 5 dòng của §3.1 |
| `qt19_mode_diff.csv` | Hiệu ghép cặp theo data seed giữa mode (u0 − clean, h0 − clean) theo G thô, G_excess, mức sàn, Leiden 42/43/44; `role = main` cho S4(i) |
| `qt19_s4.json` | S4(i) (quy tắc nguyên văn, một phía, từng vế, hai metric, Leiden 43–44, số liệu vì sao G thô không so được); S4(ii) kèm G_excess; H1(c), S3b (B1 − B0_K2) đọc từ NULL; `w1_real_unit_sensitivity`; các chỗ G thô và G_excess khác chiều |
| `qt19_w1_real.csv` | Bảng như §3.2 theo (chiến dịch, giao thức, phương pháp): G thô, G null, G_excess theo 4 cách gộp, tỷ lệ > P95 theo đợt và theo ngày, hiệu B1 − TRIV_LOCO-W1, AUC khối lượng |
| `qt19_protocol_diff.csv` | Hiệu VC − GOC của B1 ghép cặp theo đợt (L42, pool) và theo ngày (L42, mô tả), G thô và G_excess; chỉ mô tả |
| `run.json` | Khóa `parts.qt19`: tag, commit, `code_dirty`, SHA-256 tệp nguồn trước/sau, cách gộp Leiden, null đợt, phạm vi null, `review_match`, `deviations` |

### 5.7f. NH22 – Đếm cặp Δt = 0 trong T13 (Review-2026-12-05 §4 NH22, §6.6)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.diagnose_nh22
```

Cấu hình: `configs/nh22.json`; thế giới, chế độ, lớp và mốc đọc từ `configs/t13.json` (tag `t13-v2b`). Script tái tạo luồng của T13, ghép cặp như B1 (`checkpoint_pairs`) rồi đếm cặp Δt = 0 theo lớp và nhãn; không chạy lại B1, β, Leiden, B0, TRIV hay null. Cần tệp cục bộ `reports/T13/t13_results.csv`; mốc tái tạo không khớp 100% thì dừng. "Trùng" giữa B1-gốc và B1-chuẩn chỉ là trùng chỉ số, vì T13 không lưu phân hoạch. Chẩn đoán mô tả, không có tiêu chí đạt/không đạt, không đổi kết luận của T13.

Chạy khói: thêm `--n-data-seeds 1 --output-dir <thư mục tạm>`.

Ra: `reports/NH22/`

| Tệp | Nội dung |
|---|---|
| `nh22_pairs_by_mark.csv` | Một dòng mỗi (kịch bản, chế độ, p1, data seed, mốc, lớp): số cặp, số cặp Δt = 0 (tổng và theo nhãn IO–IO, IO–control, control–control), số cạnh, số cạnh chỉ có Δt = 0, số cạnh có ít nhất một Δt = 0 |
| `nh22_identity.csv` | Một dòng mỗi mốc B1 đã chạy (Leiden 42): có cặp Δt = 0 hay không, `f1_identical`, `b1_identical` (10 chỉ số), `metrics_beta_identical` (thêm β), F1* và G của hai biến thể |
| `nh22_summary.csv` | Cột `table`: `scenario_mode`, `mode`, `mode_day7`, `mode_q25` (mốc eligible), `pre_t0_not_eligible`; tổng qua mốc có đếm lặp, số chính là trung vị theo mốc |
| `nh22.json` | Bảng chéo 2 × 2, `anomalies`, các mốc (clean, off) không trùng, ví dụ sim2/seckin_u0, kiểm tái tạo |
| `run.json` | Tag, commit, `code_dirty`, SHA-256 của `configs/t13.json` và `t13_results.csv`, runtime, `deviations` |

### 5.7g. QT20 – Đọc W1-real theo đợt (Review-2026-12-12 §3.3, §4 QT20, §6.2)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_qt20
```

Cấu hình: `configs/qt20.json` (tag `qt20-v1`). Chỉ đọc CSV đã commit trong `reports/W1` và `reports/QT19`; không chạy lại B1, B0, TRIV hay null. Quy tắc nằm ở `src/eval/episode_rule.py`: trung bình 3 Leiden seed theo ngày, trung bình các ngày hợp lệ theo đợt, rồi trung bình theo đợt với CI 95% bootstrap (2.000 lần, seed 42). "Vượt" khi cận dưới > 0, "dưới" khi cận trên < 0, còn lại "chưa kết luận"; chiến dịch dưới 5 đợt chỉ mô tả. AUC áp cùng quy tắc lên AUC − 0,5 (GVHD xác nhận ở review 08; không gắn tag qt20-v2). Kết quả theo ngày và theo trung vị đợt là độ nhạy.

B0 không dùng hành động nên dưới W1 hai giao thức GOC và VC cho cùng kết quả: 12 dòng B0 của ba chiến dịch chính chỉ là 6 ô. Khi báo cáo, ghi B0 một lần (6 ô) kèm chú thích "không phụ thuộc giao thức" và không đưa bản trùng vào họ Holm (kiểm bằng `tests/test_nh30.py`).

Chạy khói: thêm `--output-dir <thư mục tạm>`.

Ra: `reports/QT20/`

| Tệp | Nội dung |
|---|---|
| `qt20_w1_g_excess.csv` | Mỗi (chiến dịch, giao thức, phương pháp): mean, CI, kết luận theo đợt; trung vị, số đợt dương, tỷ lệ (đợt × seed) > P95, p sign-flip chính xác; độ nhạy theo ngày và theo trung vị |
| `qt20_w1_auc.csv` | Cùng mẫu cho AUC của 5 điểm TRIV × 2 chiều; `direction_role` ghi chiều do TRIV_LOCO-W1 chọn, chiều đối xứng, hoặc chưa chọn chiều trước |
| `qt20_summary.json` | Câu chính (W1 + VC), so sánh đơn vị (`unit_comparison`), `notes_for_review08`, `review_match` với §3.3 |
| `run.json` | Khóa `parts.qt20`: tag, commit, `code_dirty`, `config_matches_tag`, SHA-256 tệp nguồn trước/sau |

### 5.7h. NH23 – Sign-flip chính xác và Holm cho R1, R3 (Review-2026-12-12 §4 NH23, §6.4, §6.5)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_nh23
```

Cấu hình: `configs/nh23.json` (tag `nh23-v1`). Chỉ đọc CSV đã commit; không chạy lại mô hình. R3 (B1 − TRIV_LOCO_W1, W1, `tau_end`) lấy hiệu theo đợt từ `reports/W1/w1_real_per_episode.csv`; R1 (B1 − TRIV_days_history_high, v4, q = 25%) dựng lại `reports/T9c/B1/D1/d1_compare_q25.csv` bằng `run_d1.compare_table` như `run_b1_r5.py summarize`. Trước khi tính p, cổng kiểm gọi lại `protocol_v3.compare` trên hiệu vừa dựng và so với bảng đã commit (lệch > 1e-12 thì dừng). p = sign-flip chính xác hai phía trên đủ 2^n tổ hợp dấu; Holm trong từng họ 6 ô (3 chiến dịch chính × 2 giao thức; R1 và R3 là hai họ riêng); Thailand chỉ có p thô. Hàm dùng chung (cũng cho B2-run) nằm ở `src/eval/episode_rule.py`: `sign_flip_row`, `holm_adjust`, `add_holm`.

**p và p_holm chỉ báo kèm, không đổi verdict:** verdict vẫn theo CI bootstrap của `protocol_v3.compare`; ô mà hai cách lệch nhau được ghi là hạn chế (`disagreements`, `notes_for_review08`).

Chạy khói: thêm `--output-dir <thư mục tạm>`.

Ra: `reports/NH23/`

| Tệp | Nội dung |
|---|---|
| `nh23_r3_compare.csv` | Mọi cột, dòng của `reports/W1/w1_compare.csv`, thêm `n_neg, n_pos, n_zero, p, p_min, p_holm, holm_family, holm_m, holm_reject, agrees_with_verdict` (chỉ dòng trọng số đều) |
| `nh23_r1_compare_q25.csv` | Như trên cho `reports/T9c/B1/D1/d1_compare_q25.csv` (64 dòng, 4 chiến dịch, gồm Russia_5); ref khác R1 là các họ báo kèm |
| `nh23_episode_diff.csv` | Hiệu F1* theo đợt (`f1_m`, `f1_r`, `diff`) của mọi ô trọng số đều, để tái lập mọi p |
| `nh23_summary.json` | Bảng 6 ô R1, R3, các họ báo kèm, `disagreements`, `notes_for_review08`, `review_match` với §4 NH23, cổng kiểm, SHA-256 nguồn trước/sau |
| `run.json` | Khóa `parts.nh23`: tag, commit, `code_dirty`, `config_matches_tag`, SHA-256 tệp nguồn trước/sau |

### 5.7i. NH29 – Tỷ lệ ngày theo quy tắc lấy control ("bằng", "+10")

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_nh29
```

Chỉ đọc `reports/T9c/T9/p2_daily_coverage.csv` (8 chiến dịch), đối chiếu với `p2_daily_relationship.csv` và `p3_campaign_selection.csv` cùng thư mục. Với d = `ctrl_accounts` − `io_accounts` mỗi ngày: "bằng" là d = 0, "+10" là d đúng bằng 10. Số chính tính trên ngày có cả hai nhóm (`both_active`); báo kèm ngày được phủ (`covered_c1`). Script bổ sung cho `equal_share` của T9, không chạy lại notebook.

Chạy khói: thêm `--output-dir <thư mục tạm>`.

Ra: `reports/NH29/nh29_control_rule.csv` (16 dòng: 8 chiến dịch × 2 tập ngày) và `run.json`.

### 5.7j. P1-extra – Hai bảng bổ sung cho bài 1 (Review-2026-12-26 §3.2, §3.3, §6.4)

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.summarize_p1_extra
```

Chỉ đọc CSV đã commit, không chạy lại mô hình. Bản chuẩn hóa thêm sau khi đã thấy kết quả, chỉ dùng ở phụ lục.

Chạy khói: thêm `--output-dir <thư mục tạm>`.

Ra: `reports/P1_extra/p1_b1_vs_nofilter.csv` (F1* của B1 so với co-retweet không lọc, 12 ô), `p1_normalized_gain.csv` (G vượt null và bản chuẩn hóa của B1, TRIV_LOCO, 12 ô) và `run.json`.

### 5.7k. W1-ext, W1-drop, W1-sim mở rộng – Mở rộng giao thức cửa sổ cùng ngày

Cấu hình: `configs/w1_ext.json` (tag `w1-ext-v2`), `configs/w1_drop.json` (tag `w1-drop-v2`), `configs/w1_sim_ext.json` (tag `w1-sim-v3`); ba tag cùng một commit, khối `common` giống hệt nhau. Các tag `w1-ext-v1`, `w1-drop-v1`, `w1-sim-v2` đã được thay, không có lượt chính thức nào chạy từ đó. Họ Holm và cách đọc chốt trong config trước khi có kết quả.

- **W1-ext:** B1, B0, B2, TRIV ở Ghana_Nigeria, Bangladesh (có verdict), Spain, Armenia (chỉ mô tả).
- **W1-drop:** B1 bỏ từng lớp (`drop_hashtag`, `drop_retweet`, `drop_mention`, `drop_url`) và B1_goc (`goc`) ở Catalonia, Iran_5, Russia_5, Thailand.
- **W1-sim:** sim1, sim2 với control lấy theo ngày; sim3 ở ngày chỉ số 1, 3, 5.

Lượt chính thức chạy từ một `git worktree` tại tag; `<repo>` là repo chính, `<phần>` là thư mục làm việc ngoài repo:

```powershell
git worktree add --detach <worktree> w1-ext-v2
cd <worktree>
$env:KLTN_SECKIN_DIR = '<repo>\data\Seckin'; $env:PYTHONHASHSEED = '0'; $env:TQDM_DISABLE = '1'
$env:KLTN_MACHINE = 'may_sv'   # nhãn máy: may_sv hoặc may_khoa; gate và run từ chối khi thiếu
$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'
$py = '<repo>\.venv-kltn\Scripts\python.exe'
# trước tag: đếm ngày, đo giờ, cổng so với reports/W1
& $py scripts/run_w1_ext.py count
& $py scripts/run_w1_ext.py estimate
& $py scripts/run_w1_sim_ext.py estimate
& $py scripts/run_w1_sim_ext.py gate --work-dir <phần>
& $py scripts/run_w1_ext.py gate --work-dir <phần>
# 1. bản đủ lớp của bốn chiến dịch cũ (cổng G4), phải đạt trước các bước sau
& $py scripts/run_w1_ext.py run --campaign Catalonia Iran_5 Russia_5 Thailand --work-dir <phần>
# 2. W1-ext và W1-sim
& $py scripts/run_w1_ext.py run --campaign Ghana_Nigeria Bangladesh Spain Armenia --work-dir <phần>
& $py scripts/run_w1_ext.py merge --experiment ext --work-dir <phần> --output-dir <repo>\reports\W1_ext
& $py scripts/summarize_w1_ext.py --experiment ext --output-dir <repo>\reports\W1_ext
& $py scripts/run_w1_sim_ext.py run --work-dir <phần>
& $py scripts/run_w1_sim_ext.py merge --work-dir <phần> --output-dir <repo>\reports\W1_sim_ext
& $py scripts/summarize_w1_ext.py --experiment sim --output-dir <repo>\reports\W1_sim_ext
# 3. W1-drop: bỏ hashtag trước, rồi các biến thể còn lại
& $py scripts/run_w1_ext.py run --variant drop_hashtag --work-dir <phần>
& $py scripts/run_w1_ext.py merge --experiment drop --variant drop_hashtag --work-dir <phần> --output-dir <repo>\reports\W1_drop
& $py scripts/summarize_w1_ext.py --experiment drop --output-dir <repo>\reports\W1_drop
& $py scripts/run_w1_ext.py run --variant drop_retweet drop_mention drop_url goc --work-dir <phần>
& $py scripts/run_w1_ext.py merge --experiment drop --work-dir <phần> --output-dir <repo>\reports\W1_drop
& $py scripts/summarize_w1_ext.py --experiment drop --output-dir <repo>\reports\W1_drop
```

- **Chạy song song, chạy tiếp:** thêm `--campaign`, `--protocol` để chia tiến trình. Mỗi biến thể × chiến dịch × giao thức ghi một thư mục phần; bị ngắt thì gọi lại cùng lệnh, đơn vị chạy tiếp là đợt (mô phỏng: kịch bản × control × ngày × data seed).
- **Hai máy (W1-drop):** `drop_hashtag` chạy trên máy của SV, bốn biến thể còn lại trên máy của khoa, nơi tám phần `full` được chạy lại để làm cổng G4. Ghép bằng `merge --experiment drop --work-dir <phần máy SV> <phần máy khoa>`: mỗi thư mục có đủ tám phần `full` đạt G4, mỗi biến thể nằm trọn trong một thư mục và cùng môi trường với `full` ở đó. `run.json` ghi môi trường từng máy, máy của từng phần và môi trường của máy ghép. B1-score chỉ so trong cùng một máy.
- **Hai loại CI:** `_compare` và `_g_excess` có thêm `lo_t`, `hi_t`, `verdict_t`, `ci_dependent`, `n_same_sign`, `p_min`, `p_holm_min`. Verdict theo bootstrap; ô `ci_dependent` phụ thuộc loại CI, không dùng một mình làm bằng chứng. `*_reading.json` có `ci_check` ở mỗi dòng đọc.
- **Cổng:** G1, G2 (trước tag) và G4 so với `reports/W1`, lệch không quá 1e-9 kể cả β; G3 số ngày hợp lệ; G5 TRIV và B0 của từng đợt trùng `reports/W1` ở mọi cột trừ thời gian, gồm null của B0, rồi bị bỏ trước khi ghi; G6 mỗi ô mô phỏng có ít nhất 20 data seed hợp lệ. `run` và `merge` từ chối khi cây không sạch, tag không trỏ vào HEAD, hoặc các phần khác commit, config (hash JSON chuẩn hóa), `pair_store`, môi trường.
- **Cách lưu cặp (`common.pair_store`):** dữ liệu thật dùng `table` (như tag `w1-real-v1`), mô phỏng dùng `edges`. Hai cách cho cùng cặp và cùng cạnh, nhưng trọng số có thể lệch cỡ 1e-15, nên β có thể khác ở lớp có rất ít cạnh.

Ra (mỗi thư mục có `run.json`):

| Thư mục | Tệp chính |
|---|---|
| `reports/W1_ext/` | `w1_ext_per_day.csv`, `_per_episode`, `_null_g`, `_b2_per_unit`, `_b2_null_g`, `_b2_na_cells`, `_valid_days`, `_auc`, `_compare`, `_g_excess`, `w1_ext_reading.json` |
| `reports/W1_drop/` | `w1_drop_per_day.csv`, `_per_episode`, `_null_g`, `_compare`, `_g_excess`, `w1_drop_reading.json` |
| `reports/W1_sim_ext/` | `w1_sim_ext_per_seed.csv`, `_null_g`, `_compare`, `_g_excess`, `w1_sim_ext_reading.json` |

Cả ba có thêm `_b1_score`, `_recall`, `_recall_summary`: điểm theo bậc trên mạng đa lớp của B1 và recall của cụm tốt nhất theo mức hoạt động của IO. Hai bảng `_b1_score`, `_recall` của W1-ext gồm cả bốn chiến dịch cũ.

### 5.8. T11b – Kiểm tra độ phủ tệp thử Russia_5_part_1

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.t11b_pilot_russia5
```

Ra: `reports/T11/pilot_Russia_5_part_1.json` (chỉ thống kê tổng hợp, không có accountid hay nội dung bài đăng).

### 5.9. D2 – Recall cụm F1* theo số ngày hiện diện (Review-2026-11-28 §6.2)

B1-chuẩn seed 42 tại q = 25% cho Iran_5 và Catalonia, giao thức `main` (tái tạo P6 main) và `VC`. Chạy từ tag `d2-v1` với cây sạch, theo thứ tự trong `run_order` của `configs/d2.json`; có thể chạy từng phần, lệnh sau chạy tiếp theo khóa:

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_d2 --campaign Iran_5 --protocol main
.\.venv-kltn\Scripts\python.exe -m scripts.run_d2 --campaign Iran_5 --protocol VC
.\.venv-kltn\Scripts\python.exe -m scripts.run_d2 --campaign Catalonia --protocol VC
.\.venv-kltn\Scripts\python.exe -m scripts.run_d2 --campaign Catalonia --protocol main
.\.venv-kltn\Scripts\python.exe -m scripts.run_d2 --from-partitions        # chỉ tính lại số đo từ phân hoạch đã lưu
```

Phân hoạch (có accountid) ghi vào `data/partitions/d2/` (`partitions_dir` của `configs/paths.json`, đã bị `.gitignore` chặn, kiểm bằng `git check-ignore`), không commit. F1* tính lại phải khớp F1* seed 42 của `reports/P6/results_<c>.csv` (main) và `reports/VC/results_<c>.csv` (VC); lệch thì dừng. Script từ chối chạy khi `code_dirty` hoặc HEAD không có tag `d2-v1*`; `--deviation "lý do"` ghi sai lệch vào `run.json`.

Cấu hình: `configs/d2.json`. Ra `reports/D2/`: `d2_per_episode.csv`, `d2_r2.csv`, `d2_criteria.json`, `run.json` (không có accountid).

G-v4: G vượt null của B1 dưới v4 (Catalonia, Iran_5 từ phân hoạch D2, 1 Leiden seed; Russia_5 3 seed và seed 42), `scripts/run_g_v4.py` (`check`, `run`, `summarize`), cấu hình `configs/g_v4.json`, ra `reports/G_v4/` (tag `g-v4-v1`).

G-v4b: như G-v4 nhưng đủ Leiden seed 42, 43, 44 và thêm B0_K2, B0_K3, `scripts/run_g_v4b.py` (`check`, `run`, `summarize`), cấu hình `configs/g_v4b.json`, ra `reports/G_v4b/` (tag `g-v4-v2`). Phân hoạch seed 43, 44 ghi vào `data/partitions/g_v4b/` (có accountid, không commit). Chạy tiếp được: gọi lại cùng lệnh.

### 5.10. D1 – Điểm số ngày hiện diện trong P5 (Review 05 §6.2)

P5 với 5 điểm × 2 chiều (thêm `days_episode`, `days_history`) ở GOC và VC, 20 hoán vị bí danh, TRIV_LOCO-v4 và so sánh B1-chuẩn ở q = 25%. Không chạy lại B1: B1 đọc từ CSV đã commit theo `b1_sources`. Script từ chối chạy khi `code_dirty`, HEAD chưa có tag hoặc đã có `run.json` ở thư mục ra.

```powershell
.\.venv-kltn\Scripts\python.exe -m scripts.run_d1 --preflight     # 3 điểm cũ + kiểm tra tái lập, không ghi tệp
.\.venv-kltn\Scripts\python.exe -m scripts.run_d1
```

Cấu hình: `configs/d1.json`. Ra `reports/D1/`: `d1_p5_presence.csv`, `d1_p5_summary.csv`, `d1_loco_v4_choice.csv`, `d1_compare_q25.csv`, `d1_auc_q25.csv`, `run.json`. `--config-dir configs/t9c` dùng bộ config T9c (Mục 5.11).

### 5.11. T9c – Russia_5 (15 phần) qua pipeline T9 (Review-2026-11-28 §6.1, §6.4, §6.6)

Mọi kết quả 8 chiến dịch nằm ở `reports/T9c/`, config ở `configs/t9c/` (chép từ config cũ, chỉ đổi thư mục ra và thêm Russia_5). Không sửa `configs/{p6,vc,t7,d1}.json` hay `reports/T9_EDA_Seckin/`, `reports/VC/`, `reports/P6/`, `reports/D1/`. Không tham số nào thì mọi script và notebook chạy như cũ. Chạy thật từ tag `t9c-*` với cây sạch; `run_t9c` từ chối nếu không có tag, trừ khi dùng `--output-root` ngoài `reports/` để chạy thử.

```powershell
$env:PYTHONHASHSEED = '0'; $env:TQDM_DISABLE = '1'
# Bước 0: đủ phần 1…15, manifest sha256, đối chiếu part_1 với pilot T11b
.\.venv-kltn\Scripts\python.exe -m scripts.run_t9c manifest
# Bước 3: T9 (P1–P5, ô P6 tắt bằng run_p6 = false) cho 8 chiến dịch; bản notebook đã chạy ghi ra thư mục tạm, không commit
$env:KLTN_CONFIG_DIR = 'configs/t9c'
.\.venv-kltn\Scripts\jupyter-nbconvert.exe --to notebook --execute notebooks/T9_EDA_Seckin.ipynb --output-dir $env:TEMP --ExecutePreprocessor.timeout=-1
Remove-Item Env:KLTN_CONFIG_DIR
.\.venv-kltn\Scripts\python.exe -m scripts.run_t9c t9-check
# Bước 4: K_c, K của Russia_5 do script ghi vào configs/t9c (không ghi tay); commit, tag t9c-k, rồi kiểm từ tag (phải pass, kết quả vào run.json)
.\.venv-kltn\Scripts\python.exe -m scripts.run_t9c k --write
.\.venv-kltn\Scripts\python.exe -m scripts.run_t9c k --verify
# Bước 5: P5/TRIV GOC + VC (không B1), LOCO, D1
.\.venv-kltn\Scripts\python.exe -m scripts.run_p6_vc --config-dir configs/t9c --no-b1 --campaigns Catalonia Ghana_Nigeria Iran_5 Spain Thailand Armenia Bangladesh Russia_5
.\.venv-kltn\Scripts\python.exe -m scripts.analyze_p6_vc --config-dir configs/t9c --p5-only
.\.venv-kltn\Scripts\python.exe -m scripts.run_d1 --config-dir configs/t9c
.\.venv-kltn\Scripts\python.exe -m scripts.run_t9c vc-check
.\.venv-kltn\Scripts\python.exe -m scripts.run_t9c loco
.\.venv-kltn\Scripts\python.exe -m scripts.run_t9c summary
# Bước 6 (chỉ khi Russia_5 vào tập chính): ước tính giờ CPU của B1/P6
.\.venv-kltn\Scripts\python.exe -m scripts.run_t9c estimate
```

- Notebook T9 đọc `KLTN_CONFIG_DIR`. Khi biến này có giá trị, `t9_output_dir` phải nằm dưới `reports/T9c/`, vì ô đầu xóa CSV, PNG và `run.json` cũ. `configs/t9c/t9.json` có `campaigns`, `run_p6: false` và `expected_parts` (Russia_5 phải đủ phần 1…15, kiểm cả trong `load_campaign`).
- `run_p6_vc --no-b1` chỉ dùng kèm `--config-dir`: không job P6, không B1 ở VC, chỉ P5 và TRIV; `run.json` ghi `no_b1 = true`.
- `run_d1 --config-dir configs/t9c`: mốc và P5 đọc từ `reports/T9c/`; B1 và `vc_compare_q25.csv` đọc từ `reports/VC`, `reports/P6` theo `b1_inputs` của `configs/t9c/d1.json`.
- `p4b_p5_summary.csv` 8 chiến dịch có CI bootstrap của Spain và Thailand khác bản 7 chiến dịch, vì `aggregate_episodes` dùng một RNG chung theo thứ tự chữ cái. `t9-check` tính lại trên đúng 7 chiến dịch cũ và so từng byte. Số chính thức của 7 chiến dịch cũ lấy từ `reports/T9_EDA_Seckin/`.

Ra `reports/T9c/`: `manifest_russia5.json`, `T9/`, `VC/`, `D1/`, `presence_table.csv`, `russia5_criteria.csv`, `loco_7_vs_8.csv`, `compare_7_vs_8_q25.csv`, `russia5_summary.json`, `runtime_estimate.csv` (nếu có Bước 6), `run.json` (git, tag, `code_dirty`, sha256 config theo từng bước, `deviations`). Chỉ số tổng hợp (CC BY-NC-ND), không accountid; `tests/test_t9c.py` kiểm điều này.

### 5.11b. B1-R5 – B1-chuẩn GOC và VC trên Russia_5, q = 25% (Review-2026-12-05 §6.1, §6.6; Review-2026-12-07 §6.1, §6.2; null G theo §6.3, QT17)

Chỉ B1-chuẩn (Leiden 42–44) của Russia_5 ở q = 25%. GOC = job P6 biến thể `main` (nguồn `p6_main` của D1, như Thailand), VC = `B1_chuan` của job VC. Không P6 nào khác, không B1-gốc, không chạy lại P5/TRIV. Config ở `configs/t9c_b1/` (chép `configs/t9c/`; khóa khác ghi ở `b1_r5.diff_vs_t9c` của `d1.json`). K_c = 13, K = 3 được assert trùng `configs/t9c/` tại tag `t9c-k`. Lượt chính thức chạy từ tag `b1-r5-v1*` với cây sạch: mọi đợt trừ GOC 16, 24 chạy local; GOC 16, 24 chạy trên Kaggle theo đủ 8 điều kiện của Review-2026-12-07 §6.2 (điều kiện 8 không đạt: hai đợt này vượt 70% RAM trống của máy 16 GB).

```powershell
$env:PYTHONHASHSEED = '0'
$py = '.\.venv-kltn\Scripts\python.exe'
& $py -m scripts.run_b1_r5 crosscheck --shard-dir D:\Cpp\b1r5_shards\local --host-label local       # so với tests/fixtures/b1r5_crosshost_ref.json
& $py -m scripts.run_b1_r5 run --protocol GOC --exclude-episodes 16 24 --shard-dir D:\Cpp\b1r5_shards\local --host-label local
& $py -m scripts.run_b1_r5 run --protocol VC --shard-dir D:\Cpp\b1r5_shards\local --host-label local
# Kaggle (GOC 16, 24): kaggle-extract → kaggle-pack → (Kaggle: MODE=crosscheck rồi MODE=run) → kaggle-local → kaggle-crosscheck → kaggle-import → kaggle-manifest
& $py -m scripts.run_b1_r5 merge --from D:\Cpp\b1r5_shards\local
& $py -m scripts.run_b1_r5 merge --from D:\Cpp\b1r5_shards\kaggle
& $py -m scripts.run_b1_r5 summarize
& $py -m scripts.run_b1_r5 verify
```

- **Lưu cặp (điều kiện 8: chỉ đổi cách lưu).** `checkpoint_pairs` trả `EdgePairs`: cặp gom theo cạnh (thứ tự dòng trong cạnh giữ nguyên), mỗi cặp chỉ Δt và n_users (int32); trọng số cạnh float64 cộng bù Kahan theo khối cạnh bằng cùng `groupby().sum()` của pandas (nhãn giảm dần + dòng giả để pandas dùng nhánh Kahan). Trên các mốc đã so, β, đồ thị, Leiden trùng từng bit bản bảng cặp (không đúng với mọi lớp: xem `pair_store` ở 5.7k): `tests/test_b1_r5.py` (so với Kahan viết tay) và `tests/fixtures/b1r5_equivalence.json` (37 mốc dữ liệu thật: Catalonia, Iran_5 mọi mốc P6 main q = 25%, Russia_5 GOC/VC 12–13; F1* trùng `reports/P6/results_<c>.csv`). Bộ nhớ còn lại theo số cạnh duy nhất (`memory_model`, `pair_counts.json`).
- **Tùy chọn của `run_p6_vc`** (mặc định tắt; kế hoạch khóa và `config_hash` mặc định không đổi, test so với bản ở tag `null-v1.1`): `--only P6|VC`; khóa `b1_only` của `vc.json` (chỉ kèm `--config-dir`, không cùng `--no-b1`); `main(..., partition_fn=...)`; `KLTN_SECKIN_DIR` ghi đè thư mục parquet (không vào `config_hash`).
- **Shard.** `run` ghi vào `--shard-dir` ngoài `reports/` (`shard.json`: máy, CPU, RAM, Python, gói, đường dẫn dữ liệu thật). Mỗi (giao thức, đợt) là một lượt `run_p6_vc --resume`, ghi ngay từng dòng (fsync); bảo vệ bộ nhớ dừng trước khi ghép cặp nếu dự kiến vượt 70% RAM trống. `merge` từ chối khi khác tag/commit/`config_hash`, trùng khóa, có accountid hoặc thiếu crosscheck đạt.
- **Kaggle (Review-2026-12-07 §6.2).** `kaggle-extract` (máy SV): sự kiện B1 của D(τ24) (⊇ D(τ16), D(τ13)) chỉ gồm `user`, `t_min`, `action_type`, `content`, kèm bảng nút có cờ theo đợt và `marks.json`; assert D(τ16) ⊆ D(τ24) và sự kiện cắt tại mỗi τ trùng `build_events`. Bí danh giữ thứ tự `<thứ hạng>_<HMAC-SHA256>` cho tài khoản và mọi ID nội dung; khóa ở `D:\Cpp\secrets\b1r5_hmac.key` (ngoài repo); không bảng ánh xạ, không nhãn. `kaggle-pack`: tệp trích, mã ở tag (`git archive`), wheel đúng phiên bản local, `b1_r5_kaggle.py`, `upload_manifest.json`; ghi `reports/T9c/B1/kaggle_manifest.json`. Trên Kaggle (Internet OFF), `scripts/kaggle/b1_r5_kaggle.py` assert không có mạng, kiểm sha256, cài wheel offline trong venv và assert phiên bản, chạy Kahan self-check, rồi chỉ dựng đồ thị, chọn β và Leiden (GOC 13 kiểm chéo; MODE = run thêm GOC 16, 24). `kaggle-local` + `kaggle-crosscheck`: Kaggle ↔ local trên cùng tệp băm (β, trọng số cạnh, F1* ≤ 1e-9) và bản băm ↔ ID gốc trên máy SV. `kaggle-import` ánh xạ ngược, tính F1*, mức sàn, G, null; `kaggle-manifest` ghi môi trường, thời gian, RAM đỉnh, thời điểm tải lên và xóa (cần ảnh); `kaggle-cleanup-check` in việc phải xóa. Phân hoạch (bí danh hay ID gốc) chỉ ở ngoài repo, không commit.
- **Null G.** Callback trong cùng lượt chạy B1 (và `kaggle-import`) ghi `r5_null_g.csv`, gồm B1-chuẩn và B0_K2/K3 (`random_partition` của T7, cùng seed), dùng `null_stats` của NULL (1.000 hoán vị, seed 0).
- **`summarize`.** Dùng P5 đã commit `reports/T9c/D1/d1_p5_presence.csv` (trùng commit `fc473f8`) và gọi nguyên trạng `loco_tables`, `b1_tables`, `compare_table` của `run_d1`. Từ chối khi thiếu đơn vị (không ra kết luận); dừng nếu lệch: (a) 3 chiến dịch cũ trùng `reports/D1/d1_compare_q25.csv` và bản T9c; (b) LOCO Russia_5 trùng `loco_7_vs_8.csv`; (c) n ≥ 5; (d) cột mốc B1 trùng `reports/T9c/VC/results_Russia_5.csv`; (e) f1_star null = B1.
- **Không dùng nữa (2026-12-09):** `plan-split`, `pack-inputs`, `check-inputs`, `kaggle_inputs.json`, `requirements-b1r5.lock.txt` và bản script Kaggle cũ (tải parquet gốc, clone/pip online).

Ra `reports/T9c/B1/`: `P6/`, `VC/` (`results_Russia_5.csv`), `r5_null_g.csv`, `shards/<nhãn>/` (`shard.json`, `crosscheck_<nhãn>.json`, `run.json`, `run.log`), `D1/` (`d1_compare_q25.csv`, `d1_loco_v4_choice.csv`, `run.json`), `r5_summary.json`, `kaggle_manifest.json`. Không accountid, không bí danh, không phân hoạch; `verify` quét mọi tệp.

## 6. Cấu trúc mã nguồn

```text
configs/     cấu hình từng nhiệm vụ và paths.json
notebooks/   EDA (T4, T8, T9)
scripts/     điểm chạy của từng nhiệm vụ
src/
├── simulation/  synthetic.py (DS2), synthetic_v2.py (DS2-v2)
├── graph/       time_aware.py (Eq. 2), b2_filters.py (bộ lọc co-retweet của B2; biến thể nofilter (b2-v4))
├── community/   modularity.py, leiden.py
└── eval/        metrics.py, reproduce_table2.py, t7_checkpoints.py, seckin_protocol.py, protocol_v3.py, p6_variants.py, presence.py, d2_presence_tiers.py, t9c.py, w1.py, w1_extras.py (B1-score, recall theo mức hoạt động, cổng, ghép phần của W1-ext, W1-drop, W1-sim), episode_rule.py (quy tắc đọc theo đợt, sign-flip, Holm)
tests/       pytest
reports/     kết quả đã chạy
```

## 7. Lưu ý về mức độ tái lập

Bảng 2 là bản tái dựng dựa trên nội dung công bố, chưa được xác nhận là tái lập chính xác. Seed ngẫu nhiên, lịch sự kiện trong các đợt hoạt động và cách ánh xạ hành động vào layer không được bài báo quy định đầy đủ; các lựa chọn trong mã là giả định triển khai.

## 8. Tài liệu tham khảo

Iannucci, L., Muratore, E., Matakos, A., & Kivelä, M. (2026). *Detecting Coordinated Activities Through Temporal, Multiplex, and Collaborative Analysis.* ICWSM 2026. <https://arxiv.org/abs/2512.19677>
