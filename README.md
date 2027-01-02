# KLTN – Phát hiện hoạt động phối hợp theo thời gian (Iannucci et al., 2026)

## 1. Giới thiệu

Mã nguồn tái lập và mở rộng bài báo *Detecting Coordinated Activities Through Temporal, Multiplex, and Collaborative Analysis*:

- Tái lập Bảng 2 trên dữ liệu mô phỏng (T6, T6b); bộ sinh DS2-v2 có ngụy trang (T13).
- Đánh giá theo mốc trên DS2 và các chiến dịch Seckin (T7, T9, T12, T9c); các biến thể P6, VC; đối thủ B2 dùng co-retweet.
- Giao thức cửa sổ cùng ngày W1 trên dữ liệu thật và mô phỏng (W1-real, W1-sim) và phần mở rộng (W1-ext, W1-drop, W1-sim mở rộng).

Mọi kết quả chính thức chạy trên Ubuntu 24.04, Python 3.13.14, bằng các tệp Slurm trong `jobs/`. Lệnh chạy tại thư mục gốc của repo.

## 2. Cài đặt

```bash
uv venv --python 3.13.14 ~/.venv/kltn
source ~/.venv/kltn/bin/activate
uv pip install -r requirements-lock-linux.txt
```

| Tệp | Nội dung |
|---|---|
| `requirements.txt` | Thư viện chạy mã dự án |
| `requirements-dev.txt` | `requirements.txt` + mã tham chiếu của tác giả, ghim commit `bae7b15` (cần cho test và các script T6b, T7) |
| `requirements-lock-linux.txt` | Môi trường đầy đủ của `reports/` hiện tại (Linux) |
| `requirements-lock-windows.txt` | Môi trường đầy đủ của máy viết mã và của bản số liệu ở tag `reports-win-v1` (Windows) |

Windows (chỉ để viết mã và chạy test): cài `requirements-lock-windows.txt`, thay `python` bằng `.\.venv-kltn\Scripts\python.exe`.

## 3. Mã tham chiếu của tác giả

Mã gốc: <https://github.com/letiziaia/time-aware-collaboration>, ghim tại commit `bae7b15b9e29e2c00dde585c5eaf210c10092730` (MIT License).

- **Cách 1 – cài như gói Python.** Đủ cho test và phần lớn script. Đã có trong `requirements-dev.txt` và hai tệp lock.
- **Cách 2 – clone vào `references/`.** Cần thêm cho `scripts/diagnose_t6b.py` (script so mã đang import với bản clone) và để chạy test của tác giả. Đường dẫn khai báo ở `reference_dir` trong `configs/paths.json`; `references/` không được đưa vào repo.

```bash
# Cách 1
uv pip install "time-aware-collaboration @ git+https://github.com/letiziaia/time-aware-collaboration@bae7b15b9e29e2c00dde585c5eaf210c10092730"
# Cách 2
git clone https://github.com/letiziaia/time-aware-collaboration references/time-aware-collaboration
git -C references/time-aware-collaboration checkout bae7b15b9e29e2c00dde585c5eaf210c10092730
```

## 4. Dữ liệu

Thư mục `data/` bị `.gitignore` chặn và không có trong repo; T6, T6b, T13, NULL, NH22 và W1-sim dùng dữ liệu mô phỏng sinh trong mã nên không cần thư mục này. Đường dẫn dữ liệu và thư mục kết quả khai báo ở `configs/paths.json`:

| Khóa | Đường dẫn | Dùng cho |
|---|---|---|
| `seckin_dir` | `data/Seckin` | Mọi nhiệm vụ trên chiến dịch Seckin |
| `pote_dir` | `data/Coordinated_Reply_Attacks_dataset` | T4 |
| `german_dir` | `data/CooRTweet_dataset` | T4 |
| `partitions_dir` | `data/partitions` | Phân hoạch của D2, G-v4b và của `--save-partitions` |

- Biến `KLTN_SECKIN_DIR` ghi đè thư mục Seckin ở phần lớn script; `jobs/env.sh` đặt biến này. T7, T9c, T11b và notebook T9 vẫn đọc `data/Seckin`, nên hai đường phải là một thư mục.
- `configs/data_khoa_v1.json` ghi tên, số byte và SHA256 của 32 tệp parquet (8 chiến dịch); `scripts/env_lock.py` băm lại và so với tệp này.

## 5. Chạy test

```bash
PYTHONHASHSEED=0 python -m pytest -p no:cacheprovider tests
# kèm test của tác giả (cần Cách 2, Mục 3)
PYTHONHASHSEED=0 python -m pytest -p no:cacheprovider tests references/time-aware-collaboration/tests
```

Đã nạp `jobs/env.sh` thì thêm `env -u KLTN_SECKIN_DIR` trước lệnh, nếu không 2 test trượt. Test không cần `data/`, nhưng cần gói mã tham chiếu (Cách 1, Mục 3).

## 6. Chạy chính thức

### 6.1. Chuẩn bị thư mục chạy

`jobs/env.sh`, `jobs/gui_chuoi.sh` và các tệp `.sbatch` trỏ cứng vào `~/data/kltn/run-v1`: thư mục chạy phải mang tên này, nếu không thì phải sửa các tệp đó. Đã có `run-v1` cũ thì đổi chỗ trước bằng `git worktree move`. Tag được chọn phải trùng mã với `RUN_TAG` trong `src/eval/w1_extras.py`, hiện là `env-khoa-v1`.

**a, b, c.** Lấy commit và tag mới, tạo thư mục chạy tại tag, tạo liên kết dữ liệu:

```bash
tag=env-khoa-v1   # thay bằng tag cần chạy
cd ~/data/kltn/repo
git fetch --tags
git worktree add --detach ~/data/kltn/run-v1 "$tag"
cd ~/data/kltn/run-v1
mkdir data && ln -s ~/data/kltn/Seckin data/Seckin
```

**d. Chỉ khi chạy lại toàn bộ:** chuyển kết quả cũ ra ngoài, giữ lại `T4_EDA_Pote_German`, `T8_EDA_Seckin`, `T11`.

```bash
old=~/data/kltn/reports-cu-$(date +%Y%m%d-%H%M) && mkdir "$old"
find reports -mindepth 1 -maxdepth 1 ! -name T4_EDA_Pote_German ! -name T8_EDA_Seckin ! -name T11 -exec mv -t "$old" {} +
commit=$(git rev-parse --short=12 HEAD)
for d in marks w1_run r5; do if [ -e ~/data/kltn/$d/$commit ]; then mv ~/data/kltn/$d/$commit "$old/$d"; fi; done
```

- Lý do: T7, T13, NULL, W1-real, W1-sim chạy tiếp theo khóa nên sẽ giữ dòng cũ; P6, VC, D1, NH22 từ chối chạy khi đã có kết quả của lượt khác. Vòng `for` chuyển tệp dấu và phần dở của chính commit này (nếu có), vì bước đã có dấu sẽ bị bỏ qua.
- Khi chỉ chạy thí nghiệm mới (SIM-vol, W1-VM, R5-goc) thì **không** chuyển: các script này đọc bảng trong `reports/` để kiểm cổng và so sánh.

**e.** Nạp môi trường rồi kiểm môi trường và dữ liệu trên đúng máy chạy. Phải in đủ hai dòng "Đúng môi trường đã chốt" và "Đúng dữ liệu đã chốt":

```bash
source jobs/env.sh
srun --job-name=kltn-env --nodelist="$(sed -n 's/^#SBATCH --nodelist=//p' jobs/dau.sbatch)" --cpus-per-task=2 --mem=16G python scripts/env_lock.py
```

### 6.2. Gửi chuỗi job

```bash
bash ~/data/kltn/run-v1/jobs/gui_chuoi.sh   # gửi chín job theo đúng thứ tự phụ thuộc
```

| Job | Nội dung | Chờ job |
|---|---|---|
| `dau` | T9 (7 và 8 chiến dịch), kiểm T9c, cổng 1 (hai lượt Iran_5 trùng tuyệt đối), P5/TRIV của T9c | |
| `p6` | P6, VC của 7 chiến dịch | `dau` |
| `w1a` | W1-sim, cổng G2, W1-real, W1-sim mở rộng, bản đủ lớp của W1-ext (cổng G4) | `dau` |
| `t7` | T7, T12 | `dau` |
| `t13` | T6, T6b, T13, NULL, NH22 | `dau` |
| `r5` | B1-R5 (GOC, VC) | `dau` |
| `noi` | D1, T9c, gộp B1-R5, tổng hợp W1, B2 | năm job trên |
| `w1b` | W1-ext, W1-drop, gộp và tổng hợp ba thí nghiệm W1 mới | `noi` |
| `tonghop` | D2, QT19, QT20, G-v4, G-v4b, NH23, NH29, P1-extra | `noi` |

- **Giới hạn hàng đợi.** Hàng đợi nhận tối đa 8 job cho một tài khoản, nên job thứ chín (`tonghop`) có thể bị từ chối. Khi hàng đợi có chỗ, gửi bù từ `jobs/`: `sbatch --dependency=afterok:<mã job noi> tonghop.sbatch`.
- **Điều kiện chạy, khóa môi trường.** `src`, `scripts`, `configs`, `tests` và notebook T9 phải sạch và trùng `RUN_TAG` (`require_official()` trong `src/eval/w1_extras.py`). HEAD được có thêm commit chỉ chứa kết quả. Tag riêng trong từng config chỉ là nhãn. `jobs/` khác tag thì chỉ cảnh báo. Đầu mỗi job, `scripts/env_lock.py` so CPU, glibc, Python, mọi gói, biến luồng với `configs/env_khoa_v1.json` và băm lại dữ liệu; khác một điểm thì dừng.
- **Gửi lại.** Mỗi bước xong thì `jobs/env.sh` ghi một tệp dấu theo commit; gửi lại job thì bỏ qua các bước đã có dấu. Log ở `~/data/kltn/logs`.
- **Chạy lại đúng tag `env-khoa-v1`.** `jobs/noi.sbatch` ở tag này dừng ở bước tổng hợp W1-sim; lấy bản đã sửa trước khi gửi: `git checkout ed48863 -- jobs/noi.sbatch`.

### 6.3. So với bản cũ

`reports/` là bản sinh tại tag `env-khoa-v1`; bản sinh trên Windows ở tag `reports-win-v1`. β chọn bằng tối ưu trên hàm bậc thang nên chỉ trùng tuyệt đối trong cùng một môi trường:

```bash
python scripts/compare_env.py tables --new reports --old <reports cũ>     # reports/env_compare.csv
python scripts/compare_env.py verdicts --new reports --old <reports cũ>   # reports/env_verdicts.csv
```

- Dòng T7 của `env_compare.csv` ghi TRƯỢT vì bảng mới có thêm ba cột; `env_compare_t7.csv` so lại T7 trên 24 cột chung và đạt.
- Ngoại lệ trong `reports/`, giữ từ các lượt trước vì không nằm trong chuỗi job: `T4_EDA_Pote_German/`, `T8_EDA_Seckin/`, `T11/`, `t6b/diagnostics-2026-11-18/`, `B2/b2_runtime_estimate.csv`, manifest và ảnh Kaggle trong `T9c/B1/`. Ba mục cuối bị chuyển đi ở bước 6.1d; chạy xong thì lấy lại bằng `git restore`.

## 7. Bảng nhiệm vụ

Chạy từng phần thì nạp `source jobs/env.sh` trước. Tham số mặc định đọc từ `configs/*.json`. Nhiều script có `--output-dir` hoặc `--output-root` để chạy thử mà không ghi đè `reports/`. Lệnh đầy đủ, đầu ra, cổng kiểm và hạn chế: [CHI_TIET.md](CHI_TIET.md).

| Mã | Lệnh chính (`python -m …`) | Cấu hình | Kết quả | Job | Chi tiết |
|---|---|---|---|---|---|
| T6 | `src.eval.reproduce_table2` | trong mã | `reports/t6_*.csv` | `t13` | [5.1](CHI_TIET.md#51-t6--tái-lập-bảng-2-phụ-lục-b) |
| T6b | `scripts.run_t6b_experiment`, `scripts.summarize_t6b` | `configs/t6b.json` | `reports/t6b/` | `t13` | [5.2](CHI_TIET.md#52-t6b--phân-phối-30--5-và-chẩn-đoán-cấu-hình-3) |
| T7 | `scripts.run_t7` | `configs/t7.json` | `reports/T7/` | `t7` | [5.3](CHI_TIET.md#53-t7--khung-đánh-giá-theo-mốc-ds2-iran_5-catalonia) |
| T9 | notebook `notebooks/T9_EDA_Seckin.ipynb` | `configs/t9.json` | `reports/T9_EDA_Seckin/` | `dau` | [5.4](CHI_TIET.md#54-t9--eda-và-giao-thức-theo-đợt-cho-7-chiến-dịch-seckin) |
| T12 | `scripts.t12_protocol_v3`, `scripts.t12_tiebreak_checks` | `configs/t12.json` | `reports/T12/` | `t7` | [5.5](CHI_TIET.md#55-t12--giao-thức-đánh-giá-v3-trên-kết-quả-t7) |
| P6, VC | `scripts.run_p6_vc`, `scripts.analyze_p6_vc` | `configs/p6.json`, `configs/vc.json` | `reports/P6/`, `reports/VC/` | `p6`, `noi` | [5.6](CHI_TIET.md#56-p6--vc--biến-thể-p6-và-vc-p5b) |
| T13 | `scripts.run_t13`, `scripts.summarize_t13` | `configs/t13.json` | `reports/T13/` | `t13` | [5.7](CHI_TIET.md#57-t13--ds2-v2-bộ-sinh-có-ngụy-trang) |
| W1-sim | `scripts.run_w1_sim`, `scripts.summarize_w1_sim` | `configs/w1.json` | `reports/W1/` | `w1a`, `noi` | [5.7b](CHI_TIET.md#57b-w1-sim--s4-của-giao-thức-cửa-sổ-cùng-ngày-trên-ds2-v2-review-2026-12-05-62-63) |
| W1-real | `scripts.run_w1_real`, `scripts.summarize_w1_real` | `configs/w1.json` | `reports/W1/` | `w1a`, `noi` | [5.7c](CHI_TIET.md#57c-w1-real--w1-trên-catalonia-iran_5-russia_5-thailand-goc-và-vc-review-2026-12-05-62-63-66) |
| NULL | `scripts.run_null_t13`, `scripts.summarize_null_t13` | `configs/null.json` | `reports/NULL/` | `t13` | [5.7d](CHI_TIET.md#57d-null--null-hoán-vị-nhãn-của-g-cho-s3b-và-h1c-của-t13-review-2026-12-05-63-4-qt17) |
| QT19 | `scripts.summarize_qt19` | `configs/w1.json` | `reports/QT19/` | `tonghop` | [5.7e](CHI_TIET.md#57e-qt19--tổng-hợp-g-vượt-null-review-2026-12-07-31-32-4-qt19-61-64) |
| NH22 | `scripts.diagnose_nh22` | `configs/nh22.json` | `reports/NH22/` | `t13` | [5.7f](CHI_TIET.md#57f-nh22--đếm-cặp-δt--0-trong-t13-review-2026-12-05-4-nh22-66) |
| QT20 | `scripts.summarize_qt20` | `configs/qt20.json` | `reports/QT20/` | `tonghop` | [5.7g](CHI_TIET.md#57g-qt20--đọc-w1-real-theo-đợt-review-2026-12-12-33-4-qt20-62) |
| NH23 | `scripts.summarize_nh23` | `configs/nh23.json` | `reports/NH23/` | `tonghop` | [5.7h](CHI_TIET.md#57h-nh23--sign-flip-chính-xác-và-holm-cho-r1-r3-review-2026-12-12-4-nh23-64-65) |
| NH29 | `scripts.summarize_nh29` | không có | `reports/NH29/` | `tonghop` | [5.7i](CHI_TIET.md#57i-nh29--tỷ-lệ-ngày-theo-quy-tắc-lấy-control-bằng-10) |
| P1-extra | `scripts.summarize_p1_extra` | không có | `reports/P1_extra/` | `tonghop` | [5.7j](CHI_TIET.md#57j-p1-extra--hai-bảng-bổ-sung-cho-bài-1-review-2026-12-26-32-33-64) |
| W1-ext | `scripts.run_w1_ext`, `scripts.summarize_w1_ext --experiment ext` | `configs/w1_ext.json` | `reports/W1_ext/` | `w1a`, `w1b` | [5.7k](CHI_TIET.md#57k-w1-ext-w1-drop-w1-sim-mở-rộng--mở-rộng-giao-thức-cửa-sổ-cùng-ngày) |
| W1-drop | `scripts.run_w1_ext`, `scripts.summarize_w1_ext --experiment drop` | `configs/w1_drop.json` | `reports/W1_drop/` | `w1b` | [5.7k](CHI_TIET.md#57k-w1-ext-w1-drop-w1-sim-mở-rộng--mở-rộng-giao-thức-cửa-sổ-cùng-ngày) |
| W1-sim mở rộng | `scripts.run_w1_sim_ext`, `scripts.summarize_w1_ext --experiment sim` | `configs/w1_sim_ext.json` | `reports/W1_sim_ext/` | `w1a`, `w1b` | [5.7k](CHI_TIET.md#57k-w1-ext-w1-drop-w1-sim-mở-rộng--mở-rộng-giao-thức-cửa-sổ-cùng-ngày) |
| SIM-vol | `scripts.run_sim_vol` | `configs/sim_vol.json` | chưa chạy | chưa có | [5.7l](CHI_TIET.md#57l-sim-vol-w1-vm--khối-lượng-hoạt-động-trong-giao-thức-cửa-sổ-cùng-ngày) |
| W1-VM | `scripts.run_w1_vm` | `configs/w1_vm.json` | chưa chạy | chưa có | [5.7l](CHI_TIET.md#57l-sim-vol-w1-vm--khối-lượng-hoạt-động-trong-giao-thức-cửa-sổ-cùng-ngày) |
| T11b | `scripts.t11b_pilot_russia5` | không có | `reports/T11/` | ngoài chuỗi | [5.8](CHI_TIET.md#58-t11b--kiểm-tra-độ-phủ-tệp-thử-russia_5_part_1) |
| D2 | `scripts.run_d2` | `configs/d2.json` | `reports/D2/` | `tonghop` | [5.9](CHI_TIET.md#59-d2--recall-cụm-f1-theo-số-ngày-hiện-diện-review-2026-11-28-62) |
| G-v4 | `scripts.run_g_v4` | `configs/g_v4.json` | `reports/G_v4/` | `tonghop` | [5.9](CHI_TIET.md#59-d2--recall-cụm-f1-theo-số-ngày-hiện-diện-review-2026-11-28-62) |
| G-v4b | `scripts.run_g_v4b` | `configs/g_v4b.json` | `reports/G_v4b/` | `tonghop` | [5.9](CHI_TIET.md#59-d2--recall-cụm-f1-theo-số-ngày-hiện-diện-review-2026-11-28-62) |
| D1 | `scripts.run_d1` | `configs/d1.json` | `reports/D1/` | `noi` | [5.10](CHI_TIET.md#510-d1--điểm-số-ngày-hiện-diện-trong-p5-review-05-62) |
| T9c | `scripts.run_t9c` | `configs/t9c/` | `reports/T9c/` | `dau`, `noi` | [5.11](CHI_TIET.md#511-t9c--russia_5-15-phần-qua-pipeline-t9-review-2026-11-28-61-64-66) |
| B1-R5 | `scripts.run_b1_r5` | `configs/t9c_b1/` | `reports/T9c/B1/` | `r5`, `noi` | [5.11b](CHI_TIET.md#511b-b1-r5--b1-chuẩn-goc-và-vc-trên-russia_5-q--25-review-2026-12-05-61-66-review-2026-12-07-61-62-null-g-theo-63-qt17) |
| R5-goc | `scripts.run_r5_goc` | `configs/r5_goc.json` | chưa chạy | chưa có | [5.11c](CHI_TIET.md#511c-r5-goc--b1_goc-trên-russia_5-q--25) |
| B2 | `scripts.run_b2 stage-a`, `scripts.run_b2 stage-b`, `scripts.summarize_b2` | `configs/b2.json` | `reports/B2/` | `noi` | [`jobs/noi.sbatch`](jobs/noi.sbatch) |

## 8. Cấu trúc mã nguồn

```text
configs/     cấu hình từng nhiệm vụ và paths.json
notebooks/   EDA (T4, T8, T9)
jobs/        tệp Slurm của chuỗi chạy chính thức
scripts/     điểm chạy của từng nhiệm vụ; env_lock.py (khóa môi trường, dữ liệu), compare_env.py (so hai môi trường)
src/
├── simulation/  synthetic.py (DS2), synthetic_v2.py (DS2-v2)
├── graph/       time_aware.py (Eq. 2), b2_filters.py (bộ lọc co-retweet của B2; biến thể nofilter (b2-v4))
├── community/   modularity.py, leiden.py
└── eval/        metrics.py, reproduce_table2.py, t7_checkpoints.py, seckin_protocol.py, protocol_v3.py, p6_variants.py, presence.py, d2_presence_tiers.py, t9c.py, w1.py, w1_extras.py (B1-score, recall theo mức hoạt động, cổng, ghép phần của W1-ext, W1-drop, W1-sim), episode_rule.py (quy tắc đọc theo đợt, sign-flip, Holm), volume_match.py (ghép khối lượng của W1-VM)
tests/       pytest
reports/     kết quả đã chạy
CHI_TIET.md  lệnh, đầu ra, cổng kiểm của từng nhiệm vụ
```

## 9. Mức độ tái lập

Bảng 2 là bản tái dựng dựa trên nội dung công bố, chưa được xác nhận là tái lập chính xác. Seed ngẫu nhiên, lịch sự kiện trong các đợt hoạt động và cách ánh xạ hành động vào layer không được bài báo quy định đầy đủ; các lựa chọn trong mã là giả định triển khai.

## 10. Tài liệu tham khảo

Iannucci, L., Muratore, E., Matakos, A., & Kivelä, M. (2026). *Detecting Coordinated Activities Through Temporal, Multiplex, and Collaborative Analysis.* ICWSM 2026. <https://arxiv.org/abs/2512.19677>
