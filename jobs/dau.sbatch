#!/bin/bash
#SBATCH --job-name=kltn-dau
#SBATCH --nodelist=ws12
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../logs/%x-%j.log
# Notebook T9 (7 rồi 8 chiến dịch), kiểm T9c, cổng 1, P5/TRIV của T9c.
set -e
source ~/data/kltn/run-v1/jobs/env.sh
start_job dau

nb() { jupyter-nbconvert --to notebook --execute notebooks/T9_EDA_Seckin.ipynb --output-dir "$KLTN_BASE/tmp" --ExecutePreprocessor.timeout=-1; }
nb8() { KLTN_CONFIG_DIR=configs/t9c nb; }
# Cổng 1: hai lượt Iran_5 trong cùng môi trường phải trùng tuyệt đối, kể cả β. Đọc P2 của reports/T9c/T9 nên phải sau nb8.
real() { python -m scripts.run_w1_real run --mark tau_end --campaign Iran_5 --output-dir "$KLTN_BASE/cong1/$SLURM_JOB_ID/$1"; }
cong1() {
  real 1 && real 2 &&
    python -c 'import sys; from scripts.compare_env import must_match; print("Cổng 1: ĐẠT", must_match(sys.argv[1], sys.argv[2], sys.argv[3:]))' \
      "$KLTN_BASE/cong1/$SLURM_JOB_ID"/{1,2}/w1_real_per_day.csv campaign protocol mark episode day method direction leiden_seed
}

step nb7 nb
step manifest python -m scripts.run_t9c manifest
step nb8 nb8
step t9_check python -m scripts.run_t9c t9-check
step k_verify python -m scripts.run_t9c k --verify
step cong1 cong1
step vc_t9c python -m scripts.run_p6_vc --resume --config-dir configs/t9c --no-b1 --campaigns Catalonia Ghana_Nigeria Iran_5 Spain Thailand Armenia Bangladesh Russia_5
