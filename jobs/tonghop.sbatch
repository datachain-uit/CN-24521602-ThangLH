#!/bin/bash
#SBATCH --job-name=kltn-tonghop
#SBATCH --nodelist=ws12
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../logs/%x-%j.log
# D2 và các bảng tổng hợp cuối. G-v4 đọc QT20 và D2; G-v4b đọc G-v4; P1-extra đọc G-v4b và B2.
set -e
source ~/data/kltn/run-v1/jobs/env.sh
start_job tonghop

step d2 python -m scripts.run_d2
step qt19 python -m scripts.summarize_qt19
step qt20 python -m scripts.summarize_qt20
for name in g_v4 g_v4b; do for part in check run summarize; do step "${name}_$part" python -m scripts.run_$name $part; done; done
step nh23 python -m scripts.summarize_nh23
step nh29 python -m scripts.summarize_nh29
step p1_extra python -m scripts.summarize_p1_extra
