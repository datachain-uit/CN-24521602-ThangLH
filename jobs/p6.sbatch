#!/bin/bash
#SBATCH --job-name=kltn-p6
#SBATCH --nodelist=ws12
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../logs/%x-%j.log
# P6 và VC của 7 chiến dịch, ba tiến trình (RAM đỉnh cộng lại đã đo khoảng 7,3 GB).
set -e
source ~/data/kltn/run-v1/jobs/env.sh
start_job p6

run() { python -m scripts.run_p6_vc --resume --n-processes 3 --campaigns "$@"; }

step p6_a run Catalonia & a=$!
step p6_b run Thailand Spain Armenia & b=$!
step p6_c run Iran_5 Ghana_Nigeria Bangladesh & c=$!
wait_all $a $b $c
