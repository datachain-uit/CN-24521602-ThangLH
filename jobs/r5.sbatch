#!/bin/bash
#SBATCH --job-name=kltn-r5
#SBATCH --nodelist=ws12
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../logs/%x-%j.log
# B1-R5: hai shard, hai nhãn, vì merge từ chối nhãn trùng. RAM đỉnh cộng lại ước tính 11,2 GB (GOC 24 và VC 24).
# Phép bảo vệ bộ nhớ của run_b1_r5 xét RAM trống của cả máy, không xét giới hạn 16 GB của job.
set -e
source ~/data/kltn/run-v1/jobs/env.sh
start_job r5

shard() { python -m scripts.run_b1_r5 "${@:2}" --shard-dir "$r5/$1" --host-label "khoa_$1"; }
lane() { step "crosscheck_$1" shard $1 crosscheck && step "run_$1" shard $1 run --protocol $1; }

lane GOC & a=$!
lane VC & b=$!
wait_all $a $b
