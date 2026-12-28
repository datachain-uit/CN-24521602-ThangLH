#!/bin/bash
#SBATCH --job-name=kltn-noi
#SBATCH --nodelist=ws12
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../logs/%x-%j.log
# Nối các kết quả: P6/VC, D1, T9c, B1-R5, W1, B2.
set -e
source ~/data/kltn/run-v1/jobs/env.sh
start_job noi

t9c() { python -m scripts.run_t9c "$1"; }

step analyze python -m scripts.analyze_p6_vc
step d1 python -m scripts.run_d1
step analyze_t9c python -m scripts.analyze_p6_vc --config-dir configs/t9c --p5-only
step d1_t9c python -m scripts.run_d1 --config-dir configs/t9c
step t9c_vc_check t9c vc-check
step t9c_loco t9c loco
step t9c_summary t9c summary
step t9c_estimate t9c estimate
step merge_GOC python -m scripts.run_b1_r5 merge --from "$r5/GOC"
step merge_VC python -m scripts.run_b1_r5 merge --from "$r5/VC"
step r5_summary python -m scripts.run_b1_r5 summarize
step r5_verify python -m scripts.run_b1_r5 verify
step w1_sim_summary python -m scripts.summarize_w1_sim
step w1_real_summary python -m scripts.summarize_w1_real
step b2_a python -m scripts.run_b2 stage-a
step b2_b python -m scripts.run_b2 stage-b
step b2_summary python -m scripts.summarize_b2
