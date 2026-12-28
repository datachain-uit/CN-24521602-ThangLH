#!/bin/bash
#SBATCH --job-name=kltn-t13
#SBATCH --nodelist=ws12
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../logs/%x-%j.log
# T6, T6b, T13, null của T13, NH22.
set -e
source ~/data/kltn/run-v1/jobs/env.sh
start_job t13

step table2 python -m src.eval.reproduce_table2
step t6b python -m scripts.run_t6b_experiment
step t6b_summary python -m scripts.summarize_t6b
step t13 python -m scripts.run_t13
step t13_summary python -m scripts.summarize_t13
step null_t13 python -m scripts.run_null_t13
step null_t13_summary python -m scripts.summarize_null_t13
step nh22 python -m scripts.diagnose_nh22 --jobs 2
