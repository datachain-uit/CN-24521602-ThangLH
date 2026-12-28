#!/bin/bash
#SBATCH --job-name=kltn-t7
#SBATCH --nodelist=ws12
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../logs/%x-%j.log
# T7 rồi T12.
set -e
source ~/data/kltn/run-v1/jobs/env.sh
start_job t7

step t7 python -m scripts.run_t7
step t12 python -m scripts.t12_protocol_v3
step t12_tiebreak python -m scripts.t12_tiebreak_checks
