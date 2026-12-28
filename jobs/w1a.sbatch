#!/bin/bash
#SBATCH --job-name=kltn-w1a
#SBATCH --nodelist=ws12
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../logs/%x-%j.log
# W1-sim, W1-real, rồi tám phần full (cổng G4). W1-sim mở rộng chạy nền, là một tiến trình riêng.
set -e
source ~/data/kltn/run-v1/jobs/env.sh
start_job w1a

max_parts=4  # số phần W1 chạy cùng lúc; xem RAM đỉnh in ở cuối log để chỉnh

full() {
  for c in Russia_5 Catalonia Thailand Iran_5; do for p in GOC VC; do echo "part --campaign $c --protocol $p"; done; done | pool $max_parts
  local code=$?; show_ram; return $code
}

step sim_ext python -m scripts.run_w1_sim_ext run --work-dir "$work" & sim=$!
# run_w1_sim và run_w1_real cùng ghi w1_null_g.csv, run.json; G2 đọc tệp đó: chạy lần lượt.
step w1_sim python -m scripts.run_w1_sim
step g2 python -m scripts.run_w1_sim_ext gate --work-dir "$work"
step real_count python -m scripts.run_w1_real count
step real_tau_end python -m scripts.run_w1_real run --mark tau_end
step real_tau_q50 python -m scripts.run_w1_real run --mark tau_q50
step full full
wait_all $sim
show_ram
