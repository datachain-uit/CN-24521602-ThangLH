#!/bin/bash
#SBATCH --job-name=kltn-w1b
#SBATCH --nodelist=ws12
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../logs/%x-%j.log
# W1-ext bốn chiến dịch mới, W1-drop năm biến thể, rồi ghép và tổng hợp ba thí nghiệm W1 mới.
set -e
source ~/data/kltn/run-v1/jobs/env.sh
start_job w1b

max_parts=4  # số phần W1 chạy cùng lúc; xem RAM đỉnh in trong log để chỉnh

parts() {
  {
    for c in Ghana_Nigeria Bangladesh Spain Armenia; do for p in GOC VC; do echo "part --campaign $c --protocol $p"; done; done
    for v in drop_hashtag drop_retweet drop_mention drop_url goc; do
      for c in Russia_5 Catalonia Thailand Iran_5; do for p in GOC VC; do echo "part --variant $v --campaign $c --protocol $p"; done; done
    done
  } | pool $max_parts
  local code=$?; show_ram; return $code
}

step parts parts
step merge_ext python -m scripts.run_w1_ext merge --experiment ext --work-dir "$work"
step merge_drop python -m scripts.run_w1_ext merge --experiment drop --work-dir "$work"
step merge_sim python -m scripts.run_w1_sim_ext merge --work-dir "$work"
for name in ext drop sim; do step "summary_$name" python -m scripts.summarize_w1_ext --experiment $name; done
