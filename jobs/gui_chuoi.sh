#!/bin/bash
# Gửi cả chuỗi chín job một lần; job chưa tới lượt thì tự chờ (PD). Chạy từ máy đăng nhập.
set -e
cd ~/data/kltn/run-v1/jobs
mkdir -p ~/data/kltn/logs
dau=$(sbatch --parsable dau.sbatch)
ids=
for job in p6 w1a t7 t13 r5; do ids=$ids:$(sbatch --parsable --dependency=afterok:$dau $job.sbatch); done
noi=$(sbatch --parsable --dependency=afterok$ids noi.sbatch)
for job in w1b tonghop; do sbatch --dependency=afterok:$noi $job.sbatch; done
squeue --me
