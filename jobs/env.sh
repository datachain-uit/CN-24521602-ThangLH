# Môi trường chung: nhãn máy, thư mục, hàm. Mọi job nạp tệp này đầu tiên rồi gọi start_job.
# Nạp riêng được để chạy test: chỉ đặt biến và hàm, không đổi thư mục.
export KLTN_BASE=~/data/kltn
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 TQDM_DISABLE=1
export KLTN_SECKIN_DIR=$KLTN_BASE/Seckin
export KLTN_MACHINE=may_khoa KLTN_HOST_LABEL=may_khoa
# Mặc định các thư mục này nằm trong thư mục nhà, ngoài hai thư mục được phép ghi.
export JUPYTER_CONFIG_DIR=$KLTN_BASE/.cache/jupyter/config JUPYTER_DATA_DIR=$KLTN_BASE/.cache/jupyter/data JUPYTER_RUNTIME_DIR=$KLTN_BASE/.cache/jupyter/runtime
export IPYTHONDIR=$KLTN_BASE/.cache/ipython MPLCONFIGDIR=$KLTN_BASE/.cache/matplotlib
mkdir -p "$JUPYTER_CONFIG_DIR" "$JUPYTER_DATA_DIR" "$JUPYTER_RUNTIME_DIR" "$IPYTHONDIR" "$MPLCONFIGDIR"
source ~/.venv/kltn/bin/activate

# wait_all <pid>...: chờ mọi tiến trình nền; một tiến trình lỗi thì trả 1.
wait_all() { rc=0; for pid in "$@"; do wait "$pid" || rc=1; done; return $rc; }

# start_job <tên job>: vào thư mục chạy, kiểm mã, môi trường, dữ liệu; đặt nơi ghi dấu và thư mục làm việc theo commit.
start_job() {
  cd "$KLTN_BASE/run-v1" || return 1
  commit=$(git rev-parse --short=12 HEAD) || return 1
  marks=$KLTN_BASE/marks/$commit/$1
  export work=$KLTN_BASE/w1_run/$commit
  r5=$KLTN_BASE/r5/$commit
  mkdir -p "$marks" "$KLTN_BASE/tmp" || return 1
  echo "$(date '+%F %T') job $1, commit $commit"
  python -c 'from src.eval.w1_extras import require_official, warn_jobs; require_official(); warn_jobs()' &&
    python scripts/env_lock.py
}

# step <tên> <lệnh>: bước đã xong ở commit này thì bỏ qua. Lệnh chạy trong ||, nên set -e không có tác dụng bên trong:
# mỗi step là một lệnh, hoặc một hàm nối các lệnh bằng &&.
# Bước bị ngắt sau khi ghi kết quả nhưng trước khi ghi dấu: run_d1 và merge của B1-R5 sẽ từ chối chạy lại, phải xem tay.
step() {
  local name=$1; shift
  if [ -e "$marks/$name" ]; then echo "$(date '+%F %T') bỏ qua $name (đã xong)"; return 0; fi
  echo "$(date '+%F %T') bắt đầu $name"
  "$@" || { local code=$?; echo "$(date '+%F %T') LỖI $name (mã $code)"; return $code; }
  touch "$marks/$name" || return 1
  echo "$(date '+%F %T') xong $name"
}

# part <tham số>: một phần W1-ext hoặc W1-drop. pool <số tiến trình>: đọc mỗi dòng một lệnh; một lệnh lỗi thì trả khác 0.
part() { python -m scripts.run_w1_ext run --work-dir "$work" "$@"; }
export -f part
pool() { xargs -d '\n' -P "$1" -I{} bash -c '{}'; }

# show_ram: RAM đỉnh (MB) của từng phần W1 trong run.json; không in gì khác.
show_ram() {
  python -c '
import json, pathlib, sys
for path in sorted(pathlib.Path(sys.argv[1]).glob("*/run.json")):
    print("RAM đỉnh", path.parent.name, json.loads(path.read_text(encoding="utf-8")).get("peak_rss_mb"), "MB")' "$work"
}
