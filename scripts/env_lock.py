"""Khóa môi trường và dữ liệu của mọi lượt chạy chính thức. Mọi job gọi lệnh không tham số ở đầu.

  python scripts/env_lock.py write       ghi configs/env_khoa_v1.json (chạy một lần trên máy của khoa, rồi commit)
  python scripts/env_lock.py write-data  ghi configs/data_khoa_v1.json từ dữ liệu gốc (tên, số byte, SHA256 của mọi tệp parquet 8 chiến dịch)
  python scripts/env_lock.py             kiểm môi trường và băm lại toàn bộ dữ liệu; khác một điểm thì từ chối
Thư mục dữ liệu: KLTN_SECKIN_DIR, không có thì data/Seckin của repo. Hai tệp khóa không có tên máy, đường dẫn.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from importlib.metadata import distributions
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_t7 import campaign_files  # noqa: E402
from src.eval.t9c import file_sha256  # noqa: E402

LOCK = ROOT / "configs/env_khoa_v1.json"
DATA_LOCK = ROOT / "configs/data_khoa_v1.json"
DATA = ROOT / "data/Seckin"
RUSSIA = ROOT / "reports/T9c/manifest_russia5.json"
CPUINFO = Path("/proc/cpuinfo")
VARS = ("PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


# --- Môi trường ---
def snapshot(cpuinfo=None):
    import numpy as np

    info = Path(cpuinfo or CPUINFO).read_text(encoding="utf-8").splitlines()
    cpu = next(line for line in info if line.startswith("model name"))
    simd = np.show_config(mode="dicts")["SIMD Extensions"]["found"]
    packages = {d.metadata["Name"].lower(): d.version for d in distributions()}
    return dict(cpu=cpu.split(":", 1)[1].strip(), glibc=platform.libc_ver()[1], python=platform.python_version(), simd=sorted(simd), packages=dict(sorted(packages.items())), env={name: os.environ.get(name) for name in VARS})


def assert_env(path=None, cpuinfo=None):
    path = Path(path or LOCK)
    if not path.is_file():
        raise SystemExit(f"TỪ CHỐI: chưa có {path.name}.")
    want, got = json.loads(path.read_text(encoding="utf-8")), snapshot(cpuinfo)
    diff = {}
    for key in dict.fromkeys([*want, *got]):
        a, b = want.get(key), got.get(key)
        if isinstance(a, dict) and isinstance(b, dict):  # gói, biến môi trường: chỉ nêu mục khác
            diff.update({f"{key}.{name}": (a.get(name), b.get(name)) for name in dict.fromkeys([*a, *b]) if a.get(name) != b.get(name)})
        elif a != b:
            diff[key] = (a, b)
    if diff:
        raise SystemExit(f"TỪ CHỐI: môi trường khác bản đã chốt (đã chốt, hiện tại): {diff}")
    return got


# --- Dữ liệu ---
def data_dir():
    override = os.environ.get("KLTN_SECKIN_DIR")
    return Path(override) if override else DATA


def campaigns():
    return json.loads((ROOT / "configs/t9c/t9.json").read_text(encoding="utf-8"))["campaigns"]


def hash_data(folder, names=None):
    """[{file, bytes, sha256}] của mọi tệp parquet các chiến dịch, đúng tập tệp mà mã nạp dữ liệu đọc."""
    paths = sorted((path for name in names or campaigns() for path in campaign_files(Path(folder), name)), key=lambda path: path.name)
    return [dict(file=path.name, bytes=path.stat().st_size, sha256=file_sha256(path)) for path in paths]


def write_data(folder, path=None, russia=None, names=None):
    """Ghi tệp khóa dữ liệu; các tệp Russia_5 phải trùng manifest đã commit."""
    files = {item["file"]: item for item in hash_data(folder, names)}
    known = {item["file"]: {key: item[key] for key in ("file", "bytes", "sha256")} for item in json.loads(Path(russia or RUSSIA).read_text(encoding="utf-8"))["files"]}
    if {name: item for name, item in files.items() if name.startswith("Russia_5")} != known:
        raise SystemExit("TỪ CHỐI: tệp Russia_5 khác manifest_russia5.json.")
    payload = dict(note="Dữ liệu Seckin et al. (2025) của 8 chiến dịch; env_lock.py băm lại ở đầu mọi job.", n_files=len(files), total_bytes=sum(item["bytes"] for item in files.values()), files=list(files.values()))
    Path(path or DATA_LOCK).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def assert_data(folder, path=None, names=None):
    want = {item["file"]: item for item in json.loads(Path(path or DATA_LOCK).read_text(encoding="utf-8"))["files"]}
    try:
        got = {item["file"]: item for item in hash_data(folder, names)}
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"TỪ CHỐI: {error}")
    wrong = [name for name in sorted({*want, *got}) if want.get(name) != got.get(name)]
    if wrong:
        raise SystemExit(f"TỪ CHỐI: dữ liệu khác bản đã chốt ở {wrong}.")
    return got


def assert_same_folder(folder, link=None):
    """T7 và notebook T9 đọc data/Seckin của repo, các script khác đọc KLTN_SECKIN_DIR: hai đường phải là một thư mục."""
    link = Path(link or DATA)
    if link.exists() and link.resolve() != Path(folder).resolve():
        raise SystemExit("TỪ CHỐI: data/Seckin và KLTN_SECKIN_DIR là hai thư mục khác nhau.")


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        if hasattr(console, "reconfigure"):
            console.reconfigure(encoding="utf-8")
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["write"]:
        LOCK.write_text(json.dumps(snapshot(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Đã ghi {LOCK.name}.")
        return
    if argv == ["write-data"]:
        payload = write_data(data_dir())
        print(f"Đã ghi {DATA_LOCK.name}: {payload['n_files']} tệp, {payload['total_bytes']} byte.")
        return
    if argv:
        raise SystemExit("Tham số: write, write-data hoặc để trống.")
    assert_env()
    print("Đúng môi trường đã chốt.", flush=True)
    clock = perf_counter()
    assert_same_folder(data_dir())
    files = assert_data(data_dir())
    print(f"Đúng dữ liệu đã chốt: {len(files)} tệp, băm {perf_counter() - clock:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
