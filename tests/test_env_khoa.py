"""Điều kiện chạy chung, khóa môi trường và dữ liệu, luồng của jobs/. Không cần data/, không chạy mô hình."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import env_lock, summarize_nh23, summarize_qt19, summarize_qt20
from src.eval import w1_extras as wx
from src.eval.w1 import run_args

ROOT = wx.ROOT


def git(path, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false", *args], cwd=path, check=True, capture_output=True, text=True).stdout


# --- official_run ---
@pytest.fixture
def repo(tmp_path):
    for name in ("src/a.py", "scripts/b.py", "configs/c.json", "tests/d.py", "notebooks/T9_EDA_Seckin.ipynb", "notebooks/T4_EDA.ipynb", "jobs/e.sbatch", "reports/f.csv", "README.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("1\n", encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "a")
    git(tmp_path, "tag", wx.RUN_TAG)
    return tmp_path


def test_dung_tag_thi_dat(repo):
    wx.require_official(repo)
    assert wx.official_run(repo) and wx.run_tag(repo) == wx.RUN_TAG and wx.code_state(repo)["code_dirty"] is False


def test_head_them_commit_chi_co_ket_qua_thi_dat(repo):
    (repo / "reports/g.csv").write_text("2\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "b")
    wx.require_official(repo)
    assert wx.official_run(repo) and wx.code_state(repo)["tags"] == []


@pytest.mark.parametrize("name", ["src/a.py", "scripts/b.py", "configs/c.json", "tests/d.py", "notebooks/T9_EDA_Seckin.ipynb", "src/moi.py"])
def test_sua_ma_hoac_tep_chua_track_thi_tu_choi(repo, name):
    (repo / name).write_text("2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="cây không sạch"):
        wx.require_official(repo)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "b")
    with pytest.raises(SystemExit, match=f"mã khác tag {wx.RUN_TAG}.*{re.escape(name)}"):
        wx.require_official(repo)
    assert not wx.official_run(repo) and wx.run_tag(repo) is None


def test_thieu_tag_thi_tu_choi(repo):
    git(repo, "tag", "-d", wx.RUN_TAG)
    with pytest.raises(SystemExit, match="thiếu tag"):
        wx.require_official(repo)
    assert not wx.official_run(repo)


def test_jobs_khac_tag_chi_canh_bao(repo, capsys):
    assert wx.warn_jobs(repo) == [] and capsys.readouterr().out == ""
    (repo / "jobs/e.sbatch").write_text("2\n", encoding="utf-8")
    (repo / "jobs/moi.sbatch").write_text("2\n", encoding="utf-8")
    (repo / "notebooks/T4_EDA.ipynb").write_text("2\n", encoding="utf-8")
    wx.require_official(repo)
    assert wx.warn_jobs(repo) == ["jobs/e.sbatch", "jobs/moi.sbatch"] and "CẢNH BÁO" in capsys.readouterr().out


# --- Đường dẫn trong run.json ---
@pytest.mark.parametrize("path", ["/home/nguoidung/data/kltn/r5/GOC", r"D:\nguoidung\kltn\GOC"])
def test_run_json_khong_lo_duong_dan(path):
    found = run_args(argparse.Namespace(output_root=path, output_dir=path, shard_dir=path, input_dir=None, campaigns=["Iran_5"]))
    assert "nguoidung" not in json.dumps(found) and found["campaigns"] == ["Iran_5"] and found["input_dir"] is None


def test_script_khong_ghi_nguyen_vars_args():
    """summarize_w1_real chỉ gom tham số rồi chuyển qua run_args."""
    assert [path.name for path in sorted((ROOT / "scripts").glob("*.py")) if re.search(r"(?<!\*\*)vars\(args\)", path.read_text(encoding="utf-8"))] == []


# --- QT19, QT20, NH23 không dừng khi lệch số review cũ ---
def test_ba_script_lech_review_chi_canh_bao(tmp_path, capsys):
    for module, name in ((summarize_qt19, "qt19"), (summarize_qt20, "qt20"), (summarize_nh23, "nh23")):
        log = []
        summarize_qt19.check("o", [("dung", 0.5, 0.5), ("lech", 0.5, 0.7)], log)
        log.append(dict(item="o.verdict", value="thua", review="vượt", match=False))
        assert module.write_review_diff(log, tmp_path / f"{name}_review_diff.csv") == 2
        found = pd.read_csv(tmp_path / f"{name}_review_diff.csv")
        assert list(found) == ["item", "value", "review", "match"] and found["match"].tolist() == [True, False, False]
        assert capsys.readouterr().out.count("CẢNH BÁO") == 2
        assert f'"{name}_review_diff.csv"' in Path(module.__file__).read_text(encoding="utf-8")


# --- env_lock ---
@pytest.fixture
def cpuinfo(tmp_path):
    path = tmp_path / "cpuinfo"
    path.write_text("processor\t: 0\nmodel name\t: CPU gia\n", encoding="utf-8")
    return path


def test_khoa_moi_truong(tmp_path, cpuinfo, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    lock = tmp_path / "env.json"
    with pytest.raises(SystemExit, match="chưa có env.json"):
        env_lock.assert_env(lock, cpuinfo)
    lock.write_text(json.dumps(env_lock.snapshot(cpuinfo)), encoding="utf-8")
    assert env_lock.assert_env(lock, cpuinfo)["cpu"] == "CPU gia"
    want = json.loads(lock.read_text(encoding="utf-8"))
    assert want["packages"]["numpy"] == np.__version__ and not re.search(r"[A-Za-z]:[\\/]|/home/", json.dumps(want))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    with pytest.raises(SystemExit, match="env.OMP_NUM_THREADS"):
        env_lock.assert_env(lock, cpuinfo)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    for change, name in ((dict(cpu="khac"), "cpu"), (dict(packages=dict(want["packages"], numpy="0")), "packages.numpy"), (dict(packages=dict(want["packages"], goi_thua="1")), "packages.goi_thua")):
        lock.write_text(json.dumps({**want, **change}), encoding="utf-8")
        with pytest.raises(SystemExit, match=re.escape(name)):
            env_lock.assert_env(lock, cpuinfo)


@pytest.fixture
def seckin(tmp_path):
    folder, names = tmp_path / "Seckin", ["Iran_5", "Russia_5"]
    folder.mkdir()
    for name in ("Iran_5.parquet", "Russia_5_part_1.parquet", "Russia_5_part_2.parquet", "Khac.parquet"):
        (folder / name).write_bytes(name.encode())
    items = [dict(file=f"Russia_5_part_{i}.parquet", bytes=23, sha256=hashlib.sha256(f"Russia_5_part_{i}.parquet".encode()).hexdigest()) for i in (1, 2)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(files=items)), encoding="utf-8")
    return folder, tmp_path / "data.json", manifest, names


def test_khoa_du_lieu(seckin):
    folder, lock, manifest, names = seckin
    payload = env_lock.write_data(folder, lock, manifest, names)
    assert payload["n_files"] == 3 and str(folder) not in lock.read_text(encoding="utf-8") and len(env_lock.assert_data(folder, lock, names)) == 3
    (folder / "Iran_5.parquet").write_bytes(b"Iran_5.parquex")
    with pytest.raises(SystemExit, match="Iran_5.parquet"):
        env_lock.assert_data(folder, lock, names)
    (folder / "Iran_5.parquet").unlink()
    with pytest.raises(SystemExit, match="Iran_5"):
        env_lock.assert_data(folder, lock, names)


def test_russia5_khac_manifest_thi_khong_ghi(seckin):
    folder, lock, manifest, names = seckin
    (folder / "Russia_5_part_2.parquet").write_bytes(b"x")
    with pytest.raises(SystemExit, match="manifest_russia5"):
        env_lock.write_data(folder, lock, manifest, names)
    assert not lock.exists()


def test_hai_thu_muc_du_lieu_khac_nhau(tmp_path):
    env_lock.assert_same_folder(tmp_path, tmp_path / "chua_co")
    env_lock.assert_same_folder(tmp_path, tmp_path)
    (tmp_path / "khac").mkdir()
    with pytest.raises(SystemExit, match="hai thư mục khác nhau"):
        env_lock.assert_same_folder(tmp_path, tmp_path / "khac")


def test_tep_khoa_du_lieu_da_ghi():
    data = json.loads(env_lock.DATA_LOCK.read_text(encoding="utf-8"))
    russia = json.loads(env_lock.RUSSIA.read_text(encoding="utf-8"))["files"]
    found = {item["file"]: item for item in data["files"]}
    assert data["n_files"] == len(found) == 32 and data["total_bytes"] == sum(item["bytes"] for item in data["files"])
    assert len(russia) == 15 and all(found[item["file"]]["sha256"] == item["sha256"] for item in russia)


# --- jobs/ ---
JOBS = ["dau", "p6", "w1a", "t7", "t13", "r5", "noi", "w1b", "tonghop"]
FAKE = """#!/bin/bash
[[ "$*" == *require_official* || "$*" == *env_lock* ]] && kind=check || kind=run
[[ "$*" == *peak_rss_mb* ]] && exit 0
line="$KLTN_CONFIG_DIR ${0##*/} ${*//$'\\n'/ }"
echo "$kind $line" >> "$FAKE_LOG"
[[ -n "$FAKE_FAIL" && "$line" == *"$FAKE_FAIL"* ]] && exit 3
[[ "$*" == *summarize_w1_sim*--input-dir* ]] && echo "{}" > "${!#}/w1_s4.json"
exit 0
"""


def bash_path():
    if os.name != "nt":
        return "bash"
    core = Path(subprocess.run(["git", "--exec-path"], capture_output=True, text=True, check=True).stdout.strip())
    return next((str(parent / "bin/bash.exe") for parent in core.parents if (parent / "bin/bash.exe").is_file()), None)


BASH = bash_path()


@pytest.fixture
def cluster(tmp_path):
    """Thư mục nhà giả có run-v1/jobs và python, jupyter-nbconvert giả; trả hàm chạy một job: (mã thoát, các lệnh, log)."""
    run, bin_dir = tmp_path / "data/kltn/run-v1", tmp_path / ".venv/kltn/bin"
    bin_dir.mkdir(parents=True)
    (run / "jobs").mkdir(parents=True)
    for path in (ROOT / "jobs").iterdir():
        (run / "jobs" / path.name).write_bytes(path.read_bytes())
    for name in ("python", "jupyter-nbconvert"):
        (bin_dir / name).write_bytes(FAKE.encode())
        (bin_dir / name).chmod(0o755)
    (bin_dir / "activate").write_bytes(b'export PATH=~/.venv/kltn/bin:$PATH\n')
    (run / "reports/W1").mkdir(parents=True)
    (run / "reports/W1/w1_sim_per_seed.csv").write_bytes(b"")  # bước w1_sim_summary của noi chép tệp này
    git(run, "init", "-q")
    git(run, "add", ".")
    git(run, "commit", "-qm", "a")

    def call(job, fail=""):
        log = tmp_path / "log.txt"
        log.write_text("", encoding="utf-8")
        env = {**os.environ, "HOME": tmp_path.as_posix(), "FAKE_LOG": log.as_posix(), "FAKE_FAIL": fail, "SLURM_JOB_ID": "1", "KLTN_CONFIG_DIR": "-"}
        done = subprocess.run([BASH, (run / f"jobs/{job}.sbatch").as_posix()], env=env, cwd=run / "jobs", capture_output=True, text=True, encoding="utf-8", timeout=120)
        lines = log.read_text(encoding="utf-8").splitlines()
        return done.returncode, [line[4:] for line in lines if line.startswith("run ")], done.stdout + done.stderr
    return call


needs_bash = pytest.mark.skipif(BASH is None, reason="không có bash")
COUNTS = dict(dau=9, p6=3, w1a=14, t7=3, t13=8, r5=4, noi=18, w1b=54, tonghop=12)


@needs_bash
@pytest.mark.parametrize("job", JOBS)
def test_job_chay_het_roi_gui_lai_thi_bo_qua(cluster, job):
    code, commands, log = cluster(job)
    assert code == 0 and len(commands) == COUNTS[job] and len(set(commands)) == len(commands), log
    code, again, log = cluster(job)
    assert code == 0 and again == [] and "bỏ qua" in log


@needs_bash
@pytest.mark.parametrize("job, fail", [("dau", "t9-check"), ("dau", "must_match"), ("w1a", "run_w1_sim_ext gate"), ("w1a", "--campaign Thailand --protocol VC"), ("t13", "run_null_t13"), ("noi", "run_b1_r5 verify"), ("w1b", "drop_url --campaign Iran_5 --protocol GOC"), ("tonghop", "run_g_v4 run")])
def test_mot_buoc_loi_thi_job_loi_va_chay_tiep_duoc(cluster, job, fail):
    code, first, log = cluster(job, fail)
    assert code != 0 and "LỖI" in log and any(fail in line for line in first) and len(first) <= COUNTS[job]
    code, second, _ = cluster(job)
    assert code == 0 and any(fail in line for line in second)
    if job not in ("w1a", "w1b"):  # hai job này chạy lại cả nhóm phần; từng phần tự bỏ qua đợt đã xong
        assert len(second) <= COUNTS[job] - len(first) + 1 + (fail == "must_match") * 2


@needs_bash
@pytest.mark.parametrize("job, fail, n", [("p6", "--campaigns Thailand", 1), ("r5", "crosscheck --shard-dir", 4), ("r5", "run --protocol VC", 1), ("w1a", "run_w1_sim_ext run", 1)])
def test_mot_tien_trinh_nen_loi_thi_job_loi(cluster, job, fail, n):
    assert cluster(job, fail)[0] != 0
    code, again, _ = cluster(job)
    assert code == 0 and len(again) == n


@needs_bash
@pytest.mark.parametrize("fail", ["require_official", "env_lock"])
def test_khong_dat_dieu_kien_thi_khong_chay_buoc_nao(cluster, fail):
    code, commands, _ = cluster("t7", fail)
    assert code != 0 and commands == []


@needs_bash
def test_thu_tu_va_tham_so(cluster):
    commands = cluster("dau")[1]
    order = [next(i for i, line in enumerate(commands) if text in line) for text in ("- jupyter-nbconvert", "manifest", "configs/t9c jupyter-nbconvert", "t9-check", "k --verify", "run_w1_real", "must_match", "run_p6_vc")]
    assert order == sorted(order)
    commands = cluster("w1a")[1]
    order = [next(i for i, line in enumerate(commands) if text in line) for text in ("scripts.run_w1_sim", "run_w1_sim_ext gate", "run_w1_real count", "--mark tau_end", "--mark tau_q50", "run_w1_ext run")]
    assert sorted(order[1:]) == order[1:]


def test_tep_jobs_la_lf_va_dau_tep():
    paths = sorted((ROOT / "jobs").iterdir())
    assert {path.name for path in paths} == {"env.sh", "gui_chuoi.sh", *(f"{job}.sbatch" for job in JOBS)}
    assert all(b"\r" not in path.read_bytes() for path in paths)
    for job in JOBS:
        text = (ROOT / f"jobs/{job}.sbatch").read_text(encoding="utf-8")
        assert text.startswith("#!/bin/bash\n#SBATCH") and f"start_job {job}\n" in text and "#SBATCH --nodelist=" in text and "--mem=16G" in text and "../../logs/%x-%j.log" in text
