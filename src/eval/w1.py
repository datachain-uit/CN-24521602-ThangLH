"""W1 (Review-2026-12-05 §6.2, §6.3): giao thức cửa sổ cùng ngày và null hoán vị nhãn cho G.

Các hàm thuần (trừ write_run_json): cắt DW1(τ), mốc τend, ngày hợp lệ, điểm tầm thường trên DW1 (assert AUC 0,5 của days_*), g_permutation_null đúng đoạn mã §6.3.
Mọi tham số đọc từ configs/w1.json (tag w1-v1) ở nơi gọi.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.eval.presence import permutation_scores
from src.eval.protocol_v3 import f1_floor, normalized_gain
from src.eval.t7_checkpoints import _rows_from_scores, assert_not_future

ROOT = Path(__file__).resolve().parents[2]
W1_SCORES = ("first_seen", "actions_per_active_day", "zero_delta_repost", "days_episode", "days_history")


def load_w1_config():
    paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    return json.loads((ROOT / paths["w1_config"]).read_text(encoding="utf-8"))


# --- Cắt DW1(τ) ---
def day_window(stream, day):
    """Các dòng có day == day của luồng (đã sắp tăng theo t_min), giữ thứ tự."""
    if not stream["t_min"].is_monotonic_increasing:
        raise ValueError("Luồng phải sắp tăng dần theo t_min.")
    return stream.loc[stream["day"].eq(day)]


def tau_end(stream_d):
    """τend: thời điểm hành động cuối cùng của ngày (t_min lớn nhất của DW1)."""
    if stream_d.empty:
        raise ValueError("Ngày không có hành động nào: không có τend.")
    if stream_d["day"].nunique() != 1:
        raise ValueError("tau_end cần luồng của đúng một ngày.")
    return stream_d["t_min"].max()


def valid_day(current, min_io, min_ctrl):
    """Ngày hợp lệ (configs/w1.json valid_day): ≥ min_io IO và ≥ min_ctrl control trong DW1(τ). Trả dict(n_io, n_ctrl, eligible)."""
    n_io = int(current.loc[~current["is_control"], "accountid"].nunique())
    n_ctrl = int(current.loc[current["is_control"], "accountid"].nunique())
    return dict(n_io=n_io, n_ctrl=n_ctrl, eligible=bool(n_io >= min_io and n_ctrl >= min_ctrl))


def assert_w1_cut(history, current, day, tau):
    """data_at_tau.cut: history = current = DW1(τ) (cùng tập dòng), mọi dòng có day == day và t_min ≤ τ; sai thì raise."""
    if len(history) != len(current) or not history.index.equals(current.index):
        raise AssertionError("W1: history và current không trùng nhau.")
    if not history["day"].eq(day).all():
        raise AssertionError(f"W1: có dòng ngoài ngày {day}.")
    assert_not_future(history["t_min"], tau, "assert_w1_cut")


# --- Điểm tầm thường trên DW1 ---
def w1_trivial_rows(current, scores_fn, permutation_seeds, reference_seed=42, half_scores=("days_episode", "days_history"), half_value=0.5, tolerance=1e-12):
    """TRIV_<điểm>_<chiều> trên 5 điểm × 2 chiều như triv_rows_with_auc của T13: f1_star = f1_mean20 (permutation_scores), auc, f1_seed42; thêm TRIV_best.

    Assert AUC của half_scores (cả hai chiều) = half_value trong tolerance (configs/w1.json trivial_scores.assert_auc_half); sai thì raise.
    """
    labels = ~current.groupby("accountid")["is_control"].first()
    scores = scores_fn(current)
    if list(scores.columns) != list(W1_SCORES):
        raise ValueError(f"Điểm W1 phải là {list(W1_SCORES)}, nhận {list(scores.columns)}.")
    reference = {row["method"]: row["f1_star"] for row in _rows_from_scores(scores, labels, reference_seed)}
    found = permutation_scores(scores, labels, list(permutation_seeds))
    for row in found.loc[found["method"].isin(half_scores)].to_dict("records"):
        if abs(row["auc"] - half_value) > tolerance:
            raise AssertionError(f"W1: AUC của {row['method']}/{row['direction']} = {row['auc']} ≠ {half_value} (DW1 cắt sai?).")
    rows = [dict(method=f"TRIV_{row['method']}_{row['direction']}", f1_star=row["f1_mean20"], auc=row["auc"]) for row in found.to_dict("records")]
    best = max(rows, key=lambda row: row["f1_star"])
    rows.append({**best, "method": "TRIV_best", "best_of": best["method"]})
    return [dict(row, f1_seed42=reference[row["method"]]) for row in rows]


# --- Null hoán vị nhãn cho G (Review-2026-12-05 §6.3) ---
def g_permutation_null(partition, population, truth, n_perm=1000, seed=0):
    """Phân phối G khi giữ nguyên phân hoạch và hoán vị nhãn IO trong tập đánh giá."""
    rng = np.random.default_rng(seed)
    pop = np.array(sorted(population))
    n_io = len(set(truth) & set(pop))
    clusters = [set(c) & set(pop) for c in partition if set(c) & set(pop)]
    floor = 2 * n_io / (n_io + len(pop))          # F1 của cụm "mọi tài khoản"
    out = np.empty(n_perm)
    for i in range(n_perm):
        fake = set(rng.choice(pop, size=n_io, replace=False))
        f1 = max(2 * len(c & fake) / (len(c) + n_io) for c in clusters)
        out[i] = (f1 - floor) / (1 - floor)
    return out


def g_observed(partition, population, truth):
    """G quan sát theo đúng công thức của g_permutation_null với nhãn thật; floor = protocol_v3.f1_floor (kiểm trùng công thức §6.3)."""
    pop = set(population)
    n_io = len(set(truth) & pop)
    floor = f1_floor(n_io, len(pop) - n_io)
    if abs(floor - 2 * n_io / (n_io + len(pop))) > 1e-12:
        raise AssertionError("Mức sàn của §6.3 khác protocol_v3.f1_floor.")
    clusters = [set(c) & pop for c in partition if set(c) & pop]
    f1 = max(2 * len(c & set(truth)) / (len(c) + n_io) for c in clusters)
    return float(normalized_gain(f1, floor)), float(f1), float(floor)


def null_summary(g_obs, null, q=0.95):
    """g_null_mean, g_null_p95 (np.quantile mặc định) và above_p95 = g_obs > g_null_p95."""
    p95 = float(np.quantile(null, q))
    return dict(g_null_mean=float(np.mean(null)), g_null_p95=p95, above_p95=bool(g_obs > p95))


# --- run.json chung của W1 (khóa parts: w1_sim, w1_real) ---
def git_tag():
    """Tag trỏ đúng HEAD (git describe --exact-match), None nếu không có."""
    found = subprocess.run(["git", "describe", "--tags", "--exact-match", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    return found.stdout.strip() or None


def config_matches_tag(path, tag):
    """True khi tệp config trùng bản ở tag (git diff rỗng, tag tồn tại)."""
    exists = subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"], cwd=ROOT, capture_output=True, text=True, check=False).returncode == 0
    diff = subprocess.run(["git", "diff", tag, "--", path], cwd=ROOT, capture_output=True, text=True, check=False).stdout
    return bool(exists and not diff.strip())


def write_run_json(path, part, payload, args, runtimes, started_utc):
    """Ghi run.json gộp theo lần chạy như T13, dưới parts[part]: mỗi lần gọi (started_utc, pid) là một mục trong invocations; runtime_s_by_run cộng qua các lần; code_dirty xét mọi lần.

    payload: các khóa cố định của phần (config, deviations, outputs...), ghi đè mỗi lần. Phần khác (ví dụ w1_real) giữ nguyên. Ghi qua tệp tạm.
    """
    from scripts.run_t7 import git_info, package_versions

    path = Path(path)
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    parts = old.get("parts", {})
    entry = parts.get(part, {})
    git, now = git_info(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    runs = entry.get("invocations", [])
    key = (started_utc, os.getpid())
    mine = next((run for run in runs if (run["started_utc"], run["pid"]) == key), None)
    if mine is None:
        mine = dict(started_utc=started_utc, pid=key[1], runtime_s_by_run={}, code_dirty=False)
        runs.append(mine)
    mine.update(updated_utc=now, args=vars(args), git_head=git["git_head"], tag=git_tag(), code_dirty=mine["code_dirty"] or git["code_dirty"])
    mine["runtime_s_by_run"].update(runtimes)
    total = {}
    for run in runs:
        for name, seconds in run["runtime_s_by_run"].items():
            total[name] = round(total.get(name, 0.0) + seconds, 1)
    parts[part] = dict(part=part, started_utc=entry.get("started_utc", started_utc), updated_utc=now, tag=git_tag(), commit=git["git_head"], code_dirty=any(run["code_dirty"] for run in runs), git_diff_sha256=git["git_diff_sha256"], untracked_sha256=git["untracked_sha256"], git_heads=sorted({run["git_head"] for run in runs}, key=str), tags=sorted({run.get("tag") for run in runs}, key=str), packages=package_versions(), invocations=runs, runtime_s_by_run=total, **payload)
    out = dict(experiment="W1", parts=parts)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(temp, path)
