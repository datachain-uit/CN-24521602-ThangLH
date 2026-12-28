"""W1 (Review-2026-12-05 §6.2, §6.3): giao thức cửa sổ cùng ngày và null hoán vị nhãn cho G.

Các hàm thuần (trừ write_run_json): cắt DW1(τ), mốc τend, ngày hợp lệ, điểm tầm thường trên DW1 (assert AUC 0,5 của days_*), g_permutation_null đúng đoạn mã §6.3.
Mọi tham số đọc từ configs/w1.json (tag w1-v1) ở nơi gọi.
"""
from __future__ import annotations

import json
import ntpath
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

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


def repo_path(path, root=ROOT):
    """Đường dẫn so với gốc repo; ngoài repo chỉ giữ tên cuối. So bằng chữ theo quy tắc Windows (hiểu cả \\ và /), nên D:\\... và /home/... cho cùng kết quả trên mọi hệ điều hành."""
    text = str(path)
    if not PureWindowsPath(text).drive and not text.startswith(("/", "\\")):
        text = f"{Path.cwd()}/{text}"
    found, base = (PureWindowsPath(ntpath.normpath(str(item))) for item in (text, root))
    return found.relative_to(base).as_posix() if found.is_relative_to(base) else found.name


def run_args(args):
    """vars(args) để ghi vào run.json; mọi tham số thư mục (*_dir, *_root) qua repo_path."""
    return {key: repo_path(value) if key.endswith(("_dir", "_root")) and value else value for key, value in vars(args).items()}


def write_run_json(path, part, payload, args, runtimes, started_utc, experiment="W1"):
    """Ghi run.json gộp theo lần chạy như T13, dưới parts[part]: mỗi lần gọi (started_utc, pid) là một mục trong invocations; runtime_s_by_run cộng qua các lần; code_dirty xét mọi lần.

    experiment (tùy chọn, mặc định "W1" như cũ; NULL truyền "NULL"): giá trị khóa experiment ở gốc run.json.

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
    mine.update(updated_utc=now, args=run_args(args), git_head=git["git_head"], tag=git_tag(), run_tag=git["run_tag"], code_dirty=mine["code_dirty"] or git["code_dirty"])
    mine["runtime_s_by_run"].update(runtimes)
    total = {}
    for run in runs:
        for name, seconds in run["runtime_s_by_run"].items():
            total[name] = round(total.get(name, 0.0) + seconds, 1)
    parts[part] = dict(part=part, started_utc=entry.get("started_utc", started_utc), updated_utc=now, tag=git_tag(), run_tag=git["run_tag"], commit=git["git_head"], code_dirty=any(run["code_dirty"] for run in runs), git_diff_sha256=git["git_diff_sha256"], untracked_sha256=git["untracked_sha256"], git_heads=sorted({run["git_head"] for run in runs}, key=str), tags=sorted({run.get("tag") for run in runs}, key=str), packages=package_versions(), invocations=runs, runtime_s_by_run=total, **payload)
    out = dict(experiment=experiment, parts=parts)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(temp, path)


# --- W1-real (Review-2026-12-05 §6.2, §6.6): chỉ thêm, không đổi các hàm W1-sim ở trên ---
R3_SUPPORT, R3_REJECT, R3_NA = "ủng hộ", "bác", "không áp dụng"


def covered_days(daily, episodes, control_min=1):
    """(episode, day) của mọi ngày phủ c = control_min thuộc đợt đạt (qualified), sắp theo ngày; day_index_in_episode tính từ 1."""
    covered = daily.index[daily[f"covered_c{control_min}"]].sort_values()
    rows = []
    for episode, ep in episodes.loc[episodes["qualified"]].sort_index().iterrows():
        days = covered[(covered >= ep["start"]) & (covered <= ep["end"])]
        rows.extend(dict(episode=int(episode), day=day, day_index_in_episode=index) for index, day in enumerate(days, 1))
    return pd.DataFrame(rows, columns=["episode", "day", "day_index_in_episode"])


def tau_q50(stream_d, p=50):
    """τq50 (sv_decisions.tau_q50_index): thời điểm hành động IO thứ k = (p·n + 99)//100 − 1 (từ 0) của ngày, xếp theo thời gian; n = số hành động IO của ngày trong luồng đang xét."""
    times = stream_d.loc[~stream_d["is_control"], "t_min"].sort_values(kind="stable").reset_index(drop=True)
    if times.empty:
        raise ValueError("Ngày không có hành động IO nào: không có τq50.")
    return times.iloc[(p * len(times) + 99) // 100 - 1]


def w1_day_units(stream, units, min_io, min_ctrl, mark="tau_end"):
    """Mỗi (đợt, ngày) của units: τ (τend hoặc τq50 trên chính luồng), n_io, n_ctrl, io_actions, ctrl_actions, valid trong DW1(τ). Assert ngày thuộc đúng đợt."""
    rows = []
    for unit in units.to_dict("records"):
        stream_d = day_window(stream, unit["day"])
        if stream_d.empty or not stream_d["episode"].eq(unit["episode"]).all():
            raise AssertionError(f"Ngày {unit['day']} không thuộc trọn đợt {unit['episode']}.")
        tau = tau_end(stream_d) if mark == "tau_end" else tau_q50(stream_d)
        current = stream_d.loc[stream_d["t_min"].le(tau)]
        check = valid_day(current, min_io, min_ctrl)
        rows.append(dict(unit, tau=tau, n_io=check["n_io"], n_ctrl=check["n_ctrl"], io_actions=int((~current["is_control"]).sum()), ctrl_actions=int(current["is_control"].sum()), valid=check["eligible"]))
    return pd.DataFrame(rows)


def ttd_hit(partition, population, truth, precision_min, recall_min):
    """sv_decisions.ttd_definition: True khi có cụm (giới hạn vào tập đánh giá) với Precision ≥ precision_min và Recall ≥ recall_min so với toàn bộ IO trong tập đánh giá."""
    pop = set(population)
    io = set(truth) & pop
    if not io:
        return False
    for cluster in partition:
        found = set(cluster) & pop
        hit = len(found & io)
        if found and hit / len(found) >= precision_min and hit / len(io) >= recall_min:
            return True
    return False


def hashtag_edge_share(graph, truth):
    """sv_decisions.hashtag_edge_share: số cạnh IO–control / số cạnh có ≥ 1 đầu IO (không trọng số, và theo tổng trọng số). NaN khi không có cạnh nào chạm IO."""
    io = set(truth)
    touch = mixed = touch_w = mixed_w = 0.0
    for u, v, weight in graph.edges(data="weight", default=1.0):
        a, b = u in io, v in io
        if a or b:
            touch, touch_w = touch + 1, touch_w + float(weight)
            if a != b:
                mixed, mixed_w = mixed + 1, mixed_w + float(weight)
    return dict(unweighted=mixed / touch if touch else np.nan, weighted=mixed_w / touch_w if touch_w > 0 else np.nan, n_edges_io=int(touch))


def episode_null(null_by_day):
    """D5: null của đợt = trung bình theo chỉ số hoán vị các vector null của các ngày hợp lệ (cùng độ dài)."""
    arrays = [np.asarray(null, dtype=float) for null in null_by_day]
    if not arrays or len({len(a) for a in arrays}) != 1:
        raise ValueError("Cần ≥ 1 vector null, cùng độ dài.")
    return np.mean(np.vstack(arrays), axis=0)


def loco_choice_campaign_equal(p5, campaign, score_col="f1_mean20"):
    """Chỉ mô tả (w1_loco_choice.csv): như protocol_v3.loco_choice nhưng mỗi chiến dịch khác có trọng số bằng nhau (trung bình các trung bình theo chiến dịch)."""
    other = p5[p5["campaign"].ne(campaign) & p5["eligible"].astype(bool)]
    if other.empty:
        raise ValueError(f"Không có dòng eligible nào ngoài {campaign}.")
    mean_f1 = other.groupby(["campaign", "method", "direction"])[score_col].mean().groupby(["method", "direction"]).mean().unstack()
    direction = mean_f1.idxmax(axis=1)
    score = max(direction.index, key=lambda s: mean_f1.loc[s, direction[s]])
    return str(score), str(direction[score])


def f_verdict(counts, cfg):
    """F (f_feasibility + sv_decisions.f_counting): counts = {giao thức: {chiến dịch: số đợt có ≥ 1 ngày hợp lệ tại τend}}. Đạt ở một giao thức khi ≥ min_campaigns chiến dịch chính có ≥ min_episodes_with_valid_day đợt; F đạt khi đạt ở mọi giao thức bắt buộc."""
    rule, counting = cfg["f_feasibility"], cfg["sv_decisions"]["f_counting"]["params"]
    by_protocol = {}
    for protocol in counting["protocols_required"]:
        found = counts.get(protocol, {})
        ok = [c for c in rule["campaigns"] if int(found.get(c, 0)) >= int(rule["min_episodes_with_valid_day"])]
        by_protocol[protocol] = dict(n_episodes_with_valid_day={c: int(found.get(c, 0)) for c in rule["campaigns"]}, campaigns_ok=ok, n_ok=len(ok), passed=len(ok) >= int(rule["min_campaigns"]))
    return dict(by_protocol=by_protocol, passed=all(item["passed"] for item in by_protocol.values()), rule=rule["rule_text"])


def r3_share(cfg):
    """Ngưỡng tỷ lệ vượt của R3 đọc từ r3.win_share_min: chuỗi phải bắt đầu bằng phân số "a/b" (ví dụ "2/3 chiến dịch ..."), 0 < a/b ≤ 1; không tách được thì raise (không có giá trị mặc định)."""
    import re
    from fractions import Fraction
    text = cfg.get("r3", {}).get("win_share_min")
    found = re.match(r"\s*(\d+)\s*/\s*(\d+)(?!\d)", text) if isinstance(text, str) else None
    if found is None or int(found.group(2)) == 0:
        raise ValueError(f"r3.win_share_min = {text!r}: không tách được phân số a/b ở đầu chuỗi.")
    share = Fraction(int(found.group(1)), int(found.group(2)))
    if not 0 < share <= 1:
        raise ValueError(f"r3.win_share_min = {text!r}: phân số {share} ngoài (0, 1].")
    return share


def r3_verdict(verdicts, eligible, cfg, f_passed=True):
    """R3 (D4): verdicts = {giao thức: {chiến dịch: verdict của compare}}, eligible = {giao thức: chiến dịch chính có ≥ min_episodes đợt có ngày hợp lệ}.

    Ủng hộ ở một giao thức khi n_vượt / n_đủ_điều_kiện ≥ win_share_min (phân số chính xác) và không thua ở chiến dịch đủ điều kiện nào. R3 = ủng hộ chỉ khi ủng hộ ở mọi giao thức bắt buộc; F không đạt → không áp dụng.
    """
    from fractions import Fraction
    from src.eval.protocol_v3 import LOSE, WIN
    share = r3_share(cfg)
    table = {}
    for protocol in cfg["r3"]["protocols_required"]:
        found, ok = verdicts.get(protocol, {}), [c for c in cfg["f_feasibility"]["campaigns"] if c in set(eligible.get(protocol, ()))]
        wins, loses = [c for c in ok if found.get(c) == WIN], [c for c in ok if found.get(c) == LOSE]
        supported = bool(ok) and Fraction(len(wins), len(ok)) >= share and not loses
        table[protocol] = dict(verdicts={c: found.get(c) for c in ok}, n_eligible=len(ok), n_win=len(wins), n_lose=len(loses), supported=supported)
    if not f_passed:
        verdict = R3_NA
    else:
        verdict = R3_SUPPORT if all(item["supported"] for item in table.values()) else R3_REJECT
    return dict(by_protocol=table, win_share_min=str(share), verdict=verdict)


def w1_trivial_table(current, scores_fn, permutation_seeds, half_scores=("days_episode", "days_history"), half_value=0.5, tolerance=1e-12):
    """Như w1_trivial_rows nhưng trả đủ bảng permutation_scores (method = điểm, direction, auc, f1_mean20, f1_min, f1_max, f1_std, ...) cho W1-real; assert AUC của half_scores = half_value."""
    labels = ~current.groupby("accountid")["is_control"].first()
    scores = scores_fn(current)
    if list(scores.columns) != list(W1_SCORES):
        raise ValueError(f"Điểm W1 phải là {list(W1_SCORES)}, nhận {list(scores.columns)}.")
    found = permutation_scores(scores, labels, list(permutation_seeds))
    for row in found.loc[found["method"].isin(half_scores)].to_dict("records"):
        if abs(row["auc"] - half_value) > tolerance:
            raise AssertionError(f"W1: AUC của {row['method']}/{row['direction']} = {row['auc']} ≠ {half_value} (DW1 cắt sai?).")
    return found
