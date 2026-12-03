"""D1 (Review 05 §6.2): điểm số ngày hiện diện trong P5 ở GOC và VC, 20 hoán vị bí danh, TRIV_LOCO-v4, so sánh B1-chuẩn ở q = 25% và quy tắc R1.

Không chạy lại B1 (đọc CSV đã commit). Luồng, cap và mốc dựng bằng load_campaign (T9 P1–P4), io_marks, vc_stream, vc_marks (VC). Ra reports/D1/ (không accountid).
--preflight: chỉ 3 điểm cũ (không tính điểm số ngày hiện diện), chạy các kiểm tra tái lập, không ghi tệp.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_p6_vc import read_results  # noqa: E402
from scripts.run_p6_vc import git_state, load_campaign  # noqa: E402
from scripts.run_t7 import package_versions  # noqa: E402
from src.eval.p6_variants import ceil_k, io_marks, vc_marks, vc_stream  # noqa: E402
from src.eval.presence import PRESENCE, permutation_scores, presence_baseline_scores, presence_label_stats, r1_statements  # noqa: E402
from src.eval.protocol_v3 import compare, f1_floor, loco_choice, normalized_gain, seed_average  # noqa: E402
from src.eval.seckin_protocol import baseline_scores, observed_at  # noqa: E402
from src.eval.t7_checkpoints import assert_not_future, format_tau, load_config  # noqa: E402

Mark = namedtuple("Mark", ["episode", "tau"])
MARK = ["episode", "checkpoint_type", "checkpoint_value"]
BASE = ["protocol", "campaign", "episode", "checkpoint_type", "checkpoint_value", "q", "tau", "n_io", "n_ctrl", "io_actions_episode", "eligible"]
P5_COLUMNS = [*BASE, "method", "direction", "auc", "f1_mean20", "f1_min", "f1_max", "f1_std", "oracle_k_mean", "n_permutations", "floor", "G"]
BEST = ("TRIV_best_v4", "max10")
FIRST = ["tau", "n_io", "n_ctrl", "io_actions_episode"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_files(config_dir=None):
    """paths.json, vc.json, p6.json của configs/ (mặc định) hoặc config_dir (vd. configs/t9c); d1.json theo d1_config của paths.json đó."""
    base = ROOT / (config_dir or "configs")
    return {"paths": base / "paths.json", "vc": base / "vc.json", "p6": base / "p6.json"}


def load_cfgs(config_dir=None):
    """paths.json, d1.json (qua d1_config), vc.json, p6.json, t7.json (load_config), t12.json."""
    files = config_files(config_dir)
    paths = json.loads(files["paths"].read_text(encoding="utf-8"))
    read = lambda path: json.loads((ROOT / path).read_text(encoding="utf-8"))
    return paths, read(paths["d1_config"]), json.loads(files["vc"].read_text(encoding="utf-8")), json.loads(files["p6"].read_text(encoding="utf-8")), load_config(), read(paths["t12_config"])


def input_dirs(paths, vc, p6):
    return {"t12_output_dir": ROOT / paths["t12_output_dir"], "t9_output_dir": ROOT / paths["t9_output_dir"], "vc_output_dir": ROOT / vc["output_dir"], "p6_output_dir": ROOT / p6["output_dir"]}


def input_files(d1, dirs, campaigns):
    """Đường dẫn mọi CSV đầu vào; <campaign> được mở rộng cho campaigns (vc_results) và method_campaigns (p6_results), chỉ tệp có thật."""
    files = {}
    for name, spec in d1["inputs"].items():
        if name == "note":
            continue
        directory, file = dirs[spec[0]], spec[1]
        if "<campaign>" in file:
            for campaign in (d1["method_campaigns"] if name == "p6_results" else campaigns):
                path = directory / file.replace("<campaign>", campaign)
                if path.is_file():
                    files[f"{name}:{campaign}"] = path
        else:
            files[name] = directory / file
    return files


def b1_input_files(d1, dirs, campaigns, files):
    """Tệp cho B1 (b1_tables) và rule2: như files, trừ khi d1 có b1_inputs (T9c) thì các đầu vào trong b1_inputs.files đọc từ b1_inputs.dirs (kết quả B1 đã commit)."""
    spec = d1.get("b1_inputs")
    if not spec:
        return files
    found = input_files(d1, {**dirs, **{name: ROOT / path for name, path in spec["dirs"].items()}}, campaigns)
    names = set(spec["files"])
    return {**{key: path for key, path in files.items() if key.split(":")[0] not in names}, **{key: path for key, path in found.items() if key.split(":")[0] in names}}


def check_k(d1, vc, p2_path, control_min):
    """K_c = ceil(P90) của IO trên covered_c{control_min} (như check_k của run_p6_vc.py) và bằng k_c của configs/vc.json nếu có; lệch thì dừng."""
    table = pd.read_csv(p2_path)
    table = table.loc[table["scope"].eq(f"covered_c{control_min}") & table["label"].eq("IO")].set_index("campaign")
    for campaign in d1["campaigns"]:
        if campaign not in d1["k_c"] or campaign not in table.index:
            raise ValueError(f"Thiếu k_c hoặc dòng p2 cho {campaign}.")
        expected = ceil_k(table.loc[campaign, "p90"])
        if int(d1["k_c"][campaign]) != expected or (campaign in vc["k_c"] and int(vc["k_c"][campaign]) != expected):
            raise ValueError(f"k_c[{campaign}] = {d1['k_c'][campaign]} khác ceil(P90) = {expected} hoặc khác configs/vc.json. DỪNG.")


def scorer(preflight):
    """Điểm tại một mốc: đủ 5 điểm (presence_baseline_scores) hoặc, khi preflight, chỉ 3 điểm cũ (baseline_scores)."""
    if preflight:
        return lambda history, current, tau: baseline_scores(current)
    return presence_baseline_scores


def score_marks(protocol, campaign, source, marks, seeds, score_fn, q_main):
    """Chấm mọi mốc (kể cả không đạt nếu có ≥ 1 IO và ≥ 1 control) trên D(tau) của `source`; trả (dòng P5, thống kê nhãn ở q_main, số đếm mốc)."""
    rows, stats = [], []
    counts = dict(n_marks=len(marks), n_eligible=int(marks["eligible"].astype(bool).sum()), n_ineligible_scored=0, n_unscored=0)
    for mark in marks.to_dict("records"):
        base = dict(protocol=protocol, campaign=campaign, **{key: mark[key] for key in BASE[2:]})
        base["eligible"] = bool(base["eligible"])
        if int(mark["n_io"]) < 1 or int(mark["n_ctrl"]) < 1:
            counts["n_unscored"] += 1
            continue
        tau = mark["tau"]
        history, current = observed_at(source, Mark(mark["episode"], tau))
        assert_not_future(history["t_min"], tau, f"D1 {protocol} {campaign}")
        scores = score_fn(history, current, tau)
        labels = ~current.groupby("accountid")["is_control"].first()
        if int(labels.sum()) != int(mark["n_io"]) or int((~labels).sum()) != int(mark["n_ctrl"]):
            raise AssertionError(f"n_io/n_ctrl của tập đánh giá khác mốc tại {protocol} {campaign} đợt {mark['episode']}.")
        found = permutation_scores(scores, labels, seeds)
        floor = float(f1_floor(int(mark["n_io"]), int(mark["n_ctrl"])))
        found = found.assign(floor=floor, G=normalized_gain(found["f1_mean20"], floor))
        best = found.loc[found["f1_mean20"].idxmax()]
        found = pd.concat([found, pd.DataFrame([dict(method=BEST[0], direction=BEST[1], f1_mean20=best["f1_mean20"], floor=floor, G=best["G"])])], ignore_index=True)
        rows.extend({**base, **row} for row in found.to_dict("records"))
        counts["n_ineligible_scored"] += 0 if base["eligible"] else 1
        if base["eligible"] and mark["checkpoint_type"] == "io_pct" and np.isclose(mark["q"], q_main) and set(PRESENCE) <= set(scores.columns):
            stats.append(dict(protocol=protocol, campaign=campaign, episode=mark["episode"], **presence_label_stats(scores, labels)))
    return rows, stats, counts


# --- Kiểm tra tái lập ---
def p5_methods(frame):
    """Cột method P5_{điểm}_{chiều} của VC → (điểm, chiều)."""
    return frame.assign(score=frame["method"].str[3:].str.rsplit("_", n=1).str[0], direction=frame["method"].str.rsplit("_", n=1).str[1])


def check_marks(marks, vc_results, protocol, campaign):
    """Mọi mốc của ta (tau, n_io, n_ctrl, io_actions_episode, eligible) khớp mốc P5 của reports/VC/results_<campaign>.csv cùng giao thức; dừng nếu lệch."""
    columns = [*MARK, "tau", "n_io", "n_ctrl", "io_actions_episode", "eligible"]
    ours = marks[columns].astype({"episode": int, "checkpoint_value": int})
    theirs = vc_results.loc[vc_results["protocol"].eq(protocol) & vc_results["method"].str.startswith("P5_")].drop_duplicates(MARK)[columns].astype({"episode": int, "checkpoint_value": int})
    merged = ours.merge(theirs, on=MARK, how="outer", suffixes=("", "_file"), indicator=True)
    problems = []
    if not merged["_merge"].eq("both").all():
        problems.append(f"{int((~merged['_merge'].eq('both')).sum())} mốc chỉ có ở một bên")
    both = merged.loc[merged["_merge"].eq("both")]
    for column in ("n_io", "n_ctrl", "io_actions_episode"):
        if not both[column].astype(int).equals(both[f"{column}_file"].astype(int)):
            problems.append(column)
    if not both["tau"].map(format_tau).equals(both["tau_file"].map(format_tau)) or not both["eligible"].astype(bool).equals(both["eligible_file"].astype(bool)):
        problems.append("tau/eligible")
    if problems:
        raise AssertionError(f"Mốc {protocol} {campaign} khác reports/VC/results_{campaign}.csv: {problems}. DỪNG.")
    return len(both)


def max_diff(merged, left, right, what, tolerance):
    """max |left − right|; dừng nếu vượt tolerance hoặc không có dòng nào."""
    if merged.empty:
        raise AssertionError(f"{what}: không có dòng nào để đối chiếu.")
    diff = float((merged[left] - merged[right]).abs().max())
    if not diff < tolerance:
        raise AssertionError(f"{what}: lệch {diff} ≥ {tolerance}. DỪNG.")
    return diff


def reproduction_checks(p5, files, campaigns, tolerance):
    """(1) f1_mean20 LOCO-v3 (actions_per_active_day_low) GOC ↔ t12_triv_tiebreak.csv; (2) AUC 3 điểm cũ GOC ↔ p5_baselines.csv; (3) VC ↔ auc_vc của p5_vc_all_campaigns.csv; (4) AUC GOC/VC theo mốc ↔ reports/VC/results_<campaign>.csv."""
    out = {}
    old = p5.loc[p5["eligible"] & p5["method"].isin(["first_seen", "actions_per_active_day", "zero_delta_repost"])]
    goc, vc = old.loc[old["protocol"].eq("GOC")], old.loc[old["protocol"].eq("VC")]
    triv = pd.read_csv(files["t12_triv_tiebreak"])
    triv = triv.loc[triv["campaign"].isin(campaigns)]
    if len(triv):
        mine = goc.loc[goc["checkpoint_type"].eq("io_pct") & goc["method"].eq("actions_per_active_day") & goc["direction"].eq("low"), ["campaign", "q", "episode", "f1_mean20"]]
        merged = triv.assign(q_key=triv["q"].round(4)).merge(mine.assign(q_key=mine["q"].astype(float).round(4)).drop(columns="q"), on=["campaign", "q_key", "episode"], how="left", validate="one_to_one")
        if merged["f1_mean20"].isna().any() or triv["method"].ne("TRIV_actions_per_active_day_low").any():
            raise AssertionError("Thiếu (đợt, q) của t12_triv_tiebreak.csv trong P5 GOC của D1. DỪNG.")
        out["triv_reproduction"] = dict(n=len(merged), campaigns=sorted(triv["campaign"].unique()), max_abs_diff=max_diff(merged, "f1_mean20", "f1_mean", "f1_mean20 ↔ t12_triv_tiebreak.f1_mean", tolerance), passed=True)
    base = pd.read_csv(files["p5_baselines"])
    base = base.loc[base["campaign"].isin(campaigns) & base["eligible"].astype(bool)]
    merged = goc.merge(base[["campaign", *MARK, "method", "direction", "auc"]], on=["campaign", *MARK, "method", "direction"], how="outer", suffixes=("", "_t9"), indicator=True)
    if not merged["_merge"].eq("both").all():
        raise AssertionError(f"P5 GOC và p5_baselines.csv khác tập dòng ({merged['_merge'].value_counts().to_dict()}). DỪNG.")
    out["auc_goc_p5_baselines"] = dict(n=len(merged), max_abs_diff=max_diff(merged, "auc", "auc_t9", "AUC GOC ↔ p5_baselines.csv", tolerance), passed=True)
    agg = pd.read_csv(files["p5_vc_all_campaigns"])
    agg = agg.loc[agg["campaign"].isin(campaigns)]
    mean = vc.groupby(["campaign", "checkpoint_type", "checkpoint_value", "method", "direction"], as_index=False)["auc"].mean()
    merged = agg.merge(mean, left_on=["campaign", "checkpoint_type", "checkpoint_value", "score", "direction"], right_on=["campaign", "checkpoint_type", "checkpoint_value", "method", "direction"], how="left", suffixes=("_vcfile", ""))
    merged = merged.loc[merged["auc_vc"].notna() | merged["auc"].notna()]
    if merged["auc"].isna().any() or merged["auc_vc"].isna().any():
        raise AssertionError("auc_vc của p5_vc_all_campaigns.csv và P5 VC của D1 khác tập mốc. DỪNG.")
    out["auc_vc_p5_vc_all_campaigns"] = dict(n=len(merged), max_abs_diff=max_diff(merged, "auc", "auc_vc", "AUC VC ↔ p5_vc_all_campaigns.auc_vc", tolerance), passed=True)
    per_mark = {}
    for protocol, part in (("GOC", goc), ("VC", vc)):
        theirs = []
        for campaign in campaigns:
            key = f"vc_results:{campaign}"
            if key in files:
                frame = p5_methods(read_results(files[key].parent, files[key].name))
                frame = frame.loc[frame["protocol"].eq(protocol) & frame["method"].str.startswith("P5_") & frame["eligible"].eq(True)]
                theirs.append(frame.assign(checkpoint_value=frame["checkpoint_value"].astype(int), episode=frame["episode"].astype(int))[["campaign", *MARK, "score", "direction", "auc"]])
        if theirs:
            theirs = pd.concat(theirs, ignore_index=True)
            merged = part.loc[part["campaign"].isin(theirs["campaign"].unique())].merge(theirs.rename(columns={"score": "method"}), on=["campaign", *MARK, "method", "direction"], how="outer", suffixes=("", "_vcfile"), indicator=True)
            if not merged["_merge"].eq("both").all():
                raise AssertionError(f"P5 {protocol} của D1 và reports/VC/results_*.csv khác tập dòng. DỪNG.")
            per_mark[protocol] = dict(n=len(merged), max_abs_diff=max_diff(merged, "auc", "auc_vcfile", f"AUC {protocol} theo mốc ↔ reports/VC/results_*.csv", tolerance), passed=True)
    out["auc_per_mark_vc_results"] = per_mark
    return out


# --- LOCO ---
def loco_tables(p5, d1, files):
    """Lựa chọn LOCO-v4 (5 điểm) và LOCO-v3 (3 điểm, f1_mean20) mỗi giao thức × chiến dịch; đối chiếu v3 với T12 (GOC) và VC (VC)."""
    pool = p5.loc[p5["eligible"] & p5["method"].isin(d1["scores"]) & p5["direction"].isin(d1["directions"])]
    t12 = pd.read_csv(files["t12_loco_choice"]).set_index("campaign")
    vc = pd.read_csv(files["vc_loco_choice"])
    vc = vc.loc[vc["protocol"].eq("VC")].set_index("campaign")
    rows, picks = [], {}
    for protocol in d1["protocols"]:
        part = pool.loc[pool["protocol"].eq(protocol)]
        reference = t12 if protocol == "GOC" else vc
        for campaign in d1["campaigns"]:
            row = dict(protocol=protocol, campaign=campaign)
            for version, scores in (("v4", d1["scores"]), ("v3", d1["scores_v3"])):
                frame = part.loc[part["method"].isin(scores)]
                score, direction = loco_choice(frame, campaign, score_col="f1_mean20")
                other = frame.loc[frame["campaign"].ne(campaign)]
                chosen = other.loc[other["method"].eq(score) & other["direction"].eq(direction), "f1_mean20"]
                row.update({f"{version}_score": score, f"{version}_direction": direction, f"{version}_mean_f1_other": float(chosen.mean()), f"{version}_n_rows": len(other), f"{version}_n_campaigns": int(other["campaign"].nunique())})
                picks[(protocol, campaign, version)] = (score, direction)
            row["same_choice_as_v3"] = (row["v4_score"], row["v4_direction"]) == (row["v3_score"], row["v3_direction"])
            ref = reference.loc[campaign] if campaign in reference.index else None
            row.update(ref_file="t12_loco_choice.csv" if protocol == "GOC" else "vc_loco_choice.csv", ref_score=None if ref is None else ref["score"], ref_direction=None if ref is None else ref["direction"], v3_same_as_ref=None if ref is None else bool((row["v3_score"], row["v3_direction"]) == (ref["score"], ref["direction"])))
            rows.append(row)
    return pd.DataFrame(rows), picks


# --- So sánh q = 25% ---
def seed_table(frame):
    """Trung bình seed (seed_average) của f1_star theo đợt; đổi tên f1_star → f1."""
    table = seed_average(frame, keys=["campaign", "q", "episode", "method"], metrics=["f1_star"], first=FIRST)
    return table.rename(columns={"f1_star": "f1"})


def b1_tables(d1, files, tolerance_note):
    """M = B1_chuan ở q_main theo nguồn b1_sources (t12 / p6_main / vc); thêm đối chiếu T12 ↔ P6 main (max |ΔF1*|, không dừng)."""
    q_main = d1["comparison"]["q_main"]
    pe = pd.read_csv(files["t12_per_episode"])
    pe = pe.loc[pe["method"].eq(d1["comparison"]["method"]) & np.isclose(pe["q"], q_main)]
    tables, cross = {}, {}
    for protocol, sources in d1["b1_sources"].items():
        if protocol not in d1["protocols"]:
            continue
        for campaign in d1["method_campaigns"]:
            source = sources.get(campaign)
            p6 = None
            if f"p6_results:{campaign}" in files:
                raw = read_results(files[f"p6_results:{campaign}"].parent, files[f"p6_results:{campaign}"].name)
                raw = raw.loc[raw["protocol"].eq("P6") & raw["variant"].eq("main") & raw["method"].eq("B1_chuan") & np.isclose(raw["q"].astype(float), q_main) & raw["eligible"].eq(True)]
                p6 = seed_table(raw) if len(raw) else None
            if source == "t12":
                table = pe.loc[pe["campaign"].eq(campaign), ["campaign", "q", "episode", "method", *FIRST, "f1", "n_seeds"]]
                if p6 is not None and protocol == "GOC":
                    merged = table.merge(p6, on="episode", suffixes=("", "_p6"), validate="one_to_one")
                    same = len(merged) == len(table) == len(p6) and merged["tau"].map(format_tau).equals(merged["tau_p6"].map(format_tau)) and merged["n_io"].astype(int).equals(merged["n_io_p6"].astype(int)) and merged["n_ctrl"].astype(int).equals(merged["n_ctrl_p6"].astype(int))
                    cross[campaign] = dict(n_t12=len(table), n_p6=len(p6), n_paired=len(merged), marks_match=bool(same), max_abs_diff_f1=float((merged["f1"] - merged["f1_p6"]).abs().max()), mean_abs_diff_f1=float((merged["f1"] - merged["f1_p6"]).abs().mean()), n_seeds_t12=int(merged["n_seeds"].iloc[0]), n_seeds_p6=int(merged["n_seeds_p6"].iloc[0]), note=tolerance_note)
            elif source == "p6_main":
                table = p6
            elif source == "vc":
                key = f"vc_results:{campaign}"
                raw = read_results(files[key].parent, files[key].name)
                raw = raw.loc[raw["protocol"].eq("VC") & raw["method"].eq("B1_chuan") & np.isclose(raw["q"].astype(float), q_main) & raw["eligible_vc"].eq(True) & raw["eligible"].eq(True)]
                table = seed_table(raw)
            else:
                raise ValueError(f"Nguồn B1 {source} của {protocol} {campaign} không hợp lệ.")
            if table is None or table.empty:
                raise ValueError(f"Không có B1_chuan {protocol} {campaign} ở q = {q_main}.")
            tables[(protocol, campaign)] = (table.assign(source=source), source)
    return tables, cross


def means(part, prefix):
    floor = f1_floor(part["n_io"].astype(float), part["n_ctrl"].astype(float))
    return {f"floor_{prefix}": float(floor.mean()), f"f1_{prefix}": float(part["f1"].mean()), f"G_{prefix}": float(normalized_gain(part["f1"], floor).mean())}


def compare_table(p5, d1, picks, tables):
    """compare(B1_chuan − R) theo đợt ở q_main cho từng (giao thức, chiến dịch có B1) × R × trọng số; ghép (đợt, tau) và assert tau, n_io, n_ctrl, io_actions_episode khớp."""
    cmp = d1["comparison"]
    method = cmp["method"]
    roles = {ref["name"]: ref["role"] for ref in cmp["refs"]}
    rows = []
    q25 = p5.loc[p5["eligible"] & p5["checkpoint_type"].eq("io_pct") & np.isclose(p5["q"].astype(float), cmp["q_main"])]
    for (protocol, campaign), (m_table, source) in tables.items():
        part = q25.loc[q25["protocol"].eq(protocol) & q25["campaign"].eq(campaign)]
        refs = {"TRIV_days_history_high": ("days_history", "high"), "TRIV_days_history_low": ("days_history", "low"), "TRIV_LOCO_v4": picks[(protocol, campaign, "v4")], "TRIV_LOCO_v3": picks[(protocol, campaign, "v3")]}
        for ref in [r["name"] for r in cmp["refs"]]:
            score, direction = refs[ref]
            r_table = part.loc[part["method"].eq(score) & part["direction"].eq(direction), ["episode", *FIRST, "f1_mean20"]].rename(columns={"f1_mean20": "f1"})
            paired = m_table[["episode", *FIRST, "f1"]].merge(r_table, on="episode", suffixes=("_m", "_r"), validate="one_to_one")
            if not paired["tau_m"].map(format_tau).equals(paired["tau_r"].map(format_tau)):
                raise AssertionError(f"tau của M và {ref} khác nhau ở {protocol} {campaign}. DỪNG.")
            for column in ("n_io", "n_ctrl", "io_actions_episode"):
                if not paired[f"{column}_m"].astype(int).equals(paired[f"{column}_r"].astype(int)):
                    raise AssertionError(f"{column} của M và {ref} khác nhau ở {protocol} {campaign}. DỪNG.")
            long = pd.concat([paired.assign(method=method, f1=paired["f1_m"]), paired.assign(method=ref, f1=paired["f1_r"])], ignore_index=True).rename(columns={"io_actions_episode_m": "io_actions_episode", "n_io_m": "n_io", "n_ctrl_m": "n_ctrl"})[["episode", "method", "f1", "io_actions_episode", "n_io", "n_ctrl"]]
            for weighting, column in cmp["weightings"].items():
                result = compare(long, method, ref, delta=cmp["delta"], n_boot=cmp["n_boot"], seed=cmp["bootstrap_seed"], weights=column, min_episodes=cmp["min_episodes"])
                rows.append(dict(protocol=protocol, campaign=campaign, q=cmp["q_main"], method=method, ref=ref, ref_score=score, ref_direction=direction, role=roles[ref], m_source=source, weighting=weighting, primary=weighting == cmp["primary_weighting"], n_episodes_m=len(m_table), n_episodes_r=len(r_table), n=result["n"], mean_d=result["mean"], lo=result["lo"], hi=result["hi"], verdict=result["verdict"], **means(long.loc[long["method"].eq(method)], "M"), **means(long.loc[long["method"].eq(ref)], "R")))
    table = pd.DataFrame(rows)
    return table.assign(r1_statement=r1_statements(table))


# --- Bảng tổng hợp ---
def summary_table(p5, stats, q_main):
    """Trung bình theo (protocol, campaign, mốc, method, direction) trên đợt eligible; thêm trung vị/trung bình days_* theo nhãn ở q_main (trung bình qua đợt)."""
    keys = ["protocol", "campaign", "checkpoint_type", "checkpoint_value", "q", "method", "direction"]
    eligible = p5.loc[p5["eligible"]].assign(f1_range=lambda d: d["f1_max"] - d["f1_min"])
    summary = eligible.groupby(keys, as_index=False, dropna=False).agg(n_episodes=("episode", "nunique"), auc_mean=("auc", "mean"), f1_mean20_mean=("f1_mean20", "mean"), f1_std_mean=("f1_std", "mean"), f1_range_max=("f1_range", "max"), floor_mean=("floor", "mean"), G_mean=("G", "mean"))
    if stats:
        frame = pd.DataFrame(stats).groupby(["protocol", "campaign"]).mean(numeric_only=True).drop(columns="episode")
        n_ep = pd.DataFrame(stats).groupby(["protocol", "campaign"])["episode"].nunique()
        extra = []
        for (protocol, campaign), row in frame.iterrows():
            for score in PRESENCE:
                extra.append(dict(protocol=protocol, campaign=campaign, checkpoint_type="io_pct", method=score, label_stats_episodes=int(n_ep.loc[(protocol, campaign)]), **{f"{label}_{stat}_over_episodes": row[f"{score}_{label}_{stat}"] for label in ("io", "ctrl") for stat in ("median", "mean")}))
        extra = pd.DataFrame(extra)
        is_q = summary["checkpoint_type"].eq("io_pct") & np.isclose(summary["q"].astype(float), q_main)
        summary = pd.concat([summary.loc[~is_q], summary.loc[is_q].merge(extra, on=["protocol", "campaign", "checkpoint_type", "method"], how="left")], ignore_index=True).sort_values(keys, kind="stable").reset_index(drop=True)
    return summary


def auc_q25(summary, q_main):
    part = summary.loc[summary["checkpoint_type"].eq("io_pct") & np.isclose(summary["q"].astype(float), q_main) & summary["method"].isin(PRESENCE)]
    return part.assign(triv_method="TRIV_" + part["method"] + "_" + part["direction"])[["protocol", "campaign", "triv_method", "method", "direction", "n_episodes", "auc_mean", "f1_mean20_mean", "floor_mean", "G_mean"]].reset_index(drop=True)


def rule2_old_vc(files, compare_rows):
    """R1 rule_2 áp lên dòng VC Catalonia (trọng số đều) của vc_compare_q25.csv."""
    old = pd.read_csv(files["vc_compare_q25"])
    old = old.loc[old["protocol"].eq("VC") & old["campaign"].eq("Catalonia") & old["weighting"].eq("equal") & old["comparison"].str.contains("TRIV_LOCO")]
    days = compare_rows.loc[compare_rows["protocol"].eq("VC") & compare_rows["campaign"].eq("Catalonia") & compare_rows["weighting"].eq("equal") & compare_rows["ref"].eq("TRIV_days_history_high")]
    if old.empty or days.empty:
        return None
    old, days = old.iloc[0], days.iloc[0]
    usable = old["verdict"] == "vượt" and days["verdict"] == "vượt"
    return dict(vc_compare_q25=dict(mean_d=float(old["mean_d"]), lo=float(old["ci95_low"]), hi=float(old["ci95_high"]), verdict=old["verdict"]), days_history_high=dict(mean_d=float(days["mean_d"]), lo=float(days["lo"]), hi=float(days["hi"]), verdict=days["verdict"]), usable_as_coordination_evidence=bool(usable))


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaigns", nargs="+", default=None, help="Mặc định campaigns của configs/d1.json. Chỉ dùng cho --preflight.")
    parser.add_argument("--preflight", action="store_true", help="Chỉ 3 điểm cũ + kiểm tra tái lập; không ghi tệp.")
    parser.add_argument("--config-dir", default=None, help="Bộ config khác (vd. configs/t9c): paths.json, vc.json, p6.json trong thư mục này, d1.json theo d1_config; mặc định configs/.")
    args = parser.parse_args(argv)
    if args.campaigns and not args.preflight:
        raise SystemExit("--campaigns chỉ dùng với --preflight; lần chạy chính dùng campaigns của configs/d1.json.")
    return args


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    clock, started = perf_counter(), now()
    paths, d1, vc, p6, t7, t12 = load_cfgs(args.config_dir)
    if d1["tiebreak"]["permutation_seeds"] != t12["tiebreak"]["permutation_seeds"]:
        raise SystemExit("permutation_seeds của configs/d1.json khác configs/t12.json.")
    campaigns = args.campaigns or d1["campaigns"]
    dirs = input_dirs(paths, vc, p6)
    files = input_files(d1, dirs, campaigns)
    b1_files = b1_input_files(d1, dirs, campaigns, files)
    check_k(d1, vc, files["p2_account_day_activity"], t7["control_min"])
    state = git_state()
    out_dir = ROOT / paths["d1_output_dir"]
    if not args.preflight:
        if state["code_dirty"]:
            raise SystemExit("TỪ CHỐI: code_dirty = True. Commit + tag trước khi chạy.")
        if not state["tags"]:
            raise SystemExit("TỪ CHỐI: HEAD chưa có tag (cần d1-v1).")
        if (out_dir / d1["outputs"]["run"]).is_file():
            raise SystemExit(f"TỪ CHỐI: đã có {out_dir / d1['outputs']['run']}.")
    print(f"commit {state['commit']} tags {state['tags']} code_dirty={state['code_dirty']} preflight={args.preflight}", flush=True)
    score_fn = scorer(args.preflight)
    seeds, q_main = d1["tiebreak"]["permutation_seeds"], d1["comparison"]["q_main"]
    rows, stats, counts, mark_checks = [], [], {}, {}
    for campaign in campaigns:
        tick = perf_counter()
        stream, daily, episodes, checkpoints, rules = load_campaign(campaign, paths, t7)
        goc = io_marks(checkpoints, d1["q_values"], d1["day_values"])
        capped = vc_stream(stream, daily, episodes, d1["k_c"][campaign], rules, t7["control_min"])
        vcm = vc_marks(capped, episodes, rules, d1["q_values"], goc, d1["day_values"])
        sources = {"GOC": (stream, goc), "VC": (capped, vcm)}
        campaign_rows = []
        for protocol in d1["protocols"]:
            source, marks = sources[protocol]
            found, found_stats, found_counts = score_marks(protocol, campaign, source, marks, seeds, score_fn, q_main)
            campaign_rows.extend(found)
            stats.extend(found_stats)
            counts[f"{protocol}:{campaign}"] = found_counts
        key = f"vc_results:{campaign}"
        if key in files:
            vc_results = read_results(files[key].parent, files[key].name)
            mark_checks[campaign] = {protocol: check_marks(sources[protocol][1], vc_results, protocol, campaign) for protocol in d1["protocols"]}
        else:
            mark_checks[campaign] = "không có reports/VC/results_<campaign>.csv; bỏ kiểm tra mốc"
        rows.extend(campaign_rows)
        del stream, daily, capped
        print(f"[{campaign}] {len(campaign_rows)} dòng P5 | {perf_counter() - tick:.0f}s | tổng {perf_counter() - clock:.0f}s", flush=True)
    p5 = pd.DataFrame(rows, columns=P5_COLUMNS)
    p5["eligible"] = p5["eligible"].astype(bool)
    p5["tau"] = p5["tau"].map(format_tau)
    checks = dict(marks_vs_vc_results=mark_checks, **reproduction_checks(p5, files, campaigns, d1["checks"]["tolerance"]))
    print(json.dumps(checks, ensure_ascii=False, indent=1, default=str), flush=True)
    if args.preflight:
        print(f"PREFLIGHT xong (không ghi tệp), {perf_counter() - clock:.0f}s.")
        return
    loco, picks = loco_tables(p5, d1, files)
    tables, cross = b1_tables(d1, b1_files, "Lệch chỉ báo cáo, không dừng: T12 trung bình 5 seed (42–46), P6 main 3 seed (42–44).")
    compare_rows = compare_table(p5, d1, picks, tables)
    summary = summary_table(p5, stats, q_main)
    outputs = {d1["outputs"]["p5"]: p5, d1["outputs"]["summary"]: summary, d1["outputs"]["loco"]: loco, d1["outputs"]["compare"]: compare_rows, d1["outputs"]["auc_q25"]: auc_q25(summary, q_main)}
    for frame in outputs.values():
        if "accountid" in frame.columns:
            raise AssertionError("Output có cột accountid.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(out_dir / name, index=False)
    ineligible = {key: value["n_marks"] - value["n_eligible"] for key, value in counts.items()}
    payload = dict(task="D1", review=d1["review"], started_utc=started, ended_utc=now(), runtime_s=round(perf_counter() - clock, 1), commit=state["commit"], tags=state["tags"], code_dirty=state["code_dirty"], packages=package_versions(), python=sys.version.split()[0], platform=platform.platform(), config=d1, inputs={name: dict(path=str(path.relative_to(ROOT)).replace("\\", "/"), sha256=sha256(path)) for name, path in sorted(files.items()) if path.is_file()}, checks=checks, t12_vs_p6_main=cross, mark_counts=counts, n_ineligible_marks=ineligible, n_ineligible_marks_total=int(sum(ineligible.values())), loco_v4_differs_from_v3=loco.loc[~loco["same_choice_as_v3"], ["protocol", "campaign"]].to_dict("records"), r1_rule2_vc_catalonia=rule2_old_vc(b1_files, compare_rows), notes=dict(weights=d1["comparison"]["weights_note"], vc_presence=d1["presence_definition"]["vc"], best_v4=d1["tiebreak"]["best_v4"], ineligible=d1["scoring_ineligible"], b1=d1["b1_sources"]), outputs=sorted(outputs))
    if args.config_dir:
        payload.update(config_dir=args.config_dir, config_sha256={str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in [*config_files(args.config_dir).values(), ROOT / paths["d1_config"], ROOT / "configs" / "t7.json"]}, b1_inputs={name: dict(path=str(path.relative_to(ROOT)).replace("\\", "/"), sha256=sha256(path)) for name, path in sorted(b1_files.items()) if files.get(name) != path and path.is_file()})
    (out_dir / d1["outputs"]["run"]).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print("\n=== d1_auc_q25 ===", outputs[d1["outputs"]["auc_q25"]].round(3).to_string(index=False), sep="\n")
    print("\n=== d1_loco_v4_choice ===", loco.to_string(index=False), sep="\n")
    print("\n=== d1_compare_q25 ===", compare_rows[["protocol", "campaign", "ref", "weighting", "n", "mean_d", "lo", "hi", "verdict", "r1_statement"]].round(3).to_string(index=False), sep="\n")
    print(f"\nXong {perf_counter() - clock:.0f}s; commit {state['commit']} tags {state['tags']} code_dirty={state['code_dirty']}.")


if __name__ == "__main__":
    main()
