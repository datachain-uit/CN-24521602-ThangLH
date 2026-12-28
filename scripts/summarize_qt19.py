"""QT19 (Review-2026-12-07 §3.1, §3.2, §4 QT19, §6.1, §6.4): G vượt null (G_excess = G − trung bình G của null hoán vị nhãn) cho S4(i) và mọi so sánh giữa chế độ, giao thức.

Chỉ đọc CSV/JSON đã commit trong reports/W1, reports/NULL, reports/T13; không chạy lại B1, B0, TRIV hay null; ghi vào qt19_output_dir (configs/paths.json).
Không đổi kết luận đã chốt (S4(i), S4(ii), F, R3, S3b, H1(c)); các cờ thêm ở đây chỉ mô tả. Tham số bootstrap đọc từ configs/w1.json comparison.
Hiệu ghép cặp giữa mode dùng summarize_t13.paired (protocol_v3.compare), đúng hàm đã cho ra G_excess của w1_s4.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.summarize_null_t13 import to_json  # noqa: E402
from scripts.summarize_t13 import paired  # noqa: E402
from scripts.summarize_w1_sim import FLOOR_MISMATCH_MAX, stats_cfg  # noqa: E402
from src.eval.protocol_v3 import compare  # noqa: E402
from src.eval.w1 import load_w1_config, write_run_json  # noqa: E402

PATHS = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
DS2_KEY = ["scenario", "mode", "p1_methods", "data_seed", "method", "leiden_seed"]
REAL_KEY = ["campaign", "protocol", "episode", "day", "method", "leiden_seed"]
DS2_METHODS = ["B1_chuan", "B1_goc", "B0_K2", "B0_K3"]
NULL_METHODS = ["B1_chuan", "B0_K2", "B0_K3"]
REAL_METHODS = ["B1_chuan", "B0_K2", "B0_K3"]
POOL_ALL = "42-44"
METRICS = {"g_raw": "g", "g_excess": "g_excess", "floor": "floor"}
TOL_JOIN = 1e-9
TOL_REVIEW = 0.0005 + 1e-9
ACCOUNT_COLUMN = re.compile(r"account|user|author|screen_name|tweet_id|post_id", re.IGNORECASE)
ACCOUNT_VALUE = re.compile(r"^\d{9,}$")
UNIT_NOTE = "day_pool = cách tính của Review-2026-12-07 §3.2; episode = đơn vị chốt trước ở W1-real D1/D5 và đơn vị của cột > P95"
POOL_METHOD = "A: trung vị trên mọi cặp (data seed, Leiden seed) hợp lệ, 87 dòng (sim0) hoặc 90 dòng (sim1, sim2) mỗi ô ở pool 42-44; G_excess = trung vị của (g − g_null_mean) theo từng dòng."
POOL_REASON = "Cách A khớp cả 5 dòng bảng Review-2026-12-07 §3.1 tới 3 chữ số. Cách B (trung bình 3 Leiden seed trong từng data seed rồi lấy trung vị) cho G_excess của sim0 seckin_h0 là −0,181, không khớp −0,216 của review."
EPISODE_NULL = "Null của đợt = w1_real_per_episode.csv (row_kind = seed): g_null_mean_episode, above_p95_episode, tính theo D5 của W1-real (src/eval/w1.py:episode_null, trung bình theo chỉ số hoán vị các vector null của các ngày hợp lệ). G_excess đợt = g_observed_episode − g_null_mean_episode. Pool 42-44 theo đợt = trung bình 3 seed trong mỗi đợt rồi lấy trung vị theo đợt."
COVERAGE = "w1_null_g.csv chỉ có sim0–sim2 (không có sim3); sim0 chỉ có p1 = on; B1_goc không có null (null_available = false)."
DEVIATIONS = ["Cột G vượt null của Review-2026-12-07 §3.2 được tái lập theo đơn vị (ngày hợp lệ × Leiden 42–44) (g_excess_median_day_pool); cột (đợt × seed) > P95 theo đợt. Cả bốn cách (day_pool, day_L42, episode_L42, episode_pool) đều ghi trong qt19_w1_real.csv; đơn vị chính cần GVHD xác nhận 12/12.", "S4(i): quy tắc chốt có hai vế nối bằng HOẶC (mean < 0,10 hoặc CI 95% chứa 0); passes_locked_rule áp đủ hai vế như summarize_w1_sim.s4_i_decision. Các cờ ci_contains_0, ci_within_pm_0_10 chỉ mô tả, không phải tiêu chí."]
# Số của Review-2026-12-07 chỉ dùng để kiểm tái lập (dừng nếu lệch quá 3 chữ số); không dùng để tính.
REVIEW_31 = {("sim0", "clean"): (45, 0.082, 0.138, -0.048, 0.00), ("sim0", "seckin_u0"): (12, -0.500, -0.471, -0.027, 0.00), ("sim0", "seckin_h0"): (12, -0.667, -0.467, -0.216, 0.00), ("sim1", "clean"): (44, 0.882, 0.131, 0.760, 1.00), ("sim2", "clean"): (45, 0.950, 0.134, 0.815, 0.90)}
REVIEW_S4 = {"g_raw": (-0.618, -0.726, -0.512), "g_excess": (0.007, -0.091, 0.105)}
REVIEW_H1C = {("seckin_u0", "day7", "g_excess"): (0.359, 0.297, 0.424), ("seckin_u0", "day3", "g_raw"): (0.016, -0.048, 0.078), ("seckin_u0", "day3", "g_excess"): (0.175, 0.111, 0.239)}
REVIEW_32 = {("Catalonia", "GOC"): (221, 33, 0.931, -0.518, -0.567, -0.469, -0.230, 13), ("Catalonia", "VC"): (221, 33, 0.881, -0.190, -0.262, -0.120, 0.759, 85), ("Iran_5", "GOC"): (41, 11, 0.891, -0.634, -0.740, -0.510, -0.224, 27), ("Iran_5", "VC"): (41, 11, 0.818, -0.464, -0.641, -0.276, -0.099, 42), ("Russia_5", "GOC"): (325, 7, 0.886, -0.319, -0.384, -0.239, -0.017, 57), ("Russia_5", "VC"): (325, 7, 0.877, -0.206, -0.303, -0.114, 0.325, 71), ("Thailand", "GOC"): (73, 3, 0.823, -0.429, None, None, -0.112, 11), ("Thailand", "VC"): (73, 3, 0.780, -0.314, None, None, 0.173, 89)}


# --- Tệp nguồn ---
def source_paths(w1, ncfg):
    w1_dir, null_dir = ROOT / PATHS[w1["outputs"]["dir_key"]], ROOT / PATHS[ncfg["outputs"]["dir_key"]]
    out = w1["outputs"]
    names = [out["w1_sim"]["per_seed"], out["w1_sim"]["s4"], out["null"]["null_g"], out["w1_real"]["per_day"], out["w1_real"]["per_episode"], out["w1_real"]["compare"], out["w1_real"]["auc"], out["w1_real"]["f_r3"], out["run"]]
    paths = {name: w1_dir / name for name in names}
    paths[ncfg["outputs"]["per_unit"]] = null_dir / ncfg["outputs"]["per_unit"]
    paths[ncfg["outputs"]["summary"]] = null_dir / ncfg["outputs"]["summary"]
    paths["criteria.json"] = ROOT / ncfg["source_t13"]["criteria"]
    return paths


def sha256_files(paths):
    return {str(Path(path).relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def as_bool(series):
    return series.astype(str).eq("True")


# --- Hàm thuần ---
def g_excess(frame, g="g", null="g_null_mean"):
    """G vượt null = G − trung bình G của null hoán vị (Review-2026-12-07, quy ước; Review-2026-12-05 §6.3)."""
    return frame[g].astype(float) - frame[null].astype(float)


def paired_diff(a, b, cfg):
    """Hiệu ghép cặp a − b theo chỉ mục (data seed hoặc đợt) qua summarize_t13.paired; chỉ mục thiếu ở một bên bị loại."""
    result = paired(a.dropna(), b.dropna(), cfg)
    return dict(n_pairs=int(result["n"]), mean=result["mean"], lo=result["lo"], hi=result["hi"])


def locked_rule_flags(mean, lo, hi, rule, n_pairs=None, min_pairs=None):
    """Áp đúng quy tắc S4(i) đã chốt (configs/w1.json s4_w1.i): vế 1 mean < pass_if_mean_diff_lt, vế 2 CI 95% chứa 0 (nếu bật); đạt khi một trong hai vế đúng. Cờ ±ngưỡng chỉ mô tả."""
    if n_pairs is not None and min_pairs is not None and n_pairs < min_pairs:
        return dict(pass_clause_mean=None, pass_clause_ci=None, passes_locked_rule=None, ci_contains_0=None, ci_within_pm_0_10=dict(value=None, descriptive_only=True))
    clause_mean = bool(mean < rule["pass_if_mean_diff_lt"])
    contains = bool(lo <= 0 <= hi)
    clause_ci = bool(rule["pass_if_ci95_contains_zero"] and contains)
    bound = rule["pass_if_mean_diff_lt"]
    within = dict(value=bool(-bound <= lo and hi <= bound), bound=bound, descriptive_only=True, note="không phải quy tắc đã chốt; chỉ số đọc tham khảo")
    return dict(pass_clause_mean=clause_mean, pass_clause_ci=clause_ci, passes_locked_rule=bool(clause_mean or clause_ci), ci_contains_0=contains, ci_within_pm_0_10=within)


def assert_floor_equal_goc_vc(day, columns=("n_io", "n_ctrl", "floor")):
    """GOC và VC phải có cùng tập đánh giá theo từng (chiến dịch, đợt, ngày, phương pháp, Leiden seed): n_io, n_ctrl, mức sàn; lệch thì raise."""
    keys = ["campaign", "episode", "day", "method", "leiden_seed"]
    wide = day.pivot_table(index=keys, columns="protocol", values=list(columns), aggfunc="first")
    for column in columns:
        part = wide[column].astype(float)
        if not {"GOC", "VC"} <= set(part.columns) or part[["GOC", "VC"]].isna().any().any() or not np.allclose(part["GOC"], part["VC"], atol=TOL_JOIN, rtol=0):
            raise AssertionError(f"GOC và VC khác tập đánh giá ở cột {column}.")
    return True


def assert_no_account_ids(frame, name):
    """CSV đầu ra chỉ chứa số tổng hợp: không cột dạng accountid, không chuỗi số dài kiểu ID."""
    bad = [column for column in frame.columns if ACCOUNT_COLUMN.search(str(column))]
    if bad:
        raise AssertionError(f"{name}: cột dạng ID tài khoản {bad}.")
    for column in frame.columns:
        if frame[column].dtype == object or pd.api.types.is_string_dtype(frame[column]):
            values = frame[column].dropna().astype(str)
            if values.str.match(ACCOUNT_VALUE).any():
                raise AssertionError(f"{name}: giá trị dạng ID ở cột {column}.")
    return True


def near(value, expected):
    return expected is None or (value is not None and np.isfinite(value) and abs(value - expected) <= TOL_REVIEW)


def check(label, pairs, log):
    """pairs: [(tên, giá trị, kỳ vọng)]; ghi log, match = False nếu lệch quá 3 chữ số (không dừng, xem write_review_diff)."""
    log.extend([dict(item=f"{label}.{name}", value=value, review=expected, match=near(value, expected)) for name, value, expected in pairs])


def sign(value):
    return None if value is None or not np.isfinite(value) else int(np.sign(round(value, 12)))


# --- DS2-v2 ---
def load_ds2(per_seed_path, null_path, dataset="DS2-v2"):
    per = pd.read_csv(per_seed_path)
    per = per.loc[per["method"].isin(DS2_METHODS) & as_bool(per["eligible"])].copy()
    null = pd.read_csv(null_path, dtype={"episode": str, "day": str})
    null = null.loc[null["dataset"].eq(dataset)].copy()
    null["data_seed"] = null["data_seed"].astype(float).astype(int)
    null["above_p95"] = as_bool(null["above_p95"])
    cols = DS2_KEY + ["g_observed", "g_null_mean", "g_null_p95", "above_p95", "n_eval"]
    merged = per.drop(columns=["g_null_mean"]).merge(null[cols], on=DS2_KEY, how="left", validate="one_to_one", indicator=True)
    orphans = len(null) - int(merged["_merge"].eq("both").sum())
    if orphans:
        raise AssertionError(f"{orphans} dòng null DS2-v2 không ghép được với w1_sim_per_seed.csv.")
    merged["null_available"] = merged["_merge"].eq("both")
    if not merged.loc[merged["method"].isin(NULL_METHODS), "null_available"].all():
        raise AssertionError("Thiếu null cho B1_chuan/B0 ở dòng eligible.")
    both = merged.loc[merged["null_available"]]
    if (both["g"] - both["g_observed"]).abs().max() > TOL_JOIN or (both["n_io"] + both["n_ctrl"] - both["n_eval"]).abs().max() > 0:
        raise AssertionError("G hoặc n_eval của null khác w1_sim_per_seed.csv.")
    merged["n_eval"] = merged["n_io"] + merged["n_ctrl"]
    merged["g_excess"] = g_excess(merged)
    return merged.drop(columns=["_merge", "g_observed"])


def pools(leiden_seeds):
    out = {POOL_ALL: list(leiden_seeds)}
    out.update({str(seed): [seed] for seed in leiden_seeds})
    return out


def ds2_table(ds, leiden_seeds, b1):
    rows = []
    for (scenario, mode, p1, method), part in ds.groupby(["scenario", "mode", "p1_methods", "method"], sort=True):
        for pool, seeds in pools(leiden_seeds).items():
            cell = part.loc[part["leiden_seed"].isin(seeds)]
            if cell.empty:
                continue
            has_null = bool(cell["null_available"].all())
            main = p1 == "on" and method == b1 and pool == POOL_ALL
            rows.append(dict(scenario=scenario, mode=mode, mark="tau_end", p1_methods=p1, method=method, leiden_pool=pool, n_seeds=int(cell["data_seed"].nunique()), n_rows=len(cell), n_eval=cell["n_eval"].median(), n_io=cell["n_io"].median(), n_ctrl=cell["n_ctrl"].median(), floor=cell["floor"].median(), g_raw_median=cell["g"].median(), g_null_mean_median=cell["g_null_mean"].median() if has_null else np.nan, g_excess_median=cell["g_excess"].median() if has_null else np.nan, share_above_p95=cell["above_p95"].astype(float).mean() if has_null else np.nan, null_available=has_null, role="main" if main else "descriptive"))
    return pd.DataFrame(rows)


def by_seed(ds, scenario, mode, p1, method, leiden_seed, column):
    part = ds.loc[ds["scenario"].eq(scenario) & ds["mode"].eq(mode) & ds["p1_methods"].eq(p1) & ds["method"].eq(method) & ds["leiden_seed"].eq(leiden_seed)]
    if part["data_seed"].duplicated().any():
        raise ValueError("Nhiều dòng cho một data seed.")
    return part.set_index("data_seed")[column].astype(float).sort_index()


def mode_diff_table(ds, leiden_seeds, cfg, s4i, b1):
    clean = s4i["clean_mode"]
    rows = []
    for (scenario, p1, method), part in ds.groupby(["scenario", "p1_methods", "method"], sort=True):
        for mode in sorted(set(part["mode"]) - {clean}):
            if clean not in set(part["mode"]):
                continue
            for seed in leiden_seeds:
                a_eval, b_eval = by_seed(ds, scenario, mode, p1, method, seed, "n_eval"), by_seed(ds, scenario, clean, p1, method, seed, "n_eval")
                common = a_eval.index.intersection(b_eval.index)
                floor_a, floor_b = by_seed(ds, scenario, mode, p1, method, seed, "floor").loc[common].median(), by_seed(ds, scenario, clean, p1, method, seed, "floor").loc[common].median()
                for metric, column in METRICS.items():
                    if metric == "g_excess" and method not in NULL_METHODS:
                        continue
                    result = paired_diff(by_seed(ds, scenario, mode, p1, method, seed, column), by_seed(ds, scenario, clean, p1, method, seed, column), cfg)
                    main = scenario == s4i["scenario"] and mode == s4i["test_mode"] and p1 == s4i["p1_methods"] and method == b1 and seed == leiden_seeds[0]
                    rows.append(dict(scenario=scenario, mode_pair=f"{mode} − {clean}", mode_a=mode, mode_b=clean, p1_methods=p1, method=method, leiden_seed=seed, metric=metric, **result, floor_a=floor_a, floor_b=floor_b, floor_mismatch=bool(abs(floor_a - floor_b) > FLOOR_MISMATCH_MAX), floor_mismatch_max=FLOOR_MISMATCH_MAX, n_eval_a=a_eval.loc[common].median(), n_eval_b=b_eval.loc[common].median(), role="main" if main else "descriptive"))
    return pd.DataFrame(rows)


def diff_row(table, **where):
    mask = np.ones(len(table), dtype=bool)
    for key, value in where.items():
        mask &= table[key].eq(value).to_numpy()
    part = table.loc[mask]
    if len(part) != 1:
        raise ValueError(f"Cần đúng 1 dòng cho {where}, có {len(part)}.")
    return part.iloc[0]


# --- W1-real ---
def load_real_day(per_day_path, null_path):
    cols = ["campaign", "protocol", "role", "mark", "episode", "day", "method", "leiden_seed", "n_io", "n_ctrl", "eligible", "floor", "g", "g_null_mean", "g_null_p95", "above_p95"]
    day = pd.read_csv(per_day_path, usecols=cols, dtype={"day": str, "above_p95": str})
    day = day.loc[day["method"].isin(REAL_METHODS) & day["mark"].eq("tau_end") & as_bool(day["eligible"])].copy()
    null = pd.read_csv(null_path, dtype={"day": str})
    null = null.loc[null["dataset"].eq("real")].rename(columns={"scenario": "campaign", "mode": "protocol"})
    null["episode"] = null["episode"].astype(float).astype(int)
    merged = day.merge(null[REAL_KEY + ["g_observed", "g_null_mean", "n_eval"]], on=REAL_KEY, how="outer", validate="one_to_one", indicator=True, suffixes=("", "_null"))
    if not merged["_merge"].eq("both").all():
        raise AssertionError("w1_null_g.csv (real) và w1_real_per_day.csv không ghép 1–1.")
    if (merged["g"] - merged["g_observed"]).abs().max() > TOL_JOIN or (merged["g_null_mean"] - merged["g_null_mean_null"]).abs().max() > TOL_JOIN or (merged["n_io"] + merged["n_ctrl"] - merged["n_eval"]).abs().max() > 0:
        raise AssertionError("G, G null hoặc n_eval của null khác w1_real_per_day.csv.")
    merged["above_p95"] = as_bool(merged["above_p95"])
    merged["g_excess"] = g_excess(merged)
    return merged.drop(columns=["_merge", "g_observed", "g_null_mean_null"])


def load_real_episode(path):
    ep = pd.read_csv(path)
    ep = ep.loc[ep["mark"].eq("tau_end") & ep["row_kind"].eq("seed") & ep["method"].isin(REAL_METHODS)].copy()
    ep["leiden_seed"] = ep["leiden_seed"].astype(int)
    if (ep["g"] - ep["g_observed_episode"]).abs().max() > TOL_JOIN:
        raise AssertionError("g_observed_episode khác g của đợt.")
    ep["above_p95"] = as_bool(ep["above_p95_episode"])
    ep["g_null_mean"] = ep["g_null_mean_episode"]
    ep["g_excess"] = g_excess(ep, "g_observed_episode", "g_null_mean_episode")
    return ep


def episode_values(ep, campaign, protocol, method, seeds, column):
    """Giá trị theo đợt: một seed thì lấy thẳng; nhiều seed thì trung bình các seed trong mỗi đợt."""
    part = ep.loc[ep["campaign"].eq(campaign) & ep["protocol"].eq(protocol) & ep["method"].eq(method) & ep["leiden_seed"].isin(seeds)]
    return part.groupby("episode")[column].mean().sort_index()


def day_values(day, campaign, protocol, method, seed, column):
    part = day.loc[day["campaign"].eq(campaign) & day["protocol"].eq(protocol) & day["method"].eq(method) & day["leiden_seed"].eq(seed)]
    return part.set_index(part["episode"].astype(str) + "|" + part["day"])[column].astype(float).sort_index()


def real_table(day, ep, compare_rows, auc, w1):
    seeds = w1["methods"]["leiden_seeds"]
    main_seed = seeds[0]
    rows = []
    for (campaign, protocol, method), part in day.groupby(["campaign", "protocol", "method"], sort=True):
        l42 = part.loc[part["leiden_seed"].eq(main_seed)]
        e_all = ep.loc[ep["campaign"].eq(campaign) & ep["protocol"].eq(protocol) & ep["method"].eq(method)]
        e42 = e_all.loc[e_all["leiden_seed"].eq(main_seed)]
        out = dict(campaign=campaign, protocol=protocol, method=method, mark="tau_end", role="main" if campaign in w1["campaigns_main"] else "descriptive", n_valid_days=int(l42[["episode", "day"]].drop_duplicates().shape[0]), n_episodes=int(e42["episode"].nunique()), floor_median=e42["floor"].median(), floor_median_day=l42["floor"].median())
        for metric, column in (("g_raw", "g"), ("g_null_mean", "g_null_mean"), ("g_excess", "g_excess")):
            out[f"{metric}_median_day_pool"] = part[column].median()
            out[f"{metric}_median_day_L{main_seed}"] = l42[column].median()
            out[f"{metric}_median_episode_L{main_seed}"] = e42[column].median()
            out[f"{metric}_median_episode_pool"] = episode_values(ep, campaign, protocol, method, seeds, column).median()
        out["g_excess_main_column"] = "g_excess_median_day_pool"
        out["unit_note"] = UNIT_NOTE
        out["share_episode_above_p95"] = e_all["above_p95"].astype(float).mean()
        out["share_day_above_p95"] = part["above_p95"].astype(float).mean()
        cmp = compare_rows.loc[compare_rows["campaign"].eq(campaign) & compare_rows["protocol"].eq(protocol)]
        if len(cmp) != 1:
            raise ValueError(f"w1_compare.csv: cần 1 dòng chính cho {campaign}/{protocol}.")
        cmp = cmp.iloc[0]
        vol = auc.loc[auc["campaign"].eq(campaign) & auc["protocol"].eq(protocol) & auc["mark"].eq("tau_end") & auc["score"].eq(cmp["ref_score"]) & auc["direction"].eq(cmp["ref_direction"])]
        is_b1 = method == cmp["method"]
        out.update(triv_loco_score=cmp["ref_score"], triv_loco_direction=cmp["ref_direction"], diff_b1_vs_triv_loco=cmp["mean_d"] if is_b1 else np.nan, lo=cmp["lo"] if is_b1 else np.nan, hi=cmp["hi"] if is_b1 else np.nan, verdict=cmp["verdict"] if is_b1 else None, n_compare=int(cmp["n"]), auc_volume=float(vol["auc_mean_episodes"].iloc[0]), auc_column="auc_mean_episodes")
        rows.append(out)
    return pd.DataFrame(rows)


def protocol_diff_table(day, ep, w1):
    c = w1["comparison"]
    seeds, b1 = w1["methods"]["leiden_seeds"], w1["methods"]["b1"]
    main_seed = seeds[0]
    rows = []
    for campaign in sorted(day["campaign"].unique()):
        variants = [(str(main_seed), "episode", [main_seed], "main"), (POOL_ALL, "episode", seeds, "main"), (str(main_seed), "day", [main_seed], "descriptive")]
        for leiden, unit, use, role in variants:
            for metric, column in (("g_raw", "g"), ("g_excess", "g_excess")):
                if unit == "episode":
                    vc, goc = episode_values(ep, campaign, "VC", b1, use, column), episode_values(ep, campaign, "GOC", b1, use, column)
                else:
                    vc, goc = day_values(day, campaign, "VC", b1, use[0], column), day_values(day, campaign, "GOC", b1, use[0], column)
                joined = pd.concat({"VC": vc, "GOC": goc}, axis=1).dropna()
                per = joined.rename_axis("episode").reset_index().melt(id_vars="episode", var_name="method", value_name="f1")
                result = compare(per, "VC", "GOC", delta=c["delta"], n_boot=c["n_boot"], seed=c["bootstrap_seed"], min_episodes=c["min_episodes"])
                descriptive_only = result["n"] < c["min_episodes"]
                rows.append(dict(campaign=campaign, campaign_role="main" if campaign in w1["campaigns_main"] else "descriptive", method=b1, leiden=leiden, unit=unit, metric=metric, diff="VC − GOC", n=int(result["n"]), mean=result["mean"], lo=result["lo"], hi=result["hi"], descriptive_only_lt_min_episodes=bool(descriptive_only), floor_equal_goc_vc=True, role=role))
    return pd.DataFrame(rows)


def unit_sensitivity(real, w1):
    b1 = real.loc[real["method"].eq(w1["methods"]["b1"])]
    seed = w1["methods"]["leiden_seeds"][0]
    ways = ["g_excess_median_day_pool", f"g_excess_median_day_L{seed}", f"g_excess_median_episode_L{seed}", "g_excess_median_episode_pool"]
    flips = []
    for _, row in b1.iterrows():
        for other in ways[2:]:
            if sign(row[ways[0]]) != sign(row[other]):
                flips.append(dict(campaign=row["campaign"], protocol=row["protocol"], role=row["role"], day_pool=row[ways[0]], other_column=other, other=row[other]))
    main = b1.loc[b1["role"].eq("main")]
    counts = {way: {protocol: int((main.loc[main["protocol"].eq(protocol), way] > 0).sum()) for protocol in w1["protocols"]} for way in ways}
    return dict(method=w1["methods"]["b1"], sign_flips_vs_day_pool=flips, n_main_campaigns_g_excess_positive=counts, n_main_campaigns=int(main["campaign"].nunique()), note="Chỉ mô tả; không gắn verdict; không đổi F, R3. " + UNIT_NOTE)


# --- S4, H1(c), S3b ---
def metric_block(row, rule, min_pairs):
    flags = locked_rule_flags(row["mean"], row["lo"], row["hi"], rule, int(row["n_pairs"]), min_pairs)
    return dict(n_pairs=int(row["n_pairs"]), mean=row["mean"], ci=[row["lo"], row["hi"]], **flags)


def s4_block(diff, table, s4, w1, criteria):
    i, sv = w1["s4_w1"]["i"], w1["sv_decisions"]
    b1, seeds = w1["methods"]["b1"], w1["methods"]["leiden_seeds"]
    min_pairs = sv["s4_min_seeds"]["params"]["min_valid_seeds"]
    keys = dict(scenario=i["scenario"], mode_a=i["test_mode"], p1_methods=i["p1_methods"], method=b1)
    raw, exc = diff_row(diff, **keys, leiden_seed=seeds[0], metric="g_raw"), diff_row(diff, **keys, leiden_seed=seeds[0], metric="g_excess")
    locked = s4["i"]
    stored = locked["descriptive"]["floor_check"]["g_excess_diff"]
    if abs(raw["mean"] - locked["mean_diff"]) > 1e-12 or not np.allclose([raw["lo"], raw["hi"]], locked["ci"], atol=1e-12) or int(raw["n_pairs"]) != locked["n_pairs"]:
        raise AssertionError("Hiệu G thô tính lại khác w1_s4.json → i.")
    if abs(exc["mean"] - stored["mean_diff"]) > 1e-12 or not np.allclose([exc["lo"], exc["hi"]], stored["ci"], atol=1e-12) or int(exc["n_pairs"]) != stored["n_pairs"]:
        raise AssertionError("Hiệu G_excess tính lại khác w1_s4.json → i.descriptive.floor_check.g_excess_diff.")
    by_metric = {"g_raw": metric_block(raw, i, min_pairs), "g_excess": metric_block(exc, i, min_pairs)}
    if by_metric["g_raw"]["passes_locked_rule"] != locked["passed"]:
        raise AssertionError("passes_locked_rule của G thô khác verdict đã chốt.")
    sens = {str(seed): {metric: dict(n_pairs=int(r["n_pairs"]), mean=r["mean"], ci=[r["lo"], r["hi"]]) for metric in ("g_raw", "g_excess") for r in [diff_row(diff, **keys, leiden_seed=seed, metric=metric)]} for seed in seeds[1:]}
    modes = (i["clean_mode"], i["test_mode"])
    cells = {mode: diff_row(table, scenario=i["scenario"], mode=mode, p1_methods=i["p1_methods"], method=b1, leiden_pool=str(seeds[0])) for mode in modes}
    reason = {mode: dict(n_seeds=int(c["n_seeds"]), n_eval_median=c["n_eval"], n_io_median=c["n_io"], n_ctrl_median=c["n_ctrl"], floor_median=c["floor"], g_raw_median=c["g_raw_median"], g_null_mean_median=c["g_null_mean_median"], g_excess_median=c["g_excess_median"]) for mode, c in cells.items()}
    rule = dict(text=w1["s4_w1"]["rule_text"], source="configs/w1.json → s4_w1.rule_text", pass_if_mean_diff_lt=i["pass_if_mean_diff_lt"], pass_if_ci95_contains_zero=i["pass_if_ci95_contains_zero"], pass_logic=i["pass_logic"], keys_source="configs/w1.json → s4_w1.i.{pass_if_mean_diff_lt, pass_if_ci95_contains_zero, pass_logic}", rule_sidedness="một phía", sidedness=dict(clauses_joined_by="OR", clause_mean=f"mean < {i['pass_if_mean_diff_lt']}", clause_mean_lower_bound_checked=False, clause_ci="CI 95% chứa 0", consequence="Vế 1 không có cận dưới, nên mọi hiệu âm đều qua dù vế 2 sai.", example_g_raw=dict(mean=raw["mean"], ci=[raw["lo"], raw["hi"]], pass_clause_mean=by_metric["g_raw"]["pass_clause_mean"], pass_clause_ci=by_metric["g_raw"]["pass_clause_ci"], passes_locked_rule=by_metric["g_raw"]["passes_locked_rule"])), source_review="Review-2026-12-05 §6.2; cách đọc: Review-2026-12-07 §1, §4 QT19")
    verdict = dict(source="reports/W1/w1_s4.json → i", **{key: locked[key] for key in ("n_pairs", "mean_diff", "ci", "mean_lt_0_10", "ci_contains_0", "passed", "verdict")})
    ii = {}
    for scenario, entry in s4["ii"]["by_scenario"].items():
        extra = {pool: dict(g_excess_median=r["g_excess_median"], share_above_p95=r["share_above_p95"], g_raw_median=r["g_raw_median"], floor=r["floor"]) for pool in (str(seeds[0]), POOL_ALL) for r in [diff_row(table, scenario=scenario, mode=s4["ii"]["mode"], p1_methods=s4["ii"]["p1_methods"], method=b1, leiden_pool=pool)]}
        ii[scenario] = dict(source=f"reports/W1/w1_s4.json → ii.by_scenario.{scenario}", ref=entry["ref"], n_pairs=entry["n_pairs"], mean_diff=entry["mean_diff"], ci=entry["ci"], verdict=entry["verdict"], b1_null_by_leiden_pool=extra)
    s4_ii = dict(by_scenario=ii, verdict_as_locked=s4["ii"]["verdict"], note="S4(ii) so B1 với TRIV_LOCO trong cùng tập đánh giá (cùng ngày, cùng tài khoản) nên G thô so được; G_excess chỉ báo kèm; verdict không đổi.")
    v4 = criteria[f"world_mean={s4['world_mean']:g}"]["H1c"]["main"]
    return dict(s4_i=dict(rule_as_locked=rule, verdict_as_locked=verdict, by_metric=by_metric, leiden_main=seeds[0], leiden_sensitivity=sens, reason_raw_not_comparable=reason, h1c_v4_t13=dict(source=f"reports/T13/criteria.json → world_mean={s4['world_mean']:g}.H1c.main", paired_mean_diff=v4["paired_mean_diff"], ci=v4["ci"])), s4_ii=s4_ii)


def h1c_block(null_summary):
    h = null_summary["h1c"]
    out = {}
    for key, entry in h["paired_g_excess"].items():
        pair, mark = key.split("/")
        mode = pair.split("-")[0]
        cell_a, cell_b = h["cells"][f"{mode}/{mark}"], h["cells"][f"clean/{mark}"]
        out[f"{mode} − clean/{mark}"] = dict(mode=mode, mark=mark, n_pairs=entry["n_pairs"], g_raw=dict(mean=entry["t13_g_diff"]["mean_diff"], ci=entry["t13_g_diff"]["ci"], source="t13_g_diff (G của T13, như NULL)"), g_excess=dict(mean=entry["mean_diff"], ci=entry["ci"]), floor_a=entry["floor_median_test"], floor_b=entry["floor_median_clean"], floor_differs=entry["floor_differs"], g_null_mean_median_a=cell_a["g_null_mean_median"], g_null_mean_median_b=cell_b["g_null_mean_median"], g_excess_median_a=cell_a["g_excess_median"], g_excess_median_b=cell_b["g_excess_median"])
    return dict(source="reports/NULL/null_s3b_h1c.json → h1c (đọc, không tính lại)", scope=h["scope"], pairs=out)


def s3b_block(null_summary):
    s = null_summary["s3b"]
    cells = {}
    for key, entry in s["cells"].items():
        d = entry.get("g_excess_b1_minus_b0_k2")
        if d is None:
            continue
        cells[key] = dict(n_pairs=d["n_pairs"], g_raw=dict(mean=d["t13_g_b1_minus_b0_k2"]["mean_diff"], ci=d["t13_g_b1_minus_b0_k2"]["ci"]), g_excess=dict(mean=d["mean_diff"], ci=d["ci"]), b0_share_above_p95=entry.get("b0_share_above_p95"))
    return dict(source="reports/NULL/null_s3b_h1c.json → s3b.cells.*.g_excess_b1_minus_b0_k2 (đọc, không tính lại)", diff="B1_chuan − B0_K2, trước t0", scope=s["scope"], cells=cells)


def direction_differences(diff, h1c, s3b, proto):
    """Mọi so sánh mà hiệu G thô và hiệu G_excess khác dấu."""
    out = []
    keys = ["scenario", "mode_pair", "p1_methods", "method", "leiden_seed"]
    wide = diff.loc[diff["metric"].isin(["g_raw", "g_excess"])].pivot_table(index=keys, columns="metric", values="mean", aggfunc="first").dropna()
    for index, row in wide.iterrows():
        if sign(row["g_raw"]) != sign(row["g_excess"]):
            out.append(dict(where="qt19_mode_diff.csv", key=dict(zip(keys, [x if isinstance(x, str) else int(x) for x in index])), g_raw=row["g_raw"], g_excess=row["g_excess"]))
    for name, entry in h1c["pairs"].items():
        if sign(entry["g_raw"]["mean"]) != sign(entry["g_excess"]["mean"]):
            out.append(dict(where="h1c", key=name, g_raw=entry["g_raw"]["mean"], g_excess=entry["g_excess"]["mean"]))
    for name, entry in s3b["cells"].items():
        if sign(entry["g_raw"]["mean"]) != sign(entry["g_excess"]["mean"]):
            out.append(dict(where="s3b_vs_b0", key=name, g_raw=entry["g_raw"]["mean"], g_excess=entry["g_excess"]["mean"]))
    pk = ["campaign", "leiden", "unit"]
    pw = proto.pivot_table(index=pk, columns="metric", values="mean", aggfunc="first")
    for index, row in pw.iterrows():
        if sign(row["g_raw"]) != sign(row["g_excess"]):
            out.append(dict(where="qt19_protocol_diff.csv", key=dict(zip(pk, index)), g_raw=row["g_raw"], g_excess=row["g_excess"]))
    return out


# --- Kiểm tái lập ---
def review_checks(table, s4out, h1c, real, log):
    main = table.loc[table["role"].eq("main")]
    if len(main) != len(REVIEW_31):
        raise AssertionError(f"Cần {len(REVIEW_31)} dòng main ở qt19_ds2_table.csv, có {len(main)}.")
    for (scenario, mode), (n_eval, g, gn, gx, share) in REVIEW_31.items():
        r = diff_row(main, scenario=scenario, mode=mode)
        check(f"§3.1.{scenario}.{mode}", [("n_eval", r["n_eval"], n_eval), ("g_raw", r["g_raw_median"], g), ("g_null_mean", r["g_null_mean_median"], gn), ("g_excess", r["g_excess_median"], gx), ("share_above_p95", r["share_above_p95"], share)], log)
    for metric, (mean, lo, hi) in REVIEW_S4.items():
        b = s4out["s4_i"]["by_metric"][metric]
        check(f"§3.1.S4i.{metric}", [("mean", b["mean"], mean), ("lo", b["ci"][0], lo), ("hi", b["ci"][1], hi)], log)
    for (mode, mark, metric), (mean, lo, hi) in REVIEW_H1C.items():
        b = h1c["pairs"][f"{mode} − clean/{mark}"][metric]
        check(f"§3.1.H1c.{mode}.{mark}.{metric}", [("mean", b["mean"], mean), ("lo", b["ci"][0], lo), ("hi", b["ci"][1], hi)], log)
    b1 = real.loc[real["method"].eq("B1_chuan")]
    for (campaign, protocol), (days, eps, auc_v, d, lo, hi, gx, pct) in REVIEW_32.items():
        r = diff_row(b1, campaign=campaign, protocol=protocol)
        check(f"§3.2.{campaign}.{protocol}", [("n_valid_days", r["n_valid_days"], days), ("n_episodes", r["n_episodes"], eps), ("auc_volume", r["auc_volume"], auc_v), ("diff", r["diff_b1_vs_triv_loco"], d), ("lo", r["lo"] if lo is not None else None, lo), ("hi", r["hi"] if hi is not None else None, hi), ("g_excess_day_pool", r["g_excess_median_day_pool"], gx), ("share_episode_pct", round(100 * r["share_episode_above_p95"]), pct)], log)


def write_csv(frame, path):
    assert_no_account_ids(frame, Path(path).name)
    frame.to_csv(path, index=False, encoding="utf-8")


def write_review_diff(log, path):
    """Ghi mọi dòng đối chiếu với số review cũ (item, value, review, match); dòng lệch chỉ in CẢNH BÁO, không dừng. Trả số dòng lệch."""
    bad = [row for row in log if not row["match"]]
    for row in bad:
        print(f"CẢNH BÁO: {row['item']} = {row['value']}, review ghi {row['review']}.", flush=True)
    write_csv(pd.DataFrame(log, columns=["item", "value", "review", "match"]), path)
    return len(bad)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Thư mục ghi (mặc định qt19_output_dir của configs/paths.json).")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    w1 = load_w1_config()
    ncfg = read_json(ROOT / PATHS["null_config"])
    src = source_paths(w1, ncfg)
    before = sha256_files(src.values())
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / PATHS["qt19_output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    c = w1["comparison"]
    ci = w1["sv_decisions"]["s4_i_ci"]["params"]
    if (ci["n_boot"], ci["boot_seed"]) != (c["n_boot"], c["bootstrap_seed"]):
        raise AssertionError("comparison và sv_decisions.s4_i_ci khác n_boot/seed.")
    cfg = stats_cfg(c["n_boot"], c["bootstrap_seed"], c["delta"])
    seeds, b1 = w1["methods"]["leiden_seeds"], w1["methods"]["b1"]
    o = w1["outputs"]
    ds = load_ds2(src[o["w1_sim"]["per_seed"]], src[o["null"]["null_g"]])
    table = ds2_table(ds, seeds, b1)
    diff = mode_diff_table(ds, seeds, cfg, w1["s4_w1"]["i"], b1)
    s4, null_summary, criteria = read_json(src[o["w1_sim"]["s4"]]), read_json(src[ncfg["outputs"]["summary"]]), read_json(src["criteria.json"])
    s4out = s4_block(diff, table, s4, w1, criteria)
    h1c, s3b = h1c_block(null_summary), s3b_block(null_summary)
    day = load_real_day(src[o["w1_real"]["per_day"]], src[o["null"]["null_g"]])
    floor_equal = assert_floor_equal_goc_vc(day)
    ep = load_real_episode(src[o["w1_real"]["per_episode"]])
    cmp = pd.read_csv(src[o["w1_real"]["compare"]])
    cmp = cmp.loc[cmp["primary"].astype(str).eq("True") & cmp["mark"].eq("tau_end") & cmp["method"].eq(b1)]
    real = real_table(day, ep, cmp, pd.read_csv(src[o["w1_real"]["auc"]]), w1)
    proto = protocol_diff_table(day, ep, w1)
    log = []
    review_checks(table, s4out, h1c, real, log)
    summary = dict(task="QT19", review="Review-2026-12-07 §3.1, §3.2, §4 QT19, §6.1, §6.4", definition="G_excess = G − trung bình G của null hoán vị nhãn (Review-2026-12-05 §6.3)", main_metric_note="G_excess là chỉ số chính khi so giữa chế độ, giao thức hoặc chiến dịch; G thô và mức sàn báo kèm (Review-2026-12-07 §6.1). Không đổi kết luận đã chốt.", **s4out, h1c=h1c, s3b_vs_b0=s3b, w1_real_floor_equal_goc_vc=floor_equal, w1_real_unit_sensitivity=unit_sensitivity(real, w1), direction_differences_raw_vs_excess=direction_differences(diff, h1c, s3b, proto), coverage=COVERAGE)
    write_csv(table, out_dir / "qt19_ds2_table.csv")
    write_csv(diff, out_dir / "qt19_mode_diff.csv")
    write_csv(real, out_dir / "qt19_w1_real.csv")
    write_csv(proto, out_dir / "qt19_protocol_diff.csv")
    n_bad = write_review_diff(log, out_dir / "qt19_review_diff.csv")
    path = out_dir / "qt19_s4.json"
    path.write_text(json.dumps(to_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    after = sha256_files(src.values())
    if after != before:
        raise AssertionError("Tệp nguồn đổi trong lúc chạy.")
    payload = dict(task="QT19 summarize", review="Review-2026-12-07 §4 QT19, §6.4", interpreter=f"python {platform.python_version()}", sources_sha256_before=before, sources_sha256_after=after, sources_unchanged=True, comparison=dict(n_boot=c["n_boot"], bootstrap_seed=c["bootstrap_seed"], delta=c["delta"], min_episodes=c["min_episodes"], source="configs/w1.json → comparison"), leiden_pool_method=POOL_METHOD, leiden_pool_reason=POOL_REASON, episode_null=EPISODE_NULL, coverage=COVERAGE, review_match=to_json(log), deviations=DEVIATIONS, outputs=["qt19_ds2_table.csv", "qt19_mode_diff.csv", "qt19_s4.json", "qt19_w1_real.csv", "qt19_protocol_diff.csv"])
    write_run_json(out_dir / "run.json", "qt19", payload, args, {}, started_utc, experiment="QT19")
    print(f"Ghi {out_dir}: {len(log) - n_bad}/{len(log)} số review khớp.", flush=True)


if __name__ == "__main__":
    main()
