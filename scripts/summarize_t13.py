"""T13 bước 5: tóm tắt kết quả DS2-v2 và chấm tiêu chí S3a–c, H1, H1(c) (Review-2026-11-21 §6.7, §6.8; Review-2026-11-28 §6.3).

Đọc t13_results.csv, table2_v2.csv, t13_meta.csv; ghi summary/*.csv và criteria.json. Mọi ngưỡng đọc từ configs/t13.json.
CI: bootstrap theo data seed bằng compare của T12 (data seed đóng vai "đợt"). --no-criteria: không tính, không in S3a–c, H1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_t13 import mark_collisions  # noqa: E402
from src.eval.protocol_v3 import compare, f1_floor, loco_choice, normalized_gain  # noqa: E402

PATHS = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
RESULT_REQUIRED = ["campaign", "q", "method", "seed", "n_io", "n_ctrl", "eligible", "f1_star", "nmi", "homogeneity", "wp", "n_clusters_ge2", "runtime_s", "scenario", "mode", "p1_methods", "gamma_shape", "world_mean", "data_seed", "tau_rel_t0", "checkpoint_type", "auc", "tau"]
TABLE2_REQUIRED = ["variant", "data_seed", "community_seed", "pipeline", "configuration", "f1_star", "homogeneity", "weighted_precision", "nmi", "pattern_ok"]
META_REQUIRED = ["world", "data_seed", "scenario", "gamma_shape", "world_mean", "mode", "raised_share_coord_days", "raised_share_all_coord_days", "added_action_share", "fill_share"]
MECHANISM_META = ["n_coord_actions", "raised_share_coord_days", "raised_share_all_coord_days", "added_action_share", "io_active_days_mean", "ctrl_active_days_mean", "ctrl_one_day_share", "io_actions_per_active_day_median", "ctrl_actions_per_active_day_median", "n_ctrl_unique", "fill_share"]
# Cột được phép NaN: tỷ lệ bị nâng ở sim0, fill_share ở mode không lấy mẫu kiểu Seckin.
MECHANISM_NULLABLE = ["raised_share_coord_days", "raised_share_all_coord_days", "added_action_share", "fill_share"]
PARAM_KEYS = ["experiment", "review", "ds_version", "data_seeds", "table2", "world", "fallback_mean_actions_per_day", "gamma_shape_grid", "scenarios", "ctrl_cap_per_day", "clean_sample_from", "modes", "p1_methods", "runs", "marks", "seckin_control_check"]
GROUP = ["scenario", "mode", "p1_methods", "gamma_shape", "world_mean"]
START = pd.Timestamp("2020-01-01", tz="UTC")


def load_config():
    return json.loads((ROOT / PATHS["t13_config"]).read_text(encoding="utf-8"))


def require_columns(frame, columns, name):
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} thiếu cột: {missing}")


def require_seeds(frame, seeds, name):
    """Mỗi nhóm (kịch bản, mode, p1_methods, shape, mean) phải có đúng tập data seed mong đợi."""
    expected = set(int(seed) for seed in seeds)
    for key, part in frame.groupby(GROUP, dropna=False):
        found = set(part["data_seed"].astype(int))
        if found != expected:
            raise ValueError(f"{name} nhóm {dict(zip(GROUP, key))} thiếu seed {sorted(expected - found)}, thừa seed {sorted(found - expected)}.")


def mark_id(row):
    """Mã mốc ổn định giữa các seed: q0.25, pre1440m, day3, full_7d."""
    kind = row["checkpoint_type"]
    if kind == "q":
        return f"q{float(row['q']):.2f}"
    if kind == "pre_t0":
        return f"pre{int(round(-float(row['tau_rel_t0'])))}m"
    if kind == "day":
        return f"day{(pd.Timestamp(row['tau']) + pd.Timedelta(minutes=1) - START).days}"
    return str(kind)


def prepare_results(results, cfg, seeds):
    require_columns(results, RESULT_REQUIRED, "t13_results.csv")
    frame = results.copy()
    frame["data_seed"] = frame["data_seed"].astype(int)
    frame["eligible"] = frame["eligible"].astype(str).str.lower().eq("true")
    for column in ("gamma_shape", "world_mean", "q", "tau_rel_t0", "auc", "f1_star", "n_io", "n_ctrl", "seed"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    require_seeds(frame, seeds, "t13_results.csv")
    frame["mark"] = frame.apply(mark_id, axis=1)
    frame["floor"] = f1_floor(frame["n_io"], frame["n_ctrl"])
    frame["G"] = normalized_gain(frame["f1_star"], frame["floor"])
    return frame


def quantiles(values):
    values = pd.Series(values, dtype=float).dropna()
    return dict(n=len(values), median=values.median(), p10=values.quantile(0.1), p90=values.quantile(0.9))


def paired(a, b, cfg, delta=None):
    """Hiệu theo cặp a − b theo data seed (Series chỉ mục data seed) qua compare của T12: n, mean, lo, hi, verdict."""
    joined = pd.concat({"A": a, "B": b}, axis=1).dropna()
    per = joined.rename_axis("episode").reset_index().melt(id_vars="episode", var_name="method", value_name="f1")
    stats = cfg["stats"]
    return compare(per, "A", "B", delta=stats["delta"] if delta is None else delta, n_boot=stats["n_boot"], seed=stats["boot_seed"])


def series(frame, method, value):
    """Giá trị theo data seed của một method (một dòng mỗi seed)."""
    part = frame.loc[frame["method"].eq(method)]
    if part["data_seed"].duplicated().any():
        raise ValueError(f"{method}: nhiều dòng cho một data seed.")
    return part.set_index("data_seed")[value].astype(float)


TRIV_LOCO_SCORES = ("first_seen", "actions_per_active_day", "zero_delta_repost", "active_days")


def triv_loco(frame, scores=TRIV_LOCO_SCORES):
    """TRIV_LOCO theo data seed trong một nhóm mode × kịch bản × p1_methods × mốc: (điểm, chiều) chọn từ các seed còn lại bằng loco_choice của T12, trên 4 điểm (Review-2026-11-28 §6.3(4)).

    scores (tùy chọn, mặc định 4 điểm của T13): tập điểm ứng viên; W1-sim truyền 5 điểm của v4 (configs/w1.json trivial_scores.scores).
    """
    triv = frame.loc[frame["method"].str.match(rf"^TRIV_({'|'.join(scores)})_(high|low)$")].copy()
    triv["direction"] = triv["method"].str.rsplit("_", n=1).str[1]
    triv["method"] = triv["method"].str.replace(r"^TRIV_", "", regex=True).str.rsplit("_", n=1).str[0]
    triv["campaign"] = triv["data_seed"].astype(str)
    triv["F1_star"] = triv["f1_star"]
    out = {}
    for seed in sorted(triv["data_seed"].unique()):
        score, direction = loco_choice(triv, str(seed))
        own = triv.loc[triv["data_seed"].eq(seed) & triv["method"].eq(score) & triv["direction"].eq(direction), "f1_star"]
        out[seed] = float(own.iloc[0])
    return pd.Series(out, dtype=float)


def is_official(n_seeds, cfg):
    """Đủ số data seed của lần chạy chính thức: thiếu sim0 hoặc cột meta mới là lỗi; ít seed hơn (test, chạy khói) thì được phép thiếu."""
    return n_seeds >= len(cfg["data_seeds"])


def scope(frame, cfg, mean, p1_methods=None):
    """Phạm vi tiêu chí: p1_methods (mặc định criteria.scope; H1(c) truyền riêng), shape chính, world_mean; B0/B1 chỉ Leiden seed chính."""
    sc = cfg["criteria"]["scope"]
    part = frame.loc[frame["p1_methods"].eq(p1_methods or sc["p1_methods"]) & np.isclose(frame["gamma_shape"], cfg["world"]["gamma_shape"]) & np.isclose(frame["world_mean"], mean)]
    return part.loc[part["seed"].isna() | part["seed"].eq(sc["leiden_seed"])]


def at(frame, scenario, mode, mark):
    return frame.loc[frame["scenario"].eq(scenario) & frame["mode"].eq(mode) & frame["mark"].eq(mark)]


def require_group(frame, scenario, mode, what):
    if not (frame["scenario"].eq(scenario) & frame["mode"].eq(mode)).any():
        raise ValueError(f"Thiếu dữ liệu {what}: kịch bản {scenario}, mode {mode}.")


# --- Tiêu chí ---
def s3a(frame, cfg, scenario):
    c = cfg["criteria"]["s3a"]
    require_group(frame, scenario, c["mode"], "S3a")
    part = frame.loc[frame["scenario"].eq(scenario) & frame["mode"].eq(c["mode"]) & ~frame["checkpoint_type"].isin(c["exclude_checkpoint_types"])]
    lo, hi = c["auc_range"]
    marks = {}
    for mark, rows in part.groupby("mark"):
        entry = {}
        for score in c["scores"]:
            values = rows.loc[rows["method"].eq(f"TRIV_{score}_{c['direction']}") & rows["eligible"], "auc"]
            median = float(values.median()) if len(values) else np.nan
            entry[score] = dict(median_auc=median, n_seeds=int(values.notna().sum()), threshold=[lo, hi], passed=bool(lo <= median <= hi))
        marks[mark] = entry
    q_ref = part.loc[part["checkpoint_type"].eq("q") & np.isclose(part["q"], c["triv_best_before_q"])].groupby("data_seed")["tau_rel_t0"].first()
    before = part.loc[part["tau_rel_t0"] < part["data_seed"].map(q_ref)]

    def best_share(methods):
        """Tỷ lệ data seed có max f1_star trên methods bằng 1, theo mốc: {mốc: (tỷ lệ, số seed)}."""
        best = before.loc[before["method"].isin(methods)].groupby(["mark", "data_seed"])["f1_star"].max()
        return {mark: (float((values >= 1 - c["one_tolerance"]).mean()), len(values)) for mark, values in best.groupby(level="mark")}

    # TRIV_best của tiêu chí: 3 điểm chốt ở t13-v1, trên f1_mean20; dòng TRIV_best (4 điểm, có active_days) chỉ mô tả.
    three = [f"TRIV_{score}_{direction}" for score in c["triv_best_scores"] for direction in ("high", "low")]
    triv = {mark: dict(share_seeds_triv_best_1=share, n_seeds=n, scores=c["triv_best_scores"], threshold=c["triv_best_one_max_seed_share"], passed=bool(share <= c["triv_best_one_max_seed_share"])) for mark, (share, n) in best_share(three).items()}
    triv_v4 = {mark: dict(share_seeds_triv_best_1=share, n_seeds=n) for mark, (share, n) in best_share(["TRIV_best"]).items()}
    volume_ok = all(entry["actions_per_active_day"]["passed"] for entry in marks.values()) if "actions_per_active_day" in c["scores"] else None
    passed = all(e["passed"] for entry in marks.values() for e in entry.values()) and all(e["passed"] for e in triv.values())
    return dict(auc_by_mark=marks, triv_best_before_q=triv, triv_best_4_scores_descriptive=triv_v4, volume_passed=volume_ok, passed=bool(passed))


def s3b_values(frame, cfg, scenario, mode):
    c = cfg["criteria"]["s3b"]
    require_group(frame, scenario, mode, "S3b")
    part = frame.loc[frame["scenario"].eq(scenario) & frame["mode"].eq(mode)]
    pre = part.groupby("mark")["tau_rel_t0"].max()
    out = {}
    for mark in sorted(pre.index[pre < 0]):
        rows = part.loc[part["mark"].eq(mark)]
        g = series(rows, c["method"], "G")
        median = float(g.median())
        entry = dict(g_median=median, n_seeds=int(g.notna().sum()), g_median_max=c["g_median_max"], refs={})
        for ref in c["refs"]:
            result = paired(g, series(rows, ref, "G"), cfg)
            entry["refs"][ref] = dict(mean_diff=result["mean"], ci=[result["lo"], result["hi"]], ci_lo_max=c["ci_lo_max"], passed=bool(result["lo"] <= c["ci_lo_max"]))
        entry["passed"] = bool(median <= c["g_median_max"] and all(r["passed"] for r in entry["refs"].values()))
        out[mark] = entry
    return out


def s3b(frame, cfg, scenario):
    c = cfg["criteria"]["s3b"]
    marks = s3b_values(frame, cfg, scenario, c["mode"])
    report = {mode: s3b_values(frame, cfg, scenario, mode) for mode in c["report_modes"] if (frame["scenario"].eq(scenario) & frame["mode"].eq(mode)).any()}
    for values in report.values():
        for entry in values.values():
            entry.pop("passed")
            for ref in entry["refs"].values():
                ref.pop("passed")
    return dict(by_mark=marks, passed=bool(marks) and all(e["passed"] for e in marks.values()), descriptive=report)


def s3c_value(frame, cfg, scenario, mode, q, method):
    rows = at(frame, scenario, mode, f"q{q:.2f}")
    if rows.empty:
        raise ValueError(f"Thiếu dữ liệu S3c: {scenario}, {mode}, q = {q}.")
    loco = triv_loco(rows)
    result = paired(series(rows, method, "f1_star"), loco, cfg)
    return dict(method=method, ref="TRIV_LOCO", mean_diff=result["mean"], ci=[result["lo"], result["hi"]], delta=cfg["stats"]["delta"], verdict=result["verdict"], b1_median=float(series(rows, method, "f1_star").median()), loco_median=float(loco.median()))


def s3c(frame, cfg):
    c = cfg["criteria"]["s3c"]
    out = {}
    for scenario in c["scenarios"]:
        main = s3c_value(frame, cfg, scenario, c["mode"], c["q"], c["method"])
        main["passed"] = main["verdict"] == c["verdict_required"]
        report = [s3c_value(frame, cfg, scenario, c["mode"], q, method) for q in [c["q"], *c["report_q"]] for method in [c["method"], *c["report_methods"]] if not (q == c["q"] and method == c["method"])]
        out[scenario] = dict(main=main, report=report, passed=main["passed"])
    for scenario in c["report_scenarios"]:
        if (frame["scenario"].eq(scenario)).any():
            out[scenario] = dict(report=[s3c_value(frame, cfg, scenario, c["mode"], q, method) for q in [c["q"], *c["report_q"]] for method in [c["method"], *c["report_methods"]]], passed=None)
    return out


def h1_value(frame, cfg, scenario, q):
    c = cfg["criteria"]["h1"]
    method = f"TRIV_{c['score']}_{c['direction']}"
    clean, seckin = (at(frame, scenario, mode, f"q{q:.2f}") for mode in (c["clean_mode"], c["seckin_mode"]))
    if clean.empty or seckin.empty:
        raise ValueError(f"Thiếu dữ liệu H1: {scenario}, q = {q}.")
    a, b = series(seckin, method, "auc"), series(clean, method, "auc")
    result = paired(a, b, cfg)
    lo, hi = c["clean_auc_range"]
    entry = dict(clean_median_auc=float(b.median()), seckin_median_auc=float(a.median()), paired_mean_diff=result["mean"], ci=[result["lo"], result["hi"]], clean_auc_range=[lo, hi], seckin_auc_min=c["seckin_auc_min"], paired_ci_lo_gt=c["paired_ci_lo_gt"])
    entry["checks"] = dict(clean_in_range=bool(lo <= entry["clean_median_auc"] <= hi), seckin_high=bool(entry["seckin_median_auc"] >= c["seckin_auc_min"]), paired_ci_lo=bool(result["lo"] > c["paired_ci_lo_gt"]))
    entry["passed"] = all(entry["checks"].values())
    return entry


def h1(frame, cfg, scenarios):
    c = cfg["criteria"]["h1"]
    out = {scenario: dict(main=h1_value(frame, cfg, scenario, c["q"]), report={f"q{q:.2f}": h1_value(frame, cfg, scenario, q) for q in c["report_q"]}) for scenario in scenarios}
    n_pass = sum(out[s]["main"]["passed"] for s in scenarios)
    verdict = c["aggregate"]["all"] if n_pass == len(scenarios) else c["aggregate"]["some"] if n_pass else c["aggregate"]["none"]
    return dict(by_scenario=out, n_scenarios_passed=n_pass, aggregate=verdict)


def s3c_with_fail_rule(frame, cfg):
    """S3c và quy tắc khi không đạt: cả sim1 và sim2 đều không đạt thì ghi fail_rule_applied và nguyên văn s3c_fail_rule (không đổi tham số, không kích hoạt fallback)."""
    out = s3c(frame, cfg)
    applied = not any(out[scenario]["passed"] for scenario in cfg["criteria"]["s3c"]["scenarios"])
    return dict(out, fail_rule_applied=applied, **({"s3c_fail_rule": cfg["criteria"]["s3c_fail_rule"]} if applied else {}))


class MissingH1cData(ValueError):
    """Không có dữ liệu sim0 cho H1(c)."""


def g_at(frame, cfg, mode, mark, method, value="G"):
    """Giá trị theo data seed ở kịch bản của H1(c), một mode × mốc × method, chỉ dòng eligible; thiếu thì MissingH1cData."""
    scenario = cfg["criteria"]["h1c"]["scenario"]
    rows = at(frame, scenario, mode, mark)
    values = series(rows.loc[rows["eligible"]], method, value).dropna()
    if values.empty:
        raise MissingH1cData(f"Thiếu dữ liệu H1c: {scenario}, {mode}, {mark}, {method}, {value}.")
    return values


def h1c_pair(frame, cfg, mode, mark):
    """G(mode) − G(clean) ghép theo data seed eligible ở cả hai mode (method của H1(c)); trung vị G(clean) trên mọi seed clean eligible."""
    c = cfg["criteria"]["h1c"]
    clean, test = g_at(frame, cfg, c["clean_mode"], mark, c["method"]), g_at(frame, cfg, mode, mark, c["method"])
    result = paired(test, clean, cfg)
    return dict(mode=mode, ref_mode=c["clean_mode"], mark=mark, n_seeds_clean_median=len(clean), n_seeds_test=len(test), n_pairs=result["n"], clean_g_median=float(clean.median()), test_g_median=float(test.median()), paired_mean_diff=result["mean"], ci=[result["lo"], result["hi"]])


def h1c_descriptive(frame, cfg):
    """Mô tả, không có ngưỡng, ở mốc chính: phân phối G của B1 (clean, test) và của B0 (refs của S3b), hiệu ghép B1 − B0, số cụm ≥ 2 tài khoản."""
    c = cfg["criteria"]["h1c"]
    out = {}
    for mode in (c["clean_mode"], c["test_mode"]):
        g = g_at(frame, cfg, mode, c["mark"], c["method"])
        refs = {}
        for ref in cfg["criteria"]["s3b"]["refs"]:
            values = g_at(frame, cfg, mode, c["mark"], ref)
            result = paired(g, values, cfg)
            refs[ref] = dict(g=quantiles(values), b1_minus_ref_mean=result["mean"], ci=[result["lo"], result["hi"]], n_pairs=result["n"])
        out[mode] = dict(g=quantiles(g), share_seeds_g_above_clean_max=float((g > c["clean_g_median_max"]).mean()), n_clusters_ge2=quantiles(g_at(frame, cfg, mode, c["mark"], c["method"], "n_clusters_ge2")), refs=refs)
    return out


def h1c(frame, cfg):
    """H1(c) trên phạm vi riêng (p1_methods của h1c): kiểm tra 1 trung vị G(clean) ≤ ngưỡng; kiểm tra 2 hiệu ghép trung bình ≥ ngưỡng và cận dưới CI > ngưỡng."""
    c = cfg["criteria"]["h1c"]
    main = h1c_pair(frame, cfg, c["test_mode"], c["mark"])
    checks = dict(clean_g_median=bool(main["clean_g_median"] <= c["clean_g_median_max"]), paired_diff=bool(main["paired_mean_diff"] >= c["min_mean_diff"] and main["ci"][0] > c["paired_ci_lo_gt"]))
    report = [h1c_pair(frame, cfg, mode, mark) for mark in [c["mark"], *c["report_marks"]] for mode in [c["test_mode"], *c["report_modes"]] if not (mode == c["test_mode"] and mark == c["mark"])]
    return dict(scenario=c["scenario"], p1_methods=c["p1_methods"], method=c["method"], main=dict(main, thresholds={key: c[key] for key in ("clean_g_median_max", "min_mean_diff", "paired_ci_lo_gt")}, checks=checks), passed=all(checks.values()), report=report, descriptive=h1c_descriptive(frame, cfg), note=c["note"])


def h1c_or_missing(frame, cfg, n_seeds):
    """Lần chính thức thiếu dữ liệu sim0 thì lỗi; test hoặc chạy khói (ít seed hơn) thì passed = None kèm lý do."""
    try:
        return h1c(frame, cfg)
    except MissingH1cData as error:
        if is_official(n_seeds, cfg):
            raise
        return dict(passed=None, reason=str(error))


def evaluate_criteria(frame, cfg, n_seeds):
    """criteria.json cho mỗi world_mean có trong kết quả; mỗi tiêu chí có giá trị, CI, ngưỡng, đạt/không đạt. S3a–c, H1(a) chỉ dùng criteria.scope.scenarios (sim1–3)."""
    scenarios = cfg["criteria"]["scope"]["scenarios"]
    out = {}
    for mean in sorted(frame["world_mean"].dropna().unique()):
        part = scope(frame, cfg, mean)
        s3a_result = {scenario: s3a(part, cfg, scenario) for scenario in scenarios}
        volume_failed = any(r["volume_passed"] is False for r in s3a_result.values())
        out[f"world_mean={mean:g}"] = dict(
            S3a=s3a_result, S3b={scenario: s3b(part, cfg, scenario) for scenario in scenarios}, S3c=s3c_with_fail_rule(part, cfg), H1=h1(part, cfg, scenarios), H1c=h1c_or_missing(scope(frame, cfg, mean, cfg["criteria"]["h1c"]["p1_methods"]), cfg, n_seeds),
            fallback=dict(rule=cfg["fallback_rule"], s3a_volume_failed=volume_failed, n_seeds=n_seeds, eligible_to_trigger=bool(volume_failed and n_seeds == len(cfg["data_seeds"]) and float(mean) == float(cfg["world"]["mean_actions_per_day"]))),
        )
    return out


# --- Bảng tóm tắt ---
def table2_summary(table2, v1):
    """Bảng 2 v2 (hai biến thể) so với v1 (T6b): trung vị, P10–P90 của F1*, H, WP, NMI (v1 không có NMI) và tỷ lệ đúng mẫu.

    v1 không có n_io_clusters nên giữ tiêu chí đúng mẫu cũ (cột pattern_rule); v2 báo thêm phân phối n_io_clusters (tỷ lệ lượt chạy theo từng giá trị).
    """
    require_columns(table2, TABLE2_REQUIRED, "table2_v2.csv")
    frames = [table2.assign(version="v2_" + table2["variant"].astype(str))]
    if v1 is not None:
        v1 = v1.copy()
        v1["configuration"] = v1["configuration"].astype(str)
        keys = np.where(v1["configuration"].eq("3"), v1[["homogeneity", "weighted_precision"]].min(axis=1), v1[["f1_star", "homogeneity", "weighted_precision"]].min(axis=1))
        frames.append(v1.assign(version="v1", nmi=np.nan, pattern_ok=keys >= 1 - 1e-9))
    data = pd.concat(frames, ignore_index=True)
    data["pattern_ok"] = data["pattern_ok"].astype(str).str.lower().eq("true")
    rows = []
    for (version, pipeline, configuration), part in data.groupby(["version", "pipeline", data["configuration"].astype(str)]):
        row = dict(version=version, pipeline=pipeline, configuration=configuration, n_runs=len(part), pattern_rate=float(part["pattern_ok"].mean()), pattern_rule="cũ (Review-2026-11-21 §3.2)" if version == "v1" else "mới (Review-2026-11-28 §6.3(1))")
        for metric in ("f1_star", "homogeneity", "weighted_precision", "nmi"):
            stats = quantiles(pd.to_numeric(part[metric], errors="coerce"))
            row.update({f"{metric}_{key}": value for key, value in stats.items() if key != "n"})
        if "n_io_clusters" in part:
            counts = pd.to_numeric(part["n_io_clusters"], errors="coerce").dropna()
            row.update({f"n_io_clusters_{key}": value for key, value in quantiles(counts).items() if key != "n"})
            row["n_io_clusters_shares"] = "; ".join(f"{int(value)}: {share:.4f}" for value, share in counts.value_counts(normalize=True).sort_index().items())
        rows.append(row)
    return pd.DataFrame(rows)


def b1_role(p1_methods, mode, cfg):
    """Vai trò của dòng so B1 giữa các chế độ: p1_methods = on là chính; off là phụ, riêng sampling_only/rounding_only là phân rã."""
    c = cfg["b1_mode_comparison"]
    if p1_methods == c["main_p1"]:
        return "chính"
    return "phân rã" if p1_methods == c["decomposition"]["p1_methods"] and mode in c["decomposition"]["modes"] else "phụ"


def auc_summary(frame):
    """AUC và F1* của từng điểm tầm thường theo mode × kịch bản × p1 × shape × mean × mốc × chiều (chỉ dòng eligible)."""
    triv = frame.loc[frame["method"].str.startswith("TRIV_") & frame["eligible"]]
    rows = []
    for key, part in triv.groupby([*GROUP, "mark", "method"]):
        auc, f1 = quantiles(part["auc"]), quantiles(part["f1_star"])
        rows.append(dict(zip([*GROUP, "mark", "method"], key), n_seeds=auc["n"], auc_median=auc["median"], auc_p10=auc["p10"], auc_p90=auc["p90"], f1_median=f1["median"], f1_p10=f1["p10"], f1_p90=f1["p90"]))
    return pd.DataFrame(rows)


def model_summary(frame, leiden_seed, cfg):
    """F1*, sàn, G, NMI, H, WP, số cụm >= 2 và runtime của B0/B1 (Leiden seed chính) theo mode × kịch bản × p1 × mốc; role: bảng chính, phụ hay phân rã."""
    models = frame.loc[frame["method"].str.match(r"^(B0|B1)_") & frame["seed"].eq(leiden_seed)]
    rows = []
    for key, part in models.groupby([*GROUP, "mark", "method"]):
        row = dict(zip([*GROUP, "mark", "method"], key), role=b1_role(key[2], key[1], cfg), n_seeds=len(part), eligible_share=float(part["eligible"].mean()), n_io_median=part["n_io"].median(), n_ctrl_median=part["n_ctrl"].median())
        for metric in ("f1_star", "floor", "G", "nmi", "homogeneity", "wp", "n_clusters_ge2", "runtime_s"):
            stats = quantiles(pd.to_numeric(part[metric], errors="coerce"))
            row.update({f"{metric}_{name}": value for name, value in stats.items() if name != "n"})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_summary(frame, cfg):
    """Hiệu theo cặp (mode − ref_mode) theo data seed kèm CI bootstrap: AUC khối lượng (chiều cố định), F1* và G của B1-chuẩn/B1-gốc.

    ref_mode = clean; riêng chế độ phân rã ở p1_methods = off còn so với các refs khác của b1_mode_comparison (seckin_h0). role chỉ ghi cho dòng B1.
    """
    split = cfg["b1_mode_comparison"]["decomposition"]
    volume = f"TRIV_{cfg['volume_score']['score']}_{cfg['volume_score']['direction']}"
    leiden = cfg["criteria"]["scope"]["leiden_seed"]
    rows = []
    keys = ["scenario", "p1_methods", "gamma_shape", "world_mean", "mark"]
    for key, part in frame.groupby(keys):
        modes = set(part["mode"])
        pairs = [(mode, "clean") for mode in sorted(modes - {"clean"})]
        pairs += [(mode, ref) for ref in split["refs"] if ref != "clean" for mode in split["modes"] if key[1] == split["p1_methods"] and mode in modes]
        for mode, ref_mode in pairs:
            other, ref = part.loc[part["mode"].eq(mode)], part.loc[part["mode"].eq(ref_mode)]
            if ref.empty:
                continue
            for metric, method, value in ((f"auc_{volume}", volume, "auc"), ("f1_B1_chuan", "B1_chuan", "f1_star"), ("G_B1_chuan", "B1_chuan", "G"), ("f1_B1_goc", "B1_goc", "f1_star"), ("G_B1_goc", "B1_goc", "G")):
                pick = (lambda f: f.loc[f["seed"].eq(leiden)]) if method.startswith("B1") else (lambda f: f)
                a, b = series(pick(other), method, value), series(pick(ref), method, value)
                if a.dropna().empty or b.dropna().empty:
                    continue
                result = paired(a, b, cfg)
                rows.append(dict(zip(keys, key), mode=mode, ref_mode=ref_mode, role=b1_role(key[1], mode, cfg) if method.startswith("B1") else "", metric=metric, n=result["n"], mean_diff=result["mean"], median_diff=float((a - b).dropna().median()), ci_lo=result["lo"], ci_hi=result["hi"]))
    return pd.DataFrame(rows)


def raised_summary(meta):
    """Tỷ lệ bị nâng (i), (ii), (iii), tỷ lệ bổ sung control và Δt = 0 theo nhãn: trung vị và lớn nhất theo thế giới × shape × mean × kịch bản × mode."""
    require_columns(meta, META_REQUIRED, "t13_meta.csv")
    columns = [column for column in meta.columns if column.startswith(("raised_share", "added_action_share", "fill_share", "dz_"))]
    data = meta.copy()
    for column in columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    keys = ["world", "gamma_shape", "world_mean", "scenario", "mode"]
    grouped = data.groupby(keys, dropna=False)[columns]
    return grouped.median().add_suffix("_median").join(grouped.max().add_suffix("_max")).join(data.groupby(keys, dropna=False).size().rename("n_seeds")).reset_index()


def shape_summary(frame, cfg):
    """Độ nhạy shape: AUC khối lượng và xuất hiện đầu tiên (chiều thấp) ở q chính, mọi mode, p1_methods = off."""
    methods = [f"TRIV_{cfg['volume_score']['score']}_{cfg['volume_score']['direction']}", f"TRIV_{cfg['first_seen_score']['score']}_{cfg['first_seen_score']['direction']}"]
    part = frame.loc[frame["p1_methods"].eq("off") & frame["mark"].eq(f"q{cfg['marks']['q_main']:.2f}") & frame["method"].isin(methods) & frame["eligible"]]
    rows = []
    for key, rows_part in part.groupby(["world_mean", "gamma_shape", "scenario", "mode", "method"]):
        stats = quantiles(rows_part["auc"])
        rows.append(dict(zip(["world_mean", "gamma_shape", "scenario", "mode", "method"], key), n_seeds=stats["n"], auc_median=stats["median"], auc_p10=stats["p10"], auc_p90=stats["p90"]))
    return pd.DataFrame(rows)


def leiden_check(frame, cfg):
    """Tính gần tất định của Leiden: trên các seed có đủ leiden_seeds_check, tỷ lệ cặp (data seed, mốc) có độ lệch chuẩn F1* giữa seed Leiden = 0."""
    seeds = cfg["leiden_seeds_check"]
    models = frame.loc[frame["method"].str.startswith("B1_") & frame["seed"].isin(seeds)]
    counts = models.groupby([*GROUP, "data_seed", "mark", "method"])["seed"].nunique()
    full = counts[counts.eq(len(seeds))].index
    if not len(full):
        return pd.DataFrame(columns=[*GROUP, "method", "n_pairs", "share_std_zero"])
    std = models.set_index([*GROUP, "data_seed", "mark", "method"]).loc[full].groupby(level=list(range(len(GROUP) + 3)))["f1_star"].std(ddof=0)
    table = std.reset_index().assign(zero=lambda f: f["f1_star"].abs().le(1e-12))
    return table.groupby([*GROUP, "method"]).agg(n_pairs=("zero", "size"), share_std_zero=("zero", "mean")).reset_index()


def mechanism_summary(meta, frame, cfg, n_seeds):
    """Cơ chế lấy mẫu DS2-v2: kịch bản × mode × p1_methods (shape chính, mỗi world_mean), median, P10, P90 qua data seed. Số của p1 on và off bằng nhau (P1 không đổi ngày hay số hành động).

    Lần chính thức thiếu cột, dòng hoặc giá trị thì lỗi; test hoặc chạy khói thiếu cột thì trả None.
    """
    missing = [column for column in MECHANISM_META if column not in meta.columns]
    if missing:
        if is_official(n_seeds, cfg):
            raise ValueError(f"t13_meta.csv thiếu cột cơ chế: {missing}")
        return None
    data = meta.loc[meta["world"].eq("modes")].copy()
    for column in [*MECHANISM_META, "gamma_shape", "world_mean"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.loc[np.isclose(data["gamma_shape"], cfg["world"]["gamma_shape"])]
    ran = frame.loc[np.isclose(frame["gamma_shape"], cfg["world"]["gamma_shape"])]
    required = [column for column in MECHANISM_META if column not in MECHANISM_NULLABLE]
    rows = []
    for (scenario, mode, p1, mean), _ in ran.groupby(["scenario", "mode", "p1_methods", "world_mean"]):
        part = data.loc[data["scenario"].eq(scenario) & data["mode"].eq(mode) & np.isclose(data["world_mean"], mean)]
        if part["data_seed"].duplicated().any():
            raise ValueError(f"t13_meta.csv: nhiều dòng cho một data seed ở {scenario}/{mode}.")
        if is_official(n_seeds, cfg) and (len(part) != n_seeds or part[required].isna().any().any()):
            raise ValueError(f"t13_meta.csv thiếu dòng hoặc giá trị cơ chế ở {scenario}/{mode} ({len(part)}/{n_seeds} seed).")
        row = dict(scenario=scenario, mode=mode, p1_methods=p1, world_mean=mean, n_seeds=len(part))
        for column in MECHANISM_META:
            row.update({f"{column}_{name}": value for name, value in quantiles(part[column]).items() if name != "n"})
        rows.append(row)
    return pd.DataFrame(rows)


def full_7d_dropped(frame, cfg):
    """Số thế giới bị bỏ mốc full_7d vì tau trùng mốc ngày, theo mode × p1 (gộp sim1–3, tách shape và world_mean); sim0 không có full_7d theo thiết kế."""
    part = frame.loc[frame["scenario"].isin(cfg["criteria"]["scope"]["scenarios"])]
    keys = ["mode", "p1_methods", "gamma_shape", "world_mean"]
    kept = part["checkpoint_type"].eq("full_7d").groupby([part[key] for key in [*keys, "campaign"]]).any()
    return (~kept).groupby(level=keys).agg(n_worlds="size", n_full_7d_dropped="sum").reset_index()


def ds2_params(cfg):
    """Tham số DS2-v2 đọc thẳng từ config."""
    return {key: cfg[key] for key in PARAM_KEYS}


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None, help="Thư mục kết quả của run_t13; mặc định t13_output_dir.")
    parser.add_argument("--n-data-seeds", type=int, default=None, help="Số data seed đầu mong đợi (thử khói); mặc định đủ data_seeds.")
    parser.add_argument("--no-criteria", action="store_true", help="Không tính và không in S3a–c, H1, H1c.")
    args = parser.parse_args(argv)
    cfg = load_config()
    in_dir = Path(args.input_dir) if args.input_dir else ROOT / PATHS["t13_output_dir"]
    out_dir = in_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = cfg["data_seeds"][: args.n_data_seeds] if args.n_data_seeds else cfg["data_seeds"]
    frame = prepare_results(pd.read_csv(in_dir / "t13_results.csv"), cfg, seeds)
    meta = pd.read_csv(in_dir / "t13_meta.csv")
    v1_path = ROOT / PATHS["t6b_full_dir"] / "results_all.csv"
    tables = {
        "table2_v2_vs_v1.csv": table2_summary(pd.read_csv(in_dir / "table2_v2.csv"), pd.read_csv(v1_path) if v1_path.is_file() else None),
        "auc_by_mode.csv": auc_summary(frame),
        "models_by_mode_mark.csv": model_summary(frame, cfg["criteria"]["scope"]["leiden_seed"], cfg),
        "paired_diffs.csv": paired_summary(frame, cfg),
        "raised_shares.csv": raised_summary(meta),
        "shape_sensitivity.csv": shape_summary(frame, cfg),
        "leiden_check.csv": leiden_check(frame, cfg),
        "full_7d_dropped.csv": full_7d_dropped(frame, cfg),
        "mark_collisions.csv": pd.concat([mark_collisions(cfg, seeds, mean) for mean in sorted(frame["world_mean"].dropna().unique())], ignore_index=True),
        "ds2_v2_mechanism.csv": mechanism_summary(meta, frame, cfg, len(seeds)),
    }
    for name, table in tables.items():
        if table is None:
            print(f"CẢNH BÁO: bỏ qua {name} (t13_meta.csv thiếu cột; chỉ cho phép ở test hoặc chạy khói).", flush=True)
            continue
        table.to_csv(out_dir / name, index=False)
        print(f"Đã ghi {out_dir / name} ({len(table)} dòng).", flush=True)
    (out_dir / "ds2_v2_params.json").write_text(json.dumps(ds2_params(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
    if args.no_criteria:
        print("--no-criteria: bỏ qua S3a–c, H1, H1c.", flush=True)
        return
    result = evaluate_criteria(frame, cfg, len(seeds))
    (in_dir / "criteria.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    for mean, block in result.items():
        print(f"[{mean}] S3a: {{{', '.join(f'{s}: {r['passed']}' for s, r in block['S3a'].items())}}}")
        print(f"[{mean}] S3b: {{{', '.join(f'{s}: {r['passed']}' for s, r in block['S3b'].items())}}}")
        print(f"[{mean}] S3c: {{{', '.join(f'{s}: {r['passed']}' for s, r in block['S3c'].items() if isinstance(r, dict))}}}; fail_rule_applied: {block['S3c']['fail_rule_applied']}")
        print(f"[{mean}] H1: {block['H1']['aggregate']} ({block['H1']['n_scenarios_passed']}/{len(block['H1']['by_scenario'])} kịch bản)")
        print(f"[{mean}] H1c: {block['H1c']['passed']}")
    print(f"Đã ghi {in_dir / 'criteria.json'}.", flush=True)


if __name__ == "__main__":
    main()
