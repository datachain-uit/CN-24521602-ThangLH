"""W1-sim (Review-2026-12-05 §6.2 S4): đọc w1_sim_per_seed.csv, w1_null_g.csv; tính S4(i), S4(ii) theo configs/w1.json (tag w1-v1); ghi w1_s4.json.

Chỉ Leiden seed chính (sv_decisions.ds2_v2_leiden_seed) cho kết luận; seed khác chỉ báo kèm. Mọi ngưỡng đọc từ configs/w1.json.
CI: bootstrap cặp theo data seed qua paired/compare của T13/T12 (percentile, 2.000 lần, seed 42), như H1(c).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_t13 import PATHS, load_config as load_t13  # noqa: E402
from scripts.run_w1_sim import DATASET, NULL_COLUMNS, PER_SEED_COLUMNS, read_csv, run_specs  # noqa: E402
from scripts.summarize_t13 import paired, quantiles, triv_loco  # noqa: E402
from src.eval.protocol_v3 import WIN, loco_choice  # noqa: E402
from src.eval.w1 import W1_SCORES, load_w1_config  # noqa: E402

PASS, FAIL, INCONCLUSIVE = "đạt", "không đạt", "không kết luận"
# Mô tả bổ sung sau Bước 1, trước khi có giá trị S4 (SV 2026-12-06); không đổi quy tắc hay kết luận S4.
FLOOR_MISMATCH_MAX = 0.2
FLOOR_MISMATCH_TEXT = "Mức sàn khác nhau giữa hai mode dưới W1; đọc S4(i) cùng G_excess. Cần GVHD xác nhận cách đọc."
NUMERIC = ["window_day_index", "data_seed", "leiden_seed", "n_io", "n_ctrl", "f1_star", "floor", "g", "g_null_mean", "nmi", "n_clusters_ge2", "auc", "f1_seed42"]
NULL_NUMERIC = ["data_seed", "leiden_seed", "n_io", "n_eval", "g_observed", "g_null_mean", "g_null_p95", "n_perm"]


def load_frames(in_dir, w1):
    names = w1["outputs"]
    per = read_csv(Path(in_dir) / names["w1_sim"]["per_seed"], PER_SEED_COLUMNS)
    null = read_csv(Path(in_dir) / names["null"]["null_g"], NULL_COLUMNS)
    null = null.loc[null["dataset"].eq(DATASET)].copy()
    for frame, columns in ((per, NUMERIC), (null, NULL_NUMERIC)):
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    per["eligible"] = per["eligible"].eq("True")
    null["above_p95"] = null["above_p95"].eq("True")
    per["data_seed"] = per["data_seed"].astype(int)
    null["data_seed"] = null["data_seed"].astype(int)
    return per, null


def stats_cfg(n_boot, seed, delta):
    """Dạng cfg mà paired của summarize_t13 đọc (cfg['stats'])."""
    return dict(stats=dict(n_boot=int(n_boot), boot_seed=int(seed), delta=float(delta)))


def series(frame, scenario, mode, p1, method, column, leiden_seed=None):
    """Giá trị theo data seed, chỉ dòng eligible; lỗi nếu một seed có nhiều dòng."""
    part = frame.loc[frame["scenario"].eq(scenario) & frame["mode"].eq(mode) & frame["p1_methods"].eq(p1) & frame["method"].eq(method) & frame["eligible"]]
    if leiden_seed is not None:
        part = part.loc[part["leiden_seed"].eq(leiden_seed)]
    if part["data_seed"].duplicated().any():
        raise ValueError(f"{scenario}/{mode}/{p1}/{method}: nhiều dòng cho một data seed.")
    return part.set_index("data_seed")[column].astype(float).dropna().sort_index()


def null_series(null, scenario, mode, p1, method, leiden_seed, column):
    part = null.loc[null["scenario"].eq(scenario) & null["mode"].eq(mode) & null["p1_methods"].eq(p1) & null["method"].eq(method) & null["leiden_seed"].eq(leiden_seed)]
    if part["data_seed"].duplicated().any():
        raise ValueError("Null: nhiều dòng cho một data seed.")
    return part.set_index("data_seed")[column].astype(float).sort_index()


def ci_of(result):
    return [result["lo"], result["hi"]]


def s4_i_decision(test, clean, w1):
    """S4(i) theo quy tắc chốt: hiệu G(test) − G(clean) ghép theo data seed; đạt khi mean < pass_if_mean_diff_lt HOẶC CI 95% chứa 0; < min_valid_seeds cặp → không kết luận."""
    i, sv = w1["s4_w1"]["i"], w1["sv_decisions"]
    ci, min_seeds = sv["s4_i_ci"]["params"], sv["s4_min_seeds"]["params"]["min_valid_seeds"]
    # delta chỉ ảnh hưởng verdict của compare, không dùng cho S4(i).
    result = paired(test, clean, stats_cfg(ci["n_boot"], ci["boot_seed"], sv["s4_ii_opponent"]["params"]["delta"]))
    out = dict(n_pairs=int(result["n"]), mean_diff=result["mean"], ci=ci_of(result), threshold_mean_lt=i["pass_if_mean_diff_lt"], ci_method=ci, min_valid_seeds=min_seeds)
    if result["n"] < min_seeds:
        return dict(out, mean_lt_0_10=None, ci_contains_0=None, passed=None, verdict=INCONCLUSIVE)
    mean_lt = bool(result["mean"] < i["pass_if_mean_diff_lt"])
    contains = bool(i["pass_if_ci95_contains_zero"] and result["lo"] <= 0 <= result["hi"])
    passed = mean_lt or contains
    return dict(out, mean_lt_0_10=mean_lt, ci_contains_0=contains, passed=passed, verdict=PASS if passed else FAIL)


def t13_h1c(mean):
    """H1(c) của T13 đọc từ reports/T13/criteria.json (không gõ tay); None nếu thiếu tệp."""
    path = ROOT / PATHS["t13_output_dir"] / "criteria.json"
    if not path.is_file():
        return None
    main = json.loads(path.read_text(encoding="utf-8"))[f"world_mean={mean:g}"]["H1c"]["main"]
    return dict(source=f"{PATHS['t13_output_dir']}/criteria.json [world_mean={mean:g}].H1c.main", **{key: main[key] for key in ("mode", "ref_mode", "mark", "n_pairs", "clean_g_median", "test_g_median", "paired_mean_diff", "ci")})


def floor_check(frame, null, w1, pairs, main_diff):
    """Mô tả bổ sung (không đổi kết luận): mức sàn, n_ctrl, tỷ lệ G < 0, hiệu ghép của G_excess và g − p95 null trên cùng các cặp, tỷ lệ vượt p95, cờ floor_mismatch."""
    i, sv = w1["s4_w1"]["i"], w1["sv_decisions"]
    seed, ci = sv["ds2_v2_leiden_seed"]["params"]["main"], sv["s4_i_ci"]["params"]
    cfg = stats_cfg(ci["n_boot"], ci["boot_seed"], sv["s4_ii_opponent"]["params"]["delta"])
    sc, p1, b1 = i["scenario"], i["p1_methods"], w1["methods"]["b1"]
    modes = (i["clean_mode"], i["test_mode"])
    out = dict(floor_median={}, n_ctrl_median={}, n_io_median={}, share_g_negative={}, share_g_above_null_p95={})
    excess, over = {}, {}
    for mode in modes:
        g = series(frame, sc, mode, p1, b1, "g", seed)
        out["floor_median"][mode] = float(series(frame, sc, mode, p1, b1, "floor", seed).median())
        out["n_ctrl_median"][mode] = float(series(frame, sc, mode, p1, b1, "n_ctrl", seed).median())
        out["n_io_median"][mode] = float(series(frame, sc, mode, p1, b1, "n_io", seed).median())
        out["share_g_negative"][mode] = float((g < 0).mean())
        obs = null_series(null, sc, mode, p1, b1, seed, "g_observed")
        if not np.allclose(obs.reindex(g.index).to_numpy(), g.to_numpy(), atol=1e-9, equal_nan=False):
            raise AssertionError(f"g_observed của null khác g của w1_sim_per_seed.csv ({mode}).")
        excess[mode] = (obs - null_series(null, sc, mode, p1, b1, seed, "g_null_mean")).loc[pairs]
        over[mode] = (obs - null_series(null, sc, mode, p1, b1, seed, "g_null_p95")).loc[pairs]
        out["share_g_above_null_p95"][mode] = float(null_series(null, sc, mode, p1, b1, seed, "above_p95").mean())
    test, clean = modes[1], modes[0]
    r_excess, r_over = paired(excess[test], excess[clean], cfg), paired(over[test], over[clean], cfg)
    out["g_excess_diff"] = dict(definition="g_observed − g_null_mean; hiệu test − clean theo data seed", n_pairs=r_excess["n"], mean_diff=r_excess["mean"], ci=ci_of(r_excess))
    out["g_minus_null_p95_diff"] = dict(definition="g_observed − g_null_p95; hiệu test − clean theo data seed", n_pairs=r_over["n"], mean_diff=r_over["mean"], ci=ci_of(r_over))
    gap = abs(out["floor_median"][test] - out["floor_median"][clean])
    out["floor_median_gap"] = gap
    out["floor_mismatch_max"] = FLOOR_MISMATCH_MAX
    out["floor_mismatch"] = bool(gap > FLOOR_MISMATCH_MAX)
    out["floor_mismatch_note"] = FLOOR_MISMATCH_TEXT if out["floor_mismatch"] else None
    out["same_direction_rule_vs_g_excess"] = bool(np.sign(main_diff) == np.sign(r_excess["mean"])) if np.isfinite(main_diff) and np.isfinite(r_excess["mean"]) else None
    out["note"] = "Mô tả bổ sung sau Bước 1, trước khi có bất kỳ giá trị S4 nào (SV 2026-12-06); không clip G; không đổi quy tắc hay kết luận S4."
    return out


def s4_i(frame, null, w1, t13, mean):
    i, sv = w1["s4_w1"]["i"], w1["sv_decisions"]
    seeds = sv["ds2_v2_leiden_seed"]["params"]
    sc, p1, b1 = i["scenario"], i["p1_methods"], w1["methods"]["b1"]
    clean_mode, test_mode = i["clean_mode"], i["test_mode"]
    ci = sv["s4_i_ci"]["params"]
    cfg = stats_cfg(ci["n_boot"], ci["boot_seed"], sv["s4_ii_opponent"]["params"]["delta"])
    g = {mode: series(frame, sc, mode, p1, b1, "g", seeds["main"]) for mode in (clean_mode, test_mode)}
    decision = s4_i_decision(g[test_mode], g[clean_mode], w1)
    pairs = g[test_mode].index.intersection(g[clean_mode].index)
    all_modes = list(dict.fromkeys(frame.loc[frame["scenario"].eq(sc) & frame["p1_methods"].eq(p1), "mode"]))
    report_modes = [mode for mode in all_modes if mode not in (clean_mode, test_mode)]
    leiden = {}
    for seed in seeds["report"]:
        result = paired(series(frame, sc, test_mode, p1, b1, "g", seed), series(frame, sc, clean_mode, p1, b1, "g", seed), cfg)
        leiden[str(seed)] = dict(n_pairs=result["n"], mean_diff=result["mean"], ci=ci_of(result))
    others = {}
    for mode in report_modes:
        result = paired(series(frame, sc, mode, p1, b1, "g", seeds["main"]), g[clean_mode], cfg)
        others[mode] = dict(diff=f"G({mode}) − G({clean_mode})", n_pairs=result["n"], mean_diff=result["mean"], ci=ci_of(result))
    triv = [f"TRIV_{score}_{direction}" for score in W1_SCORES for direction in ("high", "low")]
    descriptive = dict(
        g_by_mode={mode: quantiles(series(frame, sc, mode, p1, b1, "g", seeds["main"])) for mode in all_modes},
        diff_leiden_report_seeds=leiden,
        diff_report_modes=others,
        auc_median={mode: {method: float(series(frame, sc, mode, p1, method, "auc").median()) for method in triv} for mode in all_modes},
        n_io_median={mode: float(series(frame, sc, mode, p1, b1, "n_io", seeds["main"]).median()) for mode in all_modes},
        n_ctrl_median={mode: float(series(frame, sc, mode, p1, b1, "n_ctrl", seeds["main"]).median()) for mode in all_modes},
        floor_median={mode: float(series(frame, sc, mode, p1, b1, "floor", seeds["main"]).median()) for mode in all_modes},
        share_g_above_null_p95={mode: float(null_series(null, sc, mode, p1, b1, seeds["main"], "above_p95").mean()) for mode in all_modes},
        n_valid_seeds={mode: int(len(series(frame, sc, mode, p1, b1, "g", seeds["main"]))) for mode in all_modes},
        t13_h1c_v4=t13_h1c(mean),
        floor_check=floor_check(frame, null, w1, pairs, decision["mean_diff"]),
    )
    return dict(rule=w1["s4_w1"]["rule_text"], scenario=sc, window_day_index=i["window_day_index"], mark=i["mark"], p1_methods=p1, method=b1, leiden_seed=seeds["main"], clean_mode=clean_mode, test_mode=test_mode, n_valid_clean=len(g[clean_mode]), n_valid_test=len(g[test_mode]), clean_g_median=float(g[clean_mode].median()) if len(g[clean_mode]) else None, test_g_median=float(g[test_mode].median()) if len(g[test_mode]) else None, **decision, descriptive=descriptive)


def loco(frame, scenario, mode, p1):
    """TRIV_LOCO theo data seed (5 điểm × 2 chiều, chọn trên các seed còn lại) và đếm (điểm, chiều) được chọn."""
    part = frame.loc[frame["scenario"].eq(scenario) & frame["mode"].eq(mode) & frame["p1_methods"].eq(p1) & frame["eligible"] & frame["method"].str.match(r"^TRIV_.+_(high|low)$")]
    values = triv_loco(part, scores=W1_SCORES)
    triv = part.copy()
    triv["direction"] = triv["method"].str.rsplit("_", n=1).str[1]
    triv["method"] = triv["method"].str.replace(r"^TRIV_", "", regex=True).str.rsplit("_", n=1).str[0]
    triv["campaign"] = triv["data_seed"].astype(str)
    triv["F1_star"] = triv["f1_star"]
    triv = triv.loc[triv["method"].isin(W1_SCORES)]
    choices = Counter(loco_choice(triv, str(seed)) for seed in values.index)
    return values, choices


def compare_to_loco(frame, w1, scenario, p1, method, leiden_seed):
    sv = w1["sv_decisions"]
    params, min_seeds = sv["s4_ii_opponent"]["params"], sv["s4_min_seeds"]["params"]["min_valid_seeds"]
    mode = w1["s4_w1"]["ii"]["mode"]
    values, choices = loco(frame, scenario, mode, p1)
    own = series(frame, scenario, mode, p1, method, "f1_star", leiden_seed)
    result = paired(own, values, stats_cfg(params["n_boot"], params["bootstrap_seed"], params["delta"]))
    n_valid = int(len(own))
    insufficient = n_valid < min_seeds
    verdict = INCONCLUSIVE if insufficient else result["verdict"]
    top = choices.most_common(1)[0] if choices else None
    return dict(scenario=scenario, p1_methods=p1, method=method, ref="TRIV_LOCO", n_valid_seeds=n_valid, n_pairs=result["n"], mean_diff=result["mean"], ci=ci_of(result), verdict=verdict, insufficient_seeds=insufficient, method_f1_median=float(own.median()) if n_valid else None, loco_f1_median=float(values.median()) if len(values) else None, floor_median=float(series(frame, scenario, mode, p1, method, "floor", leiden_seed).median()) if n_valid else None, loco_most_chosen=dict(score=top[0][0], direction=top[0][1], n_seeds=top[1]) if top else None, loco_choice_counts={f"{score}_{direction}": n for (score, direction), n in choices.items()})


def s4_ii(frame, null, w1):
    ii, sv = w1["s4_w1"]["ii"], w1["sv_decisions"]
    seed, b1 = sv["ds2_v2_leiden_seed"]["params"]["main"], w1["methods"]["b1"]
    main = {scenario: compare_to_loco(frame, w1, scenario, ii["p1_methods"], b1, seed) for scenario in ii["scenarios"]}
    verdicts = {scenario: row["verdict"] for scenario, row in main.items()}
    passed = None if any(row["insufficient_seeds"] for row in main.values()) else s4_ii_passed(verdicts, ii["verdict_required"])
    extra = dict(
        p1_off={scenario: compare_to_loco(frame, w1, scenario, ii["p1_report_extra"], b1, seed) for scenario in ii["scenarios"]},
        b1_goc={scenario: compare_to_loco(frame, w1, scenario, ii["p1_methods"], "B1_goc", seed) for scenario in ii["scenarios"]},
        b0_g={scenario: {method: quantiles(series(frame, scenario, ii["mode"], ii["p1_methods"], method, "g", seed)) for method in w1["methods"]["b0"]} for scenario in ii["scenarios"]},
        b1_g={scenario: quantiles(series(frame, scenario, ii["mode"], ii["p1_methods"], b1, "g", seed)) for scenario in ii["scenarios"]},
        share_g_above_null_p95={f"{scenario}_p1{p1}": float(null_series(null, scenario, ii["mode"], p1, b1, seed, "above_p95").mean()) for scenario in ii["scenarios"] for p1 in (ii["p1_methods"], ii["p1_report_extra"])},
    )
    return dict(rule=w1["s4_w1"]["rule_text"], scenarios=ii["scenarios"], mode=ii["mode"], window_day_index=ii["window_day_index"], mark=ii["mark"], p1_methods=ii["p1_methods"], method=b1, leiden_seed=seed, ref=ii["ref"], verdict_required=ii["verdict_required"], score_col=sv["s4_ii_opponent"]["params"]["score_col"], scores=list(W1_SCORES), by_scenario=main, verdicts=verdicts, passed=passed, verdict=INCONCLUSIVE if passed is None else PASS if passed else FAIL, report_extra=extra)


def s4_ii_passed(verdicts, required=WIN):
    """Đạt chỉ khi mọi kịch bản bắt buộc có verdict = required."""
    return all(value == required for value in verdicts.values())


def conclusion(i_passed, ii_passed, w1):
    sv, i = w1["sv_decisions"], w1["s4_w1"]["i"]
    fail_ii = re.search(r'"(W1 loại được[^"]*)"', sv["s4_ii_opponent"]["value"]).group(1)
    if i_passed is None or (i_passed and ii_passed is None):
        return dict(text=f"S4 không kết luận do thiếu seed hợp lệ ({sv['s4_min_seeds']['params']['on_fail']}).", proceed_w1_real=None, stop_ask_sv=True, notify_gvhd_12_12=None)
    if not i_passed:
        on_fail = i["on_fail_i"]
        return dict(text=f"S4(i) không đạt: W1 không loại được thiên lệch lấy mẫu theo ngày. {on_fail[0].upper()}{on_fail[1:]}.", proceed_w1_real=False, stop_ask_sv=False, notify_gvhd_12_12=True)
    if not ii_passed:
        return dict(text=fail_ii, proceed_w1_real=True, stop_ask_sv=False, notify_gvhd_12_12=True)
    return dict(text="S4 đạt: (i) W1 loại được hiệu ứng lấy mẫu theo ngày; (ii) B1-chuẩn vượt TRIV_LOCO ở cả sim1 và sim2 dưới W1.", proceed_w1_real=True, stop_ask_sv=False, notify_gvhd_12_12=False)


def summarize(in_dir, w1, t13):
    frame, null = load_frames(in_dir, w1)
    expected = set(t13["data_seeds"])
    found = set(frame["data_seed"])
    if not found <= expected:
        raise ValueError("w1_sim_per_seed.csv có data seed ngoài configs/t13.json.")
    for spec in run_specs(w1, t13):
        part = frame.loc[frame["scenario"].eq(spec[1]) & frame["mode"].eq(spec[2]) & frame["p1_methods"].eq(spec[3])]
        if set(part["data_seed"]) != found:
            raise ValueError(f"Lượt {spec[0]} thiếu data seed.")
    mean = float(t13["world"]["mean_actions_per_day"])
    first = s4_i(frame, null, w1, t13, mean)
    second = s4_ii(frame, null, w1)
    return dict(task="W1-sim", review=w1["review"], config="configs/w1.json (tag w1-v1)", n_data_seeds=len(found), official=found == expected, world_mean=mean, i=first, ii=second, conclusion=conclusion(first["passed"], second["passed"], w1))


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None, help="Thư mục kết quả của run_w1_sim; mặc định w1_output_dir.")
    args = parser.parse_args(argv)
    w1, t13 = load_w1_config(), load_t13()
    in_dir = Path(args.input_dir) if args.input_dir else ROOT / PATHS["w1_output_dir"]
    result = summarize(in_dir, w1, t13)
    path = in_dir / w1["outputs"]["w1_sim"]["s4"]
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"Đã ghi {path}.", flush=True)


if __name__ == "__main__":
    main()
