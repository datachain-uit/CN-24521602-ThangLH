"""NULL (Review-2026-12-05 §6.3): đọc null_t13_per_unit.csv, áp quy tắc đọc S3b chốt trước trong configs/null.json, ghi null_s3b_h1c.json.

Câu đọc chỉ dùng B1_chuan, Leiden 42, role = s3b_main. Mọi ngưỡng đọc từ configs/null.json. Phần seckin_h0, day3, Leiden 43–44, B0 và eligible_only chỉ mô tả.
Tái lập T13: so từng dòng với reports/T13/t13_results.csv (f1_star và G); không tái lập được thì không ghi câu đọc.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_null_t13 import COLUMNS, check_s3b_marks, load_criteria, load_null_config, run_specs  # noqa: E402
from scripts.run_t13 import PATHS, load_config as load_t13  # noqa: E402
from scripts.summarize_t13 import paired, prepare_results  # noqa: E402
from src.eval.w1 import write_run_json  # noqa: E402

KEY = ["scenario", "mode", "p1_methods", "mark", "data_seed", "method", "leiden_seed"]
NOT_REPRODUCED = "không đọc: không tái lập được T13"
SUMMARIZE_DEVIATIONS = ["null-v1.1: summarize_null_t13.py lấy tham chiếu T13 của H1(c) (t13_g_diff) theo khóa (mode, mark) thay cho chỉ mode; ở null-v1 mục day3 của seckin_h0 ghi đè day7 và hai cặp day3 thiếu tham chiếu. Chỉ chạy lại summarize; không chạy lại B1/null, null_t13_per_unit.csv giữ nguyên (sha256 ghi trong per_unit_sha256)."]
CLUSTER_FIELDS = ["best_cluster_size", "best_cluster_n_io", "best_cluster_n_ctrl", "n_clusters_ge2", "n_io_singletons"]


def read_per_unit(path):
    frame = pd.read_csv(path, low_memory=False)
    if list(frame.columns) != COLUMNS:
        raise ValueError(f"{path} không đúng schema.")
    for column in ("eligible", "pre_t0", "above_p95", "in_band"):
        frame[column] = frame[column].map({True: True, False: False, "True": True, "False": False})
    frame["data_seed"] = frame["data_seed"].astype(int)
    frame["leiden_seed"] = frame["leiden_seed"].astype(int)
    return frame


def _median(values):
    values = pd.Series(values, dtype=float).dropna()
    return float(values.median()) if len(values) else None


def _cell_flag(share, n, rd):
    if n < rd["min_seeds"]:
        return None
    return bool(share > rd["majority_threshold"]) if rd["majority_strict"] else bool(share >= rd["majority_threshold"])


def cell_summary(rows, rd):
    """Một ô (một method, một Leiden seed): seed hợp lệ = dòng có g_observed; cell_in_band theo reading_s3b; eligible_only chỉ mô tả."""
    valid = rows.loc[rows["g_observed"].notna()]
    eligible = valid.loc[valid["eligible"].astype(bool)]
    n, n_elig = len(valid), len(eligible)
    share_in = float(valid["in_band"].astype(bool).mean()) if n else None
    share_in_elig = float(eligible["in_band"].astype(bool).mean()) if n_elig else None
    out = dict(n_seeds=n, n_seeds_eligible=n_elig, g_median=_median(valid["g_observed"]), g_null_p95_median=_median(valid["g_null_p95"]), g_null_mean_median=_median(valid["g_null_mean"]), floor_median=_median(valid["floor"]), share_above_p95=None if share_in is None else 1 - share_in, share_in_band=share_in, cell_in_band=_cell_flag(share_in, n, rd) if n else None, g_excess_median=_median(valid["g_excess"]))
    out["eligible_only"] = dict(n_seeds_eligible=n_elig, share_in_band=share_in_elig, cell_in_band_eligible_only=_cell_flag(share_in_elig, n_elig, rd) if n_elig else None)
    if out["cell_in_band"] is None:
        out["reason"] = f"n_seeds = {n} < min_seeds = {rd['min_seeds']}"
    return out


def aggregate_reading(cells, rd):
    """cells: {tên ô: cell_in_band (True/False/None)}. Gộp all_cells: có ô False → out_of_band; không False mà có None → không kết luận; còn lại in_band."""
    if rd["aggregate"] != "all_cells":
        raise ValueError(f"aggregate = {rd['aggregate']} chưa hỗ trợ.")
    out_cells = sorted(name for name, flag in cells.items() if flag is False)
    missing = sorted(name for name, flag in cells.items() if flag is None)
    if out_cells:
        return dict(verdict=rd["verdict_out_of_band"], cells_out_of_band=out_cells, cells_missing=missing)
    if missing:
        return dict(verdict=rd["verdict_missing"], cells_out_of_band=[], cells_missing=missing)
    return dict(verdict=rd["verdict_in_band"], cells_out_of_band=[], cells_missing=[])


def wilson(k, n, level=0.95):
    """CI Wilson của tỷ lệ k/n."""
    if n == 0:
        return None, None
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def b0_calibration(frame, ncfg):
    """Tỷ lệ gộp dòng B0 có above_p95 trên mọi ô chính (s3b_main, h1c_main), Leiden theo report_extra; CI Wilson; cờ khi cận dưới > flag_lo_gt."""
    c = ncfg["b0_calibration"]
    rows = frame.loc[frame["role"].isin(["s3b_main", "h1c_main"]) & frame["method"].str.startswith("B0_") & frame["leiden_seed"].isin(ncfg["report_extra"]["leiden_seeds"]) & frame["g_observed"].notna()]
    k, n = int(rows["above_p95"].astype(bool).sum()), len(rows)
    lo, hi = wilson(k, n, c["ci_level"])
    by_method = {method: dict(n=len(part), share_above_p95=float(part["above_p95"].astype(bool).mean())) for method, part in rows.groupby("method")}
    return dict(n=n, n_above_p95=k, share_above_p95=k / n if n else None, ci=[lo, hi], b0_calibration_flag=bool(lo is not None and lo > c["flag_lo_gt"]), flag_lo_gt=c["flag_lo_gt"], by_method=by_method)


def reproduction(frame, t13_frame, null_methods, tolerance):
    """So từng dòng (KEY) của T13 trong phạm vi NULL (ô và data seed NULL có, method thuộc null_methods) với dòng NULL: f1_star và G, NaN = NaN. Dòng seed NaN của T13 (mốc không chạy mô hình) so với Leiden 42."""
    ours = frame.set_index(KEY)[["f1_star", "g_observed"]].rename(columns={"f1_star": "f1_null"})
    cells = frame[["scenario", "mode", "p1_methods", "mark"]].drop_duplicates()
    ref = t13_frame.loc[t13_frame["method"].isin(null_methods) & t13_frame["data_seed"].isin(frame["data_seed"].unique())].merge(cells, on=["scenario", "mode", "p1_methods", "mark"])
    ref = ref.assign(leiden_seed=ref["seed"].fillna(42).astype(int))
    if ref.duplicated(KEY).any():
        raise ValueError("t13_results.csv có dòng trùng khóa trong phạm vi NULL.")
    joined = ref.set_index(KEY)[["f1_star", "G"]].join(ours, how="left")
    present = pd.Series(joined.index.isin(ours.index), index=joined.index)

    def close(a, b):
        return (a.isna() & b.isna()) | ((a - b).abs() <= tolerance)

    match = present & close(joined["f1_star"], joined["f1_null"]) & close(joined["G"], joined["g_observed"])
    n, matched = len(joined), int(match.sum())
    diffs = (joined["G"] - joined["g_observed"]).abs()
    return dict(source="t13_results.csv", n_compared=n, n_matched=matched, n_missing_in_null=int((~present).sum()), max_abs_diff_g=float(diffs.max()) if diffs.notna().any() else None, n_matched_by_leiden_seed={int(seed): int(part.sum()) for seed, part in match.groupby(level="leiden_seed")}, n_compared_by_leiden_seed={int(seed): int(len(part)) for seed, part in match.groupby(level="leiden_seed")}, reproduced=bool(n > 0 and matched == n), tolerance=tolerance)


def final_reading(reading, repro):
    return reading if repro["reproduced"] else dict(verdict=NOT_REPRODUCED, cells_out_of_band=[], cells_missing=[])


def cell_rows(frame, scenario, mode, mark, method, leiden_seed):
    return frame.loc[frame["scenario"].eq(scenario) & frame["mode"].eq(mode) & frame["mark"].eq(mark) & frame["method"].eq(method) & frame["leiden_seed"].eq(leiden_seed)]


def by_seed(rows, value):
    return rows.loc[rows["g_observed"].notna()].set_index("data_seed")[value].astype(float)


def cluster_content(rows):
    valid = rows.loc[rows["g_observed"].notna()]
    out = {field: dict(median=_median(valid[field]), p10=float(valid[field].quantile(0.1)) if len(valid) else None, p90=float(valid[field].quantile(0.9)) if len(valid) else None) for field in CLUSTER_FIELDS}
    out["share_best_is_singleton_1io"] = float((valid["best_cluster_size"].eq(1) & valid["best_cluster_n_io"].eq(1)).mean()) if len(valid) else None
    out["n_coord_actions_in_D_tau_total"] = int(rows.drop_duplicates(["data_seed"])["n_coord_actions_in_D_tau"].sum())
    return out


def paired_dict(a, b, t13):
    result = paired(a, b, t13)
    return dict(n_pairs=result["n"], mean_diff=result["mean"], ci=[result["lo"], result["hi"]])


def s3b_block(frame, ncfg, t13, criteria, mode, leiden_seed, with_t13=True):
    """Bảng 9 ô (scenario × mốc) của B1_chuan ở một mode và Leiden seed, kèm câu đọc theo reading_s3b."""
    rd, main = ncfg["reading_s3b"], ncfg["s3b"]["main"]
    tol = ncfg["reproduction"]["tolerance"]
    cells, flags = {}, {}
    for scenario in main["scenarios"]:
        for mark in main["mark_ids"]:
            rows = cell_rows(frame, scenario, mode, mark, main["method"], leiden_seed)
            entry = cell_summary(rows, rd)
            entry["cluster_content"] = cluster_content(rows)
            if with_t13:
                source = criteria["S3b"][scenario]["by_mark"][mark] if mode == main["mode"] else criteria["S3b"][scenario].get("descriptive", {}).get(mode, {}).get(mark)
                if source is not None:
                    entry["g_median_t13"] = source["g_median"]
                    entry["matches_t13"] = bool(entry["g_median"] is not None and abs(entry["g_median"] - source["g_median"]) <= tol)
                ref = cell_rows(frame, scenario, mode, mark, "B0_K2", leiden_seed)
                entry["g_excess_b1_minus_b0_k2"] = paired_dict(by_seed(rows, "g_excess"), by_seed(ref, "g_excess"), t13)
                if source is not None:
                    entry["g_excess_b1_minus_b0_k2"]["t13_g_b1_minus_b0_k2"] = dict(mean_diff=source["refs"]["B0_K2"]["mean_diff"], ci=source["refs"]["B0_K2"]["ci"])
                entry["b0_share_above_p95"] = {ref_method: cell_summary(cell_rows(frame, scenario, mode, mark, ref_method, leiden_seed), rd)["share_above_p95"] for ref_method in ncfg["report_extra"]["null_methods"] if ref_method.startswith("B0_")}
            name = f"{scenario}/{mark}"
            cells[name] = entry
            flags[name] = entry["cell_in_band"]
    return cells, aggregate_reading(flags, rd)


def h1c_t13_refs(criteria):
    """Hiệu G của T13 cho H1(c) theo khóa (mode, mark), từ H1c.main và H1c.report của criteria.json; trùng khóa thì raise (sửa lỗi null-v1: khóa chỉ theo mode làm day3 ghi đè day7)."""
    refs = {}
    for entry in [criteria["H1c"]["main"], *criteria["H1c"].get("report", [])]:
        key = (entry["mode"], entry["mark"])
        if key in refs:
            raise ValueError(f"criteria.json H1c có hai mục cho {key}.")
        refs[key] = dict(mean_diff=entry["paired_mean_diff"], ci=entry["ci"])
    return refs


def h1c_block(frame, ncfg, t13, criteria):
    """H1(c), chỉ mô tả: số của mỗi mode × mốc và hiệu ghép G_excess(test) − G_excess(clean), đặt cạnh hiệu G của T13."""
    h, rd = ncfg["h1c"], ncfg["reading_s3b"]
    method, leiden, scenario = h["main"]["method"], h["main"]["leiden_seed"], h["main"]["scenario"]
    clean = h["main"]["modes"][0]
    modes, marks = [*h["main"]["modes"], *h["report_modes"]], [h["main"]["mark"], *h["report_marks"]]
    cells = {}
    for mode in modes:
        for mark in marks:
            entry = cell_summary(cell_rows(frame, scenario, mode, mark, method, leiden), rd)
            entry.pop("cell_in_band")
            entry.pop("reason", None)
            cells[f"{mode}/{mark}"] = entry
    refs = h1c_t13_refs(criteria)
    pairs = {}
    for mode in modes[1:]:
        for mark in marks:
            test, ref = cell_rows(frame, scenario, mode, mark, method, leiden), cell_rows(frame, scenario, clean, mark, method, leiden)
            entry = paired_dict(by_seed(test, "g_excess"), by_seed(ref, "g_excess"), t13)
            floor_gap = abs(_median(test["floor"]) - _median(ref["floor"]))
            entry.update(floor_median_test=_median(test["floor"]), floor_median_clean=_median(ref["floor"]), floor_differs=bool(floor_gap > ncfg["h1c_descriptive"]["floor_differs_threshold"]))
            if (mode, mark) in refs:
                entry["t13_g_diff"] = refs[(mode, mark)]
            pairs[f"{mode}-{clean}/{mark}"] = entry
    return dict(scope=dict(scenario=scenario, method=method, leiden_seed=leiden, p1_methods=h["main"]["p1_methods"]), cells=cells, paired_g_excess=pairs, rule=ncfg["h1c_descriptive"]["rule"], t13_verdict=dict(passed=criteria["H1c"]["passed"]))


def summarize(frame, ncfg, t13, criteria, t13_frame):
    main = ncfg["s3b"]["main"]
    tol = ncfg["reproduction"]["tolerance"]
    repro = reproduction(frame, t13_frame, ncfg["report_extra"]["null_methods"], tol) if t13_frame is not None else None
    cells, reading = s3b_block(frame, ncfg, t13, criteria, main["mode"], main["leiden_seed"])
    if repro is None:
        medians = [cell.get("matches_t13") for cell in cells.values()]
        repro = dict(source="criteria.json (trung vị G)", n_compared=len(medians), n_matched=sum(bool(m) for m in medians), reproduced=bool(medians and all(medians)), tolerance=tol)
    s3b = dict(scope=dict(scenarios=main["scenarios"], mode=main["mode"], p1_methods=main["p1_methods"], method=main["method"], leiden_seed=main["leiden_seed"], marks=main["mark_ids"]), cells=cells, reading=final_reading(reading, repro), s3b_t13_verdict="không đạt" if not any(criteria["S3b"][s]["passed"] for s in main["scenarios"]) else "đạt", s3b_t13_verdict_unchanged=ncfg["reading_s3b"]["s3b_t13_verdict_unchanged"], status=ncfg["reading_s3b"]["status"])
    report = {}
    for mode in ncfg["s3b"]["report_modes"]:
        mode_cells, mode_reading = s3b_block(frame, ncfg, t13, criteria, mode, main["leiden_seed"])
        report[mode] = dict(cells=mode_cells, reading_descriptive=mode_reading)
    leiden = {}
    for seed in ncfg["report_extra"]["leiden_seeds"]:
        if seed == main["leiden_seed"]:
            continue
        seed_cells, seed_reading = s3b_block(frame, ncfg, t13, criteria, main["mode"], seed, with_t13=False)
        leiden[str(seed)] = dict(cells={name: {k: v for k, v in cell.items() if k != "cluster_content"} for name, cell in seed_cells.items()}, reading_descriptive=seed_reading, reading_same_as_42=seed_reading["verdict"] == reading["verdict"])
    s3b["report"] = dict(modes=report, leiden_seeds=leiden, note=ncfg["report_extra"]["note"])
    return dict(experiment="NULL", review=ncfg["review"], t13_reproduction=repro, s3b=s3b, h1c=h1c_block(frame, ncfg, t13, criteria), b0_calibration=b0_calibration(frame, ncfg), n_data_seeds=int(frame["data_seed"].nunique()))


def load_t13_results(path, t13):
    """Kết quả T13 (shape chính, world_mean chính) đã có mark, G; None nếu không có tệp."""
    path = Path(path)
    if not path.is_file():
        return None
    frame = prepare_results(pd.read_csv(path, low_memory=False), t13, t13["data_seeds"])
    return frame.loc[frame["world_mean"].eq(float(t13["world"]["mean_actions_per_day"])) & frame["gamma_shape"].eq(float(t13["world"]["gamma_shape"]))]


def to_json(value):
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    return value


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None, help="Thư mục kết quả của run_null_t13 (mặc định null_output_dir).")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ncfg, t13 = load_null_config(), load_t13()
    criteria = load_criteria(t13)
    check_s3b_marks(ncfg, criteria)
    in_dir = Path(args.input_dir) if args.input_dir else ROOT / PATHS[ncfg["outputs"]["dir_key"]]
    frame = read_per_unit(in_dir / ncfg["outputs"]["per_unit"])
    wanted = {(s, m, p) for s, m, p, _ in run_specs(ncfg)}
    if set(map(tuple, frame[["scenario", "mode", "p1_methods"]].drop_duplicates().to_numpy())) != wanted:
        raise ValueError("CSV thiếu hoặc thừa lượt so với configs/null.json.")
    t13_frame = load_t13_results(ROOT / PATHS["t13_output_dir"] / "t13_results.csv", t13)
    out = summarize(frame, ncfg, t13, criteria, t13_frame)
    path = in_dir / ncfg["outputs"]["summary"]
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(to_json(out), ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
    per_unit = in_dir / ncfg["outputs"]["per_unit"]
    payload = dict(task="NULL summarize", interpreter=f"python {platform.python_version()}", per_unit=per_unit.name, per_unit_sha256=hashlib.sha256(per_unit.read_bytes()).hexdigest(), summary=path.name, deviations=SUMMARIZE_DEVIATIONS)
    write_run_json(in_dir / ncfg["outputs"]["run"], "null_t13_summarize", payload, args, {}, started_utc, experiment="NULL")
    print(f"Ghi {path}.", flush=True)


if __name__ == "__main__":
    main()
