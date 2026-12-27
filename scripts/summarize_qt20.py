"""QT20 (Review-2026-12-12 §3.3, §4 QT20, §6.2, §6.6 câu 1): tính lại W1-real (G vượt null, AUC) theo đợt bằng src/eval/episode_rule.py.

Chỉ đọc CSV đã commit trong reports/W1 và reports/QT19; không chạy lại B1, B0, TRIV hay null; ghi vào qt20_output_dir (configs/paths.json).
Mọi tham số đọc từ configs/qt20.json (tag qt20-v1). Hiệu B1 − TRIV giữ nguyên w1_compare.csv.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.summarize_null_t13 import to_json  # noqa: E402
from scripts.summarize_qt19 import PATHS, as_bool, check, read_json, sha256_files, write_csv  # noqa: E402
from src.eval.episode_rule import ABOVE, BELOW, OPEN, bootstrap_mean_ci, episode_values, read_rule, verdict_of  # noqa: E402
from src.eval.protocol_v3 import DESCRIPTIVE  # noqa: E402
from src.eval.w1 import config_matches_tag, load_w1_config, write_run_json  # noqa: E402

KEYS = ["campaign", "protocol", "method"]
AUC_KEYS = ["campaign", "protocol", "score", "direction"]
NOT_ABOVE = "không vượt"
TOL_EXACT, TOL_JOIN = 1e-12, 1e-9
HALF_NOTE = "AUC đúng 0,5 ở mọi ngày hợp lệ (DW1 chỉ có một ngày), CI suy biến [0,5; 0,5]; không phải lỗi."
# Số của Review-2026-12-12 §3.3 chỉ dùng để kiểm tái lập (dừng nếu lệch quá 3 chữ số); không dùng để tính. Thứ tự: trung vị theo ngày, trung vị theo đợt, mean, lo, hi, n_pos, n, kết luận.
REVIEW_33 = {("Catalonia", "GOC"): (-0.230, -0.120, -0.040, -0.146, 0.072, 12, 33, OPEN), ("Catalonia", "VC"): (0.759, 0.858, 0.792, 0.648, 0.926, 32, 33, ABOVE), ("Iran_5", "GOC"): (-0.224, -0.224, -0.095, -0.272, 0.127, 3, 11, OPEN), ("Iran_5", "VC"): (-0.099, 0.143, 0.177, -0.009, 0.387, 7, 11, OPEN), ("Russia_5", "GOC"): (-0.017, 0.157, 0.170, 0.034, 0.317, 5, 7, ABOVE), ("Russia_5", "VC"): (0.325, 0.420, 0.350, 0.142, 0.547, 6, 7, ABOVE), ("Thailand", "GOC"): (-0.112, 0.092, 0.063, -0.099, 0.196, 2, 3, DESCRIPTIVE), ("Thailand", "VC"): (0.173, 0.243, 0.321, 0.164, 0.554, 3, 3, DESCRIPTIVE)}
REVIEW_MEDIAN_CI = {("Russia_5", "GOC"): (-0.049, 0.335, OPEN)}


# --- Đọc ---
def load_config():
    return read_json(ROOT / PATHS["qt20_config"])


def source_paths(cfg):
    return {name: ROOT / PATHS[item["dir_key"]] / item["file"] for name, item in cfg["sources"].items()}


def load_null_real(path, cfg, seeds):
    """Dòng real, mốc chính của w1_null_g.csv; mỗi (ô, đợt, ngày) phải có đúng các Leiden seed đã chốt."""
    null = pd.read_csv(path, dtype={"day": str}, low_memory=False)
    null = null.loc[null["dataset"].eq("real") & null["mark"].eq(cfg["scope"]["mark"]) & null["method"].isin(cfg["scope"]["g_methods"])].rename(columns={"scenario": "campaign", "mode": "protocol"})
    null["episode"] = null["episode"].astype(int)
    expected = tuple(sorted(seeds))
    if any(tuple(sorted(found)) != expected for _, found in null.groupby([*KEYS, "episode", "day"])["leiden_seed"]):
        raise AssertionError("w1_null_g.csv: có ngày không đủ đúng các Leiden seed.")
    return null.assign(value=null["g_observed"] - null["g_null_mean"])


def load_auc_real(path, cfg):
    """AUC theo ngày hợp lệ của 5 điểm TRIV × 2 chiều ở mốc chính (không có TRIV_best); một dòng mỗi ngày."""
    names = {f"TRIV_{score}": score for score in cfg["scope"]["auc_scores"]}
    day = pd.read_csv(path, dtype={"day": str}, low_memory=False)
    day = day.loc[day["method"].isin(names) & day["mark"].eq(cfg["scope"]["mark"]) & as_bool(day["eligible"]) & day["auc"].notna()].copy()
    day["score"] = day["method"].map(names)
    if day.duplicated([*AUC_KEYS, "episode", "day"]).any():
        raise AssertionError("w1_real_per_day.csv: nhiều dòng AUC cho một ngày.")
    return day.assign(value=day["auc"] - cfg["auc_rule"]["center"])


def load_share_p95(path, cfg):
    """Tỷ lệ (đợt × seed) có G đợt > P95 của null cấp đợt (D5), như share_episode_above_p95 của QT19."""
    ep = pd.read_csv(path)
    ep = ep.loc[ep["mark"].eq(cfg["scope"]["mark"]) & ep["row_kind"].eq("seed") & ep["method"].isin(cfg["scope"]["g_methods"])]
    return as_bool(ep["above_p95_episode"]).groupby([ep[key] for key in KEYS]).mean()


def load_loco_choice(path):
    """(điểm, chiều) TRIV_LOCO-W1 theo (chiến dịch, giao thức); dừng nếu lựa chọn trọng số đều theo chiến dịch khác lựa chọn chính (same_choice)."""
    choice = pd.read_csv(path).set_index(["campaign", "protocol"])
    if not choice.index.is_unique or not as_bool(choice["same_choice"]).all():
        raise AssertionError("w1_loco_choice.csv: trùng ô hoặc same_choice khác True.")
    return {key: (row["score"], row["direction"]) for key, row in choice.iterrows()}


# --- Tính ---
def direction_role(score, direction, chosen, roles):
    """Vai trò chiều AUC (auc_rule.direction_rule): chiều TRIV_LOCO-W1 chọn, chiều đối xứng của nó, hoặc điểm chưa chọn chiều trước."""
    if score != chosen[0]:
        return roles["none"]
    return roles["chosen"] if direction == chosen[1] else roles["mirror"]


def cell_row(part, cfg, shift=0.0):
    """Các cột quy tắc của một ô từ cột value (đã trừ mốc so sánh); shift cộng lại vào mean, CI và trung vị khi xuất."""
    episodes, days = episode_values(part, "value"), part.groupby(["episode", "day"])["value"].mean().to_numpy(dtype=float)
    main = read_rule(episodes, cfg)
    n, minimum = main["n"], cfg["min_episodes"]
    lo_day, hi_day = bootstrap_mean_ci(days, cfg["n_boot"], cfg["bootstrap_seed"], cfg["ci"])
    lo_median, hi_median = bootstrap_mean_ci(episodes, cfg["n_boot"], cfg["bootstrap_seed"], cfg["ci"], stat=np.median)
    first = dict(n_episodes=n, mean=main["mean"] + shift, lo=main["lo"] + shift, hi=main["hi"] + shift, verdict=main["verdict"], median_episode=main["median"] + shift, n_pos=main["n_pos"], p_sign_flip=main["p_sign_flip"])
    day = dict(n_days=len(days), mean_day=float(days.mean()) + shift, lo_day=lo_day + shift, hi_day=hi_day + shift, verdict_day=verdict_of(lo_day, hi_day, n, minimum))
    return dict(**first, **day, lo_median=lo_median + shift, hi_median=hi_median + shift, verdict_median=verdict_of(lo_median, hi_median, n, minimum))


def role_of(campaign, w1):
    return "main" if campaign in w1["campaigns_main"] else "descriptive"


def g_table(null, share, qt19, cfg, w1):
    old = qt19.set_index(KEYS)
    rows = []
    for key, part in null.groupby(KEYS, sort=True):
        row, ref = cell_row(part, cfg), old.loc[key]
        same_counts = (row["n_episodes"], row["n_days"]) == (ref["n_episodes"], ref["n_valid_days"])
        gaps = [share.loc[key] - ref["share_episode_above_p95"], row["median_episode"] - ref["g_excess_median_episode_pool"], part["value"].median() - ref["g_excess_median_day_pool"]]
        if not same_counts or not np.max(np.abs(gaps)) <= TOL_JOIN:
            raise AssertionError(f"{key}: số đợt, số ngày, tỷ lệ > P95 hoặc trung vị khác qt19_w1_real.csv.")
        rows.append(dict(zip(KEYS, key), mark=cfg["scope"]["mark"], role=role_of(key[0], w1), **row, share_episode_seed_above_p95=share.loc[key], median_day_pool=ref["g_excess_median_day_pool"]))
    return pd.DataFrame(rows)


def auc_table(day, auc, choice, cfg, w1):
    old = auc.loc[auc["mark"].eq(cfg["scope"]["mark"])].set_index(AUC_KEYS)
    rows = []
    for key, part in day.groupby(AUC_KEYS, sort=True):
        row, ref = cell_row(part, cfg, shift=cfg["auc_rule"]["center"]), old.loc[key]
        if (row["n_episodes"], row["n_days"]) != (ref["n_episodes"], ref["n_days"]) or not abs(row["mean"] - ref["auc_mean_episodes"]) <= TOL_EXACT:
            raise AssertionError(f"{key}: số đợt, số ngày hoặc AUC trung bình theo đợt khác w1_auc.csv.")
        rows.append(dict(zip(AUC_KEYS, key), mark=cfg["scope"]["mark"], role=role_of(key[0], w1), direction_role=direction_role(*key[2:], choice[key[:2]], cfg["auc_rule"]["direction_roles"]), **row, median_day_pool=ref["auc_median_days"], note=HALF_NOTE if part["value"].eq(0).all() else ""))
    if len(rows) != len(old):
        raise AssertionError("Số ô AUC khác w1_auc.csv.")
    return pd.DataFrame(rows)


# --- Tổng hợp ---
def review_checks(b1):
    log = []
    for key, (day, median, mean, lo, hi, n_pos, n, verdict) in REVIEW_33.items():
        row = b1.loc[key]
        check("/".join(key), [("median_day_pool", row["median_day_pool"], day), ("median_episode", row["median_episode"], median), ("mean", row["mean"], mean), ("lo", row["lo"], lo), ("hi", row["hi"], hi), ("n_pos", int(row["n_pos"]), n_pos), ("n_episodes", int(row["n_episodes"]), n)], log)
        log.append(dict(item="/".join(key) + ".verdict", value=row["verdict"], review=verdict, match=row["verdict"] == verdict))
    for key, (lo, hi, verdict) in REVIEW_MEDIAN_CI.items():
        row = b1.loc[key]
        check("/".join(key), [("lo_median", row["lo_median"], lo), ("hi_median", row["hi_median"], hi)], log)
        log.append(dict(item="/".join(key) + ".verdict_median", value=row["verdict_median"], review=verdict, match=row["verdict_median"] == verdict))
    if not all(item["match"] for item in log):
        raise AssertionError("Kết luận khác Review-2026-12-12 §3.3.")
    return log


def cell_changed(way, reading, verdict):
    """Ô đổi kết luận so với kết luận theo đợt: (a) khác nhau ở bất kỳ mức nào; (b), (c) chỉ có dấu nên kết luận theo đợt được gộp thành "vượt" / "không vượt" trước khi so."""
    return reading != (verdict if way == "a" else ABOVE if verdict == ABOVE else NOT_ABOVE)


def unit_comparison(b1, cfg):
    """§6.6 câu 1: kết luận theo đợt so với (a) cùng quy tắc theo ngày, (b) dấu trung vị theo ngày (chính), (c) dấu trung vị theo đợt, trên các ô B1 của chiến dịch chính."""
    main = b1.loc[b1["role"].eq("main")]
    cells = []
    for (campaign, protocol), row in main.iterrows():
        a = dict(n_days=row["n_days"], mean=row["mean_day"], ci=[row["lo_day"], row["hi_day"]], reading=row["verdict_day"], changed=cell_changed("a", row["verdict_day"], row["verdict"]))
        readings = {way: (row[column], ABOVE if row[column] > 0 else NOT_ABOVE) for way, column in (("b", "median_day_pool"), ("c", "median_episode"))}
        signs = {way: dict(median=median, reading=reading, changed=cell_changed(way, reading, row["verdict"])) for way, (median, reading) in readings.items()}
        cells.append(dict(campaign=campaign, protocol=protocol, verdict_episode=row["verdict"], a=a, **signs))
    vc, vc_all = main.xs("VC", level="protocol"), b1.xs("VC", level="protocol")
    counts = dict(n_main=len(vc), episode_rule=int(vc["verdict"].eq(ABOVE).sum()), a=int(vc["verdict_day"].eq(ABOVE).sum()), b=int((vc["median_day_pool"] > 0).sum()), c=int((vc["median_episode"] > 0).sum()))
    changed = {way: [f"{cell['campaign']}/{cell['protocol']}" for cell in cells if cell[way]["changed"]] for way in ("a", "b", "c")}
    old = dict(n_positive=int((vc_all["median_day_pool"] > 0).sum()), n_campaigns=len(vc_all), note="Câu \"3/4\" cũ (review bổ sung 06, trung vị theo ngày, W1 + VC) có đếm Thailand; Thailand dưới 5 đợt nên nay chỉ mô tả.")
    rule = dict(a="Ba mức kết luận (vượt, dưới, chưa kết luận): ô đổi khi hai kết luận khác nhau ở bất kỳ mức nào; \"dưới\" thành \"chưa kết luận\" là đổi.", b_c="Chỉ có dấu, không có CI: ô đổi khi một bên \"vượt\", bên kia \"không vượt\". Kết luận theo đợt \"chưa kết luận\" hoặc \"dưới\" được gộp thành \"không vượt\" khi so.")
    return dict(primary=cfg["unit_comparison"]["primary"], definitions={way: cfg["unit_comparison"][way] for way in ("a", "b", "c")}, changed_rule=rule, changed_cells=changed, n_main_above_w1_vc=counts, old_3_of_4=old, cells=cells)


def notes_for_review08(g, auc, null, cfg):
    """Các ô cần nêu ở review 08 (configs/qt20.json notes_cells); số lấy từ bảng vừa tính."""
    columns = ["n_episodes", "n_pos", "mean", "lo", "hi", "verdict", "p_sign_flip"]
    tables = {"g": g.set_index(KEYS).sort_index(), "auc": auc.set_index(AUC_KEYS).sort_index()}
    picked = {name: [dict(cell="/".join(key), **{column: table.loc[tuple(key), column] for column in columns}) for key in cfg["notes_cells"][name]] for name, table in tables.items()}
    b0 = null.loc[null["method"].str.startswith("B0")].pivot(index=["campaign", "method", "episode", "day", "leiden_seed"], columns="protocol", values=["g_observed", "g_null_mean"])
    same = bool(all(b0[column]["GOC"].equals(b0[column]["VC"]) for column in ("g_observed", "g_null_mean")))
    note = "B0_K3 × Russia_5 ra \"dưới\" là kết quả thật của quy tắc. Ở các ô \"vượt\" liệt kê đây, CI bootstrap không chứa mốc nhưng p sign-flip chính xác lớn (NH23: CI bootstrap hẹp khi ít đợt); kết luận giữ theo bootstrap, p báo kèm."
    return dict(g_cells=picked["g"], auc_cells=[dict(item, direction_role=tables["auc"].loc[tuple(key), "direction_role"]) for item, key in zip(picked["auc"], cfg["notes_cells"]["auc"])], cells_note=note, b0_goc_equals_vc=same, b0_note="So từng dòng g_observed, g_null_mean của B0 giữa GOC và VC trong w1_null_g.csv; ghi nhận, không sửa.", auc_threshold_status=cfg["auc_rule"]["status"], p_note="p_sign_flip là p thô, chưa hiệu chỉnh Holm; họ Holm cho G vượt null: chưa rõ — hỏi GVHD ở review 08.")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Thư mục ghi (mặc định qt20_output_dir của configs/paths.json).")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cfg, w1 = load_config(), load_w1_config()
    src, out = source_paths(cfg), cfg["outputs"]
    before = sha256_files(src.values())
    null = load_null_real(src["null_g"], cfg, w1["methods"]["leiden_seeds"])
    g = g_table(null, load_share_p95(src["per_episode"], cfg), pd.read_csv(src["qt19_real"]), cfg, w1)
    auc = auc_table(load_auc_real(src["per_day"], cfg), pd.read_csv(src["auc"]), load_loco_choice(src["loco_choice"]), cfg, w1)
    b1 = g.loc[g["method"].eq(w1["methods"]["b1"])].set_index(["campaign", "protocol"])
    log = review_checks(b1)
    units = unit_comparison(b1, cfg)
    vc = b1.loc[b1["role"].eq("main")].xs("VC", level="protocol")["verdict"]
    headline = dict(protocol="W1 + VC", method=w1["methods"]["b1"], n_above=int(vc.eq(ABOVE).sum()), n_main=len(vc), by_verdict={verdict: sorted(vc.index[vc.eq(verdict)]) for verdict in (ABOVE, OPEN, BELOW)})
    notes = notes_for_review08(g, auc, null, cfg)
    after = sha256_files(src.values())
    if after != before:
        raise AssertionError("Tệp nguồn đổi trong lúc chạy.")
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / PATHS[out["dir_key"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(g, out_dir / out["g_excess"])
    write_csv(auc, out_dir / out["auc"])
    summary = dict(task="QT20", review=cfg["review"], locked_note=cfg["locked_note"], headline=headline, unit_comparison=units, notes_for_review08=notes, review_match=log, sources_sha256_before=before, sources_sha256_after=after)
    (out_dir / out["summary"]).write_text(json.dumps(to_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    matches = config_matches_tag(PATHS["qt20_config"], cfg["tag"])
    payload = dict(task="QT20 summarize", review=cfg["review"], interpreter=f"python {platform.python_version()}", config=PATHS["qt20_config"], config_tag=cfg["tag"], config_matches_tag=matches, rule={key: cfg[key] for key in ("stat", "n_boot", "bootstrap_seed", "ci", "min_episodes")}, auc_rule=cfg["auc_rule"], sources_sha256_before=before, sources_sha256_after=after, sources_unchanged=True, outputs=[out["g_excess"], out["auc"], out["summary"]])
    write_run_json(out_dir / out["run"], "qt20", payload, args, {}, started_utc, experiment="QT20")
    print(f"Ghi {out_dir}: {len(g)} ô G vượt null, {len(auc)} ô AUC, {len(log)} số review khớp; config_matches_tag = {matches}.", flush=True)


if __name__ == "__main__":
    main()
