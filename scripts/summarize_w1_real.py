"""W1-real (Review-2026-12-05 §6.2, §6.3, §6.6): tổng hợp CSV theo ngày của run_w1_real.py thành CSV theo đợt, AUC, TRIV_LOCO-W1, so sánh, F và R3.

Mọi ngưỡng đọc từ configs/w1.json (tag w1-v1); F, R3, LOCO chỉ dùng mốc τend. Kết quả v4 (D1) đọc từ tệp đã commit, không gõ tay.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.run_t13 import PATHS  # noqa: E402
from scripts.run_t7 import git_info  # noqa: E402
from scripts.run_w1_real import CONCLUSION_FAIL, CONCLUSION_PASS, EPISODE_COLUMNS, W1_REAL_TAG, campaigns_of, f_block, kept_extra, load_setup, output_files, role_of, run_payload, write_json  # noqa: E402
from src.eval.protocol_v3 import DESCRIPTIVE, compare, loco_choice, seed_average  # noqa: E402
from src.eval.w1 import W1_SCORES, git_tag, loco_choice_campaign_equal, r3_verdict, write_run_json  # noqa: E402

KEYS = ["campaign", "protocol", "role", "mark", "episode"]
LOCO = "TRIV_LOCO_W1"
LOCO_NOTE = "loco_choice lấy trung bình f1_mean20 theo ngày hợp lệ (mỗi ngày một dòng) của các chiến dịch khác trong pool, như v4 lấy trung bình theo mốc; chiến dịch nhiều ngày (Russia_5) có trọng số lớn hơn. choice_campaign_equal, same_choice chỉ mô tả, không dùng cho compare hay R3."
WEIGHT_V4 = {"equal": "equal", "io_actions_valid_days": "io_actions_episode"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- Đọc ---
def read_day(path):
    day = pd.read_csv(path, dtype={"day": str, "best_of": str, "direction": str})
    day["eligible"] = day["eligible"].astype(str).eq("True")
    day["ttd_hit"] = day["ttd_hit"].map(lambda value: np.nan if pd.isna(value) else str(value) == "True")
    return day


def d1_table(name, data_paths):
    """Bảng D1 đã commit: d1_output_dir của configs/paths.json (D1, 7 chiến dịch); chiến dịch thiếu lấy từ d1_output_dir của config dữ liệu (T9c, có Russia_5)."""
    primary = pd.read_csv(ROOT / PATHS["d1_output_dir"] / name)
    extra = pd.read_csv(ROOT / data_paths["d1_output_dir"] / name)
    extra = extra.loc[~extra["campaign"].isin(primary["campaign"])]
    return pd.concat([primary.assign(v4_source=PATHS["d1_output_dir"]), extra.assign(v4_source=data_paths["d1_output_dir"])], ignore_index=True)


# --- TRIV_LOCO-W1 ---
def pool_frame(day, w1, protocol):
    """Dòng TRIV theo ngày (τend, ngày hợp lệ, cùng giao thức) của pool; method = tên điểm (bỏ TRIV_)."""
    pool = w1["sv_decisions"]["triv_loco_w1_pool"]["params"]["pool"]
    part = day.loc[day["mark"].eq(w1["marks"]["main"]) & day["eligible"] & day["protocol"].eq(protocol) & day["campaign"].isin(pool) & day["method"].isin([f"TRIV_{s}" for s in W1_SCORES])]
    return part.assign(method=part["method"].str.slice(5))


def loco_table(day, w1, data_paths):
    v4 = d1_table("d1_loco_v4_choice.csv", data_paths).set_index(["protocol", "campaign"])
    rows, choices = [], {}
    for protocol in sorted(day["protocol"].unique()):
        p5 = pool_frame(day, w1, protocol)
        for campaign in campaigns_of(w1):
            score, direction = loco_choice(p5, campaign, score_col="f1_mean20")
            choices[(campaign, protocol)] = (score, direction)
            other = p5.loc[p5["campaign"].ne(campaign)]
            chosen = other.loc[other["method"].eq(score) & other["direction"].eq(direction)]
            equal = loco_choice_campaign_equal(p5, campaign, score_col="f1_mean20")
            n_days = other.drop_duplicates(["campaign", "episode", "day"]).groupby("campaign").size()
            ref = v4.loc[(protocol, campaign)] if (protocol, campaign) in v4.index else None
            rows.append(dict(campaign=campaign, protocol=protocol, role=role_of(w1, campaign), score=score, direction=direction, mean_f1_mean20_pool=float(chosen["f1_mean20"].mean()), n_days_pool=int(n_days.sum()), pool_campaigns=",".join(sorted(n_days.index)), n_days_by_campaign=";".join(f"{c}:{int(n)}" for c, n in n_days.sort_index().items()), choice_campaign_equal=f"{equal[0]}/{equal[1]}", same_choice=equal == (score, direction), v4_score=None if ref is None else ref["v4_score"], v4_direction=None if ref is None else ref["v4_direction"], v4_source=None if ref is None else ref["v4_source"], note=LOCO_NOTE))
    return pd.DataFrame(rows), choices


# --- Theo đợt ---
def ttd_days(b1, main_seed):
    """TTD (D7) theo (đợt, seed): chỉ số (từ 1) của ngày hợp lệ đầu tiên theo thời gian có ttd_hit; NaN nếu không có."""
    out = {}
    for key, part in b1.groupby([*KEYS, "leiden_seed"], sort=False):
        ordered = part.sort_values("day_index_in_episode")
        hits = np.flatnonzero(ordered["ttd_hit"].eq(True).to_numpy())
        out[key] = float(hits[0] + 1) if len(hits) else np.nan
    return out


def episode_table(day, seed_rows, choices, w1):
    """w1_real_per_episode.csv: dòng seed (theo Leiden seed, kèm null cấp đợt), seed_mean (B1/B0, D1) và triv (TRIV_LOCO_W1, TRIV_best)."""
    methods = w1["methods"]
    models = [methods["b1"], *methods["b0"]]
    main_seed = w1["sv_decisions"]["ttd_definition"]["params"]["main_seed"]
    ok = day.loc[day["eligible"]]
    base = ok.loc[ok["method"].eq("TRIV_best")].groupby(KEYS).agg(n_valid_days=("day", "nunique"), io_actions_valid_days=("io_actions", "sum"), floor=("floor", "mean")).reset_index()
    m = ok.loc[ok["method"].isin(models)]
    ttd = ttd_days(m.loc[m["method"].eq(methods["b1"])], main_seed)
    per_seed = m.groupby([*KEYS, "method", "leiden_seed"]).agg(f1=("f1_star", "mean"), g=("g", "mean")).reset_index()
    per_seed["ttd_day"] = [ttd.get((*row[:5], row[6]), np.nan) if row[5] == methods["b1"] else np.nan for row in per_seed[[*KEYS, "method", "leiden_seed"]].itertuples(index=False)]
    null_cols = ["g_observed_episode", "g_null_mean_episode", "g_null_p95_episode", "above_p95_episode", "n_days"]
    seeds = seed_rows.assign(episode=seed_rows["episode"].astype(int), leiden_seed=seed_rows["leiden_seed"].astype(float))[[*KEYS, "method", "leiden_seed", *null_cols]]
    at_end = per_seed["mark"].eq(w1["marks"]["main"])
    merged = per_seed.merge(seeds, on=[*KEYS, "method", "leiden_seed"], how="outer", validate="one_to_one", indicator=True)
    bad = merged.loc[merged["_merge"].ne("both") & (merged["mark"].eq(w1["marks"]["main"]) | merged["_merge"].eq("right_only"))]
    if len(bad) or len(merged.loc[merged["_merge"].eq("both")]) != int(at_end.sum()):
        raise AssertionError(f"Null cấp đợt (dòng seed của run) không khớp dòng ngày: {len(bad)} dòng lệch.")
    merged = merged.drop(columns="_merge").merge(base, on=KEYS, how="left")
    if merged.loc[merged["n_days"].notna()].pipe(lambda f: (f["n_days"].astype(int) != f["n_valid_days"]).any()):
        raise AssertionError("n_days của null cấp đợt khác số ngày hợp lệ.")
    seed_part = merged.assign(row_kind="seed", n_seeds=1)
    day_avg = seed_average(m, keys=[*KEYS, "day", "method"], metrics=("f1_star", "g"))
    mean = day_avg.groupby([*KEYS, "method"]).agg(f1=("f1_star", "mean"), g=("g", "mean"), n_seeds=("n_seeds", "max")).reset_index()
    spread = per_seed.groupby([*KEYS, "method"])["f1"].std().rename("f1_seed_std").reset_index()
    mean = mean.merge(spread, on=[*KEYS, "method"], how="left").merge(base, on=KEYS, how="left")
    mean["ttd_day"] = [ttd.get((*row[:5], float(main_seed)), np.nan) if row[5] == methods["b1"] else np.nan for row in mean[[*KEYS, "method"]].itertuples(index=False)]
    mean_part = mean.assign(row_kind="seed_mean", leiden_seed=np.nan)
    triv = []
    for (campaign, protocol), (score, direction) in choices.items():
        part = ok.loc[ok["campaign"].eq(campaign) & ok["protocol"].eq(protocol)]
        for method, rows in ((LOCO, part.loc[part["method"].eq(f"TRIV_{score}") & part["direction"].eq(direction)]), ("TRIV_best", part.loc[part["method"].eq("TRIV_best")])):
            found = rows.groupby(KEYS).agg(f1=("f1_mean20", "mean"), g=("g", "mean")).reset_index().merge(base, on=KEYS, how="left")
            triv.append(found.assign(method=method, row_kind="triv", leiden_seed=np.nan, triv_choice=f"{score}_{direction}" if method == LOCO else np.nan))
    table = pd.concat([seed_part, mean_part, *triv], ignore_index=True)
    for column in EPISODE_COLUMNS:
        if column not in table:
            table[column] = np.nan
    return table.sort_values(["campaign", "protocol", "mark", "episode", "method", "row_kind", "leiden_seed"], kind="stable")[EPISODE_COLUMNS].reset_index(drop=True)


# --- So sánh ---
def compare_table(per_episode, choices, w1, data_paths):
    cmp = w1["comparison"]
    v4 = d1_table("d1_compare_q25.csv", data_paths)
    v4 = v4.loc[v4["ref"].eq("TRIV_days_history_high")].set_index(["protocol", "campaign", "weighting"])
    rows = []
    main = per_episode.loc[per_episode["mark"].eq(cmp["mark"]) & ((per_episode["method"].eq(cmp["method"]) & per_episode["row_kind"].eq("seed_mean")) | per_episode["method"].eq(cmp["ref"]))]
    for (campaign, protocol), (score, direction) in choices.items():
        part = main.loc[main["campaign"].eq(campaign) & main["protocol"].eq(protocol)]
        for weighting, column in cmp["weightings"].items():
            if part.empty:
                found = dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, verdict=DESCRIPTIVE)
            else:
                found = compare(part[["episode", "method", "f1", "io_actions_valid_days"]], cmp["method"], cmp["ref"], cmp["delta"], cmp["n_boot"], cmp["bootstrap_seed"], column, cmp["min_episodes"])
            mm, rr = part.loc[part["method"].eq(cmp["method"])], part.loc[part["method"].eq(cmp["ref"])]
            key = (protocol, campaign, WEIGHT_V4[weighting])
            ref = v4.loc[key] if key in v4.index else None
            rows.append(dict(campaign=campaign, protocol=protocol, role=role_of(w1, campaign), mark=cmp["mark"], method=cmp["method"], ref=cmp["ref"], ref_score=score, ref_direction=direction, weighting=weighting, primary=weighting == cmp["primary_weighting"], n=found["n"], mean_d=found["mean"], lo=found["lo"], hi=found["hi"], verdict=found["verdict"], f1_median_M=mm["f1"].median(), f1_median_R=rr["f1"].median(), floor_median=mm["floor"].median(), G_median_M=mm["g"].median(), G_median_R=rr["g"].median(), G_mean_M=mm["g"].mean(), G_mean_R=rr["g"].mean(), v4_ref="TRIV_days_history_high (q = 25%)", v4_mean_d=np.nan if ref is None else ref["mean_d"], v4_verdict=None if ref is None else ref["verdict"], v4_source=None if ref is None else ref["v4_source"]))
    return pd.DataFrame(rows)


# --- AUC ---
def v4_auc(w1, data_paths):
    """AUC v4 ở q = q_main (comparison.q_main của tệp k_c, configs/t9c/vc.json), 5 điểm × 2 chiều, mỗi (giao thức, chiến dịch W1).

    Cả d1_auc_q25.csv (chỉ days_*) và russia5_summary.json (khóa auc_q25) đều lấy auc_mean của d1_p5_summary.csv (io_pct, q_main; trung bình AUC qua đợt eligible). Nguồn: d1_p5_summary.csv của d1_output_dir (configs/paths.json) cho chiến dịch có ở đó; chiến dịch còn lại (Russia_5) đọc auc_q25 của russia5_summary.json (t9c_output_dir). Assert đủ 10 ô mỗi (giao thức, chiến dịch) và trùng d1_auc_q25.csv ở các ô days_* có sẵn.
    """
    q_main = float(json.loads((ROOT / w1["data_source"]["k_c"]["file"]).read_text(encoding="utf-8"))["comparison"]["q_main"])
    wanted = [f"TRIV_{s}_{d}" for s in W1_SCORES for d in w1["trivial_scores"]["directions"]]
    campaigns = campaigns_of(w1)
    path = Path(PATHS["d1_output_dir"]) / "d1_p5_summary.csv"
    summary = pd.read_csv(ROOT / path)
    summary = summary.loc[summary["checkpoint_type"].eq("io_pct") & np.isclose(summary["q"].astype(float), q_main) & summary["method"].isin(W1_SCORES) & summary["campaign"].isin(campaigns)]
    rows = [dict(protocol=r["protocol"], campaign=r["campaign"], triv_method=f"TRIV_{r['method']}_{r['direction']}", auc_mean=r["auc_mean"], n_episodes=r["n_episodes"], v4_source=f"{path.as_posix()} (io_pct, q = {q_main})") for r in summary.to_dict("records")]
    missing = [c for c in campaigns if c not in set(summary["campaign"])]
    json_path = Path(data_paths["t9c_output_dir"]) / "russia5_summary.json"
    body = json.loads((ROOT / json_path).read_text(encoding="utf-8"))
    for campaign in missing:
        found = body.get(campaign, body if len(missing) == 1 and "auc_q25" in body else None)
        if found is None:
            raise ValueError(f"Không có AUC v4 cho {campaign}.")
        rows += [dict(protocol=protocol, campaign=campaign, triv_method=name, auc_mean=cell["auc_mean"], n_episodes=cell["n_episodes"], v4_source=f"{json_path.as_posix()} (auc_q25)") for protocol, cells in found["auc_q25"].items() for name, cell in cells.items() if name in wanted]
    table = pd.DataFrame(rows)
    counts = table.groupby(["protocol", "campaign"])["triv_method"].nunique()
    if len(counts) != 2 * len(campaigns) or (counts != len(wanted)).any() or table.duplicated(["protocol", "campaign", "triv_method"]).any():
        raise AssertionError(f"AUC v4 không đủ {len(wanted)} ô mỗi (giao thức, chiến dịch): {counts.to_dict()}.")
    check = d1_table("d1_auc_q25.csv", data_paths).merge(table, on=["protocol", "campaign", "triv_method"], suffixes=("_d1", ""))
    if len(check) == 0 or (check["auc_mean_d1"] - check["auc_mean"]).abs().max() > 1e-12:
        raise AssertionError("AUC v4 khác d1_auc_q25.csv ở ô days_*.")
    return table


def auc_table(day, w1, data_paths):
    v4 = v4_auc(w1, data_paths).set_index(["protocol", "campaign", "triv_method"])
    ok = day.loc[day["eligible"] & day["mark"].eq(w1["marks"]["main"]) & day["method"].isin([f"TRIV_{s}" for s in W1_SCORES])]
    half = ok.loc[ok["method"].isin([f"TRIV_{s}" for s in w1["trivial_scores"]["assert_auc_half"]["scores"]])]
    if (half["auc"] - w1["trivial_scores"]["assert_auc_half"]["value"]).abs().max() > w1["trivial_scores"]["assert_auc_half"]["tolerance"]:
        raise AssertionError("AUC của days_* khác 0,5 trong CSV theo ngày.")
    rows = []
    for (campaign, protocol, method, direction), part in ok.groupby(["campaign", "protocol", "method", "direction"], sort=True):
        key = (protocol, campaign, f"{method}_{direction}")
        by_episode = part.groupby("episode")["auc"].mean()
        rows.append(dict(campaign=campaign, protocol=protocol, role=role_of(w1, campaign), mark=w1["marks"]["main"], score=method[5:], direction=direction, n_days=len(part), n_episodes=len(by_episode), auc_median_days=part["auc"].median(), auc_mean_days=part["auc"].mean(), auc_mean_episodes=by_episode.mean(), auc_v4_q25=v4.loc[key, "auc_mean"] if key in v4.index else np.nan, v4_source=v4.loc[key, "v4_source"] if key in v4.index else None))
    return pd.DataFrame(rows)


# --- F, R3, mô tả ---
def descriptive(day, per_episode, compare_rows, loco, w1):
    methods = w1["methods"]
    end = day.loc[day["eligible"] & day["mark"].eq(w1["marks"]["main"])]
    models = end.loc[end["method"].isin([methods["b1"], *methods["b0"]])]
    seeds = per_episode.loc[per_episode["row_kind"].eq("seed") & per_episode["mark"].eq(w1["marks"]["main"])]
    null = {}
    for (campaign, protocol, method), part in models.groupby(["campaign", "protocol", "method"], sort=True):
        ep = seeds.loc[seeds["campaign"].eq(campaign) & seeds["protocol"].eq(protocol) & seeds["method"].eq(method)]
        null[f"{campaign}|{protocol}|{method}"] = dict(n_day_seed=len(part), share_days_above_p95=float(part["above_p95"].astype(str).eq("True").mean()), n_episode_seed=len(ep), share_episodes_above_p95=float(ep["above_p95_episode"].astype(str).eq("True").mean()) if len(ep) else None, g_median=float(part["g"].median()), g_null_mean_median=float(part["g_null_mean"].median()), g_excess_median=float((part["g"] - part["g_null_mean"]).median()), floor_median=float(part["floor"].median()))
    b1 = end.loc[end["method"].eq(methods["b1"])]
    hashtag = {f"{c}|{p}": dict(n_days=int(part["day"].nunique()), unweighted_median=float(part.drop_duplicates(["episode", "day"])["hashtag_io_ctrl_share_unw"].median()), weighted_median=float(part.drop_duplicates(["episode", "day"])["hashtag_io_ctrl_share_w"].median())) for (c, p), part in b1.groupby(["campaign", "protocol"], sort=True)}
    b1_ep = per_episode.loc[per_episode["method"].eq(methods["b1"]) & per_episode["mark"].eq(w1["marks"]["main"])]
    ttd = {}
    for (c, p), part in b1_ep.groupby(["campaign", "protocol"], sort=True):
        main = part.loc[part["row_kind"].eq("seed_mean")]
        ttd[f"{c}|{p}"] = dict(n_episodes=len(main), n_with_ttd_seed42=int(main["ttd_day"].notna().sum()), ttd_day_median_seed42=float(main["ttd_day"].median()) if main["ttd_day"].notna().any() else None, n_with_ttd_by_seed={str(int(s)): int(g["ttd_day"].notna().sum()) for s, g in part.loc[part["row_kind"].eq("seed")].groupby("leiden_seed")})
    q50 = {}
    other = per_episode.loc[per_episode["mark"].ne(w1["marks"]["main"])]
    for (c, p), part in other.groupby(["campaign", "protocol"], sort=True):
        q50[f"{c}|{p}"] = dict(n_episodes=int(part["episode"].nunique()), n_valid_days=int(day.loc[day["eligible"] & day["mark"].eq("tau_q50") & day["campaign"].eq(c) & day["protocol"].eq(p)][["episode", "day"]].drop_duplicates().shape[0]), b1_f1_median=float(part.loc[part["method"].eq(methods["b1"]) & part["row_kind"].eq("seed_mean"), "f1"].median()), loco_f1_median=float(part.loc[part["method"].eq(LOCO), "f1"].median()))
    thailand = compare_rows.loc[compare_rows["role"].eq("descriptive")].to_dict("records")
    return dict(thailand_compare=thailand, null_g=null, hashtag_edge_share=hashtag, ttd=ttd, tau_q50=q50 or None, loco_same_choice_false=loco.loc[~loco["same_choice"].astype(bool), ["campaign", "protocol", "score", "direction", "choice_campaign_equal"]].to_dict("records"), note="Chỉ mô tả; không đổi F, R3.")


def f_r3(valid, compare_rows, day, per_episode, loco, w1, stored):
    f = f_block(valid, w1)
    if stored is not None and (stored.get("passed") != f["passed"] or stored.get("counts") != json.loads(json.dumps(f["counts"]))):
        raise AssertionError("Khóa f của w1_f_r3.json khác đếm lại từ w1_valid_days.csv.")
    min_ep = w1["comparison"]["min_episodes"]
    eligible = {protocol: [c for c in w1["f_feasibility"]["campaigns"] if f["counts"].get(protocol, {}).get(c, {}).get("n_episodes_with_valid_day", 0) >= min_ep] for protocol in w1["r3"]["protocols_required"]}
    out = dict(f=f)
    for name, weighting in (("r3", w1["r3"]["weighting"]), ("sensitivity", "io_actions_valid_days")):
        part = compare_rows.loc[compare_rows["weighting"].eq(weighting)]
        verdicts = {protocol: dict(zip(rows["campaign"], rows["verdict"])) for protocol, rows in part.groupby("protocol")}
        found = r3_verdict(verdicts, eligible, w1, f["passed"])
        found["table"] = part.loc[part["role"].eq("main"), ["campaign", "protocol", "n", "mean_d", "lo", "hi", "verdict"]].to_dict("records")
        found["weighting"] = weighting
        out[name] = found
    out["sensitivity"]["note"] = "Chỉ báo kèm; R3 dùng trọng số đều."
    out["descriptive"] = descriptive(day, per_episode, compare_rows, loco, w1)
    out["conclusion"] = CONCLUSION_PASS if f["passed"] else CONCLUSION_FAIL
    return out


def write_csv(path, frame):
    if "accountid" in frame.columns:
        raise AssertionError("CSV không được có accountid.")
    frame.to_csv(path, index=False)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Thư mục kết quả của run_w1_real.py (chạy khói); mặc định w1_output_dir.")
    args = parser.parse_args(argv)
    clock, started_utc = perf_counter(), now()
    w1, _, data_paths, k_c = load_setup()
    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
        if out_dir == ROOT or ROOT / "reports" in [out_dir, *out_dir.parents]:
            raise SystemExit("--output-dir phải nằm ngoài reports/ của repo.")
    else:
        if git_info()["code_dirty"] or git_tag() != W1_REAL_TAG:
            raise SystemExit(f"TỪ CHỐI: ghi vào reports/ cần code_dirty = False và HEAD có tag {W1_REAL_TAG}.")
        out_dir = ROOT / PATHS["w1_output_dir"]
    files = output_files(out_dir, w1)
    names = w1["outputs"]["w1_real"]
    valid = pd.read_csv(files["valid_days"], dtype={"day": str})
    stored = json.loads(files["f_r3"].read_text(encoding="utf-8")) if files["f_r3"].is_file() else {}
    if not files["per_day"].is_file():
        if stored.get("f", {}).get("passed") is False:
            print("F không đạt: không có CSV theo ngày, giữ nguyên w1_f_r3.json.", flush=True)
            return
        raise SystemExit("Chưa có w1_real_per_day.csv.")
    day = read_day(files["per_day"])
    seed_rows = pd.read_csv(files["per_episode"], dtype={"row_kind": str})
    seed_rows = seed_rows.loc[seed_rows["row_kind"].eq("seed")]
    loco, choices = loco_table(day, w1, data_paths)
    per_episode = episode_table(day, seed_rows, choices, w1)
    compare_rows = compare_table(per_episode, choices, w1, data_paths)
    auc = auc_table(day, w1, data_paths)
    result = f_r3(valid, compare_rows, day, per_episode, loco, w1, stored.get("f"))
    write_csv(files["per_episode"], per_episode)
    write_csv(out_dir / names["loco_choice"], loco)
    write_csv(out_dir / names["compare"], compare_rows)
    write_csv(out_dir / names["auc"], auc)
    write_json(files["f_r3"], result)
    write_run_json(files["run"], "w1_real", run_payload(w1, data_paths, k_c, files, kept_extra(files)), argparse.Namespace(command="summarize", **vars(args)), {"summarize": round(perf_counter() - clock, 1)}, started_utc)
    print(f"Đã ghi {names['per_episode']}, {names['loco_choice']}, {names['compare']}, {names['auc']}, {names['f_r3']} vào {out_dir}.", flush=True)


if __name__ == "__main__":
    main()
