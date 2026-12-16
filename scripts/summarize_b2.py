"""B2-run, tổng hợp (giai đoạn B): F1* theo đợt, ba LOCO, so sánh với TRIV và B1 (kèm sign-flip, Holm), G vượt null theo đợt (§6.2), bảng tóm tắt.

Đọc b2_per_unit.csv, b2_null_g.csv, b2_na_cells.csv (run_b2.py) và các tệp B1/TRIV đã commit; không chạy lại mô hình.
Cổng kiểm B1_chuan − TRIV (16 ô) chạy trước mọi số B2: dựng lại bằng chính bộ nạp của script này và so với bảng đã commit, dung sai 1e-12.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import run_b2, run_d1  # noqa: E402
from scripts.run_b1_r5 import load_p5  # noqa: E402
from scripts.summarize_nh23 import episode_diff, r1_sources  # noqa: E402
from scripts.summarize_null_t13 import to_json  # noqa: E402
from scripts.summarize_qt20 import cell_row  # noqa: E402
from src.eval.episode_rule import add_holm, sign_flip_row  # noqa: E402
from src.eval.protocol_v3 import DESCRIPTIVE, INCONCLUSIVE, LOSE, WIN, compare, f1_floor, loco_choice, normalized_gain, seed_average  # noqa: E402
from src.eval.t7_checkpoints import format_tau  # noqa: E402
from src.eval.w1 import loco_choice_campaign_equal, write_run_json  # noqa: E402

PATHS = run_b2.PATHS
NA = run_b2.NA_TEXT
GATE_TOL, TIE_TOL = 1e-12, 1e-12
EXTRA_OUTPUTS = {"g_excess": "b2_g_excess.csv", "summary": "b2_summary.json"}
EP_KEY = ["campaign", "protocol", "mode", "role", "episode"]
LOCO_COLUMNS = ["loco", "mode", "protocol", "campaign", "role", "config", "family", "applicable_target", "candidate", "n_campaigns", "campaigns_used", "n_rows", "mean_f1_other", "chosen", "choice", "tied_with", "choice_campaign_equal", "loco_applicable"]
EPISODE_COLUMNS = [*EP_KEY, "method", "config", "clustering", "n_units", "n_seeds", "f1", "f1_seed_std", "g", "floor", "nmi", "g_excess", "share_above_p95_episode"]
COMPARE_COLUMNS = ["pair", "role", "mode", "protocol", "campaign", "campaign_role", "method", "ref", "method_choice", "ref_choice", "applicable", "n", "mean_d", "lo", "hi", "verdict", "p", "p_min", "n_neg", "n_pos", "n_zero", "p_holm", "holm_m", "f1_m", "f1_r", "floor_m", "floor_r", "g_m", "g_r"]
GX_COLUMNS = ["mode", "protocol", "campaign", "role", "method", "config", "applicable", "na_reason", "n", "mean", "lo", "hi", "verdict", "median", "n_pos", "p_sign_flip", "share_above_p95", "floor_mean", "g_mean", "n_days", "mean_day", "lo_day", "hi_day", "verdict_day", "lo_median", "hi_median", "verdict_median", "median_day_pool"]
ROLE_MAIN, ROLE_SENS = "chính", "độ nhạy"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_cfgs():
    cfg = read_json(ROOT / PATHS["b2_config"])
    return cfg, read_json(ROOT / PATHS["qt20_config"]), read_json(ROOT / PATHS["nh23_config"])


def cmp_params(cfg):
    p = cfg["sv_decisions"]["comparison"]["params"]
    return dict(delta=p["delta"], n_boot=p["n_boot"], seed=p["bootstrap_seed"], min_episodes=p["min_episodes"])


def campaigns_of(cfg):
    return run_b2.campaigns_of(cfg)


# --- B1 và TRIV (đọc tệp đã commit) ---
def load_refs():
    """Bộ nạp B1/TRIV: v4 như run_b1_r5 summarize (load_p5, loco_tables, b1_tables); W1 từ w1_real_per_episode.csv."""
    cfgs, files, b1_files, inputs = r1_sources()
    d1 = cfgs["d1"]
    p5, _ = load_p5(cfgs)
    _, picks = run_d1.loco_tables(p5, d1, files)
    tables, _ = run_d1.b1_tables(d1, b1_files, "")
    w1_dir = ROOT / PATHS["w1_output_dir"]
    w1ep = pd.read_csv(w1_dir / "w1_real_per_episode.csv")
    inputs = [*inputs, w1_dir / "w1_real_per_episode.csv", w1_dir / "w1_compare.csv", ROOT / "reports/T9c/B1/D1/d1_compare_q25.csv"]
    return dict(cfgs=cfgs, d1=d1, files=files, b1_files=b1_files, p5=p5, picks=picks, tables=tables, w1ep=w1ep, inputs=sorted(set(map(Path, inputs))))


def triv_v4(refs, protocol, campaign, pick):
    p5, q = refs["p5"], refs["d1"]["comparison"]["q_main"]
    part = p5.loc[p5["protocol"].eq(protocol) & p5["campaign"].eq(campaign) & p5["eligible"] & p5["checkpoint_type"].eq("io_pct") & np.isclose(p5["q"].astype(float), q) & p5["method"].eq(pick[0]) & p5["direction"].eq(pick[1])]
    return pd.DataFrame(dict(episode=part["episode"].astype(int), f1=part["f1_mean20"], floor=part["floor"].astype(float))).sort_values("episode").reset_index(drop=True)


def b1_v4(tables, protocol, campaign):
    table = tables[(protocol, campaign)][0]
    return pd.DataFrame(dict(episode=table["episode"].astype(int), f1=table["f1"].astype(float), floor=f1_floor(table["n_io"].astype(float), table["n_ctrl"].astype(float)))).sort_values("episode").reset_index(drop=True)


def w1_table(refs, protocol, campaign, method, row_kind):
    ep = refs["w1ep"]
    part = ep.loc[ep["mark"].eq("tau_end") & ep["campaign"].eq(campaign) & ep["protocol"].eq(protocol) & ep["method"].eq(method) & ep["row_kind"].eq(row_kind)]
    return pd.DataFrame(dict(episode=part["episode"].astype(int), f1=part["f1"].astype(float), floor=part["floor"].astype(float))).sort_values("episode").reset_index(drop=True)


def ref_tables(refs, mode, protocol, campaign):
    """(B1_chuan, TRIV_LOCO) theo đợt của một ô."""
    if mode == "v4":
        return b1_v4(refs["tables"], protocol, campaign), triv_v4(refs, protocol, campaign, refs["picks"][(protocol, campaign, "v4")])
    return w1_table(refs, protocol, campaign, "B1_chuan", "seed_mean"), w1_table(refs, protocol, campaign, "TRIV_LOCO_W1", "triv")


def run_compare(m_table, r_table, cp):
    long = pd.concat([m_table.assign(method="M"), r_table.assign(method="R")], ignore_index=True)[["episode", "method", "f1"]]
    return compare(long, "M", "R", cp["delta"], cp["n_boot"], cp["seed"], None, cp["min_episodes"]), long


def same(a, b, tol=GATE_TOL):
    return bool((pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and abs(float(a) - float(b)) <= tol))


def gate_b1_triv(refs, cfg):
    """Cổng kiểm: B1_chuan − TRIV_LOCO tái lập d1_compare_q25.csv (v4, TRIV_LOCO_v4) và w1_compare.csv (W1), trọng số đều, 16 ô; lệch thì raise."""
    cp, log = cmp_params(cfg), []
    v4 = pd.read_csv(ROOT / "reports/T9c/B1/D1/d1_compare_q25.csv")
    v4 = v4.loc[v4["ref"].eq("TRIV_LOCO_v4") & v4["weighting"].eq("equal")].set_index(["protocol", "campaign"])
    w1 = pd.read_csv(ROOT / PATHS["w1_output_dir"] / "w1_compare.csv")
    w1 = w1.loc[w1["weighting"].eq("equal")].set_index(["protocol", "campaign"])
    for mode, committed in (("v4", v4), ("W1", w1)):
        for protocol in run_b2.PROTOCOLS:
            for campaign in campaigns_of(cfg):
                row = committed.loc[(protocol, campaign)]
                got, _ = run_compare(*ref_tables(refs, mode, protocol, campaign), cp)
                passed = got["n"] == int(row["n"]) and got["verdict"] == row["verdict"] and all(same(got[a], row[b]) for a, b in (("mean", "mean_d"), ("lo", "lo"), ("hi", "hi")))
                log.append(dict(mode=mode, protocol=protocol, campaign=campaign, n=got["n"], mean_d=got["mean"], committed=float(row["mean_d"]), verdict=got["verdict"], passed=bool(passed)))
    bad = [item for item in log if not item["passed"]]
    if bad or len(log) != 16:
        raise AssertionError(f"Cổng kiểm B1 − TRIV lệch: {bad}. DỪNG.")
    return log


def pool4_picks(refs, cfg):
    """TRIV_LOCO_v4_pool4: loco_tables trên đúng 4 chiến dịch của B2 (chỉ đổi nhóm); assert = days_history/high và = TRIV_LOCO_v4 ở 8 ô."""
    pool = cfg["sensitivity"]["triv_loco_v4_pool4"]["campaign_pool"]
    d1 = copy.deepcopy(refs["d1"])
    d1["campaigns"] = list(pool)
    _, picks = run_d1.loco_tables(refs["p5"].loc[refs["p5"]["campaign"].isin(pool)], d1, refs["files"])
    out = {}
    for protocol in run_b2.PROTOCOLS:
        for campaign in pool:
            pick = picks[(protocol, campaign, "v4")]
            if pick != ("days_history", "high") or pick != refs["picks"][(protocol, campaign, "v4")]:
                raise AssertionError(f"TRIV_LOCO_v4_pool4 {protocol} {campaign} = {pick}, khác days_history/high hoặc khác TRIV_LOCO_v4. DỪNG.")
            out[(protocol, campaign)] = pick
    return out


def b1_p6_tables(refs, cfg):
    """B1_chuan từ P6 main cho Catalonia, Iran_5 GOC (sv_decisions.b1_v4_sources): b1_tables trên bản sao b1_sources."""
    d1 = copy.deepcopy(refs["d1"])
    for campaign in ("Catalonia", "Iran_5"):
        d1["b1_sources"]["GOC"][campaign] = "p6_main"
    tables, _ = run_d1.b1_tables(d1, refs["b1_files"], "")
    return {campaign: b1_v4(tables, "GOC", campaign) for campaign in ("Catalonia", "Iran_5")}


# --- B2 ---
def read_outputs(out_dir, cfg):
    names = cfg["outputs"]["files"]
    paths = {key: Path(out_dir) / names[key] for key in ("per_unit", "null_g", "na_cells")}
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"TỪ CHỐI: thiếu {path.name}.")
    per_unit = pd.read_csv(paths["per_unit"], dtype={"day": str, "tau": str}, keep_default_na=False, na_values=[""])
    null = pd.read_csv(paths["null_g"], dtype={"day": str, "tau": str}, keep_default_na=False, na_values=[""])
    na = pd.read_csv(paths["na_cells"], keep_default_na=False, na_values=[""])
    for frame in (per_unit, null, na):
        for column in ("applicable", "above_p95"):
            if column in frame.columns:
                frame[column] = frame[column].astype(str).eq("True")
    na["na_reason"] = na["na_reason"].fillna("")
    return per_unit, null, na, paths


def with_unit_id(frame):
    return frame.assign(unit_id=np.where(frame["mode"].eq("W1"), frame["day"].fillna(""), frame["tau"].fillna("")), episode=frame["episode"].astype(int))


def cell_lookup(na):
    return {(r["config"], r["campaign"], r["protocol"], r["mode"]): (bool(r["applicable"]), r["na_reason"]) for r in na.to_dict("records")}


def config_of(method):
    return method[:-3] if method.endswith("_cc") else method


def unit_table(per_unit):
    """Trung bình 3 seed trong từng đơn vị (seed_average); _cc có n_seeds = 1."""
    df = with_unit_id(per_unit.loc[per_unit["applicable"]])
    return seed_average(df, keys=["campaign", "protocol", "mode", "role", "episode", "unit_id", "config", "method", "clustering"], metrics=["f1_star", "g", "nmi"], first=["floor", "family"])


def episode_table(units, null):
    """F1*, G, mức sàn theo đợt (trung bình các đơn vị trong đợt); G vượt null theo đợt từ dòng null cấp đơn vị (đã đưa nhiễu về 0); tỷ lệ seed > P95 của null cấp đợt."""
    keys = [*EP_KEY, "method", "config", "clustering"]
    ep = units.groupby(keys, as_index=False).agg(n_units=("unit_id", "size"), n_seeds=("n_seeds", "first"), f1=("f1_star", "mean"), f1_seed_std=("f1_star_seed_std", "mean"), g=("g", "mean"), floor=("floor", "mean"), nmi=("nmi", "mean"))
    unit_null = with_unit_id(null.loc[null["level"].eq("unit")])
    gx = unit_null.groupby([*keys, "unit_id"])["g_excess"].mean().groupby(level=keys).mean().rename("g_excess").reset_index()
    ep_null = null.loc[null["level"].eq("episode")].assign(episode=lambda f: f["episode"].astype(int))
    share = ep_null.groupby(keys)["above_p95"].mean().rename("share_above_p95_episode").reset_index()
    return ep.merge(gx, on=keys, how="left").merge(share, on=keys, how="left")


def loco_tables(units, na, cfg):
    """Ba LOCO (sv_decisions.b2_loco, applicable_pool_rule, loco_mapping): một dòng mỗi LOCO × ô đích × cấu hình của pool; trả (bảng, {(loco, mode, protocol, campaign): cấu hình hoặc None})."""
    spec = cfg["sv_decisions"]["b2_loco"]["params"]
    cells, rows, choices = cell_lookup(na), [], {}
    leiden = units.loc[units["clustering"].eq("leiden")]
    for loco, pool in spec["pools"].items():
        for mode in run_b2.MODES:
            for protocol in run_b2.PROTOCOLS:
                for target in spec["campaign_pool"]:
                    candidates = [c for c in pool if cells[(c, target, protocol, mode)][0]]
                    others = leiden.loc[leiden["mode"].eq(mode) & leiden["protocol"].eq(protocol) & leiden["campaign"].ne(target) & leiden["campaign"].isin(spec["campaign_pool"]) & leiden["config"].isin(candidates)]
                    stats = {c: others.loc[others["config"].eq(c)] for c in pool}
                    valid = [c for c in candidates if len(stats[c])]
                    chosen, tied, equal = None, [], ""
                    if valid:
                        frame = others.loc[others["config"].isin(valid)].assign(eligible=True, method=others["family"], direction=others["config"])
                        _, chosen = loco_choice(frame, target, "f1_star")
                        means = {c: float(stats[c]["f1_star"].mean()) for c in valid}
                        best = max(means.values())
                        if abs(means[chosen] - best) > TIE_TOL:
                            raise AssertionError(f"{loco} {mode} {protocol} {target}: loco_choice chọn {chosen} khác max trực tiếp. DỪNG.")
                        family = dict(zip(others["config"], others["family"]))
                        tied = sorted((c for c in valid if abs(means[c] - best) <= TIE_TOL), key=lambda c: (family[c], c))
                        if len(tied) > 1 and chosen != tied[0]:
                            raise SystemExit(f"{loco} {mode} {protocol} {target}: hòa trong 1e-12 {tied} nhưng loco_choice chọn {chosen}, không phải phần tử đầu theo chữ cái. DỪNG, báo SV.")
                        if mode == "W1":
                            equal = "/".join(loco_choice_campaign_equal(frame, target, "f1_star"))
                    choices[(loco, mode, protocol, target)] = chosen
                    for c in pool:
                        part = stats[c]
                        rows.append(dict(loco=loco, mode=mode, protocol=protocol, campaign=target, role=run_b2.role_of(cfg, target), config=c, family=cfg_family(cfg, c), applicable_target=cells[(c, target, protocol, mode)][0], candidate=c in valid, n_campaigns=int(part["campaign"].nunique()), campaigns_used=";".join(sorted(part["campaign"].unique())), n_rows=len(part), mean_f1_other=float(part["f1_star"].mean()) if len(part) else np.nan, chosen=c == chosen, choice=chosen if chosen else NA, tied_with=";".join(t for t in tied if t != c) if c in tied else "", choice_campaign_equal=equal, loco_applicable=chosen is not None))
    return pd.DataFrame(rows, columns=LOCO_COLUMNS), choices


def cfg_family(cfg, config):
    return next(family for family, spec in cfg["methods"].items() if config in spec["grid"]["configs"])


def loco_episodes(ep, choices):
    """Dòng theo đợt của ba LOCO = dòng của cấu hình được chọn ở ô đích (Leiden)."""
    rows = []
    for (loco, mode, protocol, campaign), chosen in choices.items():
        if chosen:
            part = ep.loc[ep["mode"].eq(mode) & ep["protocol"].eq(protocol) & ep["campaign"].eq(campaign) & ep["method"].eq(chosen)]
            rows.append(part.assign(method=loco))
    return pd.concat(rows, ignore_index=True) if rows else ep.iloc[:0]


def b2_episode_table(ep, method, mode, protocol, campaign):
    part = ep.loc[ep["method"].eq(method) & ep["mode"].eq(mode) & ep["protocol"].eq(protocol) & ep["campaign"].eq(campaign)]
    return pd.DataFrame(dict(episode=part["episode"].astype(int), f1=part["f1"].astype(float), floor=part["floor"].astype(float))).sort_values("episode").reset_index(drop=True)


def compare_row(m_table, r_table, cp, zero_tol, **base):
    """Một dòng của b2_compare.csv; m_table hoặc r_table None = không áp dụng."""
    row = dict.fromkeys(COMPARE_COLUMNS, np.nan)
    row.update(base)
    if m_table is None or r_table is None:
        row.update(applicable=False, verdict=NA)
        return row
    if set(m_table["episode"]) != set(r_table["episode"]):
        raise AssertionError(f"Tập đợt của {base['method']} và {base['ref']} khác nhau ở {base['mode']} {base['protocol']} {base['campaign']}. DỪNG.")
    result, long = run_compare(m_table, r_table, cp)
    flip = sign_flip_row(episode_diff(long, "M", "R")["diff"], zero_tol)
    g = lambda t: float(normalized_gain(t["f1"], t["floor"]).mean())  # noqa: E731
    row.update(applicable=True, n=result["n"], mean_d=result["mean"], lo=result["lo"], hi=result["hi"], verdict=result["verdict"], **{key: flip[key] for key in ("p", "p_min", "n_neg", "n_pos", "n_zero")}, f1_m=float(m_table["f1"].mean()), f1_r=float(r_table["f1"].mean()), floor_m=float(m_table["floor"].mean()), floor_r=float(r_table["floor"].mean()), g_m=g(m_table), g_r=g(r_table))
    return row


def compare_table(ep_all, choices, refs, cfg, zero_tol, pool4, b1_p6):
    cp, rows = cmp_params(cfg), []
    pairs = cfg["sv_decisions"]["comparison"]["params"]["pairs"]
    for mode in run_b2.MODES:
        for protocol in run_b2.PROTOCOLS:
            for campaign in campaigns_of(cfg):
                b1, triv = ref_tables(refs, mode, protocol, campaign)
                triv_choice = "/".join(refs["picks"][(protocol, campaign, "v4")]) if mode == "v4" else "/".join(ref_w1_choice(refs, protocol, campaign))
                for method, ref in pairs:
                    base = dict(pair=f"{method}|{ref}", role=ROLE_MAIN, mode=mode, protocol=protocol, campaign=campaign, campaign_role=run_b2.role_of(cfg, campaign), method=method, ref=ref)
                    if method == "B1_chuan":
                        chosen = choices[(ref, mode, protocol, campaign)]
                        rows.append(compare_row(b1, b2_episode_table(ep_all, ref, mode, protocol, campaign) if chosen else None, cp, zero_tol, **base, method_choice="", ref_choice=chosen or NA))
                    else:
                        chosen = choices[(method, mode, protocol, campaign)]
                        rows.append(compare_row(b2_episode_table(ep_all, method, mode, protocol, campaign) if chosen else None, triv, cp, zero_tol, **base, method_choice=chosen or NA, ref_choice=triv_choice))
                if mode == "v4":
                    pick = pool4[(protocol, campaign)]
                    triv4 = triv_v4(refs, protocol, campaign, pick)
                    for method in ("B2_coRT_LOCO", "B2_hseq_LOCO"):
                        chosen = choices[(method, mode, protocol, campaign)]
                        base = dict(pair=f"{method}|TRIV_LOCO_v4_pool4", role=ROLE_SENS, mode=mode, protocol=protocol, campaign=campaign, campaign_role=run_b2.role_of(cfg, campaign), method=method, ref="TRIV_LOCO_v4_pool4")
                        rows.append(compare_row(b2_episode_table(ep_all, method, mode, protocol, campaign) if chosen else None, triv4, cp, zero_tol, **base, method_choice=chosen or NA, ref_choice="/".join(pick)))
                    if protocol == "GOC" and campaign in b1_p6:
                        chosen = choices[("B2_LOCO", mode, protocol, campaign)]
                        base = dict(pair="B1_chuan_p6_main|B2_LOCO", role=ROLE_SENS, mode=mode, protocol=protocol, campaign=campaign, campaign_role=run_b2.role_of(cfg, campaign), method="B1_chuan_p6_main", ref="B2_LOCO")
                        rows.append(compare_row(b1_p6[campaign], b2_episode_table(ep_all, "B2_LOCO", mode, protocol, campaign) if chosen else None, cp, zero_tol, **base, method_choice="", ref_choice=chosen or NA))
    return with_holm(pd.DataFrame(rows, columns=COMPARE_COLUMNS), cfg)


def with_holm(table, cfg):
    """Họ Holm = cặp × chế độ trên dòng role = chính của chiến dịch chính; p NaN (ô không áp dụng) tự ra khỏi họ; Thailand và dòng độ nhạy để trống."""
    family = table["role"].eq(ROLE_MAIN) & table["campaign"].isin(cfg["campaigns_main"])
    return add_holm(table.drop(columns=["p_holm", "holm_m"]), ["pair", "mode"], in_family=family)[COMPARE_COLUMNS]


def ref_w1_choice(refs, protocol, campaign):
    choice = pd.read_csv(ROOT / PATHS["w1_output_dir"] / "w1_loco_choice.csv").set_index(["campaign", "protocol"])
    return choice.loc[(campaign, protocol), "score"], choice.loc[(campaign, protocol), "direction"]


def gx_methods(cfg):
    specs = run_b2.config_specs(cfg)
    return [*cfg["sv_decisions"]["b2_loco"]["params"]["names"], *[n for n in specs if n != run_b2.REPO], *[f"{n}_cc" for n in specs if n != run_b2.REPO], run_b2.REPO, f"{run_b2.REPO}_cc"]


def g_excess_table(null, ep_all, na, choices, cfg, qcfg):
    """§6.2 trên mọi ô có áp dụng (đơn vị là đợt): cột value = G vượt null đã đưa nhiễu về 0. Ô không áp dụng có dòng, verdict 'không áp dụng'."""
    cells, rows = cell_lookup(na), []
    unit_null = with_unit_id(null.loc[null["level"].eq("unit")])
    ep_null = null.loc[null["level"].eq("episode")]
    locos = cfg["sv_decisions"]["b2_loco"]["params"]["names"]
    for mode in run_b2.MODES:
        for protocol in run_b2.PROTOCOLS:
            for campaign in campaigns_of(cfg):
                for method in gx_methods(cfg):
                    if method in locos:
                        config = choices[(method, mode, protocol, campaign)]
                        source, ok, reason = config, config is not None, "" if config else "loco_no_candidate"
                    else:
                        source, config = method, config_of(method)
                        ok, reason = cells[(config, campaign, protocol, mode)]
                    row = dict.fromkeys(GX_COLUMNS, np.nan)
                    row.update(mode=mode, protocol=protocol, campaign=campaign, role=run_b2.role_of(cfg, campaign), method=method, config=config or NA, applicable=ok, na_reason=reason)
                    if not ok:
                        row["verdict"] = NA
                        rows.append(row)
                        continue
                    sel = lambda f: f.loc[f["mode"].eq(mode) & f["protocol"].eq(protocol) & f["campaign"].eq(campaign) & f["method"].eq(source)]  # noqa: E731
                    part = sel(unit_null)
                    found = cell_row(pd.DataFrame(dict(episode=part["episode"], day=part["unit_id"], value=part["g_excess"].astype(float))), qcfg)
                    eps = sel(ep_all)
                    row.update(n=found["n_episodes"], **{k: found[k] for k in ("mean", "lo", "hi", "verdict", "n_pos", "p_sign_flip", "n_days", "mean_day", "lo_day", "hi_day", "verdict_day", "lo_median", "hi_median", "verdict_median")}, median=found["median_episode"], share_above_p95=float(sel(ep_null)["above_p95"].mean()), floor_mean=float(eps["floor"].mean()), g_mean=float(eps["g"].mean()), median_day_pool=float(part.groupby("unit_id")["g_excess"].mean().median()))
                    rows.append(row)
    return pd.DataFrame(rows, columns=GX_COLUMNS)


# --- Tóm tắt ---
def method_label(cfg, config):
    if config == run_b2.REPO:
        return "B2_coRT_repo"
    return cfg["methods"][cfg_family(cfg, config)]["name"]


def summary_block(na, loco, cmp, gx, cfg, ncfg, gates, pool4):
    alpha = ncfg["alpha"]["value"]
    na_l = na.assign(method=na["config"].map(lambda c: method_label(cfg, c)))
    na_counts = [dict(method=m, mode=mo, protocol=p, reason=r or "applicable", n=int(n)) for (m, mo, p, r), n in na_l.groupby(["method", "mode", "protocol", "na_reason"]).size().items()]
    per_32 = {f"{m}|{mo}": dict(n_cells=int(len(part)), n_na=int((~part["applicable"]).sum()), by_reason={r: int(v) for r, v in part.loc[~part["applicable"], "na_reason"].value_counts().items()}) for (m, mo), part in na_l.groupby(["method", "mode"])}
    loco_na = [dict(zip(["loco", "mode", "protocol", "campaign"], k)) for k, part in loco.groupby(["loco", "mode", "protocol", "campaign"]) if not part["loco_applicable"].iloc[0]]
    main = cmp.loc[cmp["role"].eq(ROLE_MAIN) & cmp["campaign"].isin(cfg["campaigns_main"])]
    verdicts = {pair: {v: int(n) for v, n in part["verdict"].value_counts().items()} for pair, part in main.groupby("pair")}
    rr = cfg["sv_decisions"]["reading_rule"]["params"]
    scope = main.loc[main["method"].isin(rr["methods"]) & main["mode"].isin(rr["scope"]) & main["protocol"].isin(rr["streams"])]
    beats = scope.loc[scope["verdict"].eq(WIN)]
    reading = dict(text=cfg["sv_decisions"]["reading_rule"]["value"], satisfied=bool(beats.empty), n_cells=len(scope), n_win=len(beats), n_lose=int(scope["verdict"].eq(LOSE).sum()), n_inconclusive=int(scope["verdict"].eq(INCONCLUSIVE).sum()), n_not_applicable=int(scope["verdict"].eq(NA).sum()), n_descriptive=int(scope["verdict"].eq(DESCRIPTIVE).sum()), win_cells=beats[["method", "mode", "protocol", "campaign"]].to_dict("records"), note="'Không vượt' gồm 'thua', 'không kết luận' và ô không áp dụng; báo riêng từng số.")
    b1 = main.loc[main["method"].eq("B1_chuan") & main["verdict"].eq(WIN), ["mode", "protocol", "campaign"]].to_dict("records")
    decided = main["verdict"].isin([WIN, LOSE])
    sig = main["p_holm"] < alpha
    mismatch = main.loc[main["applicable"].astype(bool) & main["p_holm"].notna() & (decided != sig), ["pair", "mode", "protocol", "campaign", "verdict", "p", "p_holm"]].to_dict("records")
    notes = ["TRIV_LOCO_v4_pool4 chọn days_history/high ở 8/8 ô, trùng TRIV_LOCO_v4: các dòng pool4 trùng hệt bản chính; đây là bằng chứng độ bền của lựa chọn, không phải so sánh độc lập.", "G vượt null của B1 dưới v4 chỉ có ở Russia_5 (r5_null_g.csv); Catalonia, Iran_5 để trống.", "|G vượt null| < 1e-12 đặt bằng 0 và cờ > P95 có dung sai 1e-12 (SV_DECISIONS_POST_TAG 1).", "Verdict theo bootstrap (protocol_v3.compare); p sign-flip, p_Holm chỉ báo kèm (reporting.compare_tests.role, hỏi GVHD ở review 08)."]
    ties = loco.loc[loco["chosen"] & loco["tied_with"].ne(""), ["loco", "mode", "protocol", "campaign", "config", "tied_with"]].to_dict("records")
    if ties:
        notes.append(f"LOCO hòa (chọn theo thứ tự chữ cái): {len(ties)} ô.")
    return dict(na_counts=na_counts, na_per_method_mode=per_32, loco_not_applicable=loco_na, verdict_counts_main=verdicts, reading_rule=reading, b1_beats_b2_loco=b1, bootstrap_holm_mismatch=dict(alpha=alpha, cells=mismatch), loco_ties=ties, pool4={f"{p}|{c}": "/".join(v) for (p, c), v in pool4.items()}, gate_b1_triv=gates, notes_for_review09=notes)


def sha_files(paths):
    return {str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/"): run_b2.sha256_file(p) for p in paths}


def write_csv(frame, path, columns):
    run_b2.write_csv(frame, path, columns)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Thư mục kết quả B2 ngoài reports/ (chạy thử); mặc định b2_output_dir (cần tag b2-run-v3, mã sạch).")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cfg, qcfg, ncfg = load_cfgs()
    out_dir, state = run_b2.guard(args)
    refs = load_refs()
    gates = gate_b1_triv(refs, cfg)
    print(f"Cổng kiểm B1 − TRIV: {len(gates)}/16 ô khớp.", flush=True)
    per_unit, null, na, paths = read_outputs(out_dir, cfg)
    sources = [*refs["inputs"], *paths.values(), ROOT / PATHS["b2_config"], ROOT / PATHS["qt20_config"], ROOT / PATHS["nh23_config"], ROOT / PATHS["w1_output_dir"] / "w1_loco_choice.csv"]
    before = sha_files(sources)
    units = unit_table(per_unit)
    ep = episode_table(units, null)
    loco, choices = loco_tables(units, na, cfg)
    ep_all = pd.concat([ep.assign(chosen_config=ep["config"]), loco_episodes(ep, choices).assign(chosen_config=lambda f: f["config"])], ignore_index=True)
    pool4, b1_p6 = pool4_picks(refs, cfg), b1_p6_tables(refs, cfg)
    cmp = compare_table(ep_all, choices, refs, cfg, ncfg["zero_tol"], pool4, b1_p6)
    gx = g_excess_table(null, ep_all, na, choices, cfg, qcfg)
    if (len(loco), len(cmp), len(gx)) != (256, 66, 336):
        raise AssertionError(f"Số dòng: loco {len(loco)}, compare {len(cmp)}, g_excess {len(gx)}; cần 256, 66, 336. DỪNG.")
    if cmp.loc[cmp["applicable"].astype(bool), ["n", "mean_d"]].isna().any().any() or gx.loc[gx["applicable"].astype(bool), ["n", "mean"]].isna().any().any():
        raise AssertionError("Có NaN ở ô có áp dụng. DỪNG.")
    names = cfg["outputs"]["files"]
    write_csv(ep_all, out_dir / names["per_episode"], [*EPISODE_COLUMNS, "chosen_config"])
    write_csv(loco, out_dir / names["loco_choice"], LOCO_COLUMNS)
    write_csv(cmp, out_dir / names["compare"], COMPARE_COLUMNS)
    write_csv(gx, out_dir / EXTRA_OUTPUTS["g_excess"], GX_COLUMNS)
    summary = summary_block(na, loco, cmp, gx, cfg, ncfg, gates, pool4)
    after = sha_files(sources)
    if after != before:
        raise AssertionError("Tệp nguồn đổi trong lúc chạy. DỪNG.")
    (out_dir / EXTRA_OUTPUTS["summary"]).write_text(json.dumps(to_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    payload = run_b2.run_payload(run_b2.load_setup(), run_b2.output_files(out_dir, cfg), state, dict(summarize_outputs=[names["per_episode"], names["loco_choice"], names["compare"], *EXTRA_OUTPUTS.values()], sources_sha256_before=before, sources_sha256_after=after, sources_unchanged=True))
    write_run_json(out_dir / names["run"], "summarize", payload, args, {}, started, experiment="B2")
    print(f"Ghi {out_dir}: {len(ep_all)} dòng đợt, {len(loco)} LOCO, {len(cmp)} so sánh, {len(gx)} ô G vượt null.", flush=True)


if __name__ == "__main__":
    main()
