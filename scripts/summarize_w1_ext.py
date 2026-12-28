"""Tổng hợp W1-ext, W1-drop, W1-sim mở rộng: so sánh F1*, G vượt null, họ Holm và dòng đọc chốt trước (configs/w1_ext.json, w1_drop.json, w1_sim_ext.json).

Đọc các CSV do merge ghi trong thư mục kết quả và CSV đã commit của W1, B2; không chạy phương pháp nào. Verdict theo bootstrap; CI theo t, p, p_holm chỉ báo kèm; ô đổi kết luận khi thay loại CI có ci_dependent = True (common.tests.ci_t).
B1-score và B1-LOCO không được so sánh ở đây (stage3_rules).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from scripts import run_w1_ext as re1, run_w1_sim_ext as rx, summarize_b2 as sb  # noqa: E402
from scripts.summarize_w1_real import LOCO, episode_table, read_day  # noqa: E402
from scripts.summarize_w1_sim import NUMERIC, loco  # noqa: E402
from src.eval import w1_extras as wx  # noqa: E402
from src.eval.episode_rule import ABOVE, add_holm, episode_values, read_rule, sign_flip_row, verdict_of  # noqa: E402
from src.eval.protocol_v3 import DESCRIPTIVE, INCONCLUSIVE, LOSE, WIN, compare  # noqa: E402

PATHS = re1.PATHS
NA = sb.NA
TRIV = "TRIV_LOCO"
REAL_KEY = ["family", "pair", "method", "ref", "campaign", "protocol", "campaign_role", "method_choice", "ref_choice", "applicable"]
SIM_KEY = ["family", "pair", "method", "ref", "scenario", "mode", "window_day_index", "leiden_seed", "ref_choice", "applicable"]
STATS = ["n", "mean_d", "lo", "hi", "verdict", "p", "p_min", "n_neg", "n_pos", "n_zero", "p_holm", "holm_m"]
SEEDS = ["n_valid_seeds", "insufficient_seeds"]
GX_REAL_KEY = ["family", "method", "campaign", "protocol", "campaign_role", "config", "applicable"]
GX_SIM_KEY = ["family", "method", "scenario", "mode", "window_day_index", "leiden_seed", "applicable"]
GX_STATS = ["n", "mean", "lo", "hi", "median", "n_pos", "verdict", "p", "p_holm", "holm_m"]
CI_COLUMNS = ["lo_t", "hi_t", "verdict_t", "ci_dependent", "n_same_sign", "p_holm_min"]  # NH43, luôn ở cuối bảng
GX_CI_COLUMNS = ["p_min", "n_neg", "n_zero", *CI_COLUMNS]
DESCRIPTIVE_COLUMNS = ["share_days_above_p95", "share_seeds_above_p95_episode"]


# --- Phép so ---
def snap(values, tolerance):
    """Trị tuyệt đối dưới tolerance đặt bằng 0."""
    return values.where(values.abs().ge(tolerance), 0.0)


def t_interval(values):
    """CI 95% theo t của trung bình (ddof = 1); dưới 2 đơn vị thì trống."""
    x = np.asarray(values, dtype=float)
    if x.size < 2:
        return np.nan, np.nan
    half = float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return float(x.mean()) - half, float(x.mean()) + half


def ci_part(values, verdict, read, zero_tol):
    """Các cột CI theo t của một ô. read(lo, hi): cùng quy tắc với verdict. Ô chỉ mô tả: verdict_t theo verdict, ci_dependent trống."""
    x = np.asarray(values, dtype=float)
    lo, hi = t_interval(x)
    verdict_t, mean = read(lo, hi), x.mean()
    same = 0 if abs(mean) < zero_tol else int((np.sign(x) == np.sign(mean)).sum())
    return dict(lo_t=lo, hi_t=hi, verdict_t=verdict_t, ci_dependent=np.nan if verdict == DESCRIPTIVE else verdict_t != verdict, n_same_sign=same)


def compare_verdict(mean, lo, hi, n, rule):
    """Quy tắc của protocol_v3.compare với một CI cho trước."""
    if n < rule["min_episodes"]:
        return DESCRIPTIVE
    return WIN if mean >= rule["delta"] and lo > 0 else LOSE if mean <= -rule["delta"] and hi < 0 else INCONCLUSIVE


def snap_compare(method, ref, rule):
    """compare của hai Series theo đơn vị (đợt hoặc data seed); hiệu dưới zero_tol đặt bằng 0 trước khi so. Kèm sign-flip của cùng vector hiệu."""
    if set(method.index) != set(ref.index):
        raise AssertionError("Hai vế khác tập đơn vị.")
    diff = snap(method.sort_index() - ref.sort_index(), rule["zero_tol"])
    long = pd.concat([pd.DataFrame(dict(episode=diff.index, method="M", f1=diff.to_numpy())), pd.DataFrame(dict(episode=diff.index, method="R", f1=0.0))], ignore_index=True)
    found = compare(long, "M", "R", rule["delta"], rule["n_boot"], rule["bootstrap_seed"], None, rule["min_episodes"])
    flip = sign_flip_row(diff.to_numpy(), rule["zero_tol"])
    return dict(n=found["n"], mean_d=found["mean"], lo=found["lo"], hi=found["hi"], verdict=found["verdict"], **{key: flip[key] for key in ("p", "p_min", "n_neg", "n_pos", "n_zero")}, **ci_part(diff, found["verdict"], lambda lo, hi: compare_verdict(found["mean"], lo, hi, found["n"], rule), rule["zero_tol"]))


def excess_row(values, common):
    """read_rule trên G vượt null theo đơn vị (đã đưa nhiễu về 0)."""
    values = snap(values.astype(float), common["compare"]["zero_tol"])
    rule, tolerance = common["g_excess"]["rule"], common["compare"]["zero_tol"]
    found, flip = read_rule(values.sort_index().to_numpy(), rule), sign_flip_row(values, tolerance)
    return dict(n=found["n"], mean=found["mean"], lo=found["lo"], hi=found["hi"], median=found["median"], n_pos=found["n_pos"], verdict=found["verdict"], p=found["p_sign_flip"], **{key: flip[key] for key in ("p_min", "n_neg", "n_zero")}, **ci_part(values, found["verdict"], lambda lo, hi: verdict_of(lo, hi, found["n"], rule["min_episodes"]), tolerance))


def blank(columns, **values):
    row = dict.fromkeys(columns, np.nan)
    row.update(values)
    return row


def with_holm(rows, columns, family_columns):
    """Holm trong từng họ; dòng có family trống nằm ngoài mọi họ; ô không áp dụng có p trống nên không vào holm_m. p_holm_min: Holm trên p_min của cùng họ."""
    table = pd.DataFrame(rows, columns=columns)
    inside = table["family"].fillna("").ne("")
    out = add_holm(table.drop(columns=["p_holm", "holm_m"]), family_columns, in_family=inside)
    if "p_holm_min" in columns:
        out["p_holm_min"] = add_holm(table[[*family_columns, "p_min"]], family_columns, p_col="p_min", in_family=inside)["p_holm"]
    return out[columns]


def set_verdict(row, verdict):
    """Ô chỉ mô tả, thiếu seed: verdict_t theo verdict, ci_dependent trống."""
    row.update(verdict=verdict, **(dict(verdict_t=verdict, ci_dependent=np.nan) if "verdict_t" in row else {}))


def describe_only(row, no_p):
    """Ô chỉ mô tả: verdict 'chỉ mô tả'; no_p bỏ cả p."""
    set_verdict(row, DESCRIPTIVE)
    if no_p:
        row.update(p=np.nan, **({"p_min": np.nan} if "p_min" in row else {}))
    return row


# --- Dòng đọc ---
RULES = {
    "ext_win": lambda c: WIN in c["triv"],
    "ext_all_lose": lambda c: set(c["triv"]) == {LOSE},
    "ext_mixed": lambda c: True,
    "hashtag_not_lose": lambda c: set(c["triv"]) != {LOSE},
    "hashtag_beats_full": lambda c: set(c["triv"]) == {LOSE} and c["qualified"],
    "hashtag_weak": lambda c: set(c["triv"]) == {LOSE} and WIN in c["full"] and not c["qualified"],
    "hashtag_not_cause": lambda c: set(c["triv"]) == {LOSE} and WIN not in c["full"],
    "layer_not_lose": lambda c: set(c["triv"]) != {LOSE},
    "layer_beats_full": lambda c: set(c["triv"]) == {LOSE} and c["qualified"],
    "layer_weak": lambda c: set(c["triv"]) == {LOSE} and WIN in c["full"] and not c["qualified"],
    "layer_not_cause": lambda c: set(c["triv"]) == {LOSE} and WIN not in c["full"],
    "goc_all_lose": lambda c: set(c["triv"]) == {LOSE},
    "goc_mixed": lambda c: True,
    "sim_insufficient": lambda c: c["insufficient"],
    "sim_both": lambda c: c["u0"] and c["h0"],
    "sim_uniform_only": lambda c: c["u0"] and not c["h0"],
    "sim_hashtag_only": lambda c: c["h0"] and not c["u0"],
    "sim_none": lambda c: not c["u0"] and not c["h0"],
    "sim3_both": lambda c: c["u0"] and c["h0"],
    "sim3_one": lambda c: c["u0"] != c["h0"],
    "sim3_none": lambda c: not c["u0"] and not c["h0"],
}


def pick(rows, facts, **fill):
    """Dòng đầu tiên đúng, theo thứ tự trong config."""
    row = next(row for row in rows if RULES[row["id"]](facts))
    return dict(id=row["id"], when=row["when"], read=row["read"].format(**fill), report_gvhd=row["report_gvhd"])


def cells_of(table, **where):
    """{'chiến dịch giao thức': verdict} của các ô trong họ."""
    part = table
    for column, value in where.items():
        part = part.loc[part[column].eq(value)]
    return {f"{row['campaign']} {row['protocol']}": row["verdict"] for row in part.to_dict("records")}


def need(cells, n):
    if len(cells) != n:
        raise AssertionError(f"Bảng đọc cần {n} ô, có {len(cells)}.")
    return cells


def reading_ext(table, cfg):
    reading, holm = cfg["readings"], cfg["holm"]
    cells = need(cells_of(table, family="H1"), holm["H1"]["cells"])
    out = dict(b1=dict(pick(reading["b1"], dict(triv=list(cells.values()))), cells=cells), b2={}, other_pairs="Không có dòng đọc: chỉ báo verdict từng ô.")
    for method in reading["b2"]["methods"]:
        cells = need(cells_of(table, family="H2", pair=f"{method} - {TRIV}"), holm["H2"]["cells_max"])
        used = {name: verdict for name, verdict in cells.items() if verdict != NA}
        lose = sum(verdict == LOSE for verdict in used.values())
        won = [name for name, verdict in used.items() if verdict == WIN]
        out["b2"][method] = dict(read=reading["b2"]["template"].format(method=method, a=lose, b=len(used), c=len(cells) - len(used)), n_inconclusive=sum(verdict == INCONCLUSIVE for verdict in used.values()), if_win=reading["b2"]["if_win"] if won else "", cells_won=won, cells=cells)
    out["descriptive"] = reading["descriptive"]["read"]
    out["auc_note"] = reading["auc_note"]["text"]
    return out


def beating_cells(table, variant, rule):
    """NH45: ô vượt B1 đủ lớp, tách thành (đủ điều kiện, còn lại). Thay verdict bằng verdict_t thì hai điều kiện p_holm, ci_dependent giữ nguyên."""
    part = table.loc[table["family"].eq("H4") & table["method"].eq(variant) & table["ref"].eq("B1_full") & table["verdict"].eq(rule["verdict"])]
    found = {True: [], False: []}
    for row in part.to_dict("records"):
        found[bool(row["p_holm"] < rule["p_holm_lt"] and row["ci_dependent"] == rule["ci_dependent"])].append(f"{row['campaign']} {row['protocol']}")
    return found[True], found[False]


def reading_drop(table, cfg):
    reading, n = cfg["readings"], cfg["holm"]["H4"]["cells"]
    out = {}
    for variant in [name for name in cfg["run_order"] if name in set(table["method"])]:
        triv = need(cells_of(table, family="H4", method=variant, ref=TRIV), n)
        full = need(cells_of(table, family="H4", method=variant, ref="B1_full"), n)
        if variant == "goc":
            found = pick(reading["goc"]["rows"], dict(triv=list(triv.values())))
        else:
            rows, layer = (reading["drop_hashtag"], "hashtag") if variant == "drop_hashtag" else (reading["drop_other"]["rows"], reading["drop_other"]["variants"][variant])
            qualified, weak = beating_cells(table, variant, reading["beats_full_rule"]["qualified"])
            facts = dict(triv=list(triv.values()), full=list(full.values()), qualified=bool(qualified))
            found = dict(pick(rows, facts, layer=layer, cells=", ".join(qualified or weak)), cells_qualified=qualified, cells_weak=weak, lists=reading["beats_full_rule"]["lists"])
        out[variant] = dict(found, vs_triv=triv, vs_full=full)
    drops = [name for name in cfg["run_order"] if name != "goc"]
    if set(drops) <= set(out):
        causes = [name for name in drops if out[name]["id"] in ("hashtag_not_lose", "layer_not_lose")]
        out["layer_summary"] = dict(layers=causes, read=reading["drop_other"]["cause_rule"] if causes else reading["drop_other"]["no_single_layer"])
    return out


def reading_sim(table, excess, cfg):
    """sim1, sim2 đọc riêng theo H6; sim3 theo H8. Thiếu data seed chỉ xét cột insufficient_seeds, không suy từ chữ verdict."""
    reading, names, out = cfg["readings"], cfg["control_names"], {}
    for scenario in cfg["holm"]["H6"]["scenarios"]:
        part = table.loc[table["family"].eq("H6") & table["scenario"].eq(scenario)].set_index("mode")
        need(part, len(cfg["holm"]["H6"]["modes"]))
        facts = dict(insufficient=bool(part["insufficient_seeds"].astype(bool).any()), u0=part.loc["seckin_u0", "verdict"] == WIN, h0=part.loc["seckin_h0", "verdict"] == WIN)
        out[scenario] = dict(pick(reading["sim1_sim2"], facts), cells=part["verdict"].to_dict())
    part = excess.loc[excess["family"].eq("H8")].set_index("mode")
    need(part, cfg["holm"]["H8"]["cells"])
    if part["insufficient_seeds"].astype(bool).any():
        out["sim3"] = dict(id="sim3_insufficient", read=reading["sim3"]["insufficient"], report_gvhd=False, cells=part["verdict"].to_dict())
        return out
    above = part["verdict"].eq(ABOVE)
    facts = dict(u0=bool(above["seckin_u0"]), h0=bool(above["seckin_h0"]))
    control = names["seckin_u0" if facts["u0"] else "seckin_h0"]
    found = pick(reading["sim3"]["rows"], facts, control=control)
    note = "Với control có dòng thời gian đầy đủ (clean), CI của G vượt null nằm trên 0." if found["id"] == "sim3_none" and above["clean"] else ""
    out["sim3"] = dict(found, note=note, cells=part["verdict"].to_dict())
    return out


# --- Dòng đọc khi thay loại CI ---
CHECK_KEYS = ("id", "read", "note", "if_win", "layers", "report_gvhd")


def ci_check(line, other, part, label):
    """Khối ci_check của một dòng đọc: ô ci_dependent, dòng đọc khi thay verdict bằng verdict_t (id_t nếu có id, và câu đọc read_t), changed."""
    cells = [label(row) for row in part.to_dict("records") if row["ci_dependent"] == True]  # noqa: E712
    out = dict(cells=cells, **({"id_t": other["id"]} if "id" in other else {}), read_t=other["read"], changed=any(line.get(key) != other.get(key) for key in CHECK_KEYS))
    if out["changed"]:
        out["note"] = f"Cách đọc này phụ thuộc loại CI ở ô {', '.join(cells)}; không dùng một mình làm bằng chứng."
    return out


def by_t(table):
    return table.assign(verdict=table["verdict_t"])


def checked_ext(table, cfg):
    out, other = reading_ext(table, cfg), reading_ext(by_t(table), cfg)
    label = lambda row: f"{row['campaign']} {row['protocol']}"  # noqa: E731
    out["b1"]["ci_check"] = ci_check(out["b1"], other["b1"], table.loc[table["family"].eq("H1")], label)
    for method, line in out["b2"].items():
        line["ci_check"] = ci_check(line, other["b2"][method], table.loc[table["family"].eq("H2") & table["pair"].eq(f"{method} - {TRIV}")], label)
    return out


def checked_drop(table, cfg):
    out, other = reading_drop(table, cfg), reading_drop(by_t(table), cfg)
    inside = table.loc[table["family"].eq("H4")]
    for name, line in out.items():
        part = inside.loc[inside["method"].ne("goc") & inside["ref"].eq(TRIV)] if name == "layer_summary" else inside.loc[inside["method"].eq(name)]
        line["ci_check"] = ci_check(line, other[name], part, lambda row: f"{row['pair']}: {row['campaign']} {row['protocol']}")
    return out


def checked_sim(table, excess, cfg):
    out, other = reading_sim(table, excess, cfg), reading_sim(by_t(table), by_t(excess), cfg)
    for name, line in out.items():
        part = excess.loc[excess["family"].eq("H8")] if name == "sim3" else table.loc[table["family"].eq("H6") & table["scenario"].eq(name)]
        line["ci_check"] = ci_check(line, other[name], part, lambda row: f"{row['scenario']} {row['mode']}")
    return out


# --- Dữ liệu thật ---
def cell(frame, campaign, protocol):
    return frame.loc[frame["campaign"].eq(campaign) & frame["protocol"].eq(protocol)]


def episode_f1(day, method):
    """F1* theo đợt của mô hình: trung bình seed trong ngày, rồi trung bình các ngày hợp lệ."""
    return episode_values(day.loc[day["method"].eq(method) & day["eligible"]], "f1_star")


def episode_series(per_episode, method, row_kind):
    part = per_episode.loc[per_episode["method"].eq(method) & per_episode["row_kind"].eq(row_kind)]
    return part.assign(episode=part["episode"].astype(int)).set_index("episode")["f1"].astype(float)


def excess_by_episode(null, tolerance):
    """G vượt null theo đợt: đưa nhiễu về 0 ở từng (ngày, seed), rồi trung bình seed, ngày."""
    return episode_values(null.assign(gx=snap(null["g_observed"] - null["g_null_mean"], tolerance)), "gx")


def share_columns(null, episodes):
    """Tỷ lệ ngày vượt P95 (trung bình seed trước) và tỷ lệ (đợt × seed) có G đợt vượt P95 của null đợt."""
    flag = lambda series: series.astype(str).eq("True").astype(float)  # noqa: E731
    by_day = null.assign(above=flag(null["above_p95"])).groupby(["episode", "day"])["above"].mean()
    return dict(zip(DESCRIPTIVE_COLUMNS, (float(by_day.mean()), float(flag(episodes["above_p95_episode"]).mean()))))


def read_null(path):
    null = pd.read_csv(path, dtype={"day": str, "above_p95": str})
    return null.rename(columns={"scenario": "campaign", "mode": "protocol"})


def holm_family(name, campaign, cfg_campaigns):
    return name if campaign in cfg_campaigns else ""


def b2_tables(out_dir, cfg):
    names = cfg["outputs"]
    per = pd.read_csv(out_dir / names["b2_per_unit"], dtype={"day": str, "tau": str, "na_reason": str})
    per["applicable"] = per["applicable"].astype(str).eq("True")
    null = pd.read_csv(out_dir / names["b2_null_g"], dtype={"day": str, "tau": str})
    null["above_p95"] = null["above_p95"].astype(str).eq("True")
    na = pd.read_csv(out_dir / names["b2_na_cells"], dtype={"na_reason": str}, keep_default_na=False)
    na["applicable"] = na["applicable"].astype(str).eq("True")
    return sb.episode_table(sb.unit_table(per), null), {(row["config"], row["campaign"], row["protocol"]): row["applicable"] for row in na.to_dict("records")}


def b2_series(episodes, config, campaign, protocol, column):
    part = cell(episodes, campaign, protocol)
    return part.loc[part["method"].eq(config)].set_index("episode")[column].astype(float)


def b2_config(method, orders, applicable, campaign, protocol, cfgs):
    """Cấu hình đứng sau một tên B2 ở ô đích; None = không áp dụng."""
    if method == "B2_coRT_nofilter":
        name = wx.resolve_refs(cfgs["ext"]["b2"]["nofilter"])
        return name if applicable[(name, campaign, protocol)] else None
    return re1.b2_choice(orders, {name: applicable[(name, campaign, protocol)] for name in orders[(method, protocol)]}, method, protocol)


def summarize_ext(out_dir, cfgs, base, choices=None, orders=None):
    cfg, names = cfgs["ext"], cfgs["ext"]["outputs"]
    common = re1.common_of(cfgs)
    rule, tolerance = common["compare"], common["compare"]["zero_tol"]
    w1, _ = re1.variant_setup(re1.FULL, base["w1"], base["t7"], cfgs)
    day = read_day(out_dir / names["per_day"])
    stored = pd.read_csv(out_dir / names["per_episode"], dtype={"row_kind": str, "variant": str})
    seed_rows = stored.loc[stored["row_kind"].eq("seed")]
    choices = re1.triv_choice(cfgs, base["w1"]) if choices is None else choices
    orders = re1.b2_orders(cfgs) if orders is None else orders
    per_episode = episode_table(day, seed_rows, choices, w1)
    null = read_null(out_dir / names["null_g"])
    b2_ep, applicable = b2_tables(out_dir, cfg)
    main, compare_rows, gx_rows = cfg["campaigns"]["verdict"], [], []
    pairs = [("H1", pair) for pair in cfg["holm"]["H1"]["pairs"]] + [("H2", pair) for pair in cfg["holm"]["H2"]["pairs"]]
    for campaign in re1.new_campaigns(cfgs):
        for protocol in re1.PROTOCOLS:
            episodes, role = cell(per_episode, campaign, protocol), "main" if campaign in main else "descriptive"

            def side(name, campaign=campaign, protocol=protocol, episodes=episodes):
                if name == TRIV:
                    return episode_series(episodes, LOCO, "triv"), "_".join(choices[(campaign, protocol)])
                if name == "B1_chuan":
                    return episode_series(episodes, name, "seed_mean"), ""
                config = b2_config(name, orders, applicable, campaign, protocol, cfgs)
                return (None, NA) if config is None else (b2_series(b2_ep, config, campaign, protocol, "f1"), config)

            for family, (method, ref) in pairs:
                (m, m_choice), (r, r_choice) = side(method), side(ref)
                ok = m is not None and r is not None
                row = blank([*REAL_KEY, *STATS, *CI_COLUMNS], family=holm_family(family, campaign, main), pair=f"{method} - {ref}", method=method, ref=ref, campaign=campaign, protocol=protocol, campaign_role=role, method_choice=m_choice, ref_choice=r_choice, applicable=ok, verdict=NA, verdict_t=NA)
                if ok:
                    row.update(snap_compare(m, r, rule))
                    if role == "descriptive":
                        describe_only(row, True)
                compare_rows.append(row)
            part, seeds = cell(null, campaign, protocol), episodes.loc[episodes["row_kind"].eq("seed")]
            for method in ["B1_chuan", *w1["methods"]["b0"]]:
                own = part.loc[part["method"].eq(method)]
                values = excess_by_episode(own, tolerance)
                if method != "B1_chuan" and protocol != "GOC":
                    other = excess_by_episode(cell(null, campaign, "GOC").loc[lambda f, method=method: f["method"].eq(method)], tolerance)
                    if not np.allclose(values, other, atol=tolerance, rtol=0):
                        raise AssertionError(f"B0 của {campaign} khác nhau giữa GOC và VC.")
                    continue
                row = blank([*GX_REAL_KEY, *GX_STATS, *DESCRIPTIVE_COLUMNS, *GX_CI_COLUMNS], family=holm_family("H3", campaign, main) if method == "B1_chuan" else "", method=method, campaign=campaign, protocol=protocol, campaign_role=role, config="", applicable=True, **excess_row(values, common), **share_columns(own, seeds.loc[seeds["method"].eq(method)]))
                gx_rows.append(describe_only(row, True) if role == "descriptive" else row)
            for method in cfg["holm"]["H3"]["methods"][1:]:
                config = b2_config(method, orders, applicable, campaign, protocol, cfgs)
                row = blank([*GX_REAL_KEY, *GX_STATS, *DESCRIPTIVE_COLUMNS, *GX_CI_COLUMNS], family=holm_family("H3", campaign, main), method=method, campaign=campaign, protocol=protocol, campaign_role=role, config=config or NA, applicable=config is not None, verdict=NA, verdict_t=NA)
                if config is not None:
                    row.update(excess_row(b2_series(b2_ep, config, campaign, protocol, "g_excess"), common))
                    row["share_seeds_above_p95_episode"] = float(b2_series(b2_ep, config, campaign, protocol, "share_above_p95_episode").mean())
                    if role == "descriptive":
                        describe_only(row, True)
                gx_rows.append(row)
    table = with_holm(compare_rows, [*REAL_KEY, *STATS, *CI_COLUMNS], ["family", "pair"])
    excess = with_holm(gx_rows, [*GX_REAL_KEY, *GX_STATS, *DESCRIPTIVE_COLUMNS, *GX_CI_COLUMNS], ["family", "method"])
    triv = day.loc[day["eligible"] & day["method"].str.startswith("TRIV_") & day["method"].ne("TRIV_best")]
    keys = ["campaign", "protocol", "method", "direction"]
    auc = triv.groupby([*keys, "episode"])["auc"].mean().groupby(keys).agg(auc_mean_episode="mean", n_episodes="size").reset_index()
    auc = auc.merge(triv.groupby(keys)["auc"].agg(auc_median_day="median", n_days="size").reset_index(), on=keys)
    recall = pd.read_csv(out_dir / names["recall"], dtype={"day": str})
    return dict(per_episode=per_episode.assign(variant=re1.FULL)[["variant", *re1.rw.EPISODE_COLUMNS]], compare=table, g_excess=excess, auc=auc, recall_summary=recall_table(recall, cfg, ["variant", "campaign", "protocol", "count_by"], "episode")), checked_ext(table, cfg)


def recall_table(recall, cfg, cell_columns, unit):
    return wx.recall_summary(recall, cell_columns, unit, "leiden_seed", cfg["common"]["extras"]["recall_by_activity"]["bins"])


def summarize_drop(out_dir, cfgs, base, refs=None):
    cfg, names = cfgs["drop"], cfgs["drop"]["outputs"]
    common = re1.common_of(cfgs)
    rule, tolerance = common["compare"], common["compare"]["zero_tol"]
    day = read_day(out_dir / names["per_day"])
    stored = pd.read_csv(out_dir / names["per_episode"], dtype={"row_kind": str})
    seed_rows = stored.loc[stored["row_kind"].eq("seed")]
    null = read_null(out_dir / names["null_g"])
    if refs is None:
        refs = pd.read_csv(ROOT / cfg["refs"][TRIV]["file"], dtype={"row_kind": str})
        refs = refs.loc[refs["mark"].eq(re1.MARK)]
    main, compare_rows, gx_rows, means = cfg["campaigns"]["main"], [], [], []
    for variant in [name for name in cfg["run_order"] if name in set(day["variant"])]:
        b1 = cfg["variants"][variant]["b1"]
        for campaign in re1.campaigns_for(variant, cfgs):
            for protocol in re1.PROTOCOLS:
                role, old = "main" if campaign in main else "descriptive", cell(refs, campaign, protocol)
                mine = cell(day.loc[day["variant"].eq(variant)], campaign, protocol)
                own = episode_f1(mine, b1)
                for name in cfg["holm"]["H4"]["refs"]:
                    spec = cfg["refs"][name]
                    ref = episode_series(old, spec["method"], spec["row_kind"])
                    choice = old.loc[old["method"].eq(spec["method"]) & old["row_kind"].eq(spec["row_kind"]), "triv_choice"].iloc[0] if name == TRIV else ""
                    row = blank([*REAL_KEY, *STATS, *CI_COLUMNS], family=holm_family("H4", campaign, main), pair=f"{variant} - {name}", method=variant, ref=name, campaign=campaign, protocol=protocol, campaign_role=role, method_choice="", ref_choice=choice, applicable=True)
                    row.update(snap_compare(own, ref, rule))
                    compare_rows.append(describe_only(row, False) if role == "descriptive" else row)
                part = cell(null.loc[null["variant"].eq(variant)], campaign, protocol)
                seeds = cell(seed_rows.loc[seed_rows["variant"].eq(variant)], campaign, protocol)
                row = blank([*GX_REAL_KEY, *GX_STATS, *DESCRIPTIVE_COLUMNS, *GX_CI_COLUMNS], family=holm_family("H5", campaign, main), method=variant, campaign=campaign, protocol=protocol, campaign_role=role, config="", applicable=True, **excess_row(excess_by_episode(part, tolerance), common), **share_columns(part, seeds))
                gx_rows.append(describe_only(row, False) if role == "descriptive" else row)
                ok = mine.loc[mine["eligible"]]
                g, floor, days = episode_values(ok, "g"), episode_values(ok, "floor"), ok.groupby("episode")["day"].nunique()
                means += [blank(["variant", *re1.rw.EPISODE_COLUMNS], variant=variant, campaign=campaign, protocol=protocol, role=role, mark=re1.MARK, episode=episode, method=b1, row_kind="seed_mean", n_valid_days=int(days[episode]), f1=own[episode], g=g[episode], floor=floor[episode], n_seeds=ok["leiden_seed"].nunique()) for episode in own.index]
    table = with_holm(compare_rows, [*REAL_KEY, *STATS, *CI_COLUMNS], ["family", "pair"])
    excess = with_holm(gx_rows, [*GX_REAL_KEY, *GX_STATS, *DESCRIPTIVE_COLUMNS, *GX_CI_COLUMNS], ["family", "method"])
    per_episode = pd.concat([seed_rows, pd.DataFrame(means)], ignore_index=True)[["variant", *re1.rw.EPISODE_COLUMNS]]
    recall = pd.read_csv(out_dir / names["recall"], dtype={"day": str})
    return dict(per_episode=per_episode, compare=table, g_excess=excess, recall_summary=recall_table(recall, cfg, ["variant", "campaign", "protocol", "count_by"], "episode")), checked_drop(table, cfg)


# --- Mô phỏng ---
def read_sim(out_dir, cfg):
    per = pd.read_csv(out_dir / cfg["outputs"]["per_seed"], dtype=str, keep_default_na=False)
    null = pd.read_csv(out_dir / cfg["outputs"]["null_g"], dtype=str, keep_default_na=False)
    for column in NUMERIC:
        per[column] = pd.to_numeric(per[column], errors="coerce")
    for column in ("window_day_index", "data_seed", "leiden_seed", "g_observed", "g_null_mean"):
        null[column] = pd.to_numeric(null[column], errors="coerce")
    per["eligible"] = per["eligible"].eq("True")
    return per, null


def sim_family(name, scenario, mode, day, leiden, main_seed, method, cfg):
    """Họ của một ô mô phỏng; trống = ngoài mọi họ."""
    spec = cfg["holm"][name]
    inside = method == cfg["methods"]["b1"] and leiden == main_seed and scenario in spec["scenarios"] and mode in spec["modes"] and day == spec.get("window_day_index", day)
    return name if inside else ""


def summarize_sim(out_dir, cfg):
    common = wx.resolve_refs(cfg["common"])
    rule, minimum = common["compare"], common["compare"]["min_valid_seeds"]
    main_seed, report = wx.resolve_refs(cfg["leiden_seed"]["main"]), wx.resolve_refs(cfg["leiden_seed"]["report"])
    per, null = read_sim(out_dir, cfg)
    b1, b0 = cfg["methods"]["b1"], wx.resolve_refs(cfg["methods"]["b0"])
    compare_rows, gx_rows = [], []
    for _, scenario, mode, p1, day in rx.new_specs(cfg):
        part = per.loc[per["scenario"].eq(scenario) & per["mode"].eq(mode) & per["p1_methods"].eq(p1) & per["window_day_index"].eq(day)]
        own_null = null.loc[null["scenario"].eq(scenario) & null["mode"].eq(mode) & null["p1_methods"].eq(p1) & null["window_day_index"].eq(day)]
        ok = part.loc[part["eligible"]]
        n_valid = int(ok["data_seed"].nunique())
        seeds = dict(n_valid_seeds=n_valid, insufficient_seeds=n_valid < minimum)
        triv, choices = loco(part, scenario, mode, p1) if n_valid > 1 else (pd.Series(dtype=float), {})
        top = max(sorted(choices), key=lambda key: choices[key]) if choices else None
        base = dict(scenario=scenario, mode=mode, window_day_index=day)
        for method in (b1, "B1_goc"):
            for leiden in (main_seed, *report):
                family = sim_family("H6", scenario, mode, day, leiden, main_seed, method, cfg)
                row = blank([*SIM_KEY, *STATS, *SEEDS, *CI_COLUMNS], family=family, pair=f"{method} - {TRIV}", method=method, ref=TRIV, leiden_seed=leiden, ref_choice="_".join(top) if top else "", applicable=n_valid > 1, **base, **seeds)
                if n_valid > 1:
                    own = ok.loc[ok["method"].eq(method) & ok["leiden_seed"].eq(leiden)].set_index("data_seed")["f1_star"]
                    row.update(snap_compare(own, triv, rule))
                if scenario == "sim3" or method != b1:
                    describe_only(row, False)
                elif seeds["insufficient_seeds"]:
                    set_verdict(row, INCONCLUSIVE)
                compare_rows.append(row)
        for method in (b1, *b0):
            for leiden in (main_seed, *report):
                family = sim_family("H7", scenario, mode, day, leiden, main_seed, method, cfg) or sim_family("H8", scenario, mode, day, leiden, main_seed, method, cfg)
                row = blank([*GX_SIM_KEY, *GX_STATS, *SEEDS, *GX_CI_COLUMNS], family=family, method=method, leiden_seed=leiden, applicable=n_valid > 0, **base, **seeds)
                own = own_null.loc[own_null["method"].eq(method) & own_null["leiden_seed"].eq(leiden)].set_index("data_seed")
                if n_valid:
                    row.update(excess_row(own["g_observed"] - own["g_null_mean"], common))
                if scenario == "sim3" and day != cfg["holm"]["H8"]["window_day_index"]:
                    describe_only(row, False)
                elif seeds["insufficient_seeds"]:
                    set_verdict(row, INCONCLUSIVE)
                gx_rows.append(row)
    table = with_holm(compare_rows, [*SIM_KEY, *STATS, *SEEDS, *CI_COLUMNS], ["family"])
    excess = with_holm(gx_rows, [*GX_SIM_KEY, *GX_STATS, *SEEDS, *GX_CI_COLUMNS], ["family"])
    recall = pd.read_csv(out_dir / cfg["outputs"]["recall"])
    return dict(compare=table, g_excess=excess, recall_summary=recall_table(recall, cfg, [*rx.CELL, "count_by"], "data_seed")), checked_sim(table, excess, cfg)


# --- Lệnh ---
def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=["ext", "drop", "sim"], required=True)
    parser.add_argument("--output-dir", default=None, help="Thư mục kết quả đã merge (mặc định theo configs/paths.json).")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        if hasattr(console, "reconfigure"):
            console.reconfigure(encoding="utf-8")
    args, cfgs = parse_args(argv), dict(re1.load_cfgs(), sim=rx.load_cfg())
    cfg, state = cfgs[args.experiment], wx.code_state()
    wx.require_official()
    out_dir = re1.output_dir_of(args, cfg)
    run = wx.read_json(out_dir / cfg["outputs"]["run"])
    if run["commit"] != state["commit"]:
        raise SystemExit("TỪ CHỐI: run.json của kết quả khác commit hiện tại.")
    if args.experiment == "sim":
        tables, reading = summarize_sim(out_dir, cfg)
    else:
        base = re1.load_base()
        tables, reading = (summarize_ext if args.experiment == "ext" else summarize_drop)(out_dir, cfgs, base)
    for name, table in tables.items():
        wx.write_rows(out_dir / cfg["outputs"][name], table, list(table.columns))
    wx.write_json(out_dir / cfg["outputs"]["reading"], dict(experiment=cfg["experiment"], tag=cfg["tag"], commit=state["commit"], order=cfg["readings"]["order"], reading=reading))
    print(f"Đã ghi {', '.join(cfg['outputs'][name] for name in [*tables, 'reading'])} vào {out_dir.name}.", flush=True)


if __name__ == "__main__":
    main()
