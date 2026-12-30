"""Tổng hợp SIM-vol, W1-VM, R5-goc (configs/sim_vol.json, w1_vm.json, r5_goc.json): gộp các lượt, TRIV_LOCO, họ Holm H9–H12, cổng A, B, C và dòng đọc chốt trước.

Không có lệnh riêng: merge của run_sim_vol, run_w1_vm, run_r5_goc gọi các hàm summarize_* ở đây. Verdict theo bootstrap; CI theo t, p báo kèm. Riêng W1-VM, p_holm và ci_dependent quyết định giữa dòng mạnh và dòng yếu (readings.qualified).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import run_w1_real as rw, summarize_w1_ext as sx  # noqa: E402
from scripts.summarize_p1_extra import episode_stats, triv_units  # noqa: E402
from scripts.summarize_w1_sim import loco  # noqa: E402
from src.eval.episode_rule import ABOVE, BELOW, episode_values  # noqa: E402
from src.eval.protocol_v3 import INCONCLUSIVE, LOSE, WIN, loco_choice  # noqa: E402
from src.eval.t7_checkpoints import format_tau  # noqa: E402

TRIV = sx.TRIV
B1 = "B1_chuan"
W1_PROTOCOL, VM_PROTOCOL = "W1", "W1_VM"
VOL_CELL = ["scenario", "gamma_shape", "io_ratio", "n_coord", "mode", "protocol"]
F1_LEVELS = ["f1_method", "f1_ref"]
VOL_KEY = ["family", *VOL_CELL, "method", "ref", "leiden_seed", "ref_choice"]
VOL_COMPARE = [*VOL_KEY, *F1_LEVELS, *sx.STATS, *sx.SEEDS, *sx.CI_COLUMNS]
VOL_EXCESS = ["family", *VOL_CELL, "method", "leiden_seed", *sx.GX_STATS, *sx.SEEDS, *sx.GX_CI_COLUMNS]
VM_COMPARE = ["family", "method", "ref", "campaign", "campaign_role", "ref_choice", *F1_LEVELS, "g_norm_method", "g_norm_ref", *sx.STATS, *sx.CI_COLUMNS]
VM_EXCESS = ["family", "method", "campaign", "campaign_role", *sx.GX_STATS, "g_excess_norm", *sx.GX_CI_COLUMNS]
R5_COMPARE = ["family", "method", "ref", "campaign", "protocol", "ref_choice", *F1_LEVELS, *sx.STATS, *sx.CI_COLUMNS]
R5_CELLS = [(campaign, protocol) for campaign in ("Catalonia", "Iran_5", "Russia_5") for protocol in ("GOC", "VC")]


def average_runs(frame, keys, values, runs):
    """Trung bình values theo keys; mỗi nhóm phải có đúng một dòng cho mọi tổ hợp của runs = {cột: các giá trị}. Thiếu, thừa hoặc trùng một lượt thì báo lỗi."""
    need = int(np.prod([len(found) for found in runs.values()]))
    if any(not frame[column].isin(found).all() for column, found in runs.items()) or frame.duplicated([*keys, *runs]).any():
        raise ValueError("Có lượt lạ hoặc trùng.")
    groups = frame.groupby(keys, dropna=False, sort=True)
    if frame.empty or groups.size().ne(need).any():
        raise ValueError(f"Mỗi nhóm {keys} phải có đúng {need} lượt.")
    if frame[values].isna().any().any():
        raise ValueError(f"Có giá trị trống ở {values}.")
    return groups[values].mean().reset_index()


def with_excess(null, tolerance):
    """G vượt null từng lượt (nhiễu dưới tolerance về 0)."""
    return null.assign(gx=sx.snap(null["g_observed"] - null["g_null_mean"], tolerance))


def first_rule(rows, rules, facts):
    return next(row for row in rows if rules[row["id"]](facts))


# --- SIM-vol ---
def vol_cells(cfg):
    """Mọi ô × giao thức theo thứ tự của config."""
    return [dict(scenario=run["scenario"], gamma_shape=float(run["gamma_shape"]), io_ratio=float(ratio), n_coord=int(run["n_coord"]), mode=mode, protocol=protocol) for run in cfg["runs"] for ratio in cfg["io_activity_ratios"] for mode in cfg["modes"] for protocol in (W1_PROTOCOL, VM_PROTOCOL)]


def in_cell(frame, cell):
    keep = pd.Series(True, index=frame.index)
    for column in VOL_CELL:
        keep &= frame[column].eq(cell[column])
    return frame.loc[keep]


def seed_level(frame, cell, values, cfg, keys=("data_seed", "method", "leiden_seed")):
    """Mỗi data seed một dòng: W1_VM lấy trung bình 5 seed lấy mẫu trước."""
    if cell["protocol"] == W1_PROTOCOL:
        if frame["sampling_seed"].notna().any() or frame.duplicated(list(keys)).any():
            raise ValueError("W1 không ghép chỉ có một lượt mỗi data seed.")
        return frame[[*keys, *values]].reset_index(drop=True)
    return average_runs(frame, list(keys), list(values), dict(sampling_seed=cfg["protocols"][VM_PROTOCOL]["sampling_seeds"]))


def summarize_vol(per, null, cfg):
    """per, null: bảng số của SIM-vol (cfg đã phân giải). Trả ({auc, compare, g_excess}, dòng đọc)."""
    common, volume = cfg["common"], cfg["threshold"]["score"]
    rule, minimum = common["compare"], common["compare"]["min_valid_seeds"]
    main_seed, leiden_seeds = cfg["leiden_seed"]["main"], [cfg["leiden_seed"]["main"], *cfg["leiden_seed"]["report"]]
    b1, b0 = cfg["methods"]["b1"], cfg["methods"]["b0"]
    null = with_excess(null, rule["zero_tol"])
    auc_rows, compare_rows, gx_rows = [], [], []
    for cell in vol_cells(cfg):
        part = in_cell(per, cell)
        ok = part.loc[part["eligible"]]
        n_valid = int(ok["data_seed"].nunique())
        seeds = dict(n_valid_seeds=n_valid, insufficient_seeds=n_valid < minimum)
        if n_valid:
            triv_auc = seed_level(ok.loc[ok["method"].str.match(r"^TRIV_.+_(high|low)$")], cell, ["auc"], cfg)
            for method, found in triv_auc.groupby("method", sort=True):
                is_volume = method == f"TRIV_{volume['score']}_{volume['direction']}"
                read = is_volume and cell["scenario"] == "sim0" and cell["protocol"] == W1_PROTOCOL
                median = float(found["auc"].median())
                auc_rows.append(dict(cell, score=method, auc_median=median, auc_mean=float(found["auc"].mean()), **seeds, threshold_met=median >= cfg["threshold"]["min"] if read else np.nan))
        f1 = seed_level(ok, cell, ["f1_star"], cfg) if n_valid else None
        triv, choices = loco(f1.assign(scenario="", mode="", p1_methods="", eligible=True), "", "", "") if n_valid > 1 else (None, {})
        top = "_".join(max(sorted(choices), key=lambda key: choices[key])) if choices else ""
        for method in (b1, "B1_goc", *b0):
            for leiden in leiden_seeds:
                row = sx.blank(VOL_COMPARE, family="", **cell, method=method, ref=TRIV, leiden_seed=leiden, ref_choice=top, **seeds, verdict=INCONCLUSIVE, verdict_t=INCONCLUSIVE)
                if n_valid > 1:
                    own = f1.loc[f1["method"].eq(method) & f1["leiden_seed"].eq(leiden)].set_index("data_seed")["f1_star"]
                    row.update(sx.snap_compare(own, triv, rule), f1_method=float(own.mean()), f1_ref=float(triv.mean()))
                compare_rows.append(seed_verdict(row, seeds, method == b1))
        excess = seed_level(in_cell(null, cell), cell, ["gx"], cfg) if n_valid else None
        for method in (b1, *b0):
            for leiden in leiden_seeds:
                row = sx.blank(VOL_EXCESS, family="", **cell, method=method, leiden_seed=leiden, **seeds, verdict=INCONCLUSIVE, verdict_t=INCONCLUSIVE)
                if n_valid:
                    own = excess.loc[excess["method"].eq(method) & excess["leiden_seed"].eq(leiden)].set_index("data_seed")["gx"]
                    if len(own) != n_valid:
                        raise ValueError(f"Null của {method} thiếu data seed ở {cell}.")
                    row.update(sx.excess_row(own, common))
                gx_rows.append(seed_verdict(row, seeds, True))
    auc = pd.DataFrame(auc_rows, columns=[*VOL_CELL, "score", "auc_median", "auc_mean", *sx.SEEDS, "threshold_met"])
    table, excess = sx.with_holm(compare_rows, VOL_COMPARE, ["family"]), sx.with_holm(gx_rows, VOL_EXCESS, ["family"])
    if table["leiden_seed"].eq(main_seed).sum() != len(vol_cells(cfg)) * (2 + len(b0)):
        raise AssertionError("Bảng so sánh của SIM-vol thiếu ô.")
    return dict(auc=auc, compare=table, g_excess=excess), reading_vol(auc, table, cfg)


def seed_verdict(row, seeds, has_verdict):
    """B1_goc và B0 ở phép so F1*: chỉ mô tả; ô thiếu seed: không kết luận."""
    if not has_verdict:
        return sx.describe_only(row, False)
    if seeds["insufficient_seeds"]:
        sx.set_verdict(row, INCONCLUSIVE)
    return row


VOL_RULES = {
    "vol_insufficient": lambda c: c["insufficient"],
    "vol_selection": lambda c: bool(c["at_one"]),
    "vol_activity": lambda c: bool(c["below_one"]),
    "vol_none": lambda c: True,
}


def number_text(value):
    return f"{value:g}".replace(".", ",")


def reading_vol(auc, compare, cfg):
    """Dòng đọc của SIM-vol: chỉ 18 ô sim0, W1 không ghép. compare chỉ dùng để liệt kê verdict của sim1, sim2. Ô không có seed hợp lệ nào không có dòng trong auc nên tính là thiếu seed."""
    volume, names = cfg["threshold"]["score"], cfg["control_names"]
    wanted = [cell for cell in vol_cells(cfg) if cell["scenario"] == "sim0" and cell["protocol"] == W1_PROTOCOL]
    rows, missing = [], []
    for cell in wanted:
        found = in_cell(auc, cell)
        found = found.loc[found["score"].eq(f"TRIV_{volume['score']}_{volume['direction']}")].to_dict("records")
        if len(found) > 1:
            raise AssertionError(f"Trùng ô {cell}.")
        text = f"shape {number_text(cell['gamma_shape'])}, {names[cell['mode']]}"
        rows += [dict(found[0], text=text)] if found else []
        if not found or found[0]["insufficient_seeds"]:
            missing.append(f"{text}, tỷ lệ {number_text(cell['io_ratio'])}")
    met = [row for row in rows if row["auc_median"] >= cfg["threshold"]["min"]]
    at_one, below_one = [row for row in met if row["io_ratio"] == 1.0], [row for row in met if row["io_ratio"] != 1.0]
    row = first_rule(cfg["readings"]["rows"], VOL_RULES, dict(insufficient=bool(missing), at_one=at_one, below_one=below_one))
    read = row["read"].format(cells="; ".join(item["text"] for item in at_one))
    if row["id"] == "vol_selection" and all(item["mode"] == "vol_hashtag_post" for item in at_one):
        read = f"{read} {row['only_post']}"
    label = lambda item: f"{item['text']}, tỷ lệ {number_text(item['io_ratio'])}"  # noqa: E731
    others = compare.loc[compare["scenario"].ne("sim0") & compare["method"].eq(B1) & compare["leiden_seed"].eq(cfg["leiden_seed"]["main"])]
    cells = {f"{item['scenario']} {item['mode']} tỷ lệ {number_text(item['io_ratio'])} {item['protocol']}": item["verdict"] for item in others.to_dict("records")}
    return dict(id=row["id"], when=row["when"], read=read, report_gvhd=row["report_gvhd"], cells_met=[label(item) for item in met], cells_insufficient=missing, sim1_sim2=dict(note=cfg["readings"]["sim1_sim2"], cells=cells), raised_note=cfg["raised_note"])


# --- Cổng của W1-VM ---
def gate_a(table, cfg):
    """table: một dòng mỗi (chiến dịch, seed lấy mẫu, ngày hợp lệ) với auc_low. Đạt khi trung bình seed → ngày → đợt của từng chiến dịch nằm trong khoảng."""
    low, high = cfg["gates"]["A"]["range"]
    names = [*cfg["campaigns"]["verdict"], *cfg["campaigns"]["descriptive"]]
    missing = sorted(set(names) - set(table["campaign"]))
    rows = []
    for campaign in [name for name in names if name not in missing]:
        day = average_runs(table.loc[table["campaign"].eq(campaign)], ["episode", "day"], ["auc_low"], dict(sampling_seed=cfg["matching"]["sampling_seeds"]))
        value = float(episode_values(day, "auc_low").mean())
        rows.append(dict(campaign=campaign, n_days=len(day), n_episodes=int(day["episode"].nunique()), auc_low=value, passed=low <= value <= high))
    return dict(passed=not missing and all(row["passed"] for row in rows), missing=missing, rows=rows)


def vol_gate_cells(table, cells, main_seed):
    part = table.loc[table["protocol"].eq(VM_PROTOCOL) & table["method"].eq(B1) & table["leiden_seed"].eq(main_seed)]
    found = [(cell, in_cell(part, cell).to_dict("records")) for cell in cells]
    if any(len(rows) > 1 for _, rows in found):
        raise AssertionError("Trùng ô trong bảng của SIM-vol.")
    name = lambda cell: f"{cell['scenario']} shape {number_text(cell['gamma_shape'])} {cell['mode']} tỷ lệ {number_text(cell['io_ratio'])}"  # noqa: E731
    return [(name(cell), rows[0] if rows else None) for cell, rows in found]


def gate_b(excess, cfg, vol_cfg):
    """18 ô sim0 dưới W1_VM: trung bình G vượt null < max_mean hoặc CI bootstrap chứa 0; ô thiếu hoặc dưới 20 seed coi như chưa đạt."""
    cells = [cell for cell in vol_cells(vol_cfg) if cell["scenario"] == "sim0" and cell["protocol"] == VM_PROTOCOL]
    rows = []
    for name, row in vol_gate_cells(excess, cells, vol_cfg["leiden_seed"]["main"]):
        enough = row is not None and not row["insufficient_seeds"]
        rows.append(dict(cell=name, insufficient=not enough, passed=bool(enough and (row["mean"] < cfg["gates"]["B"]["max_mean"] or row["lo"] <= 0 <= row["hi"]))))
    return dict(passed=len(rows) == 18 and all(row["passed"] for row in rows), rows=rows)


def gate_c(compare, cfg, vol_cfg):
    """sim1, sim2 dưới W1_VM, control rút đều, tỷ lệ 1: B1 vượt TRIV_LOCO ở cả hai theo CI bootstrap; ô thiếu seed coi như chưa đạt."""
    cells = [cell for cell in vol_cells(vol_cfg) if cell["scenario"] in ("sim1", "sim2") and cell["protocol"] == VM_PROTOCOL and cell["mode"] == "vol_uniform" and cell["io_ratio"] == 1.0]
    rows = []
    for name, row in vol_gate_cells(compare, cells, vol_cfg["leiden_seed"]["main"]):
        enough = row is not None and not row["insufficient_seeds"]
        rows.append(dict(cell=name, insufficient=not enough, verdict=row["verdict"] if row else "", verdict_t=row["verdict_t"] if row else "", passed=bool(enough and row["verdict"] == WIN)))
    return dict(passed=len(rows) == 2 and all(row["passed"] for row in rows), rows=rows)


# --- W1-VM ---
def triv_table(day, cfg):
    """Dòng TRIV theo ngày hợp lệ, đã trung bình 5 seed lấy mẫu; method = tên điểm (bỏ TRIV_)."""
    part = day.loc[day["eligible"] & day["method"].str.startswith("TRIV_") & day["method"].ne("TRIV_best")]
    if part.groupby(["campaign", "episode", "day"])[["n_io", "n_ctrl"]].nunique().ne(1).any().any():
        raise ValueError("Số IO hoặc control của một ngày đổi giữa các lượt.")
    found = average_runs(part, ["campaign", "episode", "day", "method", "direction"], ["f1_mean20", "auc", "floor", "n_io", "n_ctrl"], dict(sampling_seed=cfg["matching"]["sampling_seeds"]))
    return found.assign(method=found["method"].str.slice(5), eligible=True)


def vm_choices(triv, cfg):
    """{chiến dịch: (điểm, chiều)}: một lựa chọn cho cả 5 seed lấy mẫu. Đích trong pool chọn từ ba chiến dịch còn lại; đích ngoài pool chọn từ cả bốn."""
    pool = cfg["triv_loco"]["pool"]
    frame = triv.loc[triv["campaign"].isin(pool)]
    if set(frame["campaign"]) != set(pool):
        raise ValueError(f"Nhóm chọn TRIV_LOCO phải đủ {pool}.")
    return {campaign: loco_choice(frame, campaign, score_col="f1_mean20") for campaign in [*cfg["campaigns"]["verdict"], *cfg["campaigns"]["descriptive"]]}


def model_norm(null, runs):
    """G chuẩn hóa theo (chiến dịch, đợt, phương pháp), cách gộp của P1-extra: trung bình G và G_null qua mọi lượt trong ngày, rồi chuẩn hóa, rồi trung bình các ngày."""
    units = average_runs(null, ["campaign", "episode", "day", "method"], ["g_observed", "g_null_mean"], runs).rename(columns=dict(g_observed="g", g_null_mean="g_null"))
    return pd.concat({key: episode_stats(part)["g_norm"] for key, part in units.groupby(["campaign", "method"])}, names=["campaign", "method"]).reorder_levels(["campaign", "episode", "method"])


def triv_norm(own):
    """G chuẩn hóa theo đợt của điểm số đã chọn; own: một dòng mỗi ngày của triv_table."""
    return episode_stats(triv_units(own.rename(columns=dict(f1_mean20="f1"))))["g_norm"]


def summarize_vm(day, seed_rows, null, cfg, gate_c_passed):
    """day, seed_rows, null: ba bảng số của W1-VM có cột sampling_seed (cfg đã phân giải). Trả ({per_episode, auc, loco_choice, compare, g_excess}, dòng đọc)."""
    common = cfg["common"]
    rule, runs = common["compare"], dict(sampling_seed=cfg["matching"]["sampling_seeds"], leiden_seed=common["protocol"]["leiden_seeds"])
    models = [cfg["methods"]["b1"], *cfg["methods"]["b0"]]
    ok = day.loc[day["eligible"]]
    f1 = average_runs(ok.loc[ok["method"].isin(models)], ["campaign", "episode", "day", "method"], ["f1_star", "g", "floor"], runs)
    gains = average_runs(with_excess(null, rule["zero_tol"]), ["campaign", "episode", "day", "method"], ["gx"], runs)
    if len(gains) != len(f1):
        raise ValueError("Bảng null và bảng ngày khác số (ngày, phương pháp).")
    triv = triv_table(day, cfg)
    choices = vm_choices(triv, cfg)
    keys = ["campaign", "episode", "method"]
    means = f1.groupby(keys)[["f1_star", "g", "floor"]].mean().join(gains.groupby(keys)["gx"].mean()).join(model_norm(null, runs)).join(f1.groupby(keys)["day"].nunique().rename("n_valid_days")).reset_index()
    compare_rows, gx_rows, mean_rows, choice_rows = [], [], [], []
    for campaign, (score, direction) in choices.items():
        has_verdict = campaign in cfg["campaigns"]["verdict"] and gate_c_passed
        role, choice = "main" if campaign in cfg["campaigns"]["verdict"] else "descriptive", f"{score}_{direction}"
        own = triv.loc[triv["campaign"].eq(campaign) & triv["method"].eq(score) & triv["direction"].eq(direction)]
        ref, ref_norm = episode_values(own, "f1_mean20"), triv_norm(own)
        side = lambda method, column, campaign=campaign: means.loc[means["campaign"].eq(campaign) & means["method"].eq(method)].set_index("episode")[column]  # noqa: E731
        method = cfg["methods"]["b1"]
        row = sx.blank(VM_COMPARE, family="H9" if has_verdict else "", method=method, ref=TRIV, campaign=campaign, campaign_role=role, ref_choice=choice, f1_method=float(side(method, "f1_star").mean()), f1_ref=float(ref.mean()), g_norm_method=float(side(method, "g_norm").mean()), g_norm_ref=float(ref_norm.mean()), **sx.snap_compare(side(method, "f1_star"), ref, rule))
        compare_rows.append(row if has_verdict else sx.describe_only(row, True))
        for method in models:
            inside = has_verdict and method == cfg["methods"]["b1"]
            row = sx.blank(VM_EXCESS, family="H10" if inside else "", method=method, campaign=campaign, campaign_role=role, g_excess_norm=float(side(method, "g_norm").mean()), **sx.excess_row(side(method, "gx"), common))
            gx_rows.append(row if has_verdict else sx.describe_only(row, True))
        choice_rows.append(dict(campaign=campaign, campaign_role=role, score=score, direction=direction, pool="|".join(name for name in cfg["triv_loco"]["pool"] if name != campaign)))
        mean_rows += [dict(campaign=campaign, episode=episode, method=TRIV, row_kind="triv", f1=value, g_excess_norm=ref_norm[episode], triv_choice=choice, n_valid_days=own.loc[own["episode"].eq(episode), "day"].nunique()) for episode, value in ref.items()]
    mean_rows = [*means.rename(columns=dict(f1_star="f1", gx="g_excess", g_norm="g_excess_norm")).assign(row_kind="mean").to_dict("records"), *mean_rows]
    per_episode = pd.concat([seed_rows, pd.DataFrame(mean_rows)], ignore_index=True)
    per_episode["protocol"] = VM_PROTOCOL
    table, excess = sx.with_holm(compare_rows, VM_COMPARE, ["family"]), sx.with_holm(gx_rows, VM_EXCESS, ["family"])
    auc = triv.groupby(["campaign", "method", "direction", "episode"])["auc"].mean().groupby(["campaign", "method", "direction"]).agg(auc_mean_episode="mean", n_episodes="size").reset_index()
    tables = dict(per_episode=per_episode[["sampling_seed", *rw.EPISODE_COLUMNS, "g_excess", "g_excess_norm"]], auc=auc, loco_choice=pd.DataFrame(choice_rows), compare=table, g_excess=excess)
    return tables, checked_vm(table, excess, cfg) if gate_c_passed else dict(campaigns={}, note=cfg["gates"]["C"]["on_fail"])


VM_RULES = {
    "vm_both": lambda c: c["null"] and c["triv"] and c["null_ok"] and c["triv_ok"],
    "vm_both_weak": lambda c: c["null"] and c["triv"],
    "vm_null_only": lambda c: c["null"] and c["null_ok"],
    "vm_null_only_weak": lambda c: c["null"],
    "vm_not_null": lambda c: True,
}


def reading_vm(compare, excess, cfg):
    reading, spec = cfg["readings"], cfg["readings"]["qualified"]
    ok = lambda row: bool(row["p_holm"] < spec["p_holm_lt"] and row["ci_dependent"] == spec["ci_dependent"])  # noqa: E731
    h9, h10 = (table.loc[table["family"].eq(name)].set_index("campaign") for name, table in (("H9", compare), ("H10", excess)))
    for name, part in (("H9", h9), ("H10", h10)):
        if list(part.index) != cfg["campaigns"]["verdict"] or len(part) != cfg["holm"][name]["cells"]:
            raise AssertionError(f"Họ {name} phải có đúng các ô {cfg['campaigns']['verdict']}.")
    out = {}
    for campaign in cfg["campaigns"]["verdict"]:
        triv, null = h9.loc[campaign], h10.loc[campaign]
        facts = dict(null=null["verdict"] == ABOVE, triv=triv["verdict"] == WIN, null_ok=ok(null), triv_ok=ok(triv))
        row = first_rule(reading["rows"], VM_RULES, facts)
        note = row["below"] if row["id"] == "vm_not_null" and null["verdict"] == BELOW else ""
        out[campaign] = dict(id=row["id"], when=row["when"], read=row["read"].format(campaign=campaign), note=note, vs_null=null["verdict"], vs_triv=triv["verdict"], qualified=dict(null=facts["null_ok"], triv=facts["triv_ok"]))
    return out


def checked_vm(compare, excess, cfg):
    """Dòng đọc từng chiến dịch, kèm ci_check: dòng đọc khi thay verdict bằng verdict_t."""
    out, other = reading_vm(compare, excess, cfg), reading_vm(sx.by_t(compare), sx.by_t(excess), cfg)
    for campaign, line in out.items():
        part = pd.concat([compare.loc[compare["family"].eq("H9") & compare["campaign"].eq(campaign)], excess.loc[excess["family"].eq("H10") & excess["campaign"].eq(campaign)]])
        line["ci_check"] = sx.ci_check(line, other[campaign], part, lambda row: f"{row['family']} {row['campaign']}")
    return dict(campaigns=out, note=cfg["readings"]["note"], not_win=cfg["readings"]["not_win"])


# --- R5-goc ---
UNIT_COLUMNS = ["episode", "tau", "n_io", "n_ctrl"]


def unit_f1(rows, seeds):
    """F1* theo đợt (trung bình đúng các Leiden seed) kèm tau, n_io, n_ctrl của mốc."""
    if rows.groupby("episode")[["tau", "n_io", "n_ctrl"]].nunique().ne(1).any().any():
        raise ValueError("Một đợt có hơn một mốc.")
    found = average_runs(rows, UNIT_COLUMNS, ["f1_star"], dict(seed=seeds))
    return found.rename(columns=dict(f1_star="f1"))


def triv_v4(p5, campaign, protocol, choice, spec):
    """F1* của TRIV_LOCO v4 theo đợt: lọc eligible, checkpoint_type, q trước khi ghép, vì bảng P5 có cả mốc theo ngày trùng (đợt, tau) với mốc q."""
    rule = spec["filter"]
    part = p5.loc[p5["campaign"].eq(campaign) & p5["protocol"].eq(protocol) & p5["method"].eq(choice[0]) & p5["direction"].eq(choice[1])]
    part = part.loc[part["eligible"].eq(rule["eligible"]) & part["checkpoint_type"].eq(rule["checkpoint_type"]) & np.isclose(part["q"].astype(float), rule["q"])]
    return part[[*UNIT_COLUMNS, spec["score_col"]]].rename(columns={spec["score_col"]: "f1"})


def pair_units(method, ref, name):
    """Ghép một-một theo đợt; tập đợt, tau, n_io, n_ctrl phải trùng. Trả hai Series F1* theo đợt."""
    merged = method.merge(ref, on="episode", how="outer", suffixes=("_m", "_r"), validate="one_to_one", indicator=True)
    if merged.empty or not merged["_merge"].eq("both").all():
        raise AssertionError(f"{name}: hai vế khác tập đợt.")
    if not merged["tau_m"].map(format_tau).equals(merged["tau_r"].map(format_tau)):
        raise AssertionError(f"{name}: tau khác nhau.")
    for column in ("n_io", "n_ctrl"):
        if not merged[f"{column}_m"].astype(int).equals(merged[f"{column}_r"].astype(int)):
            raise AssertionError(f"{name}: {column} khác nhau.")
    merged = merged.set_index("episode")
    return merged["f1_m"].astype(float), merged["f1_r"].astype(float)


def summarize_r5(sides, refs, choices, cfg):
    """sides, refs["B1_chuan"], refs["TRIV_LOCO_v4"]: {(chiến dịch, giao thức): bảng UNIT_COLUMNS + f1}. Trả (bảng compare H11, H12; dòng đọc)."""
    rows = []
    for family in ("H11", "H12"):
        method, ref = cfg["holm"][family]["pair"]
        for campaign, protocol in R5_CELLS:
            own, other = pair_units(sides[(campaign, protocol)], refs[ref][(campaign, protocol)], f"{method} - {ref}, {campaign} {protocol}")
            choice = "_".join(choices[(campaign, protocol)]) if family == "H11" else ""
            rows.append(sx.blank(R5_COMPARE, family=family, method=method, ref=ref, campaign=campaign, protocol=protocol, ref_choice=choice, f1_method=float(own.mean()), f1_ref=float(other.mean()), **sx.snap_compare(own, other, cfg["common"]["compare"])))
    table = sx.with_holm(rows, R5_COMPARE, ["family"])
    return table, checked_goc(table, cfg)


GOC_RULES = {"goc_all_lose": lambda c: set(c) == {LOSE}, "goc_mixed": lambda c: True}


def reading_goc(table, cfg):
    cells = sx.need(sx.cells_of(table, family="H11"), cfg["holm"]["H11"]["cells"])
    row = first_rule(cfg["readings"]["rows"], GOC_RULES, list(cells.values()))
    return dict(id=row["id"], when=row["when"], read=row["read"], report_gvhd=row["report_gvhd"], cells=cells)


def checked_goc(table, cfg):
    line, other = reading_goc(table, cfg), reading_goc(sx.by_t(table), cfg)
    line["ci_check"] = sx.ci_check(line, other, table.loc[table["family"].eq("H11")], lambda row: f"{row['campaign']} {row['protocol']}")
    return dict(H11=line, H12=dict(note=cfg["readings"]["H12"], cells=sx.need(sx.cells_of(table, family="H12"), cfg["holm"]["H12"]["cells"])))
