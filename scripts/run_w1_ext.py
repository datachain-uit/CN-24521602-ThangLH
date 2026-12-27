"""W1-ext và W1-drop (configs/w1_ext.json, configs/w1_drop.json): mọi biến thể W1 trên dữ liệu thật, dùng lại run_w1_real và run_b2.

Lệnh con:
- count (G3): ngày phủ, ngày hợp lệ, đợt, K_c của bốn chiến dịch mới; không chạy phương pháp nào, không ghi tệp.
- estimate: chạy vài ngày mẫu mỗi ô rồi in số dòng và giây; không in, không ghi chỉ số.
- gate (G1): bản đủ lớp, tắt phần ghi thêm, bốn chiến dịch cũ; so với reports/W1.
- run: lượt chính thức (cần tag). Bản full của chiến dịch cũ là cổng G4, phải đạt trước chiến dịch mới và mọi biến thể; biến thể qua cổng G5 ở từng đợt.
- merge: ghép các phần vào thư mục kết quả.
Mỗi biến thể × chiến dịch × giao thức là một thư mục phần trong --work-dir (ngoài reports/), chạy tiếp được theo đợt. gate và run cần KLTN_MACHINE (common.gates.machine); W1-drop ghép được từ hai máy. Phân hoạch, đồ thị, accountid chỉ giữ trong bộ nhớ.
"""
from __future__ import annotations

import argparse
import copy
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import run_b2, run_w1_real as rw  # noqa: E402
from scripts.run_p6_vc import peak_memory_mb, seckin_dir  # noqa: E402
from scripts.run_t7 import campaign_files  # noqa: E402
from scripts.summarize_b2 import unit_table  # noqa: E402
from scripts.summarize_w1_real import pool_frame, read_day  # noqa: E402
from src.eval import w1_extras as wx  # noqa: E402
from src.eval.protocol_v3 import f1_floor, loco_choice  # noqa: E402
from src.eval.t7_checkpoints import format_tau  # noqa: E402
from src.eval.t9c import runtime_fit  # noqa: E402
from src.eval.w1 import day_window, load_w1_config, w1_day_units  # noqa: E402

PATHS = run_b2.PATHS
MARK = "tau_end"
FULL = "full"
PROTOCOLS = rw.PROTOCOLS
EXTRA_CONFIGS = ("configs/t9c/paths.json", "configs/t7.json", "configs/paths.json")
TIME_COLUMNS = ("runtime_s", "day_wall_s")
CELL = ["variant", "campaign", "protocol", "role"]
NULL_EPISODE = ["g_observed_episode", "g_null_mean_episode", "g_null_p95_episode", "above_p95_episode", "n_days"]
GATE_PREFIXES = ("TRIV_", "B0_")
DAY_KEYS = [*rw.DAY_KEY, "day", "method", "direction", "leiden_seed"]
NULL_KEYS = ["scenario", "mode", "mark", "episode", "day", "method", "leiden_seed"]
EPISODE_KEYS = [*rw.DAY_KEY, "method", "leiden_seed"]


# --- Thiết lập ---
def load_cfgs():
    ext, drop = (wx.read_json(ROOT / PATHS[key]) for key in ("w1_ext_config", "w1_drop_config"))
    return dict(ext=ext, drop=drop)


def variants_of(cfgs):
    return [FULL, *cfgs["drop"]["run_order"]]


def experiment_of(variant):
    return "ext" if variant == FULL else "drop"


def campaigns_for(variant, cfgs):
    """Chiến dịch được phép theo biến thể: full có bốn chiến dịch cũ (cổng) và bốn chiến dịch mới; biến thể bỏ lớp và goc chỉ có bốn chiến dịch cũ."""
    names = cfgs["ext"]["campaigns"]
    return [*names["gate"], *names["verdict"], *names["descriptive"]] if variant == FULL else [*cfgs["drop"]["campaigns"]["main"], *cfgs["drop"]["campaigns"]["descriptive"]]


def new_campaigns(cfgs):
    return [*cfgs["ext"]["campaigns"]["verdict"], *cfgs["ext"]["campaigns"]["descriptive"]]


def variant_setup(variant, w1, t7, cfgs):
    """(w1, t7) của biến thể: thêm vai trò của chiến dịch mới; drop_* đổi ds1_layers; goc đổi methods.b1. B0 vẫn chạy, chỉ để làm cổng G5. Không sửa bản gốc."""
    w1, t7 = copy.deepcopy(w1), copy.deepcopy(t7)
    w1["campaigns_main"] = [*w1["campaigns_main"], *cfgs["ext"]["campaigns"]["verdict"]]
    w1["campaigns_descriptive"] = [*w1["campaigns_descriptive"], *cfgs["ext"]["campaigns"]["descriptive"]]
    if variant != FULL:
        spec = cfgs["drop"]["variants"][variant]
        w1["methods"].update(b1=spec["b1"])
        t7.update(ds1_layers=list(spec["layers"]))
    return w1, t7


def common_of(cfgs):
    return wx.resolve_refs(cfgs["ext"]["common"])


def tables_of(cfgs):
    fields = wx.recall_fields(cfgs["ext"]["common"]["extras"]["recall_by_activity"]["bins"])
    return {
        "per_day": ("b1", ["variant", *rw.DAY_COLUMNS]),
        "null_g": ("b1", ["variant", *rw.NULL_COLUMNS]),
        "per_episode": ("b1", ["variant", *rw.EPISODE_COLUMNS]),
        "valid_days": ("b1", rw.VALID_COLUMNS),
        "b1_score": ("b1", [*CELL, "episode", "day", *wx.SCORE_FIELDS]),
        "recall": ("b1", [*CELL, "episode", "day", "leiden_seed", "count_by", *fields]),
        "b2_per_unit": ("b2", run_b2.UNIT_COLUMNS),
        "b2_null_g": ("b2", run_b2.NULL_COLUMNS),
    }


MERGE_KEYS = {
    "per_day": ["variant", *DAY_KEYS],
    "null_g": ["variant", *NULL_KEYS],
    "per_episode": ["variant", *EPISODE_KEYS],
    "valid_days": ["campaign", "protocol", "episode", "day"],
    "b1_score": ["variant", "campaign", "protocol", "episode", "day"],
    "recall": ["variant", "campaign", "protocol", "episode", "day", "leiden_seed", "count_by"],
    "b2_per_unit": ["campaign", "protocol", "episode", "day", "method", "leiden_seed"],
    "b2_null_g": ["level", "campaign", "protocol", "episode", "day", "method", "leiden_seed"],
}


def load_data(campaign, base, cfgs):
    """Luồng GOC, VC và ngày phủ (run_w1_real.load_streams); chiến dịch mới kèm số đếm reposted_postid (chỉ ghi nhận)."""
    streams, units = rw.load_streams(campaign, base["data_paths"], base["t7"], base["k_c"])
    source = None
    if campaign in new_campaigns(cfgs):
        columns = ["post_time", "is_repost", "reposted_postid", "reposted_accountid"]
        frame = pd.concat([pd.read_parquet(path, columns=columns) for path in campaign_files(seckin_dir(base["data_paths"]), campaign)], ignore_index=True)
        source = run_b2.repost_source_counts(frame, set(streams["GOC"]["day"].unique()))
    return dict(streams=streams, units=units, source=source)


def load_base():
    w1, t7, data_paths, k_c = rw.load_setup()
    return dict(w1=w1, t7=t7, data_paths=data_paths, k_c=k_c)


# --- Bảng đã commit ---
@lru_cache(maxsize=None)
def committed(name):
    return pd.read_csv(ROOT / PATHS["w1_output_dir"] / name, dtype=str, keep_default_na=False)


def reference(campaign, protocol):
    """Phần của một chiến dịch × giao thức trong reports/W1 tại tau_end: per_day, null_g (dataset = real), per_episode (row_kind = seed)."""
    day, null, episode = (committed(name) for name in ("w1_real_per_day.csv", "w1_null_g.csv", "w1_real_per_episode.csv"))
    pick = lambda frame: frame.loc[frame["campaign"].eq(campaign) & frame["protocol"].eq(protocol) & frame["mark"].eq(MARK)]  # noqa: E731
    return dict(
        per_day=pick(day),
        null_g=null.loc[null["dataset"].eq(rw.DATASET) & null["scenario"].eq(campaign) & null["mode"].eq(protocol) & null["mark"].eq(MARK)],
        per_episode=pick(episode).loc[lambda frame: frame["row_kind"].eq("seed")],
    )


def compare_tables(tables, old, tolerance):
    """So ba bảng ở mọi cột trừ thời gian (dòng đợt: khóa và các cột null). Trả {bảng: kết quả gate_compare}."""
    columns = dict(per_day=[c for c in rw.DAY_COLUMNS if c not in TIME_COLUMNS], null_g=rw.NULL_COLUMNS, per_episode=[*EPISODE_KEYS, *NULL_EPISODE])
    keys = dict(per_day=DAY_KEYS, null_g=NULL_KEYS, per_episode=EPISODE_KEYS)
    return {name: wx.gate_compare(tables[name], old[name], keys[name], columns[name], tolerance) for name in columns}


def gate_full(tables, campaign, protocol, tolerance):
    """G1, G4: ba bảng của bản full trùng reports/W1."""
    return compare_tables(tables, reference(campaign, protocol), tolerance)


def drop_reference(campaign, protocol):
    """Dòng TRIV, B0 của reports/W1 dùng cho G5."""
    return {name: frame.loc[frame["method"].str.startswith(GATE_PREFIXES)] for name, frame in reference(campaign, protocol).items()}


def gate_drop(day_rows, nulls, episode_rows, campaign, protocol, episode, tolerance):
    """G5: dòng TRIV, B0 của một đợt trùng reports/W1, gồm null cấp ngày và cấp đợt của B0."""
    rows = dict(per_day=(day_rows, rw.DAY_COLUMNS), null_g=(nulls, rw.NULL_COLUMNS), per_episode=(episode_rows, rw.EPISODE_COLUMNS))
    new = {name: wx.as_text([row for row in found if row["method"].startswith(GATE_PREFIXES)], columns) for name, (found, columns) in rows.items()}
    old = {name: frame.loc[frame["episode"].eq(str(episode))] for name, frame in drop_reference(campaign, protocol).items()}
    return compare_tables(new, old, tolerance)


def without_gate_rows(rows):
    return [row for row in rows if not row["method"].startswith(GATE_PREFIXES)]


# --- LOCO tính lại từ CSV đã commit ---
def triv_choice(cfgs, w1=None):
    """{(chiến dịch mới, giao thức): (điểm, chiều)}: chọn từ cả bốn chiến dịch của pool; assert trùng config."""
    w1 = load_w1_config() if w1 is None else w1
    day = read_day(ROOT / PATHS["w1_output_dir"] / "w1_real_per_day.csv")
    out = {}
    for protocol in PROTOCOLS:
        frame = pool_frame(day, w1, protocol)
        for campaign in new_campaigns(cfgs):
            if campaign in set(frame["campaign"]):
                raise AssertionError(f"{campaign} nằm trong nhóm chọn TRIV_LOCO.")
            found = loco_choice(frame, campaign, score_col="f1_mean20")
            if list(found) != cfgs["ext"]["triv_loco"]["expected"][protocol]:
                raise SystemExit(f"TRIV_LOCO tính lại {found} khác config ở {protocol}. DỪNG.")
            out[(campaign, protocol)] = found
    return out


def b2_orders(cfgs, tolerance=1e-12):
    """{(loco, giao thức): cấu hình xếp theo F1* trung bình của cả bốn chiến dịch, hòa thì theo chữ cái}: assert trùng fallback_order của config."""
    b2 = wx.read_json(ROOT / PATHS["b2_config"])
    spec = b2["sv_decisions"]["b2_loco"]["params"]
    per_unit = pd.read_csv(ROOT / PATHS["b2_output_dir"] / "b2_per_unit.csv", dtype={"day": str, "tau": str})
    per_unit["applicable"] = per_unit["applicable"].astype(str).eq("True")
    units = unit_table(per_unit.loc[per_unit["mode"].eq("W1") & per_unit["clustering"].eq("leiden")])
    if set(units["campaign"]) != set(spec["campaign_pool"]):
        raise AssertionError("Nhóm chọn B2_LOCO khác bốn chiến dịch W1 cũ.")
    out = {}
    for loco, pool in spec["pools"].items():
        for protocol in PROTOCOLS:
            means = units.loc[units["protocol"].eq(protocol) & units["config"].isin(pool)].groupby("config")["f1_star"].mean().to_dict()
            order = []
            while means:
                best = max(means.values())
                first = min(name for name, value in means.items() if best - value <= tolerance)
                order.append(first)
                del means[first]
            if order != cfgs["ext"]["b2"]["fallback_order"][loco][protocol] or order[0] != cfgs["ext"]["b2"]["expected_first_choice"][loco][protocol]:
                raise SystemExit(f"{loco} {protocol}: thứ tự tính lại {order} khác config. DỪNG.")
            out[(loco, protocol)] = order
    return out


def b2_choice(orders, applicable, loco, protocol):
    """Cấu hình đầu tiên có áp dụng ở ô đích; None nếu không còn."""
    return next((name for name in orders[(loco, protocol)] if applicable[name]), None)


# --- Một phần ---
def extras_hook(rows, variant, goc_stream, w1, common):
    extras = common["extras"]
    seeds = common["protocol"]["trivial_scores"]["tiebreak"]["permutation_seeds"]

    def hook(found):
        base = dict(variant=variant, **{key: found["base"][key] for key in ("campaign", "protocol", "role", "episode", "day")})
        goc = day_window(goc_stream, found["day"]).groupby("accountid").size()
        counts = dict(own=found["current"].groupby("accountid").size(), goc=goc)
        score, recalls = wx.extras_of(found, w1["methods"]["b1"], counts, extras["b1_score"], extras["recall_by_activity"], seeds)
        rows["b1_score"].append(dict(base, **score))
        rows["recall"] += [dict(base, **row) for row in recalls]

    return hook


def valid_table(stream, units, campaign, protocol, w1):
    """Ngày phủ tại tau_end của một ô, dạng VALID_COLUMNS (như w1_valid_days.csv)."""
    vd = w1["valid_day"]
    found = w1_day_units(stream, units, vd["min_io"], vd["min_ctrl"], MARK)
    return found.assign(campaign=campaign, protocol=protocol, role=rw.role_of(w1, campaign), day=found["day"].map(rw.day_text), tau_end=found["tau"].map(format_tau), floor=f1_floor(found["n_io"], found["n_ctrl"]))[rw.VALID_COLUMNS]


def day_counts(valid, k_c):
    ok = valid.loc[valid["valid"].astype(bool)]
    return [len(valid), len(ok), int(ok["episode"].nunique()), int(k_c)]


def pair_store_of(cfgs):
    """Cách lưu cặp của mọi phần B1 trên dữ liệu thật (common.pair_store.real)."""
    return cfgs["ext"]["common"]["pair_store"]["real"]


def identity_of(variant, campaign, protocol, kind, state, cfgs):
    experiment = experiment_of(variant)
    return dict(experiment=cfgs[experiment]["experiment"], kind=kind, variant=variant, campaign=campaign, protocol=protocol, extras=kind == "run", official=kind == "run", pair_store=pair_store_of(cfgs), commit=state["commit"], config_sha256=wx.config_hashes(PATHS[f"w1_{experiment}_config"], EXTRA_CONFIGS))


def part_dir(work_dir, kind, variant, campaign, protocol):
    return Path(work_dir) / f"{'G1_' if kind == 'gate' else ''}{variant}__{campaign}__{protocol}"


def b2_setup(cfgs):
    setup = run_b2.load_setup()
    keep = [*grid_of(setup["cfg"]), run_b2.nofilter_id(setup["cfg"])]
    specs = {name: dict(spec, clusterings=("leiden",)) for name, spec in run_b2.config_specs(setup["cfg"]).items() if name in keep}
    return setup, specs


def grid_of(b2):
    return b2["sv_decisions"]["b2_loco"]["params"]["pools"]["B2_LOCO"]


def b2_units(valid):
    rows = valid.loc[valid["valid"].astype(bool)].sort_values(["episode", "day"])
    return [dict(campaign=row["campaign"], protocol=row["protocol"], mode="W1", role=row["role"], episode=int(row["episode"]), day=row["day"], q=np.nan, tau=row["tau_end"], tau_ts=None, n_io=int(row["n_io"]), n_ctrl=int(row["n_ctrl"])) for row in rows.to_dict("records")]


def b2_flags(stream, units, setup, specs):
    """Số tài khoản bị gắn cờ của mọi cấu hình trên mọi ngày hợp lệ (không dùng nhãn), để xác định ô áp dụng trước khi tính chỉ số."""
    flags = []
    for unit in units:
        history, current, t0, days = run_b2.cut_unit(stream, unit, setup["cfg"])
        built = run_b2.unit_networks(history, t0, days, specs)
        flags += run_b2.flag_rows(unit, built, specs, set(history["accountid"].astype(str)), set(current["accountid"].astype(str)))
    return pd.DataFrame(flags, columns=run_b2.FLAG_COLUMNS)


def b2_day(stream, unit, setup, specs, applicability):
    history, current, t0, days = run_b2.cut_unit(stream, unit, setup["cfg"])
    nets = run_b2.unit_networks(history, t0, days, specs)["nets"]
    return run_b2.score_unit(unit, history, current, nets, applicability, specs, setup["seeds"], setup["null"])


def run_b2_part(store, stream, valid, k_c, cfgs):
    """B2 dưới W1 của một chiến dịch mới × giao thức: 8 cấu hình của lưới và coRT_nofilter, Leiden 42–44, null cấp ngày và cấp đợt."""
    setup, specs = b2_setup(cfgs)
    units = b2_units(valid)
    na = run_b2.na_cells(b2_flags(stream, units, setup, specs), specs, k_c)
    applicability = {row["config"]: (bool(row["applicable"]), row["na_reason"]) for row in na.to_dict("records")}
    store.run["info"]["b2_na_cells"] = na.to_dict("records")
    nf = setup["null"]
    plan = {}
    for unit in units:
        plan.setdefault(unit["episode"], []).append(unit)
    for episode, items in plan.items():
        if ("b2", str(episode)) in store.done:
            continue
        clock, rows, nulls, collected = perf_counter(), [], [], {}
        for unit in items:
            found, vectors = b2_day(stream, unit, setup, specs, applicability)
            rows += found
            nulls += run_b2.null_rows_unit(found, nf["n_perm"], nf["seed"])
            for key, pair in vectors.items():
                collected.setdefault(key, []).append(pair)
        nulls += run_b2.episode_null_rows(items[0], collected, nf)
        store.add("b2", episode, dict(b2_per_unit=rows, b2_null_g=nulls), perf_counter() - clock)
        print(f"[{store.dir.name}] B2 đợt {episode}: {len(items)} ngày hợp lệ, {perf_counter() - clock:.1f}s", flush=True)


def run_b1_part(store, variant, campaign, protocol, data, valid, w1, t7, common, with_extras, is_new=False):
    """B1, B0, TRIV theo từng đợt; biến thể qua cổng G5 rồi bỏ B0, TRIV trước khi ghi. valid_days chỉ ghi cho chiến dịch mới; chiến dịch cũ đã có w1_valid_days.csv."""
    stream, tolerance = data["streams"][protocol], common["gates"]["tolerance"]
    episodes = list(data["units"].groupby("episode", sort=True))
    for index, (episode, days) in enumerate(episodes, 1):
        if ("b1", str(int(episode))) in store.done:
            continue
        rows = dict(b1_score=[], recall=[])
        hook = extras_hook(rows, variant, data["streams"]["GOC"], w1, common) if with_extras else None
        clock = perf_counter()
        day_rows, nulls, episode_rows, _ = rw.run_episode(stream, days, campaign, protocol, MARK, w1, t7, hook, pair_store=common["pair_store"]["real"])
        if variant != FULL:
            found = gate_drop(day_rows, nulls, episode_rows, campaign, protocol, int(episode), tolerance)
            if not all(item["passed"] for item in found.values()):
                store.save(gates=dict(G5=dict(passed=False, episode=int(episode), tables=found)))
                raise SystemExit(f"Cổng G5 trượt ở {store.dir.name} đợt {int(episode)}: {found}. DỪNG.")
            seen = store.run["info"].setdefault("g5_max_diff", dict.fromkeys(found, 0.0))
            seen.update({name: max(seen[name], item["max_diff"]) for name, item in found.items()})
            day_rows, nulls, episode_rows = (without_gate_rows(rows_) for rows_ in (day_rows, nulls, episode_rows))
        tag = lambda items: [dict(row, variant=variant) for row in items]  # noqa: E731
        found = valid.loc[valid["episode"].eq(int(episode))].to_dict("records")
        store.add("b1", episode, dict(per_day=tag(day_rows), null_g=tag(nulls), per_episode=tag(episode_rows), valid_days=found if is_new else [], **rows), perf_counter() - clock)
        n_ok = sum(bool(row["valid"]) for row in found)
        print(f"[{store.dir.name}] đợt {int(episode)} ({index}/{len(episodes)}): {len(days)} ngày, {n_ok} hợp lệ, {perf_counter() - clock:.1f}s", flush=True)


def finish_gates(store, variant, campaign, protocol, kind, valid, k_c, cfgs, tolerance):
    """Cổng của phần khi đã xong: G1/G4 (full, chiến dịch cũ), G3 (chiến dịch mới), G5 (biến thể; mọi đợt đã qua trước khi ghi)."""
    if variant != FULL:
        seen = store.run["info"].get("g5_max_diff", {})
        return dict(G5=dict(passed=True, tables={name: dict(passed=True, n_rows=len(frame), max_diff=seen.get(name, 0.0), failed={}) for name, frame in drop_reference(campaign, protocol).items()}))
    if campaign in new_campaigns(cfgs):
        return dict(G3=gate_days(valid, campaign, k_c, cfgs))
    found = gate_full({name: store.read(name) for name in ("per_day", "null_g", "per_episode")}, campaign, protocol, tolerance)
    name = "G1" if kind == "gate" else "G4"
    return {name: dict(passed=all(item["passed"] for item in found.values()), tables=found)}


def gate_days(valid, campaign, k_c, cfgs):
    counts, expected = day_counts(valid, k_c[campaign]), cfgs["ext"]["expected_days"][campaign]
    return dict(passed=counts == expected, counts=counts, expected=expected)


def run_part(work_dir, kind, variant, campaign, protocol, data, base, cfgs, state, environment=None):
    w1, t7 = variant_setup(variant, base["w1"], base["t7"], cfgs)
    common = common_of(cfgs)
    store = wx.PartStore(part_dir(work_dir, kind, variant, campaign, protocol), tables_of(cfgs), identity_of(variant, campaign, protocol, kind, state, cfgs), environment)
    if store.run["complete"]:
        if not store.run["gates"] or wx.gate_failures(store.run["gates"]):
            raise SystemExit(f"[{store.dir.name}] đã chạy xong nhưng cổng TRƯỢT: {wx.gate_failures(store.run['gates'])}. DỪNG.")
        print(f"[{store.dir.name}] đã xong, bỏ qua.", flush=True)
        return store
    valid = valid_table(data["streams"][protocol], data["units"], campaign, protocol, w1)
    is_new = campaign in new_campaigns(cfgs)
    if is_new and not gate_days(valid, campaign, base["k_c"], cfgs)["passed"]:
        raise SystemExit(f"Cổng G3 trượt ở {store.dir.name}: {gate_days(valid, campaign, base['k_c'], cfgs)}. DỪNG.")
    run_b1_part(store, variant, campaign, protocol, data, valid, w1, t7, common, kind == "run", is_new)
    if is_new:
        store.run["info"]["repost_source"] = data["source"]
        run_b2_part(store, data["streams"][protocol], valid, base["k_c"], cfgs)
    gates = finish_gates(store, variant, campaign, protocol, kind, valid, base["k_c"], cfgs, common["gates"]["tolerance"])
    store.save(gates=gates, complete=True)
    print(f"[{store.dir.name}] xong; cổng: {', '.join(f'{name} ' + ('đạt' if gate['passed'] else 'TRƯỢT') for name, gate in gates.items())}; {store.run['seconds']}; RAM đỉnh {store.run['peak_rss_mb']} MB", flush=True)
    if wx.gate_failures(gates):
        raise SystemExit(f"Cổng trượt ở {store.dir.name}: {gates}. DỪNG.")
    return store


# --- G1, G4 trên cả tám phần ---
def gate_status(work_dir, kind, cfgs, state):
    """(danh sách thiếu hoặc chưa đạt, tổng số dòng từng bảng, các môi trường khác nhau) của tám phần full × chiến dịch cũ × giao thức."""
    missing, rows, environments = [], {}, []
    name = "G1" if kind == "gate" else "G4"
    for campaign in cfgs["ext"]["campaigns"]["gate"]:
        for protocol in PROTOCOLS:
            path = part_dir(work_dir, kind, FULL, campaign, protocol)
            run = wx.read_json(path / "run.json") if (path / "run.json").is_file() else {}
            identity = identity_of(FULL, campaign, protocol, kind, state, cfgs)
            if not run.get("complete") or not run["gates"].get(name, {}).get("passed") or any(run.get(key) != value for key, value in identity.items()):
                missing.append(path.name)
                continue
            for table, found in run["gates"][name]["tables"].items():
                rows[table] = rows.get(table, 0) + found["n_rows"]
            if run.get("environment") not in environments:
                environments.append(run.get("environment"))
    return missing, rows, environments


def require_full(work_dir, kind, cfgs, state, environment=None):
    """Tám phần full đạt cổng trong cùng một môi trường; environment (khi run) phải là môi trường đó. Trả (số dòng, môi trường)."""
    missing, rows, environments = gate_status(work_dir, kind, cfgs, state)
    if missing:
        raise SystemExit(f"TỪ CHỐI: cổng {'G1' if kind == 'gate' else 'G4'} chưa đạt đủ tám phần, còn {missing}.")
    expected = list(cfgs["ext"]["gates"]["G1"]["rows"].values())
    if [rows["per_day"], rows["per_episode"], rows["null_g"]] != expected:
        raise SystemExit(f"TỪ CHỐI: số dòng cổng {rows} khác config {expected}.")
    if len(environments) != 1 or not environments[0]:
        raise SystemExit("TỪ CHỐI: tám phần full không cùng một môi trường.")
    if environment is not None and environments[0] != environment:
        raise SystemExit("TỪ CHỐI: tám phần full chạy trong môi trường khác môi trường hiện tại.")
    return rows, environments[0]


# --- Lệnh con ---
def cmd_count(args, base, cfgs):
    w1, _ = variant_setup(FULL, base["w1"], base["t7"], cfgs)
    names = args.campaign or new_campaigns(cfgs)
    table = rw.count_units(w1, base["t7"], base["data_paths"], base["k_c"], names)
    rows, failed = [], []
    for (campaign, protocol), part in table.groupby(["campaign", "protocol"], sort=False):
        gate = gate_days(part, campaign, base["k_c"], cfgs)
        rows.append(dict(zip(["chiến dịch", "giao thức", *cfgs["ext"]["expected_days"]["columns"], "khớp config"], [campaign, protocol, *gate["counts"], gate["passed"]])))
        failed += [] if gate["passed"] else [f"{campaign} {protocol}"]
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    if failed:
        raise SystemExit(f"Cổng G3 trượt: {failed}. DỪNG.")
    print("G3: ĐẠT (tập ngày hợp lệ GOC = VC).", flush=True)


def spread(seconds, n):
    """Thời gian khi chia các phần cho n tiến trình (phần dài xếp trước)."""
    loads = [0.0] * n
    for value in sorted(seconds, reverse=True):
        loads[loads.index(min(loads))] += value
    return max(loads)


def cmd_estimate(args, base, cfgs):
    """Giờ dự kiến từ các ngày mẫu ở phân vị 0; 50; 90; 100 theo số dòng. Chỉ in giây và số dòng."""
    plan = [(FULL, name) for name in new_campaigns(cfgs)] + [(variant, name) for variant in ("drop_hashtag", "goc") for name in cfgs["ext"]["campaigns"]["gate"]]
    plan = [item for item in plan if (not args.variant or item[0] in args.variant) and (not args.campaign or item[1] in args.campaign)]
    common, points, cells = common_of(cfgs), [], []
    setup, specs = b2_setup(cfgs)
    for campaign in dict.fromkeys(name for _, name in plan):
        clock = perf_counter()
        data = load_data(campaign, base, cfgs)
        print(f"[{campaign}] nạp dữ liệu {perf_counter() - clock:.1f}s", flush=True)
        for variant in [item[0] for item in plan if item[1] == campaign]:
            w1, t7 = variant_setup(variant, base["w1"], base["t7"], cfgs)
            for protocol in args.protocol or PROTOCOLS:
                stream = data["streams"][protocol]
                valid = valid_table(stream, data["units"], campaign, protocol, w1)
                size = valid["io_actions"] + valid["ctrl_actions"]
                ok = valid.assign(x=size).loc[valid["valid"].astype(bool)].sort_values("x", kind="stable").reset_index(drop=True)
                picks = sorted({int(round(p * (len(ok) - 1))) for p in args.sample_quantiles})
                hook = extras_hook(dict(b1_score=[], recall=[]), variant, data["streams"]["GOC"], w1, common)
                kinds = ["b1", "b2"] if variant == FULL else ["b1"]
                cells += [dict(variant=variant if kind == "b1" else "B2", campaign=campaign, protocol=protocol, x=ok["x"].to_numpy()) for kind in kinds]
                for unit in ok.iloc[picks].to_dict("records"):
                    clock = perf_counter()
                    rw.run_day(stream, dict(unit, day=pd.Timestamp(unit["day"], tz="UTC")), campaign, protocol, MARK, w1, t7, hook, pair_store=pair_store_of(cfgs))
                    points.append(dict(variant=variant, x=unit["x"], s=perf_counter() - clock))
                    print(f"[{variant} {campaign} {protocol}] x={unit['x']} dòng: {points[-1]['s']:.2f}s", flush=True)
                    if variant == FULL:
                        item = b2_units(pd.DataFrame([unit]))[0]
                        clock = perf_counter()
                        b2_flags(stream, [item], setup, specs)
                        b2_day(stream, item, setup, specs, {name: (True, "") for name in specs})
                        points.append(dict(variant="B2", x=unit["x"], s=perf_counter() - clock))
                        print(f"[B2 {campaign} {protocol}] x={unit['x']} dòng: {points[-1]['s']:.2f}s", flush=True)
        del data
    points, rows = pd.DataFrame(points), []
    for cell in cells:
        part = points.loc[points["variant"].eq(cell["variant"])]
        if part["x"].nunique() < 2:
            continue
        fit = runtime_fit(part["x"], part["s"])
        seconds = float(np.exp(fit["a"] + fit["b"] * np.log(cell["x"].astype(float))).sum())
        rows.append(dict(variant=cell["variant"], campaign=cell["campaign"], protocol=cell["protocol"], n_valid_days=len(cell["x"]), seconds=round(seconds, 1)))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False), flush=True)
    for variant, part in table.groupby("variant", sort=False):
        print(f"{variant}: {part['seconds'].sum() / 3600:.2f} giờ với 1 tiến trình, {spread(part['seconds'], 4) / 3600:.2f} giờ với 4 tiến trình.", flush=True)
    print(f"RAM đỉnh {peak_memory_mb()} MB.", flush=True)


def work_dirs_of(args):
    if not args.work_dir:
        raise SystemExit("Cần --work-dir (ngoài reports/).")
    found = [Path(item).resolve() for item in (args.work_dir if isinstance(args.work_dir, list) else [args.work_dir])]
    if any(out == ROOT or ROOT / "reports" in [out, *out.parents] for out in found):
        raise SystemExit("--work-dir phải nằm ngoài reports/ của repo.")
    if len(set(found)) != len(found):
        raise SystemExit("--work-dir có thư mục lặp lại.")
    return found


def work_dir_of(args):
    found = work_dirs_of(args)
    if len(found) != 1:
        raise SystemExit("Lệnh này chỉ nhận một --work-dir; chỉ merge --experiment drop nhận nhiều thư mục.")
    return found[0]


def cmd_parts(args, base, cfgs, kind):
    environment = wx.environment(wx.machine_label(cfgs["ext"]["common"]["gates"]["machine"]))
    work_dir, state = work_dir_of(args), wx.code_state()
    if kind == "gate":
        wx.check_clean(state)
        variants = [FULL]
    else:
        variants = args.variant or [FULL]
        for variant in variants:
            wx.check_official(state, cfgs[experiment_of(variant)]["tag"])
    gate_names = cfgs["ext"]["campaigns"]["gate"]
    plan = []
    for variant in variants:
        names = args.campaign or (gate_names if kind == "gate" else campaigns_for(variant, cfgs))
        unknown = set(names) - set(gate_names if kind == "gate" else campaigns_for(variant, cfgs))
        if unknown:
            raise SystemExit(f"Chiến dịch không thuộc {variant}: {sorted(unknown)}.")
        plan += [(variant, name) for name in names]
    if any(variant != FULL or name not in gate_names for variant, name in plan):
        require_full(work_dir, "run", cfgs, state, environment)
        triv_choice(cfgs, base["w1"])
        b2_orders(cfgs)
    for campaign in dict.fromkeys(name for _, name in plan):
        data = load_data(campaign, base, cfgs)
        for variant in [item[0] for item in plan if item[1] == campaign]:
            for protocol in args.protocol or PROTOCOLS:
                run_part(work_dir, kind, variant, campaign, protocol, data, base, cfgs, state, environment)
        del data
    if kind == "gate":
        missing, *_ = gate_status(work_dir, "gate", cfgs, state)
        print(f"G1: còn thiếu {missing}." if missing else f"G1: ĐẠT đủ tám phần, {require_full(work_dir, 'gate', cfgs, state, environment)[0]}.", flush=True)


def previous_rows(path, columns, variants, new):
    """Kết quả đã merge trước đó phải còn nguyên trong bản mới (drop_hashtag merge trước các biến thể khác)."""
    old = wx.read_rows(path, columns)
    if len(old) and (not set(old["variant"]) <= set(variants) or not new.loc[new["variant"].isin(set(old["variant"]))].reset_index(drop=True).equals(old)):
        raise SystemExit(f"TỪ CHỐI merge: {Path(path).name} đã có, khác bản mới.")


def output_dir_of(args, cfg):
    """--output-dir (ví dụ reports/ của repo chính khi chạy từ worktree), mặc định theo configs/paths.json; tên thư mục phải đúng tên trong config."""
    default = ROOT / PATHS[cfg["outputs"]["dir_key"]]
    out = Path(args.output_dir).resolve() if args.output_dir else default
    if out.name != default.name:
        raise SystemExit(f"Thư mục kết quả phải tên {default.name}.")
    return out


def gate_log(runs):
    return {part_name(run): run["gates"] for run in runs}


def variant_home(work_dirs, variant, cfgs):
    """Thư mục làm việc chứa biến thể: phải đúng một thư mục."""
    homes = [work for work in work_dirs if any(part_dir(work, "run", variant, campaign, protocol).is_dir() for campaign in campaigns_for(variant, cfgs) for protocol in PROTOCOLS)]
    if len(homes) != 1:
        raise SystemExit(f"TỪ CHỐI merge: {variant} {'có ở nhiều thư mục làm việc' if homes else 'không có trong thư mục làm việc nào'}.")
    return homes[0]


def machines_of(found, full):
    """found: [(thư mục, run.json của phần)]; full: {thư mục: môi trường của tám phần full}. Trả {nhãn máy: môi trường}; mỗi phần phải cùng môi trường với full của thư mục đó."""
    wrong = [part_name(run) for work, run in found if run.get("environment") != full[work]]
    if wrong:
        raise SystemExit(f"TỪ CHỐI merge: {wrong} khác môi trường với bản full cùng thư mục.")
    out = {}
    for environment in full.values():
        if out.setdefault(environment["machine"], environment) != environment:
            raise SystemExit(f"TỪ CHỐI merge: nhãn {environment['machine']} có hai môi trường khác nhau.")
    return out


def cmd_merge(args, cfgs):
    experiment, state = args.experiment, wx.code_state()
    work_dirs = work_dirs_of(args) if experiment == "drop" else [work_dir_of(args)]
    label = wx.machine_label(cfgs["ext"]["common"]["gates"]["machine"], required=False)
    cfg = cfgs[experiment]
    wx.check_official(state, cfg["tag"])
    out_dir = output_dir_of(args, cfg)
    variants = [FULL] if experiment == "ext" else [name for name in cfg["run_order"] if name in (args.variant or cfg["run_order"])]
    schema = {name: columns for name, (_, columns) in tables_of(cfgs).items()}
    homes = {variant: work_dirs[0] if experiment == "ext" else variant_home(work_dirs, variant, cfgs) for variant in variants}
    full = {work: require_full(work, "run", cfgs, state) for work in dict.fromkeys(homes.values())}
    directories = [part_dir(homes[variant], "run", variant, campaign, protocol) for variant in variants for campaign in campaigns_for(variant, cfgs) for protocol in PROTOCOLS]
    identity = {key: identity_of(variants[0], "", "", "run", state, cfgs)[key] for key in ("experiment", "kind", "official", "pair_store", "commit", "config_sha256")}
    frames, runs = wx.merge_parts(directories, schema, MERGE_KEYS, identity)
    machines = machines_of(list(zip([directory.parent for directory in directories], runs, strict=True)), {work: environment for work, (_, environment) in full.items()})
    fresh = new_campaigns(cfgs)
    if experiment == "ext":
        frames.update({name: frames[name].loc[frames[name]["campaign" if name != "null_g" else "scenario"].isin(fresh)].reset_index(drop=True) for name in ("per_day", "null_g", "per_episode")})
        found, want = {name: len(frames[name]) for name in ("per_day", "null_g", "b2_per_unit")}, {name: cfg["expected_rows"][name] for name in ("per_day", "null_g", "b2_per_unit")}
        found["per_episode"], want["per_episode"] = len(frames["per_episode"]), cfg["expected_rows"]["per_episode_seed"]
        for name in ("b1_score", "recall"):
            is_new = frames[name]["campaign"].isin(fresh)
            found.update({f"{name} new": int(is_new.sum()), f"{name} old": int((~is_new).sum())})
            want.update({f"{name} {key}": cfg["expected_rows"][name][key] for key in ("new", "old")})
        names = ["valid_days", "per_day", "null_g", "per_episode", "b1_score", "recall", "b2_per_unit", "b2_null_g"]
    else:
        names = ["per_day", "null_g", "per_episode", "b1_score", "recall"]
        found = {name: len(frames[name]) for name in names}
        want = {name: len(variants) * cfg["expected_rows_per_variant"]["per_episode_seed" if name == "per_episode" else name] for name in names}
    wx.check_counts(found, want)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("per_day", "null_g"):
        previous_rows(out_dir / cfg["outputs"][name], schema[name], variants, frames[name])
    for name in names:
        wx.write_rows(out_dir / cfg["outputs"][name], frames[name], schema[name])
    info = {f"{run['campaign']} {run['protocol']}": run["info"] for run in runs if run["campaign"] in fresh}
    if experiment == "ext":
        cells = [row for item in info.values() for row in item["b2_na_cells"]]
        wx.write_rows(out_dir / cfg["outputs"]["b2_na_cells"], pd.DataFrame(cells), run_b2.NA_COLUMNS)
    before = next((rows for missing, rows, _ in (gate_status(work, "gate", cfgs, state) for work in work_dirs) if not missing), None)
    payload = dict(experiment=cfg["experiment"], review=cfg["review"], tag=cfg["tag"], **state, pair_store=identity["pair_store"], config_sha256=identity["config_sha256"], machines=machines, part_machine={part_name(run): run["environment"]["machine"] for run in runs}, merge_environment=wx.environment(label), g4_by_machine={environment["machine"]: dict(passed=True, n_rows=rows) for rows, environment in full.values()}, variants=variants, args=wx.clean_args(args), merged_utc=wx.now(), n_rows=found, gates=gate_log(runs), g1_before_tag=dict(passed=True, n_rows=before) if before else "không có đủ trong thư mục làm việc", seconds={part_name(run): run["seconds"] for run in runs}, peak_rss_mb={part_name(run): run["peak_rss_mb"] for run in runs}, repost_source={name: item["repost_source"] for name, item in info.items()}, deviations=cfg.get("deviations", []), outputs=cfg["outputs"])
    wx.write_json(out_dir / cfg["outputs"]["run"], payload)
    print(f"Đã ghép {len(runs)} phần vào {out_dir.name}: {found}.", flush=True)


def part_name(run):
    return f"{run['variant']}__{run['campaign']}__{run['protocol']}"


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["count", "estimate", "gate", "run", "merge"])
    parser.add_argument("--variant", nargs="+", default=None, help="full, drop_hashtag, drop_retweet, drop_mention, drop_url, goc (mặc định full).")
    parser.add_argument("--campaign", nargs="+", default=None)
    parser.add_argument("--protocol", nargs="+", choices=PROTOCOLS, default=None)
    parser.add_argument("--work-dir", nargs="+", default=None, help="Thư mục chứa các phần, ngoài reports/. merge --experiment drop nhận nhiều thư mục (mỗi máy một thư mục).")
    parser.add_argument("--experiment", choices=["ext", "drop"], default=None, help="merge: thí nghiệm cần ghép.")
    parser.add_argument("--output-dir", default=None, help="merge: thư mục kết quả (mặc định theo configs/paths.json).")
    parser.add_argument("--sample-quantiles", nargs="+", type=float, default=[0.0, 0.5, 0.9, 1.0], help="estimate: phân vị số dòng của ngày mẫu.")
    args = parser.parse_args(argv)
    if args.command == "merge" and args.experiment is None:
        raise SystemExit("merge cần --experiment.")
    return args


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        if hasattr(console, "reconfigure"):
            console.reconfigure(encoding="utf-8")
    args, cfgs = parse_args(argv), load_cfgs()
    unknown = set(args.variant or ()) - set(variants_of(cfgs))
    if unknown:
        raise SystemExit(f"Biến thể lạ: {sorted(unknown)}.")
    if args.command == "merge":
        cmd_merge(args, cfgs)
        return
    base = load_base()
    rw.check_kc(base["data_paths"], base["k_c"], campaigns_for(FULL, cfgs), base["t7"]["control_min"])
    if args.command == "count":
        cmd_count(args, base, cfgs)
    elif args.command == "estimate":
        cmd_estimate(args, base, cfgs)
    else:
        cmd_parts(args, base, cfgs, args.command)


if __name__ == "__main__":
    main()
