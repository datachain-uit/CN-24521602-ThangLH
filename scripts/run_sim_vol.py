"""SIM-vol (configs/sim_vol.json): 3 kiểu chọn control × 3 tỷ lệ hoạt động của IO trên DS2-v2, dưới W1 không ghép và W1-VM (ghép khối lượng, 5 seed lấy mẫu). Dùng lại run_w1_sim.run_unit.

Lệnh con:
- gate (G7, G8): chạy lại các ô cũ rồi so với reports/W1 và reports/W1_sim_ext; phải đạt trước run.
- estimate: một data seed phát triển (ngoài danh sách chính thức) cho mỗi thế giới; chỉ in số dòng và giây.
- run: lượt chính thức (cần require_official()). --cell chia tiến trình.
- merge: kiểm đủ đơn vị, ghi vào thư mục kết quả rồi tổng hợp (summarize_gd2).
Mỗi thế giới (kịch bản × shape × tỷ lệ) là một thư mục phần trong --work-dir, chạy tiếp theo data seed (cột episode của phần = data seed, bỏ khi merge). Phân hoạch, accountid chỉ giữ trong bộ nhớ.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import run_w1_sim as rs, summarize_gd2 as sg  # noqa: E402
from scripts.run_t13 import load_config as load_t13, world_jobs  # noqa: E402
from scripts.run_w1_ext import output_dir_of, work_dir_of  # noqa: E402
from src.eval import w1_extras as wx  # noqa: E402
from src.eval.volume_match import matched_stream  # noqa: E402
from src.eval.w1 import load_w1_config  # noqa: E402
from src.simulation.synthetic_v2 import world_background  # noqa: E402

PATHS = rs.PATHS
CONFIG_KEY = "sim_vol_config"
# config_hashes chỉ theo tham chiếu một bước; khối common dẫn tiếp qua w1_ext.json nên liệt kê đủ ở đây.
EXTRA_CONFIGS = ("configs/w1.json", "configs/w1_vm.json", "configs/w1_ext.json", "configs/t13.json", "configs/t7.json", "configs/qt20.json", "configs/nh23.json", "configs/paths.json")
STAGE = "sim"
DEV_SEED = 1
TAG_COLUMNS = ["protocol", "sampling_seed", "io_ratio", "n_coord"]
PER_SEED_COLUMNS = [*TAG_COLUMNS, *rs.PER_SEED_COLUMNS]
NULL_COLUMNS = [*TAG_COLUMNS, "gamma_shape", *rs.NULL_COLUMNS_DAY]
WORLD_KEYS = ["scenario", "gamma_shape", "io_ratio", "n_coord", "mode", "data_seed"]
META_COLUMNS = ["n_world_actions", "n_coord_actions", "raised_share_coord_days", "raised_share_all_coord_days", "added_action_share"]
INFO_COLUMNS = ["fill_share", "n_ctrl_unique", "n_ctrl_needed"]
WORLD_COLUMNS = [*WORLD_KEYS, *META_COLUMNS, *INFO_COLUMNS]
SCHEMA = dict(per_seed=PER_SEED_COLUMNS, null_g=NULL_COLUMNS, world=WORLD_COLUMNS)
TABLES = {name: (STAGE, ["episode", *columns]) for name, columns in SCHEMA.items()}
UNIT_KEYS = ["protocol", "sampling_seed", "gamma_shape", "io_ratio", "n_coord", *rs.UNIT]
MERGE_KEYS = dict(per_seed=[*UNIT_KEYS, "method", "leiden_seed"], null_g=[*UNIT_KEYS, "method", "leiden_seed"], world=WORLD_KEYS)
ROWS_VALID, ROWS_INVALID, NULLS_VALID = 23, 15, 9


def load_cfg():
    return wx.resolve_refs(wx.read_json(ROOT / PATHS[CONFIG_KEY]))


# --- Thế giới và đơn vị ---
def worlds(cfg):
    """12 thế giới của lưới."""
    return [dict(run, io_ratio=float(ratio), modes=list(cfg["modes"])) for run in cfg["runs"] for ratio in cfg["io_activity_ratios"]]


def gate_worlds(cfg):
    """Thế giới của G7 (sim0, 6 tài khoản nhãn IO, ngày 6) và G8 (sim1, sim2, ngày 1): shape 2, tỷ lệ 1, hai kiểu control đã có kết quả."""
    days = {run["scenario"]: run["window_day_index"] for run in cfg["runs"]}
    make = lambda scenario: dict(scenario=scenario, gamma_shape=2.0, n_coord=6, window_day_index=days[scenario], io_ratio=1.0, modes=list(cfg["same_as"]))  # noqa: E731
    return dict(G7=[make("sim0")], G8=[make("sim1"), make("sim2")])


def world_name(world):
    return f"{world['scenario']}_s{world['gamma_shape']:g}_io{world['io_ratio']:g}"


def world_config(world, cfg, t13):
    """Bản sao configs/t13.json với mode của SIM-vol và ba khóa ghi đè của world."""
    out = copy.deepcopy(t13)
    out["world"].update(gamma_shape=float(world["gamma_shape"]), n_coord=int(world["n_coord"]), io_activity_ratio=float(world["io_ratio"]))
    out.update(modes={name: cfg["modes"][name] for name in world["modes"]}, clean_sample_from=cfg["clean_sample_from"])
    return out


def run_world(world, data_seed, cfg, w1, t13, sampling_seeds):
    """Mọi đơn vị của một thế giới × data seed: W1 không ghép rồi W1-VM theo từng seed lấy mẫu. Trả {bảng: dòng}, đã kèm cột episode = data seed."""
    t = world_config(world, cfg, t13)
    wcfg, shape, sim = t["world"], float(world["gamma_shape"]), int(world["scenario"][3:])
    mean, min_each = float(wcfg["mean_actions_per_day"]), cfg["protocols"][sg.VM_PROTOCOL]["min_each"]
    _, meta, jobs = world_jobs(data_seed, sim, shape, wcfg, t, world_background(data_seed, shape, wcfg))
    rows = dict(per_seed=[], null_g=[], world=[])
    for mode in world["modes"]:
        base = dict(episode=int(data_seed), io_ratio=float(world["io_ratio"]), n_coord=int(world["n_coord"]))
        spec = (mode, world["scenario"], mode, cfg["p1_methods"], world["window_day_index"])
        for protocol, sampling in [(sg.W1_PROTOCOL, np.nan), *((sg.VM_PROTOCOL, seed) for seed in sampling_seeds)]:
            match = None if protocol == sg.W1_PROTOCOL else lambda stream_d, seed=sampling: matched_stream(stream_d, seed, min_each, (int(data_seed),))
            per_seed, nulls, _ = rs.run_unit(spec, jobs, data_seed, w1, t, mean, None, rs.NULL_COLUMNS_DAY, day_match=match)
            tag = dict(base, protocol=protocol, sampling_seed=sampling)
            rows["per_seed"] += [dict(tag, **row) for row in per_seed]
            rows["null_g"] += [dict(tag, gamma_shape=shape, **row) for row in nulls]
        info = jobs[mode][1]
        rows["world"].append(dict(base, scenario=world["scenario"], gamma_shape=shape, mode=mode, data_seed=int(data_seed), **{key: meta[key] for key in META_COLUMNS}, **{key: info[key] for key in INFO_COLUMNS}))
    return rows


def run_cell(directory, worlds_, seeds, cfg, w1, t13, identity, environment, sampling_seeds, progress=print):
    """Một thư mục phần, chạy tiếp theo data seed."""
    store = wx.PartStore(directory, TABLES, identity, environment)
    if store.run["complete"]:
        progress(f"[{store.dir.name}] đã xong, bỏ qua.")
        return store
    for data_seed in seeds:
        if (STAGE, str(int(data_seed))) in store.done:
            continue
        clock, rows = perf_counter(), {name: [] for name in TABLES}
        for world in worlds_:
            for name, found in run_world(world, data_seed, cfg, w1, t13, sampling_seeds).items():
                rows[name] += found
        store.add(STAGE, data_seed, rows, perf_counter() - clock)
        progress(f"[{store.dir.name}] data seed {data_seed}: {len(rows['per_seed'])} dòng, {perf_counter() - clock:.1f}s")
    found = part_gate(store.read("per_seed"), store.read("null_g"), store.read("world"), worlds_, seeds, sampling_seeds)
    store.save(gates=dict(rows=found), complete=True)
    return store


def part_gate(per, null, world, worlds_, seeds, sampling_seeds):
    """Đủ mọi đơn vị và đúng số dòng theo số đơn vị hợp lệ."""
    units = per.drop_duplicates(UNIT_KEYS)
    n_units = sum(len(item["modes"]) for item in worlds_) * len(seeds) * (1 + len(sampling_seeds))
    n_valid = int(units["eligible"].eq("True").sum())
    want = dict(units=n_units, per_seed=ROWS_VALID * n_valid + ROWS_INVALID * (n_units - n_valid), null_g=NULLS_VALID * n_valid, world=n_units // (1 + len(sampling_seeds)))
    have = dict(units=len(units), per_seed=len(per), null_g=len(null), world=len(world))
    return dict(passed=have == want, rows=have, expected=want)


# --- Nhận dạng phần ---
def config_hashes():
    return wx.config_hashes(PATHS[CONFIG_KEY], EXTRA_CONFIGS)


def identity_of(kind, part, state, cfg):
    if cfg["common"]["pair_store"] != "edges":
        raise SystemExit("Mô phỏng chỉ chạy với pair_store = edges.")
    return dict(experiment=cfg["experiment"], kind=kind, part=part, official=kind == "run", pair_store=cfg["common"]["pair_store"], commit=state["commit"], config_sha256=config_hashes())


def current_environment(cfg):
    return wx.environment(wx.machine_label(cfg["common"]["machine"]))


# --- Cổng G7, G8 ---
def gate_reference(cfg, name):
    """Dòng đối chiếu của G7 hoặc G8 trong CSV đã commit, đổi tên mode theo same_as."""
    names = {old: new for new, old in cfg["same_as"].items()}
    frame = wx.read_rows(ROOT / cfg["gates"][name]["reference"], rs.PER_SEED_COLUMNS)
    keep = frame["mode"].isin(names) & frame["p1_methods"].eq(cfg["p1_methods"])
    wanted = pd.concat([frame.loc[keep & frame["scenario"].eq(world["scenario"]) & frame["window_day_index"].eq(str(world["window_day_index"]))] for world in gate_worlds(cfg)[name]])
    return wanted.assign(mode=wanted["mode"].map(names))


def gate_result(per, reference, units, cfg):
    columns = [column for column in rs.PER_SEED_COLUMNS if column not in cfg["common"]["time_columns"]]
    found = wx.gate_compare(per[rs.PER_SEED_COLUMNS], reference, [*rs.UNIT, "method", "leiden_seed"], columns, cfg["common"]["tolerance"])
    n_units = len(reference.drop_duplicates(rs.UNIT))
    return dict(found, n_units=n_units, passed=found["passed"] and n_units == units)


def gate_dir(work_dir, name):
    return Path(work_dir) / f"gate__{name}"


def cmd_gate(args, cfg, w1, t13):
    state, environment, work_dir = wx.code_state(), current_environment(cfg), work_dir_of(args)
    wx.require_official()
    for name, items in gate_worlds(cfg).items():
        store = run_cell(gate_dir(work_dir, name), items, cfg["world"]["data_seeds"], cfg, w1, t13, identity_of("gate", name, state, cfg), environment, [])
        found = gate_result(store.read("per_seed"), gate_reference(cfg, name), cfg["gates"][name]["units"], cfg)
        store.save(gates={**store.run["gates"], name: found})
        print(f"{name}: {'ĐẠT' if found['passed'] else 'TRƯỢT'}; {found['n_rows']} dòng, lệch lớn nhất {found['max_diff']:.3g}; {found['note']}", flush=True)
        if wx.gate_failures(store.run["gates"]):
            raise SystemExit(f"Cổng {name} trượt: {found['failed']} {found['note']}. DỪNG.")


def require_gates(work_dir, state, cfg, environment=None):
    """G7, G8 phải đạt, cùng commit, cùng config và cùng môi trường với lượt chính."""
    out = {}
    for name in gate_worlds(cfg):
        path = gate_dir(work_dir, name) / "run.json"
        run = wx.read_json(path) if path.is_file() else {}
        wrong = any(run.get(key) != value for key, value in identity_of("gate", name, state, cfg).items())
        if wrong or not run.get("complete") or not run["gates"].get(name, {}).get("passed") or (environment is not None and run["environment"] != environment):
            raise SystemExit(f"TỪ CHỐI: cổng {name} chưa đạt với cùng commit, config, môi trường.")
        out[name] = run["gates"][name]
    return out


# --- Lệnh con ---
def pick_worlds(cfg, names):
    found = {world_name(world): world for world in worlds(cfg)}
    unknown = set(names or ()) - set(found)
    if unknown:
        raise SystemExit(f"Ô lạ: {sorted(unknown)}; có {sorted(found)}.")
    return {name: found[name] for name in names or found}


def cmd_estimate(args, cfg, w1, t13):
    """Data seed phát triển, giữ trong bộ nhớ; chỉ in số dòng và giây."""
    if DEV_SEED in cfg["world"]["data_seeds"]:
        raise SystemExit("Data seed phát triển nằm trong danh sách chính thức.")
    total, n = 0.0, len(cfg["world"]["data_seeds"])
    for name, world in pick_worlds(cfg, args.cell).items():
        clock = perf_counter()
        rows = run_world(world, DEV_SEED, cfg, w1, t13, cfg["protocols"][sg.VM_PROTOCOL]["sampling_seeds"])
        seconds = perf_counter() - clock
        total += seconds
        print(f"[{name}] {len(rows['per_seed'])} dòng, {seconds:.1f}s", flush=True)
    print(f"Tổng {total:.1f}s mỗi data seed; dự kiến {total * n / 3600:.2f} giờ cho {n} data seed với 1 tiến trình.", flush=True)


def cmd_run(args, cfg, w1, t13):
    state, environment, work_dir = wx.code_state(), current_environment(cfg), work_dir_of(args)
    wx.require_official()
    require_gates(work_dir, state, cfg, environment)
    for name, world in pick_worlds(cfg, args.cell).items():
        store = run_cell(work_dir / f"vol__{name}", [world], cfg["world"]["data_seeds"], cfg, w1, t13, identity_of("run", name, state, cfg), environment, cfg["protocols"][sg.VM_PROTOCOL]["sampling_seeds"])
        if wx.gate_failures(store.run["gates"]):
            raise SystemExit(f"[{name}] sai số dòng: {store.run['gates']}. DỪNG.")
        print(f"[{name}] xong: {store.run['n_rows']}; {store.run['seconds']}; RAM đỉnh {store.run['peak_rss_mb']} MB.", flush=True)


def numbers(frame):
    """Bảng chuỗi → số; eligible → bool."""
    out = frame.copy()
    for column in ("sampling_seed", "io_ratio", "n_coord", "gamma_shape", "window_day_index", "data_seed", "leiden_seed", "f1_star", "auc", "g_observed", "g_null_mean"):
        if column in out:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    if "eligible" in out:
        out["eligible"] = out["eligible"].astype(str).eq("True")
    return out


def one_environment(runs):
    if any(run["environment"] != runs[0]["environment"] for run in runs) or not runs[0]["environment"]:
        raise SystemExit("TỪ CHỐI merge: các phần khác môi trường.")
    return runs[0]["environment"]


def merge_frames(work_dir, cfg, state):
    names = list(pick_worlds(cfg, None))
    identity = {key: value for key, value in identity_of("run", "", state, cfg).items() if key != "part"}
    frames, runs = wx.merge_parts([Path(work_dir) / f"vol__{name}" for name in names], {name: columns for name, (_, columns) in TABLES.items()}, MERGE_KEYS, identity)
    if [run["part"] for run in runs] != names:
        raise SystemExit("TỪ CHỐI merge: tên phần không khớp thư mục.")
    return {name: frame.drop(columns="episode") for name, frame in frames.items()}, runs


def check_units(frames, cfg):
    """Đúng tập đơn vị của lưới và số dòng theo số đơn vị hợp lệ."""
    units = frames["per_seed"].drop_duplicates(UNIT_KEYS)
    sampling = ["", *(str(seed) for seed in cfg["protocols"][sg.VM_PROTOCOL]["sampling_seeds"])]
    want = {(sg.VM_PROTOCOL if s else sg.W1_PROTOCOL, s, float(w["gamma_shape"]), w["io_ratio"], int(w["n_coord"]), w["scenario"], mode, cfg["p1_methods"], int(w["window_day_index"]), int(seed)) for w in worlds(cfg) for mode in w["modes"] for s in sampling for seed in cfg["world"]["data_seeds"]}
    have = {(p, s, float(a), float(b), int(c), scenario, mode, p1, int(d), int(seed)) for p, s, a, b, c, scenario, mode, p1, d, seed in units[UNIT_KEYS].itertuples(index=False)}
    if have != want or len(units) != cfg["expected_rows"]["units"]:
        raise SystemExit("TỪ CHỐI merge: thiếu hoặc thừa đơn vị.")
    n_valid = int(units["eligible"].eq("True").sum())
    found = {name: len(frame) for name, frame in frames.items()}
    wx.check_counts(found, dict(per_seed=ROWS_VALID * n_valid + ROWS_INVALID * (len(units) - n_valid), null_g=NULLS_VALID * n_valid, world=cfg["expected_rows"]["world"]))
    return found


def write_results(out_dir, cfg, frames, schema, tables, reading, payload):
    """Ghi bảng gốc, bảng tổng hợp, dòng đọc rồi run.json sau cùng."""
    names = cfg["outputs"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        wx.write_rows(out_dir / names[name], frame, schema[name])
    for name, table in tables.items():
        wx.write_rows(out_dir / names[name], table, list(table.columns))
    wx.write_json(out_dir / names["reading"], dict(experiment=cfg["experiment"], tag=cfg["tag"], commit=payload["commit"], order=cfg["readings"]["order"], reading=reading))
    wx.write_json(out_dir / names["run"], payload)


def run_payload(cfg, state, identity, runs, args, n_rows, **extra):
    """run.json chung của ba thí nghiệm."""
    environment = one_environment(runs)
    label = wx.machine_label(cfg["common"]["machine"], required=False)
    return dict(experiment=cfg["experiment"], review=cfg["review"], tag=cfg["tag"], **state, pair_store=identity["pair_store"], config_sha256=identity["config_sha256"], machines={environment["machine"]: environment}, merge_environment=wx.environment(label), args=wx.clean_args(args), merged_utc=wx.now(), n_rows=n_rows, part_gates={run["part"]: run["gates"] for run in runs}, seconds={run["part"]: run["seconds"] for run in runs}, peak_rss_mb={run["part"]: run["peak_rss_mb"] for run in runs}, outputs=cfg["outputs"], **extra)


def cmd_merge(args, cfg, w1, t13):
    state, work_dir = wx.code_state(), work_dir_of(args)
    wx.require_official()
    out_dir = output_dir_of(args, cfg)
    frames, runs = merge_frames(work_dir, cfg, state)
    gates = require_gates(work_dir, state, cfg, one_environment(runs))
    found = check_units(frames, cfg)
    tables, reading = sg.summarize_vol(numbers(frames["per_seed"]), numbers(frames["null_g"]), cfg)
    payload = run_payload(cfg, state, identity_of("run", "", state, cfg), runs, args, found, gates=gates)
    write_results(out_dir, cfg, frames, SCHEMA, tables, reading, payload)
    print(f"Đã ghép {len(runs)} phần vào {out_dir.name}: {found}.", flush=True)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["gate", "estimate", "run", "merge"])
    parser.add_argument("--cell", nargs="+", default=None, help="Thế giới cần chạy, ví dụ sim0_s0.5_io1 (mặc định cả 12).")
    parser.add_argument("--work-dir", default=None, help="Thư mục chứa các phần, ngoài reports/.")
    parser.add_argument("--output-dir", default=None, help="merge: thư mục kết quả (mặc định theo configs/paths.json).")
    return parser.parse_args(argv)


def use_utf8():
    for console in (sys.stdout, sys.stderr):
        if hasattr(console, "reconfigure"):
            console.reconfigure(encoding="utf-8")


def main(argv=None):
    use_utf8()
    args = parse_args(argv)
    commands = dict(gate=cmd_gate, estimate=cmd_estimate, run=cmd_run, merge=cmd_merge)
    commands[args.command](args, load_cfg(), load_w1_config(), load_t13())


if __name__ == "__main__":
    main()
