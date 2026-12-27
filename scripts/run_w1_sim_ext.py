"""W1-sim mở rộng (configs/w1_sim_ext.json): sim1, sim2, sim3 trên DS2-v2 với control lấy theo ngày, dùng lại run_w1_sim.

Lệnh con:
- gate (G2): 7 lượt cũ × 30 data seed, tắt phần ghi thêm; so với reports/W1.
- estimate: một data seed của các lượt mới; chỉ in giây.
- run: lượt chính thức (cần tag); ghi thêm B1-score và recall theo mức hoạt động của IO.
- merge: kiểm đủ đơn vị, cổng G6 rồi ghi vào thư mục kết quả.
Đơn vị chạy tiếp = (kịch bản, mode, p1, ngày, data seed). Phân hoạch chỉ giữ trong bộ nhớ.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from scripts import run_w1_sim as rs  # noqa: E402
from scripts.run_p6_vc import peak_memory_mb  # noqa: E402
from scripts.run_t13 import append_rows, load_config as load_t13  # noqa: E402
from scripts.run_w1_ext import output_dir_of, work_dir_of  # noqa: E402
from src.eval import w1_extras as wx  # noqa: E402
from src.eval.w1 import load_w1_config  # noqa: E402

PATHS = rs.PATHS
CONFIG_KEY = "w1_sim_ext_config"
EXTRA_CONFIGS = ("configs/t13.json", "configs/paths.json")
CELL = ["scenario", "mode", "p1_methods", "window_day_index"]
SEED_KEYS = [*rs.UNIT, "method", "leiden_seed"]
NULL_KEYS_OLD = [*rs.NULL_UNIT, "method", "leiden_seed"]


def load_cfg():
    return wx.read_json(ROOT / PATHS[CONFIG_KEY])


def new_specs(cfg):
    """(tên, kịch bản, mode, p1, chỉ số ngày) của các lượt mới."""
    return [(f"{scenario}_{mode}_d{day}", scenario, mode, cfg["p1_methods"], day) for run in cfg["runs"] for scenario in run["scenarios"] for mode in run["modes"] for day in run["window_day_index"]]


def score_columns():
    return [*rs.UNIT, *wx.SCORE_FIELDS]


def recall_columns(cfg):
    return [*rs.UNIT, "leiden_seed", "count_by", *wx.recall_fields(cfg["common"]["extras"]["recall_by_activity"]["bins"])]


def extras_hook(rows, w1, common):
    extras = common["extras"]
    seeds = common["protocol"]["trivial_scores"]["tiebreak"]["permutation_seeds"]

    def hook(found):
        base = {key: found["base"][key] for key in rs.UNIT}
        counts = dict(own=found["current"].groupby("accountid").size())
        score, recalls = wx.extras_of(found, w1["methods"]["b1"], counts, extras["b1_score"], extras["recall_by_activity"], seeds)
        rows["b1_score"].append(dict(base, **score))
        rows["recall"] += [dict(base, **row) for row in recalls]

    return hook


def files_of(directory):
    return {name: Path(directory) / f"{name}.csv" for name in ("per_seed", "null_g", "b1_score", "recall")}


def trim_extras(files, done, cfg):
    """Bỏ dòng ghi thêm của đơn vị chưa xong; đơn vị xong mà thiếu dòng ghi thêm (đơn vị hợp lệ) thì báo lỗi."""
    per = rs.read_csv(files["per_seed"], rs.PER_SEED_COLUMNS)
    valid = {tuple(row) for row in per.loc[per["eligible"].eq("True"), rs.UNIT].itertuples(index=False)}
    for name, columns, size in (("b1_score", score_columns(), 1), ("recall", recall_columns(cfg), 3)):
        frame = wx.read_rows(files[name], columns)
        keys = [tuple(row) for row in frame[rs.UNIT].itertuples(index=False)]
        if any(key not in done for key in keys):
            frame = frame.loc[[key in done for key in keys]]
            wx.write_rows(files[name], frame, columns)
        count = frame.groupby(rs.UNIT).size().to_dict() if len(frame) else {}
        if count != {key: size for key in valid & done}:
            raise SystemExit(f"{files[name].name} không khớp các đơn vị đã xong. DỪNG.")


def run_units(directory, specs, seeds, w1, t13, cfg, null_columns, with_extras, progress=print):
    """Chạy các đơn vị còn thiếu; dòng ghi thêm ghi trước, per_seed ghi sau cùng. Trả giây chạy lần này."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files, common = files_of(directory), wx.resolve_refs(cfg["common"])
    done = rs.done_units(files["per_seed"], files["null_g"], specs, w1, null_columns)
    if with_extras:
        trim_extras(files, done, cfg)
    mean, total = float(t13["world"]["mean_actions_per_day"]), 0.0
    for data_seed in seeds:
        todo = [spec for spec in specs if rs.unit_of(spec, data_seed) not in done]
        if not todo:
            continue
        clock, rows = perf_counter(), dict(b1_score=[], recall=[])
        hook = extras_hook(rows, w1, common) if with_extras else None
        for spec, per_seed, nulls, _ in rs.run_seed(data_seed, todo, w1, t13, mean, hook, null_columns):
            unit = rs.unit_of(spec, data_seed)
            mine = {name: [row for row in found if tuple(str(row[key]) for key in rs.UNIT) == unit] for name, found in rows.items()}
            if with_extras:
                append_rows(files["b1_score"], mine["b1_score"], score_columns())
                append_rows(files["recall"], mine["recall"], recall_columns(cfg))
            append_rows(files["null_g"], nulls, null_columns)
            append_rows(files["per_seed"], per_seed, rs.PER_SEED_COLUMNS)
            done.add(unit)
        total += perf_counter() - clock
        progress(f"[{directory.name}] data seed {data_seed}: {len(todo)} đơn vị, {perf_counter() - clock:.1f}s")
    return total


# --- run.json của phần ---
def pair_store_of():
    """Mô phỏng dùng cách lưu mặc định của checkpoint_pairs (run_w1_sim không truyền tham số); config ghi khác thì dừng."""
    found = load_cfg()["common"]["pair_store"]["sim"]
    if found != "edges":
        raise SystemExit(f"Mô phỏng chỉ chạy với pair_store = edges, config ghi {found!r}.")
    return found


def identity_of(kind, state):
    return dict(experiment="W1-sim", kind=kind, official=kind == "run", pair_store=pair_store_of(), commit=state["commit"], config_sha256=wx.config_hashes(PATHS[CONFIG_KEY], EXTRA_CONFIGS))


def open_part(directory, identity, environment=None):
    path = Path(directory) / "run.json"
    Path(directory).mkdir(parents=True, exist_ok=True)
    run = wx.read_json(path) if path.is_file() else dict(identity, environment=environment, created_utc=wx.now(), complete=False, gates={}, seconds=0.0)
    wx.check_same_part(Path(directory).name, run, identity, environment)
    wx.write_json(path, run)
    return run


def close_part(directory, run, seconds, gates, n_rows):
    run.update(complete=True, gates=gates, n_rows=n_rows, seconds=round(run["seconds"] + seconds, 1), peak_rss_mb=peak_memory_mb(), updated_utc=wx.now())
    wx.write_json(Path(directory) / "run.json", run)


# --- Cổng ---
def gate_old(directory, tolerance):
    """G2: per_seed và null của 7 lượt cũ trùng reports/W1."""
    files, out_dir = files_of(directory), ROOT / PATHS["w1_output_dir"]
    old_seed = rs.read_csv(out_dir / "w1_sim_per_seed.csv", rs.PER_SEED_COLUMNS)
    old_null = pd.read_csv(out_dir / "w1_null_g.csv", dtype=str, keep_default_na=False)
    old_null = old_null.loc[old_null["dataset"].eq(rs.DATASET)]
    columns = [column for column in rs.PER_SEED_COLUMNS if column != "runtime_s"]
    return dict(
        per_seed=wx.gate_compare(rs.read_csv(files["per_seed"], rs.PER_SEED_COLUMNS), old_seed, SEED_KEYS, columns, tolerance),
        null_g=wx.gate_compare(rs.read_csv(files["null_g"], rs.NULL_COLUMNS), old_null, NULL_KEYS_OLD, rs.NULL_COLUMNS, tolerance),
    )


def valid_seeds(per):
    """Số data seed hợp lệ của từng ô (kịch bản, mode, p1, ngày)."""
    units = per.drop_duplicates(rs.UNIT)
    return units.assign(ok=units["eligible"].astype(str).eq("True")).groupby(CELL, sort=False)["ok"].sum().astype(int)


def gate_seeds(per, specs, minimum):
    counts = {"|".join(map(str, key)): int(value) for key, value in valid_seeds(per).items()}
    short = sorted(key for key, value in counts.items() if value < minimum)
    return dict(passed=not short and len(counts) == len(specs), counts=counts, minimum=minimum, below_minimum=short)


# --- Lệnh con ---
def current_environment(cfg):
    return wx.environment(wx.machine_label(cfg["common"]["gates"]["machine"]))


def cmd_gate(args, cfg, w1, t13):
    state, environment = wx.code_state(), current_environment(cfg)
    wx.check_clean(state)
    directory = work_dir_of(args) / "G2_sim"
    run = open_part(directory, identity_of("gate", state), environment)
    seconds = run_units(directory, rs.run_specs(w1, t13), t13["data_seeds"], w1, t13, cfg, rs.NULL_COLUMNS, False)
    found = gate_old(directory, cfg["common"]["gates"]["tolerance"])
    rows = [item["n_expected"] for item in found.values()]
    passed = all(item["passed"] for item in found.values()) and rows == list(cfg["gates"]["G2"]["rows"].values())
    close_part(directory, run, seconds, dict(G2=dict(passed=passed, tables=found)), {name: item["n_rows"] for name, item in found.items()})
    print(f"G2: {'ĐẠT' if passed else 'TRƯỢT'}; {found}; {run['seconds']}s; RAM đỉnh {run['peak_rss_mb']} MB.", flush=True)
    if not passed:
        raise SystemExit("Cổng G2 trượt. DỪNG.")


def cmd_estimate(args, cfg, w1, t13):
    """Một data seed của 13 lượt mới, có phần ghi thêm, giữ trong bộ nhớ; chỉ in giây."""
    clock, rows = perf_counter(), dict(b1_score=[], recall=[])
    hook = extras_hook(rows, w1, wx.resolve_refs(cfg["common"]))
    rs.run_seed(t13["data_seeds"][0], new_specs(cfg), w1, t13, float(t13["world"]["mean_actions_per_day"]), hook, rs.NULL_COLUMNS_DAY)
    seconds = perf_counter() - clock
    print(f"W1-sim: {seconds:.1f}s mỗi data seed, dự kiến {seconds * len(t13['data_seeds']) / 60:.1f} phút cho {len(t13['data_seeds'])} data seed; RAM đỉnh {peak_memory_mb()} MB.", flush=True)


def cmd_run(args, cfg, w1, t13):
    state, environment = wx.code_state(), current_environment(cfg)
    wx.check_official(state, cfg["tag"])
    directory, specs = work_dir_of(args) / "sim_ext", new_specs(cfg)
    run = open_part(directory, identity_of("run", state), environment)
    seconds = run_units(directory, specs, t13["data_seeds"], w1, t13, cfg, rs.NULL_COLUMNS_DAY, True)
    files, common = files_of(directory), wx.resolve_refs(cfg["common"])
    per = rs.read_csv(files["per_seed"], rs.PER_SEED_COLUMNS)
    gate = gate_seeds(per, specs, common["compare"]["min_valid_seeds"])
    sizes = dict(per_seed=len(per), null_g=len(rs.read_csv(files["null_g"], rs.NULL_COLUMNS_DAY)), b1_score=len(wx.read_rows(files["b1_score"], score_columns())), recall=len(wx.read_rows(files["recall"], recall_columns(cfg))))
    close_part(directory, run, seconds, dict(G6=gate), sizes)
    print(f"W1-sim xong: {sizes}; G6 {'đạt' if gate['passed'] else 'có ô thiếu seed: ' + str(gate['below_minimum'])}; {run['seconds']}s; RAM đỉnh {run['peak_rss_mb']} MB.", flush=True)


def cmd_merge(args, cfg, w1, t13):
    """G6 không đạt không chặn merge: ô thiếu seed được đọc theo dòng insufficient_seeds."""
    state = wx.code_state()
    wx.check_official(state, cfg["tag"])
    out_dir, directory, specs = output_dir_of(args, cfg), work_dir_of(args) / "sim_ext", new_specs(cfg)
    if not (directory / "run.json").is_file():
        raise SystemExit("TỪ CHỐI merge: thiếu phần sim_ext.")
    identity, label = identity_of("run", state), wx.machine_label(cfg["common"]["gates"]["machine"], required=False)
    run = open_part(directory, identity)
    if not run["complete"]:
        raise SystemExit("TỪ CHỐI merge: sim_ext chưa xong.")
    files = files_of(directory)
    schema = dict(per_seed=rs.PER_SEED_COLUMNS, null_g=rs.NULL_COLUMNS_DAY, b1_score=score_columns(), recall=recall_columns(cfg))
    keys = dict(per_seed=SEED_KEYS, null_g=SEED_KEYS, b1_score=rs.UNIT, recall=[*rs.UNIT, "leiden_seed", "count_by"])
    frames = {name: wx.read_rows(files[name], columns) for name, columns in schema.items()}
    for name, frame in frames.items():
        if frame.duplicated(keys[name]).any() or len(frame) != run["n_rows"][name]:
            raise SystemExit(f"TỪ CHỐI merge: {name} trùng khóa hoặc khác số dòng của run.json.")
    units = {tuple(row) for row in frames["per_seed"][rs.UNIT].itertuples(index=False)}
    if units != {rs.unit_of(spec, seed) for spec in specs for seed in t13["data_seeds"]} or len(units) != cfg["expected_rows"]["units"]:
        raise SystemExit("TỪ CHỐI merge: thiếu đơn vị.")
    n_valid = int(valid_seeds(frames["per_seed"]).sum())
    wx.check_counts({name: len(frame) for name, frame in frames.items() if name != "per_seed"}, dict(null_g=9 * n_valid, b1_score=n_valid, recall=3 * n_valid))
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("per_seed", "null_g"):
        old = wx.read_rows(out_dir / cfg["outputs"][name], schema[name])
        if len(old) and not old.equals(frames[name].reset_index(drop=True)):
            raise SystemExit(f"TỪ CHỐI merge: {cfg['outputs'][name]} đã có, khác bản mới.")
    for name, frame in frames.items():
        wx.write_rows(out_dir / cfg["outputs"][name], frame, schema[name])
    g2 = work_dir_of(args) / "G2_sim" / "run.json"
    before = wx.read_json(g2) if g2.is_file() else {}
    same = all(before.get(key) == value for key, value in identity_of("gate", state).items())
    payload = dict(experiment=cfg["experiment"], review=cfg["review"], tag=cfg["tag"], **state, pair_store=identity["pair_store"], config_sha256=identity["config_sha256"], machines={run["environment"]["machine"]: run["environment"]}, part_machine={"sim_ext": run["environment"]["machine"]}, merge_environment=wx.environment(label), args=wx.clean_args(args), merged_utc=wx.now(), n_rows=run["n_rows"], gates=run["gates"], g2_before_tag=before["gates"].get("G2") if same else "không có trong thư mục làm việc", seconds=run["seconds"], peak_rss_mb=run["peak_rss_mb"], outputs=cfg["outputs"])
    wx.write_json(out_dir / cfg["outputs"]["run"], payload)
    print(f"Đã ghi W1-sim vào {out_dir.name}: {run['n_rows']}.", flush=True)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["gate", "estimate", "run", "merge"])
    parser.add_argument("--work-dir", default=None, help="Thư mục chứa các phần, ngoài reports/.")
    parser.add_argument("--output-dir", default=None, help="merge: thư mục kết quả (mặc định theo configs/paths.json).")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        if hasattr(console, "reconfigure"):
            console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    commands = dict(gate=cmd_gate, estimate=cmd_estimate, run=cmd_run, merge=cmd_merge)
    commands[args.command](args, load_cfg(), load_w1_config(), load_t13())


if __name__ == "__main__":
    main()
