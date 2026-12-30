"""W1-VM (configs/w1_vm.json): W1 trên luồng gốc đã ghép khối lượng trong từng ngày, 8 chiến dịch × 5 seed lấy mẫu × 3 Leiden seed. Dùng lại run_w1_real.run_episode.

Lệnh con, theo thứ tự:
- gate-a: cổng A (AUC khối lượng sau khi ghép) và bảng mô tả; không chạy B1.
- gate: cổng G9 (phép ghép tắt, Iran_5 gốc, trùng reports/W1).
- estimate: chạy ngày mẫu trên luồng chưa ghép (cận trên của luồng đã ghép); chỉ in số dòng và giây.
- run: lượt chính thức; từ chối khi thiếu cổng A, G9, hoặc cổng B, C (đọc từ bản ghép của SIM-vol). Cổng C trượt thì vẫn chạy nhưng chỉ mô tả.
- merge: ghép, tổng hợp (summarize_gd2), ghi vào thư mục kết quả.
Mỗi chiến dịch × seed lấy mẫu là một thư mục phần trong --work-dir, chạy tiếp theo đợt. Nhãn chỉ dùng khi ghép khối lượng; accountid, phân hoạch chỉ giữ trong bộ nhớ.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from scripts import run_sim_vol as rv, run_w1_ext as re1, run_w1_real as rw, summarize_gd2 as sg  # noqa: E402
from scripts.run_p6_vc import load_campaign  # noqa: E402
from scripts.run_w1_ext import output_dir_of, work_dir_of  # noqa: E402
from src.eval import w1_extras as wx  # noqa: E402
from src.eval.seckin_protocol import MODEL_COLUMNS, build_events  # noqa: E402
from src.eval.t9c import runtime_fit  # noqa: E402
from src.eval.volume_match import matched_stream  # noqa: E402
from src.eval.w1 import covered_days, day_window  # noqa: E402

PATHS = rv.PATHS
CONFIG_KEY = "w1_vm_config"
EXTRA_CONFIGS = ("configs/w1_ext.json", "configs/t7.json", "configs/t13.json", "configs/qt20.json", "configs/nh23.json", "configs/sim_vol.json", "configs/paths.json", "configs/t9c/paths.json", "configs/t9c/t9.json", "configs/t9c/vc.json")
STAGE, STAGE_A = "b1", "a"
SCHEMA = dict(per_day=["sampling_seed", *rw.DAY_COLUMNS], null_g=["sampling_seed", *rw.NULL_COLUMNS], per_episode=["sampling_seed", *rw.EPISODE_COLUMNS])
TABLES = {name: (STAGE, columns) for name, columns in SCHEMA.items()}
DESCRIBE_COLUMNS = ["campaign", "sampling_seed", "episode", "day", "n_io", "n_ctrl", "auc_low", "auc_events_low", "kept_share_io", "kept_share_ctrl"]
TABLES_A = dict(describe=(STAGE_A, DESCRIBE_COLUMNS))
MERGE_KEYS = dict(per_day=["sampling_seed", *re1.DAY_KEYS], null_g=["sampling_seed", *re1.NULL_KEYS], per_episode=["sampling_seed", *re1.EPISODE_KEYS])
GATE_CAMPAIGN = "Iran_5"


# --- Thiết lập ---
def load_cfg():
    return wx.resolve_refs(wx.read_json(ROOT / PATHS[CONFIG_KEY]))


def load_base():
    """Thiết lập W1 với vai trò của bốn chiến dịch mới (như bản full của W1-ext)."""
    base = re1.load_base()
    w1, t7 = re1.variant_setup(re1.FULL, base["w1"], base["t7"], re1.load_cfgs())
    return dict(base, w1=w1, t7=t7)


def campaigns_of(cfg):
    return [*cfg["campaigns"]["verdict"], *cfg["campaigns"]["descriptive"]]


def load_goc(campaign, base):
    """Luồng gốc và ngày phủ; không dựng luồng VC."""
    stream, daily, episodes, _, _ = load_campaign(campaign, base["data_paths"], base["t7"])
    return stream, covered_days(daily, episodes, base["t7"]["control_min"])


def check_days(valid, campaign, cfg):
    found = [len(valid), int(valid["valid"].sum()), int(valid.loc[valid["valid"].astype(bool), "episode"].nunique())]
    if found != cfg["expected_days"][campaign]:
        raise SystemExit(f"Số ngày của {campaign} {found} khác config {cfg['expected_days'][campaign]}. DỪNG.")


def identity_of(kind, part, state, cfg):
    return dict(experiment=cfg["experiment"], kind=kind, part=part, official=kind == "run", pair_store=cfg["common"]["pair_store"], commit=state["commit"], config_sha256=wx.config_hashes(PATHS[CONFIG_KEY], EXTRA_CONFIGS))


# --- Cổng A ---
def low_auc(counts, labels):
    """AUC khi số nhỏ được coi là IO; labels: True = IO."""
    return float(roc_auc_score(labels.astype(int), -counts.reindex(labels.index).astype(float)))


def describe_day(before, after, layers):
    """Một ngày hợp lệ đã ghép: AUC số bài, AUC số sự kiện, tỷ lệ bài giữ lại theo nhóm. Trong một ngày, actions_per_active_day = số bài."""
    is_io = ~after.groupby("accountid")["is_control"].first().astype(bool)
    events = build_events(after[MODEL_COLUMNS], layers).groupby("user_id").size().reindex(is_io.index, fill_value=0)
    kept = lambda control: float(after["is_control"].eq(control).sum() / before["is_control"].eq(control).sum())  # noqa: E731
    return dict(n_io=int(is_io.sum()), n_ctrl=int((~is_io).sum()), auc_low=low_auc(after.groupby("accountid").size(), is_io), auc_events_low=low_auc(events, is_io), kept_share_io=kept(False), kept_share_ctrl=kept(True))


def describe_part(store, campaign, stream, valid, cfg, layers):
    """Mọi ngày hợp lệ × seed lấy mẫu của một chiến dịch. Ngày dưới min_each không được ghép nên không vào bảng."""
    spec = cfg["matching"]
    todo = valid.loc[valid["valid"].astype(bool)]
    matched = {seed: matched_stream(stream, seed, spec["min_each"]) for seed in spec["sampling_seeds"]}
    for episode, days in todo.groupby("episode", sort=True):
        if (STAGE_A, str(int(episode))) in store.done:
            continue
        clock, rows = perf_counter(), []
        for day in days["day"]:
            stamp = pd.Timestamp(day, tz="UTC")
            before = day_window(stream, stamp)
            rows += [dict(campaign=campaign, sampling_seed=seed, episode=int(episode), day=day, **describe_day(before, day_window(found, stamp), layers)) for seed, found in matched.items()]
        store.add(STAGE_A, episode, dict(describe=rows), perf_counter() - clock)
    n = len(todo) * len(spec["sampling_seeds"])
    store.save(gates=dict(rows=dict(passed=len(store.read("describe")) == n, expected=n)), complete=True)
    return store


def part_a(work_dir, campaign):
    return Path(work_dir) / f"gate_a__{campaign}"


def read_describe(work_dir, state, cfg, environment=None):
    """Bảng mô tả của cả 8 chiến dịch; thiếu phần, khác commit, config hoặc môi trường thì từ chối."""
    identity = {key: value for key, value in identity_of("gate_a", "", state, cfg).items() if key != "part"}
    frames, runs = wx.merge_parts([part_a(work_dir, name) for name in campaigns_of(cfg)], dict(describe=DESCRIBE_COLUMNS), dict(describe=["campaign", "sampling_seed", "episode", "day"]), identity)
    found = rv.one_environment(runs)
    if environment is not None and found != environment:
        raise SystemExit("TỪ CHỐI: cổng A chạy trong môi trường khác.")
    return frames["describe"]


def numbers(frame):
    out = frame.copy()
    text = {"campaign", "protocol", "role", "mark", "day", "method", "direction", "tau", "best_of", "row_kind", "triv_choice", "eligible", "dataset", "scenario", "mode", "p1_methods", "above_p95", "above_p95_episode", "ttd_hit"}
    for column in out.columns.difference(list(text)):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    if "eligible" in out:
        out["eligible"] = out["eligible"].astype(str).eq("True")
    return out


def cmd_gate_a(args, cfg):
    state, environment, work_dir, base = wx.code_state(), rv.current_environment(cfg), work_dir_of(args), load_base()
    wx.require_official()
    for campaign in args.campaign or campaigns_of(cfg):
        store = wx.PartStore(part_a(work_dir, campaign), TABLES_A, identity_of("gate_a", campaign, state, cfg), environment)
        if store.run["complete"]:
            continue
        stream, units = load_goc(campaign, base)
        valid = re1.valid_table(stream, units, campaign, cfg["stream"], base["w1"])
        check_days(valid, campaign, cfg)
        describe_part(store, campaign, stream, valid, cfg, tuple(base["t7"]["ds1_layers"]))
        print(f"[{store.dir.name}] {store.run['n_rows']}; {store.run['seconds']}", flush=True)
    if any(not (part_a(work_dir, name) / "run.json").is_file() for name in campaigns_of(cfg)):
        print("Cổng A: chưa đủ 8 chiến dịch.", flush=True)
        return
    found = sg.gate_a(numbers(read_describe(work_dir, state, cfg, environment)), cfg)
    print(f"Cổng A: {'ĐẠT' if found['passed'] else 'TRƯỢT'}; {found['rows']}", flush=True)
    if not found["passed"]:
        raise SystemExit(f"Cổng A trượt. {cfg['gates']['A']['on_fail']}")


# --- Chạy một phần ---
def run_vm_part(store, stream, units, campaign, sampling_seed, cfg, base):
    """Một chiến dịch × seed lấy mẫu; sampling_seed None = phép ghép tắt (G9). Ghi theo đợt."""
    source = stream if sampling_seed is None else matched_stream(stream, sampling_seed, cfg["matching"]["min_each"])
    seed = np.nan if sampling_seed is None else int(sampling_seed)
    for episode, days in units.groupby("episode", sort=True):
        if (STAGE, str(int(episode))) in store.done:
            continue
        clock = perf_counter()
        day_rows, nulls, episode_rows, _ = rw.run_episode(source, days, campaign, cfg["stream"], re1.MARK, base["w1"], base["t7"], None, pair_store=cfg["common"]["pair_store"])
        tag = lambda rows: [dict(row, sampling_seed=seed) for row in rows]  # noqa: E731
        store.add(STAGE, episode, dict(per_day=tag(day_rows), null_g=tag(nulls), per_episode=tag(episode_rows)), perf_counter() - clock)
        print(f"[{store.dir.name}] đợt {int(episode)}: {len(day_rows)} dòng, {perf_counter() - clock:.1f}s", flush=True)
    return store


def part_rows(campaign, cfg):
    """Số dòng của một phần theo expected_days: 20 mỗi ngày hợp lệ, 14 mỗi ngày không hợp lệ; null 9 mỗi ngày hợp lệ; 9 mỗi đợt."""
    covered, valid, episodes = cfg["expected_days"][campaign]
    return dict(per_day=20 * valid + 14 * (covered - valid), null_g=9 * valid, per_episode=9 * episodes)


def finish_part(store, campaign, cfg):
    have = {name: len(store.read(name)) for name in SCHEMA}
    store.save(gates={**store.run["gates"], "rows": dict(passed=have == part_rows(campaign, cfg), rows=have, expected=part_rows(campaign, cfg))}, complete=True)
    return store


def part_dir(work_dir, campaign, seed):
    return Path(work_dir) / f"vm__{campaign}__s{seed}"


# --- G9 ---
def gate_g9(per_day, reference, cfg):
    columns = [column for column in rw.DAY_COLUMNS if column not in cfg["common"]["time_columns"]]
    found = wx.gate_compare(per_day[rw.DAY_COLUMNS], reference, re1.DAY_KEYS, columns, cfg["common"]["tolerance"])
    return dict(found, passed=found["passed"] and found["n_rows"] == cfg["gates"]["G9"]["rows"])


def cmd_gate(args, cfg):
    state, environment, work_dir, base = wx.code_state(), rv.current_environment(cfg), work_dir_of(args), load_base()
    wx.require_official()
    store = wx.PartStore(work_dir / "gate__G9", TABLES, identity_of("gate", "G9", state, cfg), environment)
    if not store.run["complete"]:
        stream, units = load_goc(GATE_CAMPAIGN, base)
        run_vm_part(store, stream, units, GATE_CAMPAIGN, None, cfg, base)
    store.save(gates=dict(G9=gate_g9(store.read("per_day"), re1.reference(GATE_CAMPAIGN, cfg["stream"])["per_day"], cfg)), complete=True)
    found = store.run["gates"]["G9"]
    print(f"G9: {'ĐẠT' if found['passed'] else 'TRƯỢT'}; {found['n_rows']} dòng, lệch lớn nhất {found['max_diff']:.3g}; {found['note']}", flush=True)
    if not found["passed"]:
        raise SystemExit(f"Cổng G9 trượt: {found['failed']} {found['note']}. DỪNG.")


# --- Cổng trước khi chạy dữ liệu thật ---
def read_sim(sim_dir, environment):
    """compare và g_excess của bản ghép SIM-vol; phải sinh từ cùng RUN_TAG, mã sạch, cùng hash config và cùng môi trường."""
    vol_cfg, path = rv.load_cfg(), Path(sim_dir)
    if not (path / vol_cfg["outputs"]["run"]).is_file():
        raise SystemExit("TỪ CHỐI: chưa có kết quả SIM-vol cho cổng B, C.")
    run = wx.read_json(path / vol_cfg["outputs"]["run"])
    if run.get("run_tag") != wx.RUN_TAG or run.get("code_dirty") is not False:
        raise SystemExit("TỪ CHỐI: SIM-vol không sinh từ mã sạch ở cùng RUN_TAG.")
    if run.get("config_sha256") != rv.config_hashes() or list(run.get("machines", {}).values()) != [environment]:
        raise SystemExit("TỪ CHỐI: SIM-vol khác config hoặc môi trường.")
    return vol_cfg, *(pd.read_csv(path / vol_cfg["outputs"][name]) for name in ("compare", "g_excess"))


def require_gates(work_dir, sim_dir, state, cfg, environment):
    """A và G9 phải đạt, rồi B; C trượt thì chỉ mô tả. Trả {A, G9, B, C}."""
    a = sg.gate_a(numbers(read_describe(work_dir, state, cfg, environment)), cfg)
    if not a["passed"]:
        raise SystemExit(f"TỪ CHỐI: cổng A trượt. {cfg['gates']['A']['on_fail']}")
    path = Path(work_dir) / "gate__G9" / "run.json"
    g9 = wx.read_json(path) if path.is_file() else {}
    same = all(g9.get(key) == value for key, value in identity_of("gate", "G9", state, cfg).items()) and g9.get("environment") == environment
    if not same or not g9["gates"].get("G9", {}).get("passed"):
        raise SystemExit("TỪ CHỐI: cổng G9 chưa đạt với cùng commit, config, môi trường.")
    vol_cfg, compare, excess = read_sim(sim_dir, environment)
    b, c = sg.gate_b(excess, cfg, vol_cfg), sg.gate_c(compare, cfg, vol_cfg)
    if not b["passed"]:
        raise SystemExit(f"TỪ CHỐI: cổng B trượt ở {[row['cell'] for row in b['rows'] if not row['passed']]}. {cfg['gates']['B']['on_fail']}")
    return dict(A=a, G9=g9["gates"]["G9"], B=b, C=c)


def sim_dir_of(args):
    return Path(args.sim_dir).resolve() if args.sim_dir else ROOT / PATHS["sim_vol_output_dir"]


# --- Lệnh con ---
def cmd_estimate(args, cfg):
    """Ngày mẫu trên luồng chưa ghép, đã có kết quả: không sinh số W1-VM nào. Luồng đã ghép ít bài hơn nên đây là cận trên."""
    base, points, sizes = load_base(), [], {}
    for campaign in args.campaign or campaigns_of(cfg):
        stream, units = load_goc(campaign, base)
        valid = re1.valid_table(stream, units, campaign, cfg["stream"], base["w1"])
        ok = valid.loc[valid["valid"].astype(bool)].assign(x=valid["io_actions"] + valid["ctrl_actions"]).sort_values("x", kind="stable").reset_index(drop=True)
        sizes[campaign] = ok["x"].to_numpy(dtype=float)
        for index in sorted({int(round(p * (len(ok) - 1))) for p in args.sample_quantiles}):
            unit = ok.iloc[index].to_dict()
            clock = perf_counter()
            rw.run_day(stream, dict(unit, day=pd.Timestamp(unit["day"], tz="UTC")), campaign, cfg["stream"], re1.MARK, base["w1"], base["t7"], None, pair_store=cfg["common"]["pair_store"])
            points.append((unit["x"], perf_counter() - clock))
            print(f"[{campaign}] {unit['x']} dòng: {points[-1][1]:.2f}s", flush=True)
    fit = runtime_fit(pd.Series([x for x, _ in points]), pd.Series([s for _, s in points]))
    hours = {name: len(cfg["matching"]["sampling_seeds"]) * float(np.exp(fit["a"] + fit["b"] * np.log(x)).sum()) / 3600 for name, x in sizes.items()}
    print(f"Giờ dự kiến (cận trên, 1 tiến trình): {({name: round(value, 2) for name, value in hours.items()})}; tổng {sum(hours.values()):.2f}.", flush=True)


def cmd_run(args, cfg):
    state, environment, work_dir = wx.code_state(), rv.current_environment(cfg), work_dir_of(args)
    wx.require_official()
    gates = require_gates(work_dir, sim_dir_of(args), state, cfg, environment)
    if not gates["C"]["passed"]:
        print(f"Cổng C trượt: {cfg['gates']['C']['on_fail']}", flush=True)
    base = load_base()
    for campaign in args.campaign or campaigns_of(cfg):
        stream = None
        for seed in args.sampling_seed or cfg["matching"]["sampling_seeds"]:
            store = wx.PartStore(part_dir(work_dir, campaign, seed), TABLES, identity_of("run", f"{campaign}__s{seed}", state, cfg), environment)
            if not store.run["complete"]:
                if stream is None:
                    stream, units = load_goc(campaign, base)
                    check_days(re1.valid_table(stream, units, campaign, cfg["stream"], base["w1"]), campaign, cfg)
                finish_part(run_vm_part(store, stream, units, campaign, seed, cfg, base), campaign, cfg)
            if wx.gate_failures(store.run["gates"]):
                raise SystemExit(f"[{store.dir.name}] sai số dòng: {store.run['gates']}. DỪNG.")
            print(f"[{store.dir.name}] xong: {store.run['n_rows']}; {store.run['seconds']}; RAM đỉnh {store.run['peak_rss_mb']} MB.", flush=True)


def cmd_merge(args, cfg):
    state, work_dir = wx.code_state(), work_dir_of(args)
    wx.require_official()
    out_dir = output_dir_of(args, cfg)
    identity = {key: value for key, value in identity_of("run", "", state, cfg).items() if key != "part"}
    parts = [(campaign, seed) for campaign in campaigns_of(cfg) for seed in cfg["matching"]["sampling_seeds"]]
    frames, runs = wx.merge_parts([part_dir(work_dir, *part) for part in parts], SCHEMA, MERGE_KEYS, identity)
    if [run["part"] for run in runs] != [f"{campaign}__s{seed}" for campaign, seed in parts]:
        raise SystemExit("TỪ CHỐI merge: tên phần không khớp thư mục.")
    gates = require_gates(work_dir, sim_dir_of(args), state, cfg, rv.one_environment(runs))
    found = {name: len(frame) for name, frame in frames.items()}
    expected = cfg["expected_rows"]
    wx.check_counts(found, dict(per_day=expected["per_day"], null_g=expected["null_g"], per_episode=expected["per_episode_seed"]))
    describe = read_describe(work_dir, state, cfg)
    null = numbers(frames["null_g"]).rename(columns=dict(scenario="campaign", mode="protocol"))
    tables, reading = sg.summarize_vm(numbers(frames["per_day"]), numbers(frames["per_episode"]), null, cfg, gates["C"]["passed"])
    tables.update(describe=describe, gate_a=pd.DataFrame(gates["A"]["rows"]))
    payload = rv.run_payload(cfg, state, identity, runs, args, found, gates={name: gate["passed"] for name, gate in gates.items()})
    out_dir.mkdir(parents=True, exist_ok=True)
    wx.write_json(out_dir / cfg["outputs"]["gates"], gates)
    rv.write_results(out_dir, cfg, {name: frames[name] for name in ("per_day", "null_g")}, SCHEMA, tables, reading, payload)
    print(f"Đã ghép {len(runs)} phần vào {out_dir.name}: {found}.", flush=True)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["gate-a", "gate", "estimate", "run", "merge"])
    parser.add_argument("--campaign", nargs="+", default=None)
    parser.add_argument("--sampling-seed", nargs="+", type=int, default=None)
    parser.add_argument("--work-dir", default=None, help="Thư mục chứa các phần, ngoài reports/.")
    parser.add_argument("--sim-dir", default=None, help="Kết quả SIM-vol đã merge (mặc định theo configs/paths.json).")
    parser.add_argument("--output-dir", default=None, help="merge: thư mục kết quả (mặc định theo configs/paths.json).")
    parser.add_argument("--sample-quantiles", nargs="+", type=float, default=[0.0, 0.5, 0.9, 1.0])
    return parser.parse_args(argv)


def main(argv=None):
    rv.use_utf8()
    args, cfg = parse_args(argv), load_cfg()
    unknown = set(args.campaign or ()) - set(campaigns_of(cfg)) | set(map(str, set(args.sampling_seed or ()) - set(cfg["matching"]["sampling_seeds"])))
    if unknown:
        raise SystemExit(f"Chiến dịch hoặc seed lạ: {sorted(unknown)}.")
    commands = {"gate-a": cmd_gate_a, "gate": cmd_gate, "estimate": cmd_estimate, "run": cmd_run, "merge": cmd_merge}
    commands[args.command](args, cfg)


if __name__ == "__main__":
    main()
