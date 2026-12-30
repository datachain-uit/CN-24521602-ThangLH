"""R5-goc (configs/r5_goc.json): B1_goc (bỏ cặp Δt = 0) của Russia_5 dưới v4, q = 25%, GOC và VC; đọc cùng Catalonia, Iran_5 (H11, H12). Kết quả là số tạm.

Lệnh con:
- estimate: bộ nhớ dự kiến mỗi (giao thức, đợt); không đọc dữ liệu thô, không chạy B1.
- run: lượt chính thức; dừng trước khi ghép cặp nếu bộ nhớ dự kiến vượt tỷ lệ RAM trống.
- merge: cổng G10, ghép, tổng hợp (summarize_gd2), ghi vào thư mục kết quả.
Mốc, luồng, K_c, tập đánh giá như B1_chuan của B1-R5 (configs/t9c_b1). Đầu vào khóa bằng SHA256. Phân hoạch, accountid chỉ giữ trong bộ nhớ.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import run_b1_r5 as r5, run_p6_vc, run_sim_vol as rv, summarize_gd2 as sg  # noqa: E402
from scripts.run_null_t13 import null_stats  # noqa: E402
from scripts.run_w1_ext import output_dir_of, work_dir_of  # noqa: E402
from src.eval import w1_extras as wx  # noqa: E402
from src.eval.p6_variants import COLUMNS, _cell, io_marks, method_rows, p6_rows, vc_marks, vc_stream  # noqa: E402
from src.eval.t7_checkpoints import format_tau, observe  # noqa: E402

PATHS = rv.PATHS
CONFIG_KEY = "r5_goc_config"
EXTRA_CONFIGS = ("configs/w1_ext.json", "configs/w1.json", "configs/t7.json", "configs/qt20.json", "configs/nh23.json", "configs/null.json", "configs/paths.json", "configs/t9c_b1/d1.json", "configs/t9c_b1/p6.json", "configs/t9c_b1/paths.json", "configs/t9c_b1/vc.json")
STAGE = "b1"
PROTOCOLS = ("GOC", "VC")
NULL_COLUMNS = ["protocol", "campaign", "episode", "q", "tau", "method", "leiden_seed", "n_io", "n_ctrl", "n_eval", "f1_star", "floor", "g", "g_null_mean", "g_null_p95", "above_p95", "g_excess", "n_perm", "perm_seed"]
SCHEMA = dict(results=COLUMNS, null_g=NULL_COLUMNS)
TABLES = {name: (STAGE, columns) for name, columns in SCHEMA.items()}
MERGE_KEYS = dict(results=["protocol", "episode", "seed"], null_g=["protocol", "episode", "leiden_seed"])


def load_cfg():
    return wx.resolve_refs(wx.read_json(ROOT / PATHS[CONFIG_KEY]))


# --- Đầu vào ---
def lf_sha256(path):
    """SHA256 của nội dung sau khi đổi CRLF thành LF."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_inputs(files, root=ROOT):
    """Mọi tệp khóa phải có và trùng SHA256; lệch thì từ chối."""
    wrong = [name for name, value in files.items() if not (Path(root) / name).is_file() or lf_sha256(Path(root) / name) != value]
    if wrong:
        raise SystemExit(f"TỪ CHỐI: tệp đầu vào thiếu hoặc khác SHA256 của config: {wrong}.")


def read_table(name):
    frame = pd.read_csv(ROOT / name, dtype={"tau": str, "checkpoint_type": str})
    frame["eligible"] = frame["eligible"].astype(str).eq("True")
    return frame


def b1_units(frame, method, cfg, **where):
    """F1* theo đợt của một phương pháp ở q = 25%, đúng các Leiden seed của config."""
    part = frame.loc[frame["eligible"] & frame["method"].eq(method) & np.isclose(frame["q"].astype(float), cfg["q"]) & frame["seed"].isin(cfg["seeds"])]
    if "checkpoint_type" in part:
        part = part.loc[part["checkpoint_type"].eq(cfg["sources"]["TRIV_LOCO_v4"]["filter"]["checkpoint_type"])]
    for column, value in where.items():
        part = part.loc[part[column].eq(value)]
    return sg.unit_f1(part, cfg["seeds"])


def load_choices(cfg):
    """{(chiến dịch, giao thức): (điểm, chiều)} của TRIV_LOCO v4; phải trùng expected ở cả 6 ô."""
    spec = cfg["sources"]["TRIV_LOCO_v4"]
    table = pd.read_csv(ROOT / spec["choice"]).set_index(["campaign", "protocol"])
    out = {cell: (str(table.loc[cell, "v4_score"]), str(table.loc[cell, "v4_direction"])) for cell in sg.R5_CELLS}
    if set(out.values()) != {tuple(spec["expected"])}:
        raise SystemExit(f"TỪ CHỐI: lựa chọn TRIV_LOCO v4 {out} khác config.")
    return out


def load_refs(cfg):
    """Các vế lấy từ bảng đã có: B1_goc của Catalonia, Iran_5; B1_chuan và TRIV_LOCO v4 của cả ba chiến dịch."""
    r5_name, src = cfg["campaign"], cfg["sources"]
    name = lambda pattern, campaign: pattern.split(",")[0].replace("<chiến dịch>", campaign)  # noqa: E731
    t7, p5, choices = read_table(src["B1_goc"]["GOC"]["file"]), read_table(src["TRIV_LOCO_v4"]["values"]), load_choices(cfg)
    goc, chuan, triv = {}, {}, {}
    for campaign, protocol in sg.R5_CELLS:
        cell = (campaign, protocol)
        triv[cell] = sg.triv_v4(p5, campaign, protocol, choices[cell], src["TRIV_LOCO_v4"])
        path = src["B1_chuan"][r5_name][protocol] if campaign == r5_name else name(src["B1_chuan"][protocol], campaign)
        where = dict(variant="main") if protocol == "GOC" else dict(protocol="VC")
        chuan[cell] = b1_units(read_table(path), "B1_chuan", cfg, campaign=campaign, **where)
        if campaign != r5_name:
            goc[cell] = b1_units(t7, "B1_goc", cfg, campaign=campaign) if protocol == "GOC" else b1_units(read_table(name(src["B1_goc"]["VC"], campaign)), "B1_goc", cfg, campaign=campaign, protocol="VC")
    return goc, dict(B1_chuan=chuan, TRIV_LOCO_v4=triv), choices


# --- Bộ nhớ ---
def expected_mb(cfg, pairs, edges):
    """Cận trên của B1_goc: bản cặp gốc còn trong bộ nhớ khi lọc, nên dùng bytes_per_pair của config này thay cho mô hình B1_chuan."""
    base = cfg["memory"]["base"]
    return float(base["base_mb"] + (cfg["memory"]["bytes_per_pair"] * pairs + base["bytes_per_edge"] * edges) / 2**20)


def memory_plan(cfg, cfgs):
    pairs, edges = r5.pair_counts(cfgs), r5.edge_counts(cfgs)
    return {key: expected_mb(cfg, pairs[key], edges[key]) for key in sorted(pairs)}


def guard_memory(expected, available, share, name):
    if expected > share * available:
        raise SystemExit(f"BẢO VỆ BỘ NHỚ: {name} dự kiến {expected:.0f} MB > {share:.0%} RAM trống ({available:.0f} MB). Dừng trước khi ghép cặp.")


# --- Một đợt ---
def build_marks(data, cfg, cfgs):
    """{giao thức: (luồng, mốc q = 25%)}, cùng hàm và cùng K_c với run_p6_vc."""
    stream, daily, episodes, checkpoints, rules = data
    goc = io_marks(checkpoints, [cfg["q"]])
    capped = vc_stream(stream, daily, episodes, int(cfg["k_c"]), rules, cfgs["t7"]["control_min"])
    return dict(GOC=(stream, goc), VC=(capped, vc_marks(capped, episodes, rules, [cfg["q"]], goc)))


def episode_rows(protocol, source, mark, cfg, cfgs, config_hash):
    """(dòng kết quả, dòng null) của B1_goc ở một mốc. Mốc không đạt: một dòng, không có null."""
    campaign, method, parts = cfg["campaign"], cfg["method"], {}
    if protocol == "GOC":
        keep = lambda variant, seed, partition: parts.__setitem__(int(seed), partition)  # noqa: E731
        rows = list(p6_rows(source, mark, campaign, cfg["variants"], cfg["seeds"], int(cfgs["p6"]["cap_k_p6"][campaign]), cfgs["t7"], config_hash, set(), partition_fn=keep, method=method))
    else:
        keep = lambda name, seed, partition: parts.__setitem__(int(seed), partition)  # noqa: E731
        rows = list(method_rows("VC", "vc", source, mark, campaign, [method], cfg["seeds"], False, False, cfgs["t7"], config_hash, set(), partition_fn=keep))
    rows = [dict(row, protocol=protocol, **{column: _cell(column, row[column]) for column in ("tau_goc", "tau_vc")}) for row in rows]  # cùng dạng chữ với reports/T9c để so G10
    if not bool(mark["eligible"]):
        return rows, []
    _, current = observe(source, mark["tau"], mark["episode"])
    population, truth = set(current["accountid"]), set(current.loc[~current["is_control"], "accountid"])
    if (len(truth), len(population) - len(truth)) != (int(mark["n_io"]), int(mark["n_ctrl"])):
        raise AssertionError("Tập đánh giá khác n_io, n_ctrl của mốc.")
    ng, nulls = cfg["null_g"]["config"], []
    for row in rows:
        stats = null_stats(parts[int(row["seed"])], population, truth, row["f1_star"], ng["n_perm"], ng["seed"], ng["quantile"], 1e-12)
        nulls.append(dict(protocol=protocol, campaign=campaign, episode=mark["episode"], q=mark["q"], tau=mark["tau"], method=method, leiden_seed=int(row["seed"]), n_io=len(truth), n_ctrl=len(population) - len(truth), g=stats["g_observed"], n_perm=ng["n_perm"], perm_seed=ng["seed"], **{key: stats[key] for key in ("n_eval", "f1_star", "floor", "g_null_mean", "g_null_p95", "above_p95", "g_excess")}))
    return rows, nulls


def run_protocol(store, protocol, source, marks, cfg, cfgs, config_hash, plan=None, available=None):
    """Mọi đợt của một giao thức. plan, available: bộ nhớ dự kiến và hàm đọc RAM trống (None: bỏ phép bảo vệ, chỉ dùng cho test)."""
    share = cfgs["d1"]["b1_r5"]["limits"]["memory_share_of_available"]
    for mark in marks.to_dict("records"):
        episode = int(mark["episode"])
        if (STAGE, str(episode)) in store.done:
            continue
        if plan is not None and bool(mark["eligible"]):
            guard_memory(plan[(protocol, episode)], available(), share, f"{protocol} đợt {episode}")
        clock = perf_counter()
        rows, nulls = episode_rows(protocol, source, mark, cfg, cfgs, config_hash)
        store.add(STAGE, episode, dict(results=rows, null_g=nulls), perf_counter() - clock)
        print(f"[{store.dir.name}] đợt {episode}: {len(rows)} dòng, {perf_counter() - clock:.1f}s", flush=True)
    return store


# --- G10 ---
def gate_marks(results, reference, q):
    """G10: cột mốc của mọi dòng trùng bảng đối chiếu ở io_pct, q; mỗi (giao thức, đợt) của bảng đối chiếu phải có trong kết quả."""
    ref = reference.loc[reference["checkpoint_type"].eq("io_pct") & pd.to_numeric(reference["q"], errors="coerce").eq(q)]
    ref = ref.drop_duplicates(["protocol", "episode", *r5.MARK_CHECK])[["protocol", "episode", *r5.MARK_CHECK]]
    if ref.duplicated(["protocol", "episode"]).any():
        raise AssertionError("Mốc đối chiếu không duy nhất theo đợt.")
    merged = results[["protocol", "episode", *r5.MARK_CHECK]].merge(ref, on=["protocol", "episode"], how="outer", suffixes=("", "_ref"), indicator=True)
    wrong = [column for column in r5.MARK_CHECK if not merged[column].equals(merged[f"{column}_ref"].rename(column))]
    return dict(passed=not wrong and bool(merged["_merge"].eq("both").all()) and len(results) > 0, n_rows=len(results), columns_diff=wrong)


# --- Lệnh con ---
def identity_of(kind, part, state, cfg):
    if cfg["common"]["pair_store"] != "edges":
        raise SystemExit("p6_rows và method_rows chỉ chạy với pair_store = edges.")
    return dict(experiment=cfg["experiment"], kind=kind, part=part, official=kind == "run", pair_store=cfg["common"]["pair_store"], commit=state["commit"], config_sha256=wx.config_hashes(PATHS[CONFIG_KEY], EXTRA_CONFIGS))


def load_r5():
    cfgs = r5.load_cfgs()
    r5.check_config(cfgs)
    run_p6_vc.check_k(cfgs["p6"], cfgs["vc"], ROOT / cfgs["paths"]["t9_output_dir"] / run_p6_vc.P2_FILE, cfgs["t7"]["control_min"])
    return cfgs


def available_mb():
    import psutil

    return psutil.virtual_memory().available / 2**20


def cmd_estimate(args, cfg):
    cfgs = r5.load_cfgs()
    share, plan = cfgs["d1"]["b1_r5"]["limits"]["memory_share_of_available"], memory_plan(cfg, cfgs)
    for (protocol, episode), value in plan.items():
        print(f"{protocol} đợt {episode}: {value:.0f} MB", flush=True)
    print(f"Lớn nhất {max(plan.values()):.0f} MB, cần RAM trống {max(plan.values()) / share:.0f} MB; hiện trống {available_mb():.0f} MB.", flush=True)


def cmd_run(args, cfg):
    state, environment, work_dir = wx.code_state(), rv.current_environment(cfg), work_dir_of(args)
    wx.require_official()
    check_inputs(cfg["inputs_sha256"]["files"])
    cfgs = load_r5()
    data = build_marks(run_p6_vc.load_campaign(cfg["campaign"], cfgs["paths"], cfgs["t7"]), cfg, cfgs)
    config_hash = wx.config_sha256(ROOT / PATHS[CONFIG_KEY])
    for protocol in args.protocol or PROTOCOLS:
        store = wx.PartStore(work_dir / f"r5goc__{protocol}", TABLES, identity_of("run", protocol, state, cfg), environment)
        if store.run["complete"]:
            continue
        source, marks = data[protocol]
        run_protocol(store, protocol, source, marks, cfg, cfgs, config_hash, memory_plan(cfg, cfgs), available_mb)
        store.save(gates=dict(G10=marks_gate(store.read("results"), cfg, protocol)), complete=True)
        print(f"[{store.dir.name}] xong: {store.run['n_rows']}; G10 {'đạt' if store.run['gates']['G10']['passed'] else 'TRƯỢT'}; RAM đỉnh {store.run['peak_rss_mb']} MB.", flush=True)
        if wx.gate_failures(store.run["gates"]):
            raise SystemExit(f"Cổng G10 trượt: {store.run['gates']}. DỪNG.")


def marks_gate(results, cfg, protocol=None):
    reference = pd.read_csv(ROOT / cfg["gates"]["G10"]["reference"], dtype=str, keep_default_na=False)
    return gate_marks(results, reference if protocol is None else reference.loc[reference["protocol"].eq(protocol)], cfg["q"])


def russia_units(results, cfg):
    """B1_goc của Russia_5 từ bảng chuỗi của lượt này: {(chiến dịch, giao thức): F1* theo đợt}."""
    frame = results.assign(eligible=results["eligible"].eq("True"), **{column: pd.to_numeric(results[column], errors="coerce") for column in ("episode", "q", "seed", "n_io", "n_ctrl", "f1_star")})
    return {(cfg["campaign"], protocol): b1_units(frame, cfg["method"], cfg, protocol=protocol) for protocol in PROTOCOLS}


def describe_null(null):
    """Trung bình G vượt null theo đợt của từng giao thức: chỉ mô tả."""
    frame = null.assign(g_excess=pd.to_numeric(null["g_excess"]))
    return {protocol: dict(n_episodes=int(part["episode"].nunique()), g_excess_mean=float(part.groupby("episode")["g_excess"].mean().mean())) for protocol, part in frame.groupby("protocol")}


def cmd_merge(args, cfg):
    state, work_dir = wx.code_state(), work_dir_of(args)
    wx.require_official()
    out_dir = output_dir_of(args, cfg)
    check_inputs(cfg["inputs_sha256"]["files"])
    identity = {key: value for key, value in identity_of("run", "", state, cfg).items() if key != "part"}
    frames, runs = wx.merge_parts([work_dir / f"r5goc__{protocol}" for protocol in PROTOCOLS], SCHEMA, MERGE_KEYS, identity)
    results, expected = frames["results"], cfg["expected_rows"]
    found = {protocol: int(results["protocol"].eq(protocol).sum()) for protocol in PROTOCOLS}
    wx.check_counts(dict(found, null_g=len(frames["null_g"])), dict(GOC=expected["GOC"], VC=expected["VC"], null_g=len(PROTOCOLS) * len(cfg["seeds"]) * expected["eligible_episodes"]))
    g10 = marks_gate(results, cfg)
    if not g10["passed"]:
        raise SystemExit(f"TỪ CHỐI merge: cổng G10 trượt {g10}.")
    goc, refs, choices = load_refs(cfg)
    table, reading = sg.summarize_r5({**goc, **russia_units(results, cfg)}, refs, choices, cfg)
    reading["null_g"] = dict(role=cfg["null_g"]["role"], **describe_null(frames["null_g"]))
    payload = rv.run_payload(cfg, state, identity, runs, args, dict(results=len(results), null_g=len(frames["null_g"])), gates=dict(G10=g10), note=cfg["run_note"], inputs_sha256=cfg["inputs_sha256"])
    rv.write_results(out_dir, cfg, frames, SCHEMA, dict(compare=table), reading, payload)
    print(f"Đã ghép {len(runs)} phần vào {out_dir.name}: {found}.", flush=True)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["estimate", "run", "merge"])
    parser.add_argument("--protocol", nargs="+", choices=PROTOCOLS, default=None)
    parser.add_argument("--work-dir", default=None, help="Thư mục chứa các phần, ngoài reports/.")
    parser.add_argument("--output-dir", default=None, help="merge: thư mục kết quả (mặc định theo configs/paths.json).")
    return parser.parse_args(argv)


def main(argv=None):
    rv.use_utf8()
    args = parse_args(argv)
    dict(estimate=cmd_estimate, run=cmd_run, merge=cmd_merge)[args.command](args, load_cfg())


if __name__ == "__main__":
    main()
