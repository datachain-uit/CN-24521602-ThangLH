"""G-v4b (Review-2026-12-26 §4 NH32, §6.4): G vượt null dưới v4 của B1-chuẩn với đủ Leiden seed 42, 43, 44 và của B0 (K = 2, 3) ở Catalonia, Iran_5; Russia_5 lấy từ r5_null_g.csv.

Seed 42 đọc phân hoạch D2; seed 43, 44 phân cụm lại bằng đúng p6_rows, method_rows, lưu ở data/partitions/g_v4b (có accountid, không commit).
check: cổng 1 (tính lại F1* seed 42 để đối chiếu, không tính số mới, không ghi tệp). run: phân cụm rồi null, chạy tiếp được. summarize: g_v4b_g_excess.csv, g_v4b_table4.csv, run.json.
run và summarize chỉ chạy khi cây sạch và src, scripts, configs trùng tag g-v4-v2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import run_d2, run_g_v4  # noqa: E402
from scripts.run_b1_r5 import NULL_COLUMNS, NullRecorder  # noqa: E402
from scripts.run_t7 import check_ignored  # noqa: E402
from scripts.summarize_qt19 import PATHS, read_json, write_csv  # noqa: E402
from src.eval.episode_rule import ABOVE, BELOW, add_holm  # noqa: E402
from src.eval.p6_variants import method_rows, p6_rows  # noqa: E402
from src.eval.t7_checkpoints import observe  # noqa: E402

TASK, B1 = "G-v4b", "B1_chuan"
UNIT = ["protocol", "campaign", "episode", "method", "leiden_seed"]
GX_COLUMNS = [column for column in run_g_v4.GX_COLUMNS if column != "p_holm_seed42"] + ["seed_mean_range"]


# --- Config ---
def load_cfg():
    return run_g_v4.resolve(read_json(ROOT / PATHS["g_v4b_config"]))


def config_sha():
    """sha256 của config ở dạng LF, vì giá trị đã ghi sinh từ tệp LF."""
    return hashlib.sha256((ROOT / PATHS["g_v4b_config"]).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def make_recorder(path, cfg):
    return NullRecorder(path, dict(d1=dict(null_g=run_g_v4.null_params(cfg)), t7=dict(b0_clusters=cfg["null_g"]["b0_clusters"])), config_sha())


# --- Phân hoạch seed 43, 44 ---
def cluster(protocol, source, mark, campaign, seeds, p6, t7):
    """{seed: (phân hoạch, F1*)} của một đợt, mọi seed trong một lần gọi nên mạng và β chỉ tính một lần."""
    found = {}
    keep = lambda name, seed, partition: found.__setitem__(seed, partition)  # noqa: E731
    if protocol == "main":
        rows = list(p6_rows(source, mark, campaign, ["main"], seeds, int(p6["cap_k_p6"][campaign]), t7, TASK, set(), None, partition_fn=keep))
    else:
        rows = list(method_rows("VC", "vc", source, mark, campaign, [B1], seeds, False, False, t7, TASK, set(), partition_fn=keep))
    f1 = {int(row["seed"]): float(row["f1_star"]) for row in rows}
    if len(rows) != len(seeds) or set(found) != set(seeds) or set(f1) != set(seeds):
        raise AssertionError(f"{campaign} {protocol} đợt {mark['episode']}: thiếu hoặc thừa seed.")
    return {seed: (found[seed], f1[seed]) for seed in seeds}


def ensure_partitions(protocol, source, mark, campaign, paths, refs, p6, t7, tolerance):
    """Bảo đảm đủ phân hoạch hợp lệ của mọi seed ở paths; trả True nếu phải phân cụm. F1* mọi seed khớp refs rồi mới ghi."""
    if all(run_d2.read_partition(path, mark, seed) is not None for seed, path in paths.items()):
        return False
    found = cluster(protocol, source, mark, campaign, list(paths), p6, t7)
    for seed, (_, f1) in found.items():
        if not abs(f1 - refs[seed]) <= tolerance:
            raise SystemExit(f"DỪNG: cổng 2, F1* {campaign} {protocol} đợt {mark['episode']} seed {seed} lệch CSV đã commit ({f1!r} và {refs[seed]!r}).")
    for seed, (partition, _) in found.items():
        run_d2.write_partition(paths[seed], partition, campaign, protocol, mark, seed)
    return True


def committed_b1(cfg):
    """{(chiến dịch, giao thức D2, seed): bảng B1 đã commit theo đợt} của seed 43, 44 (reports/P6, reports/VC)."""
    _, d2, p6, vc, _ = run_d2.load_cfgs()
    part = cfg["partitions"]
    return {(campaign, protocol, seed): run_d2.committed_table(dict(d2, seed=seed), p6, vc, campaign, protocol) for campaign in part["campaigns"] for protocol in part["protocol_labels"] for seed in cfg["new_partitions"]["seeds"]}


# --- Cổng 2, 3, 4 trên g_v4b_null_g.csv ---
def gate_same(found, ref, keys, columns, gate, label):
    """found và ref phải cùng tập khóa, đủ số dòng của cổng, và lệch không quá dung sai ở mọi cột."""
    merged = found[[*keys, *columns]].merge(ref[[*keys, *columns]], on=keys, suffixes=("", "_ref"), how="outer", validate="one_to_one")
    if not len(found) == len(ref) == len(merged) == gate["rows"]:
        raise SystemExit(f"DỪNG: {label}, số dòng {len(found)}, {len(ref)}, {len(merged)} khác {gate['rows']}.")
    for column in columns:
        if not (merged[column] - merged[f"{column}_ref"]).abs().le(gate["tolerance"]).all():
            raise SystemExit(f"DỪNG: {label}, cột {column} lệch số đã commit.")


def b1_reference(cfg):
    labels = cfg["partitions"]["protocol_labels"]
    return pd.concat([table.reset_index()[["episode", "f1_star"]].assign(campaign=campaign, protocol=labels[protocol], method=B1, leiden_seed=seed) for (campaign, protocol, seed), table in committed_b1(cfg).items()], ignore_index=True)


def t7_reference(cfg):
    table = pd.read_csv(ROOT / cfg["gates"]["4"]["file"], low_memory=False)
    keep = table["campaign"].isin(cfg["partitions"]["campaigns"]) & table["method"].isin(cfg["null_g"]["methods"]) & table["method"].ne(B1) & table["seed"].isin(cfg["cells"]["seeds"]) & np.isclose(table["q"], cfg["partitions"]["q"]) & table["eligible"].astype(bool)
    return table.loc[keep].assign(protocol="GOC", leiden_seed=lambda t: t["seed"].astype(int))


def check_null(null, cfg):
    """Đủ 594 đơn vị, đúng config, mốc trùng D2, rồi cổng 2, 3, 4; sai thì dừng."""
    d2 = pd.read_csv(ROOT / cfg["partitions"]["per_episode"])
    d2 = d2.assign(protocol=d2["protocol"].map(cfg["partitions"]["protocol_labels"]))
    units = {(*row, method, seed) for row in d2[UNIT[:3]].itertuples(index=False, name=None) for method in cfg["null_g"]["methods"] for seed in cfg["cells"]["seeds"]}
    same_run = list(null.columns) == NULL_COLUMNS and set(null["config_hash"]) == {config_sha()}
    if not same_run or len(null) != cfg["expected_rows"]["null_g"] or set(null[UNIT].itertuples(index=False, name=None)) != units:
        raise SystemExit("DỪNG: g_v4b_null_g.csv thiếu, thừa dòng hoặc không cùng config.")
    marks = null.merge(d2, on=UNIT[:3], suffixes=("", "_d2"), validate="many_to_one")
    if not all(marks[key].eq(marks[f"{key}_d2"]).all() for key in ("tau", "n_io", "n_ctrl")):
        raise SystemExit("DỪNG: cổng 1, tau, n_io, n_ctrl khác d2_per_episode.csv.")
    gates, b1 = cfg["gates"], null["method"].eq(B1)
    new_seed = null["leiden_seed"].isin(cfg["new_partitions"]["seeds"])
    gate_same(null.loc[b1 & new_seed], b1_reference(cfg), UNIT, ["f1_star"], gates["2"], "cổng 2")
    gate_same(null.loc[b1 & ~new_seed], pd.read_csv(ROOT / gates["3"]["file"]), UNIT, gates["3"]["columns"], gates["3"], "cổng 3")
    gate_same(null.loc[~b1 & null["protocol"].eq("GOC")], t7_reference(cfg), UNIT, ["f1_star"], gates["4"], "cổng 4")


# --- Tổng hợp ---
def g_excess_table(null_new, cfg):
    """18 ô (phương pháp × chiến dịch × giao thức), đủ 3 seed; Holm và seed_mean_range chỉ cho B1."""
    cells, new_name = cfg["cells"], f"{PATHS[cfg['outputs']['dir_key']]}/{cfg['outputs']['null_g']}"
    seeds, rows = cells["seeds"], []
    for method, role in cells["roles"].items():
        for campaign, origin in cells["campaigns"].items():
            is_new = origin == "g_v4b_null_g"
            frame = null_new if is_new else pd.read_csv(ROOT / origin)
            for protocol in cells["protocols"]:
                part = frame.loc[frame["campaign"].eq(campaign) & frame["protocol"].eq(protocol) & frame["method"].eq(method)]
                row = run_g_v4.cell_row(part, seeds, cfg)
                if row["n"] != cells["n_episodes"][campaign]:
                    raise AssertionError(f"{campaign} {protocol} {method}: {row['n']} đợt, khác config.")
                by_seed = (part["g"] - part["g_null_mean"]).groupby(part["leiden_seed"]).mean()
                rows.append(dict(mode=cells["mode"], campaign=campaign, protocol=protocol, method=method, role=role, leiden_seeds=f"{min(seeds)}-{max(seeds)}", n_leiden_seeds=len(seeds), source_file=new_name if is_new else origin, holm_family=cfg["holm"]["family"] if method == B1 else None, seed_mean_range=float(by_seed.max() - by_seed.min()) if method == B1 else np.nan, **row))
    table = pd.DataFrame(rows)
    table = add_holm(table, ["mode", "method"], cfg["holm"]["p_col"], table["method"].eq(cfg["holm"]["method"]))
    if int(table["holm_m"].notna().sum()) != cfg["holm"]["cells"]:
        raise AssertionError("Số ô của họ Holm khác config.")
    return table[GX_COLUMNS]


def table4(g_excess, cfg):
    """Bảng 4 với B1 đủ 3 seed; 6 dòng W1 phải trùng bảng của G-v4."""
    table = run_g_v4.table4(g_excess, cfg)
    ours, old = (frame.loc[frame["mode"].eq("W1")].reset_index(drop=True) for frame in (table, pd.read_csv(ROOT / cfg["table4"]["previous"])))
    try:
        pd.testing.assert_frame_equal(ours, old, check_dtype=False, check_exact=False, rtol=0, atol=1e-12)
    except AssertionError as error:
        raise AssertionError("Phần W1 khác g_v4_table4.csv. DỪNG.") from error
    return table


def reading(g_excess, cfg):
    """Dòng cách đọc chốt trước: B1 so verdict với G-v4; B0 chỉ theo các ô mới, ô Russia_5 đã biết báo riêng."""
    text, key = cfg["reading_prespecified"], ["campaign", "protocol"]
    old = pd.read_csv(ROOT / cfg["table4"]["previous"])
    b1 = g_excess.loc[g_excess["method"].eq(B1)].merge(old.loc[old["mode"].eq("v4"), [*key, "mean", "verdict"]], on=key, suffixes=("", "_g_v4"), validate="one_to_one")
    if len(b1) != cfg["holm"]["cells"]:
        raise AssertionError("Thiếu ô B1 khi so với G-v4.")
    b1 = b1.assign(shift=b1["mean"] - b1["mean_g_v4"])
    changed = b1.loc[b1["verdict"].ne(b1["verdict_g_v4"])]
    b1_line = "B1_same" if changed.empty else "B1_changed"
    b0 = g_excess.loc[g_excess["method"].ne(B1)]
    is_new = b0["campaign"].isin(cfg["partitions"]["campaigns"])
    new, known = b0.loc[is_new], b0.loc[~is_new]
    b0_line = "B0_above" if new["verdict"].eq(ABOVE).any() else "B0_below" if new["verdict"].eq(BELOW).any() else "B0_open"
    show = lambda frame, extra: json.loads(frame[[*key, *extra]].to_json(orient="records", force_ascii=False, double_precision=15))  # noqa: E731
    cell = ["method", "n", "mean", "p_sign_flip", "verdict"]
    return dict(B1=dict(line=b1_line, read=text[b1_line]["read"], cells=show(b1, ["mean_g_v4", "mean", "shift", "seed_mean_range", "verdict_g_v4", "verdict"])), B0=dict(line=b0_line, read=text[b0_line]["read"], n_new_cells=len(new), new_cells_flagged=show(new.loc[new["verdict"].isin([ABOVE, BELOW])], cell), known_russia5=show(known, cell), caution=text["B0_caution"]))


# --- run.json ---
def write_run(path, part, state, cfg, **fields):
    """update_run của G-v4 ghi cứng task và config của G-v4: ghi lại đúng của G-v4b rồi đọc lại để kiểm."""
    run_g_v4.update_run(path, part, state, cfg, **fields)
    expected = dict(task=TASK, tag=cfg["tag"], config=PATHS["g_v4b_config"], config_sha256=config_sha())
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(dict(read_json(path), **expected), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)
    check_run(path, cfg)


def check_run(path, cfg):
    found = read_json(path)
    expected = dict(task=TASK, tag=cfg["tag"], config=PATHS["g_v4b_config"], config_sha256=config_sha())
    wrong = [key for key, value in expected.items() if found.get(key) != value]
    if wrong:
        raise SystemExit(f"DỪNG: run.json không phải của G-v4b ở {wrong}.")


# --- Lệnh ---
def keep_awake():
    """Giữ Windows không ngủ trong lúc tiến trình này chạy; trả về đã bật được hay chưa."""
    if sys.platform != "win32":
        return False
    import ctypes

    return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001))


def cmd_check(cfg):
    run_g_v4.null_params(cfg)
    total = sum(len(units) for *_, units in run_g_v4.verified_units(cfg))
    print(f"check xong: {total} đơn vị, cổng 1 đạt; không phân cụm, không tính null, không ghi tệp.", flush=True)


def cmd_run(cfg):
    state, clock = run_g_v4.guard(cfg), perf_counter()
    print(f"commit {state['commit']} tag {cfg['tag']} | giữ máy thức: {'có' if keep_awake() else 'KHÔNG'}", flush=True)
    paths, _, p6, _, t7 = run_d2.load_cfgs()
    out_dir, out, new = ROOT / PATHS[cfg["outputs"]["dir_key"]], cfg["outputs"], cfg["new_partitions"]
    dirs = {seed: ROOT / paths["partitions_dir"] / new["subdirs"][str(seed)] for seed in new["seeds"]}
    for directory in dirs.values():
        check_ignored(directory)
    combos, committed = run_g_v4.verified_units(cfg), committed_b1(cfg)
    recorder, tolerance = make_recorder(out_dir / out["null_g"], cfg), cfg["gates"]["2"]["tolerance"]
    done, clustered, hashes, seconds = 0, 0, {}, {}
    total = sum(len(units) for *_, units in combos)
    for campaign, protocol, source, units in combos:
        (name, method), tick = run_g_v4.RECORDER_ARGS[protocol], perf_counter()
        tables = {seed: committed[(campaign, protocol, seed)] for seed in new["seeds"]}
        for table in tables.values():
            run_d2.check_marks(pd.DataFrame([mark for mark, _ in units]), table, campaign, protocol)
        for mark, partition42 in units:
            step, episode = perf_counter(), int(mark["episode"])
            files = {seed: run_d2.partition_path(directory, campaign, protocol, episode) for seed, directory in dirs.items()}
            refs = {seed: float(table.loc[episode, "f1_star"]) for seed, table in tables.items()}
            fresh = ensure_partitions(protocol, source, mark, campaign, files, refs, p6, t7, tolerance)
            history, current = observe(source, mark["tau"], episode)
            partitions = {cfg["partitions"]["leiden_seed"]: partition42}
            for seed, path in files.items():
                partitions[seed] = run_d2.read_partition(path, mark, seed)
                run_g_v4.gate_unit(partitions[seed], history, current, mark, refs[seed], tolerance, f"{campaign} {protocol} đợt {episode} seed {seed}")
                hashes[f"s{seed}/{campaign}/{protocol}/{path.name}"] = run_d2.sha256(path)
            for seed, partition in partitions.items():
                recorder(name, campaign, source, mark, method, seed, partition)
            done, clustered = done + 1, clustered + int(fresh)
            print(f"[{campaign} {protocol}] đợt {episode}: {perf_counter() - step:.0f}s{'' if fresh else ' (dùng phân hoạch đã có)'} | {done}/{total} | tổng {(perf_counter() - clock) / 60:.1f} phút", flush=True)
        seconds[f"{campaign}:{protocol}"] = round(perf_counter() - tick, 1)
    null = pd.read_csv(out_dir / out["null_g"])
    check_null(null, cfg)
    gates = {gate["text"]: "đạt" if gate.get("checked", True) else "không có số cũ để so" for gate in cfg["gates"].values() if isinstance(gate, dict)}
    params = run_g_v4.null_params(cfg)
    write_run(out_dir / out["run"], "run", state, cfg, gates=gates, rows=dict(found=len(null), expected=cfg["expected_rows"]["null_g"]), n_perm=params["n_perm"], perm_seed=params["seed"], episodes_clustered_this_session=clustered, runtime_s_by_cell_this_session=seconds, runtime_s_this_session=round(perf_counter() - clock, 1), new_partitions_sha256=hashes)
    print(f"run xong: {len(null)} dòng, mọi cổng đạt, {(perf_counter() - clock) / 60:.1f} phút.", flush=True)


def cmd_summarize(cfg):
    state = run_g_v4.guard(cfg)
    out_dir, out = ROOT / PATHS[cfg["outputs"]["dir_key"]], cfg["outputs"]
    check_run(out_dir / out["run"], cfg)
    null = pd.read_csv(out_dir / out["null_g"])
    check_null(null, cfg)
    g_excess = g_excess_table(null, cfg)
    tables = dict(g_excess=g_excess, table4=table4(g_excess, cfg))
    found, expected = {name: len(table) for name, table in tables.items()}, {name: cfg["expected_rows"][name] for name in tables}
    if found != expected:
        raise AssertionError(f"Số dòng {found} khác {expected}.")
    result = reading(g_excess, cfg)
    for name, table in tables.items():
        write_csv(table, out_dir / out[name])
    write_run(out_dir / out["run"], "summarize", state, cfg, rows=dict(found=found, expected=expected), reading=result)
    print(g_excess[["method", "campaign", "protocol", "n", "mean", "lo", "hi", "p_sign_flip", "p_holm", "seed_mean_range", "verdict"]].to_string(index=False))
    for name in ("B1", "B0"):
        print(f"{name}: {result[name]['line']} | {result[name]['read']}")
    print(f"summarize xong: {found}.", flush=True)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "run", "summarize"])
    command = parser.parse_args(argv).command
    {"check": cmd_check, "run": cmd_run, "summarize": cmd_summarize}[command](load_cfg())


if __name__ == "__main__":
    main()
