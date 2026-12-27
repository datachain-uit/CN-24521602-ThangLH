"""G-v4 (Review-2026-12-20 §6.4, §6.1 A4, B1, B2): G vượt null của B1-chuẩn dưới v4 ở Catalonia, Iran_5 từ phân hoạch đã lưu của D2 (Leiden seed 42); Russia_5 lấy từ r5_null_g.csv (3 seed và riêng seed 42).

Chỉ chạy null hoán vị nhãn, không phân cụm lại. Quy tắc đọc Review-2026-12-12 §6.2 (src/eval/episode_rule.py), tham số dẫn từ configs/g_v4.json.
check: cổng 1–4 (không null, không G, không ghi tệp). run: cổng rồi null, ghi g_v4_null_g.csv từng dòng, chạy tiếp theo khóa. summarize: g_v4_g_excess.csv, g_v4_table4.csv, run.json.
run và summarize chỉ chạy khi cây sạch và src, scripts, configs trùng tag g-v4-v1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import run_d2  # noqa: E402
from scripts.run_b1_r5 import NULL_COLUMNS, NullRecorder  # noqa: E402
from scripts.run_p6_vc import git_state  # noqa: E402
from scripts.run_t7 import check_ignored, package_versions  # noqa: E402
from scripts.summarize_qt19 import PATHS, read_json, write_csv  # noqa: E402
from scripts.summarize_qt20 import load_null_real  # noqa: E402
from src.eval.episode_rule import add_holm, episode_values, read_rule, sign_flip_row  # noqa: E402
from src.eval.metrics import partition_metrics  # noqa: E402
from src.eval.protocol_v3 import f1_floor  # noqa: E402
from src.eval.t7_checkpoints import observe  # noqa: E402
from src.eval.w1 import load_w1_config  # noqa: E402

RECORDER_ARGS = {"main": ("P6", "main"), "VC": ("VC", "B1_chuan")}
NULL_PARAMS = ["n_perm", "seed", "quantile"]
GX_COLUMNS = ["mode", "campaign", "protocol", "method", "role", "leiden_seeds", "n_leiden_seeds", "source_file", "n", "mean", "lo", "hi", "median", "n_pos", "verdict", "p_sign_flip", "p_min", "p_holm", "holm_m", "holm_family", "p_holm_seed42", "share_above_p95", "floor_mean", "g_mean", "g_null_mean_mean"]
TABLE4_COLUMNS = ["mode", "campaign", "protocol", "leiden_seeds_note", "n_episodes", "n_pos", "mean", "lo", "hi", "p", "p_min", "p_holm", "holm_m", "verdict", "floor_mean", "g_mean"]


# --- Config ---
def lookup(ref):
    value = read_json(ROOT / ref["file"])
    for part in ref["key"].split("."):
        value = value[part]
    return value


def resolve(node):
    """Thay mọi {file, key} bằng giá trị được dẫn."""
    if isinstance(node, dict):
        return lookup(node) if set(node) == {"file", "key"} else {key: resolve(value) for key, value in node.items()}
    return [resolve(value) for value in node] if isinstance(node, list) else node


def load_cfg():
    return resolve(read_json(ROOT / PATHS["g_v4_config"]))


def config_sha():
    """sha256 của config ở dạng LF, vì giá trị đã ghi sinh từ tệp LF."""
    return hashlib.sha256((ROOT / PATHS["g_v4_config"]).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def null_params(cfg):
    """Tham số null cho NullRecorder; dừng nếu khác null_g của r5 (null_g.same_as)."""
    block = cfg["null_g"]
    params = dict({key: block["params"][key] for key in NULL_PARAMS}, tolerance=block["tolerance"])
    other = {key: block["same_as"][key] for key in params}
    if params != other:
        raise AssertionError(f"Tham số null {params} khác của r5 {other}.")
    return params


def make_recorder(path, cfg):
    """NullRecorder của B1-R5 với danh sách K của B0 rỗng: chỉ ghi dòng B1_chuan."""
    return NullRecorder(path, dict(d1=dict(null_g=null_params(cfg)), t7=dict(b0_clusters=[])), config_sha())


# --- Cổng kiểm ---
def gate_unit(partition, history, current, mark, f1_ref, tolerance, label):
    """Cổng 3, 4 của một đợt; dừng khi sai."""
    if partition is None:
        raise SystemExit(f"DỪNG: thiếu hoặc hỏng phân hoạch {label}.")
    if set().union(*partition) != set(history["accountid"].astype(str)):
        raise SystemExit(f"DỪNG: cổng 3, tập nút của phân hoạch {label} khác D(tau).")
    population = set(current["accountid"].astype(str))
    truth = set(current.loc[~current["is_control"], "accountid"].astype(str))
    if (len(truth), len(population) - len(truth)) != (int(mark["n_io"]), int(mark["n_ctrl"])):
        raise SystemExit(f"DỪNG: cổng 4, tập đánh giá {label} khác n_io, n_ctrl.")
    if not abs(partition_metrics(partition, population, truth)["f1_star"] - f1_ref) <= tolerance:
        raise SystemExit(f"DỪNG: cổng 4, F1* tính lại của {label} lệch d2_per_episode.csv.")


def gate_hashes(part_dir, campaign, protocol, episodes, expected):
    """Cổng 1: đúng tập tệp và sha256 của reports/D2/run.json."""
    found = [run_d2.partition_path(part_dir, campaign, protocol, episode) for episode in episodes]
    paths = {str(path.relative_to(part_dir)).replace("\\", "/"): path for path in found}
    if set(paths) != set(expected):
        raise SystemExit(f"DỪNG: cổng 1, tập phân hoạch {campaign} {protocol} khác reports/D2/run.json.")
    bad = [name for name, path in paths.items() if not path.is_file() or run_d2.sha256(path) != expected[name]]
    if bad:
        raise SystemExit(f"DỪNG: cổng 1, sha256 lệch hoặc thiếu tệp: {bad}.")


def verified_units(cfg):
    """Cổng 1–4 cho mọi combo của D2; trả [(campaign, protocol, source, [(mark, partition)])]."""
    paths, d2, _, vc, t7 = run_d2.load_cfgs()
    part_cfg, tolerance = cfg["partitions"], cfg["null_g"]["tolerance"]
    part_dir = ROOT / paths["partitions_dir"] / part_cfg["subdir"]
    check_ignored(part_dir)
    run, table = read_json(ROOT / part_cfg["verify_sha256_from"]), pd.read_csv(ROOT / part_cfg["per_episode"])
    out = []
    for campaign in part_cfg["campaigns"]:
        data = run_d2.load_campaign(campaign, paths, t7)
        for protocol in part_cfg["protocol_labels"]:
            ref = table.loc[table["campaign"].eq(campaign) & table["protocol"].eq(protocol) & np.isclose(table["q"], part_cfg["q"])].set_index("episode")
            gate_hashes(part_dir, campaign, protocol, ref.index, run["combos"][f"{campaign}:{protocol}"]["partitions_sha256"])
            source, marks = run_d2.marks_for(protocol, data, d2, vc, t7, campaign)
            run_d2.check_marks(marks, ref, campaign, protocol)
            units = []
            for mark in marks.to_dict("records"):
                partition = run_d2.read_partition(run_d2.partition_path(part_dir, campaign, protocol, mark["episode"]), mark, part_cfg["leiden_seed"])
                history, current = observe(source, mark["tau"], mark["episode"])
                gate_unit(partition, history, current, mark, float(ref.loc[int(mark["episode"]), "f1_star"]), tolerance, f"{campaign} {protocol} đợt {mark['episode']}")
                units.append((mark, partition))
            print(f"[{campaign} {protocol}] {len(units)} đợt: cổng 1 đạt | cổng 2 đạt | cổng 3 đạt | cổng 4 đạt", flush=True)
            out.append((campaign, protocol, source, units))
    return out


# --- Bảo vệ lượt chính thức ---
def same_as_tag(tag):
    return subprocess.run(["git", "diff", "--quiet", tag, "--", "src", "scripts", "configs"], cwd=ROOT, capture_output=True, check=False).returncode == 0


def guard(cfg):
    state = git_state()
    if state["code_dirty"] or not same_as_tag(cfg["tag"]):
        raise SystemExit(f"TỪ CHỐI: cần cây sạch và src, scripts, configs trùng tag {cfg['tag']} (code_dirty={state['code_dirty']}, tags={state['tags']}).")
    return state


def update_run(path, part, state, cfg, **fields):
    """Cập nhật run.json: khóa chung và khối của lệnh con."""
    payload = read_json(path) if path.is_file() else dict(task="G-v4", review=cfg["review"])
    payload.update(tag=cfg["tag"], commit=state["commit"], code_dirty=state["code_dirty"], packages=package_versions(), python=sys.version.split()[0], config=PATHS["g_v4_config"], config_sha256=config_sha())
    payload[part] = dict(fields, commit=state["commit"], code_dirty=state["code_dirty"], updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# --- Tổng hợp ---
def snap(values, zero_tol):
    return values.where(values.abs() >= zero_tol, 0.0)


def episode_table(frame, zero_tol):
    """Một dòng mỗi đợt: trung bình các Leiden seed của value (G vượt null), floor, g, g_null_mean; dừng nếu một đợt có hơn 1 tau."""
    if frame.groupby("episode")["tau"].nunique().ne(1).any():
        raise AssertionError("Dưới v4 mỗi đợt phải có đúng 1 tau.")
    table = frame.assign(value=snap(frame["g"] - frame["g_null_mean"], zero_tol)).groupby("episode")[["value", "floor", "g", "g_null_mean"]].mean()
    return table.assign(value=snap(table["value"], zero_tol))


def cell_row(frame, seeds, cfg):
    """Các cột số của một ô; mỗi đợt phải có đúng các Leiden seed đã chốt."""
    if frame.empty or any(sorted(found) != sorted(seeds) for _, found in frame.groupby("episode")["leiden_seed"]):
        raise AssertionError(f"Có đợt không đủ đúng các Leiden seed {seeds}.")
    zero_tol = cfg["episode_value"]["zero_tol"]
    table = episode_table(frame, zero_tol)
    return dict(read_rule(table["value"], cfg["reading_rule"]), p_min=sign_flip_row(table["value"], zero_tol)["p_min"], share_above_p95=float(frame["above_p95"].astype(bool).mean()), floor_mean=float(table["floor"].mean()), g_mean=float(table["g"].mean()), g_null_mean_mean=float(table["g_null_mean"].mean()))


def g_excess_table(null_new, cfg):
    """6 ô họ chính và các ô độ nhạy seed 42, kèm p_Holm của hai họ."""
    cells, extra = cfg["cells"], cfg["sensitivity_seed42"]
    jobs = [(campaign, item["seeds"], item["from"], "main") for campaign, item in cells["campaigns"].items()]
    jobs += [(campaign, extra["seeds"], cells["campaigns"][campaign]["from"], extra["role"]) for campaign in extra["campaigns"]]
    new_name = f"{PATHS[cfg['outputs']['dir_key']]}/{cfg['outputs']['null_g']}"
    rows = []
    for campaign, seeds, origin, role in jobs:
        is_new = origin == "g_v4_null_g"
        frame = null_new if is_new else pd.read_csv(ROOT / origin)
        for protocol in cells["protocols"]:
            part = frame.loc[frame["campaign"].eq(campaign) & frame["protocol"].eq(protocol) & frame["method"].eq(cells["method"]) & frame["leiden_seed"].isin(seeds)]
            label = str(seeds[0]) if len(seeds) == 1 else f"{min(seeds)}-{max(seeds)}"
            family = cfg["holm"]["family"] if role == "main" else extra["holm"]["family"]
            rows.append(dict(mode=cells["mode"], campaign=campaign, protocol=protocol, method=cells["method"], role=role, leiden_seeds=label, n_leiden_seeds=len(seeds), source_file=new_name if is_new else origin, holm_family=family, **cell_row(part, seeds, cfg)))
    table = pd.DataFrame(rows)
    main, p_col = table["role"].eq("main"), cfg["holm"]["p_col"]
    chosen = add_holm(table, ["mode", "method"], p_col, main)
    seed42 = add_holm(table, ["mode", "method"], p_col, table["n_leiden_seeds"].eq(1))
    sizes = (int(main.sum()), int(seed42["holm_m"].notna().sum()))
    if sizes != (cfg["holm"]["cells"], extra["holm"]["cells"]):
        raise AssertionError(f"Số ô của hai họ Holm {sizes} khác config.")
    return chosen.assign(p_holm_seed42=seed42["p_holm"], holm_m=chosen["holm_m"].where(main, seed42["holm_m"]))[GX_COLUMNS]


def w1_table(cfg):
    """6 ô W1 của B1 từ qt20_w1_g_excess.csv, thêm p_Holm, p_min, mức sàn và G (từ w1_null_g.csv, gộp như QT20)."""
    spec = cfg["table4"]["w1_g_excess"]
    table = pd.read_csv(ROOT / spec["file"])
    for column, value in spec["filter"].items():
        table = table.loc[table[column].eq(value)]
    table = add_holm(table.reset_index(drop=True), ["method"], cfg["holm"]["p_col"])
    null = load_null_real(ROOT / cfg["table4"]["w1_floor_g"]["file"], read_json(ROOT / PATHS["qt20_config"]), load_w1_config()["methods"]["leiden_seeds"])
    null = null.assign(floor=[f1_floor(int(n_io), int(n_eval - n_io)) for n_io, n_eval in zip(null["n_io"], null["n_eval"])])
    rows = []
    for row in table.to_dict("records"):
        part = null.loc[null["campaign"].eq(row["campaign"]) & null["protocol"].eq(row["protocol"]) & null["method"].eq(row["method"])]
        values = episode_values(part, "value")
        if len(values) != row["n_episodes"] or not abs(values.mean() - row["mean"]) <= 1e-12:
            raise AssertionError(f"W1 {row['campaign']} {row['protocol']}: giá trị đợt khác qt20_w1_g_excess.csv.")
        rows.append(dict(row, mode="W1", leiden_seeds_note=cfg["table4"]["leiden_seeds_note"]["3"], p=row["p_sign_flip"], p_min=sign_flip_row(values, cfg["episode_value"]["zero_tol"])["p_min"], floor_mean=float(episode_values(part, "floor").mean()), g_mean=float(episode_values(part, "g_observed").mean())))
    return pd.DataFrame(rows)[TABLE4_COLUMNS]


def table4(g_excess, cfg):
    """Bảng ghép cho Bảng 4 của bài 1: v4 (họ chính) rồi W1."""
    main = g_excess.loc[g_excess["role"].eq("main")].rename(columns={"n": "n_episodes", "p_sign_flip": "p"})
    main = main.assign(leiden_seeds_note=main["n_leiden_seeds"].astype(str).map(cfg["table4"]["leiden_seeds_note"]))
    return pd.concat([main[TABLE4_COLUMNS], w1_table(cfg)], ignore_index=True)


def seed_difference(g_excess, cfg):
    """reading_prespecified.seed_difference: verdict theo seed 42 so với trung bình 3 seed, từng giao thức."""
    extra = cfg["sensitivity_seed42"]
    part = g_excess.loc[g_excess["campaign"].isin(extra["campaigns"])].set_index(["campaign", "protocol", "role"])
    pairs = [(part.loc[(*key, "main")], part.loc[(*key, extra["role"])]) for key in sorted({key[:2] for key in part.index})]
    return dict(verdict_differs=any(a["verdict"] != b["verdict"] for a, b in pairs), max_abs_mean_diff=max(abs(float(a["mean"]) - float(b["mean"])) for a, b in pairs))


def check_null_file(null, cfg):
    """Đủ số dòng, đúng khóa, config_hash và F1* so với d2_per_episode.csv."""
    ref = pd.read_csv(ROOT / cfg["partitions"]["per_episode"])
    ref = ref.assign(protocol=ref["protocol"].map(cfg["partitions"]["protocol_labels"]))
    merged = null.merge(ref, on=["campaign", "protocol", "episode"], suffixes=("", "_d2"), validate="one_to_one")
    same_run = list(null.columns) == NULL_COLUMNS and set(null["config_hash"]) == {config_sha()} and set(null["method"]) == set(cfg["null_g"]["methods"])
    complete = len(null) == len(merged) == len(ref) == cfg["expected_rows"]["null_g"]
    if not (complete and same_run and (merged["f1_star"] - merged["f1_star_d2"]).abs().le(cfg["null_g"]["tolerance"]).all()):
        raise SystemExit("DỪNG: g_v4_null_g.csv thiếu dòng hoặc không khớp config, d2_per_episode.csv.")


# --- Lệnh ---
def cmd_check(cfg):
    null_params(cfg)
    total = sum(len(units) for *_, units in verified_units(cfg))
    print(f"check xong: {total} đơn vị, cổng 1–4 đạt; không tính null, không ghi tệp.", flush=True)


def cmd_run(cfg):
    state, clock = guard(cfg), perf_counter()
    out_dir, out = ROOT / PATHS[cfg["outputs"]["dir_key"]], cfg["outputs"]
    combos = verified_units(cfg)
    recorder = make_recorder(out_dir / out["null_g"], cfg)
    for campaign, protocol, source, units in combos:
        name, method = RECORDER_ARGS[protocol]
        for mark, partition in units:
            recorder(name, campaign, source, mark, method, cfg["partitions"]["leiden_seed"], partition)
        print(f"[{campaign} {protocol}] null xong {len(units)} đợt", flush=True)
    null = pd.read_csv(out_dir / out["null_g"])
    check_null_file(null, cfg)
    committed = read_json(ROOT / cfg["partitions"]["verify_sha256_from"])["combos"]
    hashes = {name: value for campaign, protocol, *_ in combos for name, value in committed[f"{campaign}:{protocol}"]["partitions_sha256"].items()}
    seconds = {f"{campaign}:{protocol}": round(float(part["runtime_null_s"].sum()), 2) for (campaign, protocol), part in null.groupby(["campaign", "protocol"])}
    params = null_params(cfg)
    update_run(out_dir / out["run"], "run", state, cfg, gates={text: "đạt" for text in cfg["gates"]}, rows=dict(found=len(null), expected=cfg["expected_rows"]["null_g"]), n_perm=params["n_perm"], perm_seed=params["seed"], runtime_null_s=seconds, runtime_s=round(perf_counter() - clock, 1), partitions_sha256=hashes)
    print(f"run xong: {len(null)} dòng, {perf_counter() - clock:.0f}s.", flush=True)


def cmd_summarize(cfg):
    state = guard(cfg)
    out_dir, out = ROOT / PATHS[cfg["outputs"]["dir_key"]], cfg["outputs"]
    null = pd.read_csv(out_dir / out["null_g"])
    check_null_file(null, cfg)
    g_excess = g_excess_table(null, cfg)
    tables = dict(g_excess=g_excess, table4=table4(g_excess, cfg))
    found = {name: len(table) for name, table in tables.items()}
    expected = {name: cfg["expected_rows"][name] for name in tables}
    if found != expected:
        raise AssertionError(f"Số dòng {found} khác {expected}.")
    for name, table in tables.items():
        write_csv(table, out_dir / out[name])
    update_run(out_dir / out["run"], "summarize", state, cfg, rows=dict(found=found, expected=expected), russia5_seed42_vs_mean3=seed_difference(g_excess, cfg))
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
