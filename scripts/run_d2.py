"""D2 (Review-2026-11-28 §6.2): B1-chuẩn seed 42 tại q = 25% (main = P6 main, VC), lưu phân hoạch, recall cụm F1* theo tầng days_history, quy tắc R2.

Phân hoạch (có accountid) ghi vào partitions_dir/<partitions_subdir> của configs (đã .gitignore, kiểm bằng git check-ignore), một parquet mỗi (chiến dịch, giao thức, đợt);
chạy tiếp theo khóa: đợt đã có tệp hợp lệ thì bỏ qua. --from-partitions: chỉ tính lại số đo, không chạy Leiden.
F1* tính lại từ phân hoạch phải khớp F1* seed 42 đã commit (reports/P6, reports/VC); lệch thì dừng, không ghi kết quả. Ra reports/D2/ (không accountid).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_p6_vc import read_results  # noqa: E402
from scripts.run_p6_vc import git_state, load_campaign  # noqa: E402
from scripts.run_t7 import check_ignored, package_versions  # noqa: E402
from src.eval.d2_presence_tiers import assert_no_accountid, episode_metrics, r2_conclusion, r2_summary, tier_bins  # noqa: E402
from src.eval.p6_variants import io_marks, method_rows, p6_rows, vc_marks, vc_stream  # noqa: E402
from src.eval.protocol_v3 import f1_floor, normalized_gain  # noqa: E402
from src.eval.t7_checkpoints import format_tau, load_config, observe  # noqa: E402

PART_COLUMNS = ["campaign", "protocol", "episode", "q", "tau", "seed", "accountid", "cluster"]
CONFIG_HASH = "d2"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cfgs():
    paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    read = lambda path: json.loads((ROOT / path).read_text(encoding="utf-8"))
    return paths, read(paths["d2_config"]), read("configs/p6.json"), read("configs/vc.json"), load_config()


def output_columns(labels):
    tiers = [f"n_io_{name}" for name in labels] + [f"recall_{name}" for name in labels]
    return ["campaign", "protocol", "episode", "q", "tau", "n_io", "n_ctrl", "io_actions_episode", "f1_floor", "f1_star", "f1_star_committed", "f1_match", "f1_star_t12_mean5", "G", "best_cluster_size", "n_io_in_cluster", "n_ctrl_in_cluster", *tiers, "delta", "ctrl_ge2_share_in_cluster", "ctrl_ge2_share_eval"]


# --- Phân hoạch trên đĩa ---
def partition_path(directory, campaign, protocol, episode):
    return Path(directory) / campaign / protocol / f"episode{int(episode)}.parquet"


def write_partition(path, partition, campaign, protocol, mark, seed):
    """Ghi nguyên tử (tệp tạm rồi os.replace); cluster = vị trí cụm trong danh sách (giữ thứ tự cho phá hòa)."""
    records = [(node, index) for index, community in enumerate(partition) for node in sorted(community)]
    frame = pd.DataFrame(records, columns=["accountid", "cluster"]).assign(campaign=campaign, protocol=protocol, episode=int(mark["episode"]), q=float(mark["q"]), tau=format_tau(mark["tau"]), seed=int(seed))
    frame = frame.assign(accountid=frame["accountid"].astype(str), cluster=frame["cluster"].astype(int))[PART_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def read_partition(path, mark, seed):
    """Đọc lại danh sách cụm theo thứ tự cluster; None nếu tệp không hợp lệ (thiếu, hỏng, sai tau/seed, accountid trùng, cluster không liên tục)."""
    try:
        frame = pd.read_parquet(path)
    except Exception:  # noqa: BLE001 — tệp hỏng coi như chưa có
        return None
    if list(frame.columns) != PART_COLUMNS or frame.empty:
        return None
    if set(frame["tau"]) != {format_tau(mark["tau"])} or set(frame["seed"].astype(int)) != {int(seed)} or set(frame["episode"].astype(int)) != {int(mark["episode"])}:
        return None
    if frame["accountid"].duplicated().any() or sorted(frame["cluster"].unique()) != list(range(frame["cluster"].nunique())):
        return None
    return [set(group["accountid"].astype(str)) for _, group in frame.groupby("cluster", sort=True)]


# --- Mốc, B1 và đối chiếu ---
def marks_for(protocol, data, d2, vc, t7, campaign):
    """(luồng B1 nhận, mốc eligible io_pct tại q): main = luồng gốc + io_marks (như P6); VC = vc_stream + vc_marks (như run_p6_vc)."""
    stream, daily, episodes, checkpoints, rules = data
    if protocol == "main":
        source, marks = stream, io_marks(checkpoints, [d2["q"]])
    else:
        goc = io_marks(checkpoints, vc["q_values"], vc["day_values"])
        source = vc_stream(stream, daily, episodes, vc["k_c"][campaign], rules, t7["control_min"])
        marks = vc_marks(source, episodes, rules, vc["q_values"], goc, vc["day_values"])
    keep = marks["checkpoint_type"].eq("io_pct") & np.isclose(marks["q"].astype(float), d2["q"]) & marks["eligible"].astype(bool)
    return source, marks.loc[keep].reset_index(drop=True)


def run_b1(protocol, source, mark, campaign, d2, p6, t7):
    """Một phân hoạch B1-chuẩn seed 42 bằng đúng hàm của lần chạy đã commit (p6_rows main / method_rows VC) qua partition_fn; trả (partition, f1_star của dòng)."""
    seed, found = d2["seed"], []
    keep = lambda name, s, partition: found.append(partition) if s == seed else None
    if protocol == "main":
        rows = list(p6_rows(source, mark, campaign, ["main"], [seed], int(p6["cap_k_p6"][campaign]), t7, CONFIG_HASH, set(), None, partition_fn=keep))
    else:
        rows = list(method_rows("VC", "vc", source, mark, campaign, [d2["method"]], [seed], False, False, t7, CONFIG_HASH, set(), partition_fn=keep))
    if len(found) != 1 or len(rows) != 1:
        raise AssertionError(f"{campaign} {protocol} đợt {mark['episode']}: cần đúng 1 phân hoạch/1 dòng seed {seed}.")
    return found[0], float(rows[0]["f1_star"])


def committed_table(d2, p6, vc, campaign, protocol):
    """Dòng B1-chuẩn seed 42, q, eligible của CSV đã commit, đánh chỉ số theo episode."""
    spec = d2["committed"][protocol]
    directory = ROOT / (p6 if protocol == "main" else vc)["output_dir"]
    frame = read_results(directory, spec["file"].replace("<campaign>", campaign))
    keep = frame["protocol"].eq(spec["protocol"]) & frame["variant"].eq(spec["variant"]) & frame["method"].eq(d2["method"]) & frame["seed"].eq(d2["seed"]) & np.isclose(frame["q"].astype(float), d2["q"]) & frame["eligible"].astype(bool)
    frame = frame.loc[keep]
    if frame["episode"].duplicated().any():
        raise AssertionError(f"CSV đã commit có đợt trùng ({campaign}, {protocol}).")
    return frame.set_index("episode")


def t12_table(paths, d2):
    frame = pd.read_csv(ROOT / paths["t12_output_dir"] / "t12_per_episode.csv")
    frame = frame.loc[frame["method"].eq(d2["method"]) & np.isclose(frame["q"].astype(float), d2["q"])]
    return frame.set_index(["campaign", "episode"])["f1"]


def check_marks(marks, committed, campaign, protocol):
    """Tập đợt eligible và (tau, n_io, n_ctrl) phải khớp CSV đã commit; lệch thì dừng."""
    ours = set(marks["episode"].astype(int))
    theirs = set(committed.index.astype(int))
    if ours != theirs:
        raise SystemExit(f"DỪNG: tập đợt eligible của {campaign} {protocol} khác CSV đã commit (thiếu {sorted(theirs - ours)}, thừa {sorted(ours - theirs)}).")
    for mark in marks.to_dict("records"):
        ref = committed.loc[int(mark["episode"])]
        if format_tau(mark["tau"]) != format_tau(ref["tau"]) or int(mark["n_io"]) != int(ref["n_io"]) or int(mark["n_ctrl"]) != int(ref["n_ctrl"]):
            raise SystemExit(f"DỪNG: mốc {campaign} {protocol} đợt {mark['episode']} lệch tau/n_io/n_ctrl so với CSV đã commit.")


def combo_rows(campaign, protocol, source, marks, committed, t12, d2, part_dir, ids):
    """Số đo D2 của mọi đợt từ phân hoạch đã lưu; dừng nếu thiếu phân hoạch, sai tập nút hoặc F1* lệch CSV đã commit."""
    tiers, labels = d2["tiers"], d2["tiers"]["labels"]
    rows, tied, hashes = [], 0, {}
    for mark in marks.to_dict("records"):
        path = partition_path(part_dir, campaign, protocol, mark["episode"])
        partition = read_partition(path, mark, d2["seed"])
        if partition is None:
            raise SystemExit(f"DỪNG: thiếu hoặc hỏng phân hoạch {campaign} {protocol} đợt {mark['episode']}.")
        history, current = observe(source, mark["tau"], mark["episode"])
        if set().union(*partition) != set(history["accountid"].astype(str)):
            raise SystemExit(f"DỪNG: tập nút của phân hoạch {campaign} {protocol} đợt {mark['episode']} khác D(tau).")
        ids.update(history["accountid"].astype(str))
        found = episode_metrics(partition, history, current, mark["tau"], tier_bins(tiers["bins"]), labels, tiers["min_io_per_tier"], d2["control_share"]["min_days"])
        if found["n_io_eval"] != int(mark["n_io"]) or found["n_ctrl_eval"] != int(mark["n_ctrl"]):
            raise SystemExit(f"DỪNG: tập đánh giá {campaign} {protocol} đợt {mark['episode']} khác n_io/n_ctrl của mốc.")
        ref = float(committed.loc[int(mark["episode"]), "f1_star"])
        match = bool(abs(found["f1_star"] - ref) <= d2["committed"]["f1_tolerance"])
        floor = float(f1_floor(int(mark["n_io"]), int(mark["n_ctrl"])))
        high, low = f"recall_{d2['r2']['high_tier']}", f"recall_{d2['r2']['low_tier']}"
        t12_value = float(t12.get((campaign, int(mark["episode"])), np.nan)) if protocol == "main" else np.nan
        row = dict(campaign=campaign, protocol=protocol, episode=int(mark["episode"]), q=float(mark["q"]), tau=format_tau(mark["tau"]), n_io=int(mark["n_io"]), n_ctrl=int(mark["n_ctrl"]), io_actions_episode=int(mark["io_actions_episode"]), f1_floor=floor, f1_star_committed=ref, f1_match=match, f1_star_t12_mean5=t12_value, G=float(normalized_gain(found["f1_star"], floor)), **{k: v for k, v in found.items() if k not in ("n_tied", "n_io_eval", "n_ctrl_eval")})
        row["delta"] = row[high] - row[low]
        rows.append(row)
        tied += int(found["n_tied"] > 1)
        hashes[str(path.relative_to(part_dir)).replace("\\", "/")] = sha256(path)
    frame = pd.DataFrame(rows, columns=output_columns(labels))
    bad = frame.loc[~frame["f1_match"], "episode"].tolist()
    if bad:
        raise SystemExit(f"DỪNG: F1* tính lại lệch CSV đã commit ở {campaign} {protocol}, đợt {bad}. Không ghi kết quả.")
    return frame, tied, hashes


# --- Tổng hợp ---
def r2_table(per_episode, d2):
    r2, labels, out = d2["r2"], d2["tiers"]["labels"], []
    for (campaign, protocol), part in per_episode.groupby(["campaign", "protocol"], sort=False):
        found = r2_summary(part, r2["low_tier"], r2["high_tier"], r2["min_mean_delta"], r2["n_boot"], r2["boot_seed"], r2["min_episodes"])
        means = {f"mean_recall_{name}": part[f"recall_{name}"].mean() for name in labels}
        out.append(dict(campaign=campaign, protocol=protocol, primary=protocol == r2["primary_protocol"], **found, **means, mean_ctrl_ge2_share_in_cluster=part["ctrl_ge2_share_in_cluster"].mean(), mean_ctrl_ge2_share_eval=part["ctrl_ge2_share_eval"].mean()))
    return pd.DataFrame(out)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", nargs="+", default=None, help="Chiến dịch (mặc định mọi chiến dịch trong run_order của configs/d2.json).")
    parser.add_argument("--protocol", nargs="+", default=None, choices=["main", "VC"], help="Giao thức (mặc định cả hai).")
    parser.add_argument("--from-partitions", action="store_true", help="Chỉ tính lại số đo từ phân hoạch đã lưu, không chạy Leiden.")
    parser.add_argument("--deviation", action="append", default=[], help="Ghi một sai lệch so với kế hoạch vào deviations của run.json (lặp được).")
    parser.add_argument("--output-dir", default=None, help="Chạy thử: thư mục ra ngoài reports/ (phân hoạch vào <partitions_subdir>/_dryrun).")
    parser.add_argument("--allow-dirty", action="store_true", help="Chỉ dùng kèm --output-dir: cho chạy khi code_dirty hoặc HEAD chưa có tag d2-v1*.")
    args = parser.parse_args(argv)
    if args.allow_dirty and not args.output_dir:
        raise SystemExit("--allow-dirty chỉ dùng với --output-dir (chạy thử ngoài reports/).")
    return args


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    started, clock = now(), perf_counter()
    paths, d2, p6, vc, t7 = load_cfgs()
    if float(d2["r2"]["ci_lo_gt"]) != 0.0:
        raise SystemExit("r2.ci_lo_gt phải bằng 0 (compare cố định cận dưới CI > 0).")
    state = git_state()
    if not args.allow_dirty and (state["code_dirty"] or not any(tag.startswith("d2-v1") for tag in state["tags"])):
        raise SystemExit(f"TỪ CHỐI: cần cây sạch và HEAD có tag d2-v1* (code_dirty={state['code_dirty']}, tags={state['tags']}).")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else ROOT / paths["d2_output_dir"]
    if args.output_dir and (out_dir == ROOT or ROOT / "reports" in [out_dir, *out_dir.parents]):
        raise SystemExit("--output-dir phải nằm ngoài reports/ của repo.")
    part_root = ROOT / paths["partitions_dir"]
    part_dir = part_root / d2["partitions_subdir"] / ("_dryrun" if args.output_dir else "")
    if part_root not in part_dir.parents:
        raise SystemExit("Thư mục phân hoạch phải nằm trong partitions_dir.")
    check_ignored(part_dir)
    combos = [(c, p) for c, p in d2["run_order"] if (args.campaign is None or c in args.campaign) and (args.protocol is None or p in args.protocol)]
    if not combos:
        raise SystemExit("Không có tổ hợp (chiến dịch, giao thức) nào được chọn.")
    print(f"commit {state['commit']} tags {state['tags']} code_dirty={state['code_dirty']} combos={combos} from_partitions={args.from_partitions}", flush=True)
    t12 = t12_table(paths, d2)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {name: out_dir / file for name, file in d2["outputs"].items()}
    run = json.loads(outputs["run"].read_text(encoding="utf-8")) if outputs["run"].is_file() else dict(task="D2", review=d2["review"], created_utc=started, config=d2, combos={}, sessions=[], deviations=[])
    run["deviations"] = [*run.get("deviations", []), *({"utc": started, "text": text} for text in args.deviation)]
    session = dict(started_utc=started, commit=state["commit"], tags=state["tags"], code_dirty=state["code_dirty"], args=vars(args), python=sys.version.split()[0], platform=platform.platform(), cpu_count=os.cpu_count())
    per_episode = pd.read_csv(outputs["per_episode"]) if outputs["per_episode"].is_file() else pd.DataFrame(columns=output_columns(d2["tiers"]["labels"]))
    ids, data_cache = set(), {}
    for campaign, protocol in combos:
        tick = perf_counter()
        if campaign not in data_cache:
            data_cache.clear()
            data_cache[campaign] = load_campaign(campaign, paths, t7)
        source, marks = marks_for(protocol, data_cache[campaign], d2, vc, t7, campaign)
        committed = committed_table(d2, p6, vc, campaign, protocol)
        check_marks(marks, committed, campaign, protocol)
        load_s, b1_s, ran = perf_counter() - tick, 0.0, 0
        if not args.from_partitions:
            for mark in marks.to_dict("records"):
                path = partition_path(part_dir, campaign, protocol, mark["episode"])
                if read_partition(path, mark, d2["seed"]) is not None:
                    continue
                step = perf_counter()
                partition, f1_row = run_b1(protocol, source, mark, campaign, d2, p6, t7)
                b1_s += perf_counter() - step
                ran += 1
                ref = float(committed.loc[int(mark["episode"]), "f1_star"])
                if abs(f1_row - ref) > d2["committed"]["f1_tolerance"]:
                    raise SystemExit(f"DỪNG: F1* B1 {campaign} {protocol} đợt {mark['episode']} lệch CSV đã commit ({f1_row!r} vs {ref!r}).")
                write_partition(path, partition, campaign, protocol, mark, d2["seed"])
                print(f"[{campaign} {protocol}] đợt {mark['episode']}: {perf_counter() - step:.0f}s | tổ hợp {perf_counter() - tick:.0f}s", flush=True)
        frame, tied, hashes = combo_rows(campaign, protocol, source, marks, committed, t12, d2, part_dir, ids)
        per_episode = pd.concat([per_episode.loc[~(per_episode["campaign"].eq(campaign) & per_episode["protocol"].eq(protocol))], frame], ignore_index=True)
        key = f"{campaign}:{protocol}"
        previous = run["combos"].get(key, {})
        run["combos"][key] = dict(commit=state["commit"], tags=state["tags"], code_dirty=state["code_dirty"], n_episodes=len(frame), n_f1_match_false=int((~frame["f1_match"]).sum()), n_episodes_f1_tied=tied, episodes_b1_run_this_session=ran, runtime_b1_s=round(previous.get("runtime_b1_s", 0.0) + b1_s, 1) if not args.from_partitions else previous.get("runtime_b1_s"), runtime_load_s=round(load_s, 1), runtime_total_s_last_session=round(perf_counter() - tick, 1), partitions_sha256=hashes, updated_utc=now())
        print(f"[{campaign} {protocol}] xong: {len(frame)} đợt, B1 {b1_s:.0f}s ({ran} đợt mới), tổng {perf_counter() - tick:.0f}s, f1_match sai = {run['combos'][key]['n_f1_match_false']}, đợt có hòa F1 = {tied}.", flush=True)
    order = {tuple(item): i for i, item in enumerate(d2["run_order"])}
    per_episode = per_episode.assign(_o=[order[(c, p)] for c, p in zip(per_episode["campaign"], per_episode["protocol"])]).sort_values(["_o", "episode"]).drop(columns="_o").reset_index(drop=True)
    r2 = r2_table(per_episode, d2)
    for frame in (per_episode, r2):
        assert_no_accountid(frame, ids)
    criteria = dict(review=d2["review"], r2=r2.to_dict("records"), conclusion_main=r2_conclusion(r2, d2["r2"]["primary_protocol"], d2["r2"]["require_all_campaigns"]), conclusion_rule=d2["r2"]["conclusion"], vc_flags={row["campaign"]: bool(row["pass_campaign"]) for row in r2.to_dict("records") if row["protocol"] == "VC"}, combos_present=sorted(f"{c}:{p}" for c, p in r2[["campaign", "protocol"]].itertuples(index=False)), single_commit=len({info["commit"] for info in run["combos"].values()}) == 1, config=d2)
    per_episode.to_csv(outputs["per_episode"], index=False)
    r2.to_csv(outputs["r2"], index=False)
    outputs["criteria"].write_text(json.dumps(criteria, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    session.update(ended_utc=now(), runtime_s=round(perf_counter() - clock, 1))
    run.update(commit=state["commit"], tags=state["tags"], code_dirty=state["code_dirty"], packages=package_versions(), partitions_dir=str(part_dir.relative_to(ROOT)).replace("\\", "/"), sessions=[*run["sessions"], session], updated_utc=now())
    outputs["run"].write_text(json.dumps(run, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Xong {perf_counter() - clock:.0f}s; ghi {', '.join(path.name for path in outputs.values())} vào {out_dir}.", flush=True)


if __name__ == "__main__":
    main()
