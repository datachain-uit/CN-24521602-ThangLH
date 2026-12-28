"""NH23 (Review-2026-12-12 §4 NH23, §6.4, §6.5): sign-flip chính xác theo đợt và Holm cho R1, R3; p, p_holm chỉ báo kèm, verdict giữ theo protocol_v3.compare.

Chỉ đọc CSV đã commit; không chạy lại mô hình. R3 lấy hiệu theo đợt từ reports/W1/w1_real_per_episode.csv; R1 dựng lại như scripts/run_b1_r5.py summarize (run_d1.compare_table) và lấy hiệu bằng cách bọc run_d1.compare.
Trước khi tính p: cổng kiểm gọi protocol_v3.compare trên hiệu vừa dựng và so với bảng đã commit; lệch thì dừng, không ghi gì. Mọi tham số đọc từ configs/nh23.json (tag nh23-v1) và config gốc.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts import run_b1_r5, run_d1  # noqa: E402
from scripts.summarize_qt19 import PATHS, read_json, sha256_files, write_csv, write_review_diff  # noqa: E402
from src.eval.episode_rule import add_holm, sign_flip_row  # noqa: E402
from src.eval.protocol_v3 import compare  # noqa: E402
from src.eval.w1 import config_matches_tag, load_w1_config, write_run_json  # noqa: E402

KEY = ["campaign", "protocol", "ref"]
NEW_COLUMNS = ["n_neg", "n_pos", "n_zero", "p", "p_min", "p_holm", "holm_family", "holm_m", "holm_reject", "agrees_with_verdict"]
DIFF_COLUMNS = ["family", "campaign", "protocol", "ref", "episode", "f1_m", "f1_r", "diff"]
# Số của Review-2026-12-12 §4 NH23 (người review tính, R3): chỉ dùng để đối chiếu; (campaign, p review, cách so, số đợt âm, n).
REVIEW_R3 = [("Russia_5", 0.0156, "round4", 7, 7), ("Iran_5", 0.0010, "round4", 11, 11), ("Catalonia", 0.0001, "below", None, None)]
REVIEW_R3_HOLM_MAX = 0.031


# --- Đọc ---
def load_config():
    return read_json(ROOT / PATHS["nh23_config"])


def source_path(spec):
    return ROOT / read_json(ROOT / spec["paths_file"])[spec["dir_key"]] / spec["file"]


def read_table(path):
    return pd.read_csv(path)


def r3_diffs(per_episode, w1, cfg):
    """{(campaign, protocol, ref): DataFrame episode, f1_m, f1_r, diff} của R3; B1 chỉ dòng seed_mean, sắp đợt tăng dần, dropna như compare."""
    cmp = w1["comparison"]
    ep = per_episode.loc[per_episode["mark"].eq(cmp["mark"])]
    rows = ep.loc[(ep["method"].eq(cmp["method"]) & ep["row_kind"].eq(cfg["r3"]["b1_row_kind"])) | ep["method"].eq(cmp["ref"])]
    out = {}
    for (campaign, protocol), part in rows.groupby(["campaign", "protocol"], sort=True):
        out[(campaign, protocol, cmp["ref"])] = episode_diff(part[["episode", "method", "f1"]], cmp["method"], cmp["ref"])
    return out


def episode_diff(long, method, ref):
    """Đúng bước pivot/sort/dropna của protocol_v3.compare."""
    wide = long.pivot(index="episode", columns="method", values="f1").sort_index()
    frame = pd.DataFrame({"f1_m": wide[method], "f1_r": wide[ref]}).dropna()
    return frame.assign(diff=frame["f1_m"] - frame["f1_r"]).rename_axis("episode").reset_index()


@contextmanager
def recorded_compare():
    """Tạm thay run_d1.compare bằng bản ghi lại (frame, method, ref, weights, kết quả) của mỗi lần gọi rồi gọi hàm gốc; luôn trả lại hàm gốc trong finally."""
    original, calls = run_d1.compare, []

    def recorder(per_episode, method, ref, *args, **kwargs):
        result = original(per_episode, method, ref, *args, **kwargs)
        calls.append(dict(frame=per_episode.copy(), method=method, ref=ref, weights=kwargs.get("weights", args[3] if len(args) > 3 else None), result=result))
        return result

    run_d1.compare = recorder
    try:
        yield calls
    finally:
        run_d1.compare = original


def r1_sources():
    """Đường dẫn đầu vào của R1 như run_b1_r5 cmd_summarize (chưa đọc dữ liệu): cfgs, files, b1_files và danh sách mọi tệp có thật (gồm P5 đã commit)."""
    cfgs = run_b1_r5.load_cfgs()
    d1, paths = cfgs["d1"], cfgs["paths"]
    dirs = {**run_d1.input_dirs(paths, cfgs["vc"], cfgs["p6"]), **{key: ROOT / value for key, value in d1["input_dirs"].items() if key != "note"}}
    files = run_d1.input_files(d1, dirs, d1["campaigns"])
    b1_files = run_b1_r5.b1_files_for(cfgs, run_b1_r5.out_root(cfgs, None), files, dirs)
    inputs = sorted({ROOT / d1["p5_committed"]["path"], *(Path(path) for path in {**files, **b1_files}.values() if Path(path).is_file())})
    return cfgs, files, b1_files, inputs


def r1_build(cfgs, files, b1_files, strict=True):
    """Dựng lại d1_compare_q25.csv (load_p5, loco_tables, b1_tables, compare_table nguyên trạng); trả (bảng mới, các lần gọi compare)."""
    d1 = cfgs["d1"]
    p5, _ = run_b1_r5.load_p5(cfgs, strict)
    _, picks = run_d1.loco_tables(p5, d1, files)
    tables, _ = run_d1.b1_tables(d1, b1_files, "")
    with recorded_compare() as calls:
        rows = run_d1.compare_table(p5, d1, picks, tables)
    return rows, list(calls)


def r1_diffs(rows, calls, committed, d1, cfg):
    """Ghép lần gọi thứ i với dòng thứ i của compare_table; assert số lần gọi = số dòng = expected_rows, method, ref, trọng số, n, mean_d khớp; trả hiệu của các lần gọi weights = None."""
    expected = cfg["r1"]["expected_rows"]
    if not len(calls) == len(rows) == len(committed) == expected:
        raise AssertionError(f"R1: {len(calls)} lần gọi compare, {len(rows)} dòng mới, {len(committed)} dòng đã commit; cần {expected}. DỪNG.")
    columns = {weighting: column for weighting, column in d1["comparison"]["weightings"].items()}
    for i, (call, row) in enumerate(zip(calls, rows.to_dict("records"))):
        same = call["method"] == row["method"] and call["ref"] == row["ref"] and call["weights"] == columns[row["weighting"]] and call["result"]["n"] == row["n"] and same_float(call["result"]["mean"], row["mean_d"])
        if not same:
            raise AssertionError(f"R1: lần gọi {i} không khớp dòng {i} của compare_table ({row['protocol']} {row['campaign']} {row['ref']} {row['weighting']}). DỪNG.")
    keys = ["protocol", "campaign", "ref", "ref_score", "ref_direction", "weighting", "verdict"]
    if not rows[keys].astype(str).equals(committed[keys].astype(str)):
        raise AssertionError("R1: khóa, ref_score, ref_direction hoặc verdict của bảng dựng lại khác d1_compare_q25.csv đã commit. DỪNG.")
    out = {}
    for call, row in zip(calls, rows.to_dict("records")):
        if call["weights"] is None:
            out[(row["campaign"], row["protocol"], row["ref"])] = episode_diff(call["frame"], call["method"], call["ref"])
    return out


def same_float(a, b, tol=0.0):
    return bool((np.isnan(a) and np.isnan(b)) or abs(a - b) <= tol)


# --- Cổng kiểm ---
def gate(diffs, committed, method, cmp, tol):
    """Với mọi dòng trọng số đều: protocol_v3.compare trên f1_m, f1_r vừa dựng phải cho n, verdict trùng và mean_d, lo, hi lệch ≤ tol so với bảng đã commit (Thailand: lo, hi cùng rỗng)."""
    log = []
    for row in committed.loc[committed["weighting"].eq("equal")].to_dict("records"):
        frame = diffs[(row["campaign"], row["protocol"], row["ref"])]
        long = pd.concat([frame.assign(method=method, f1=frame["f1_m"]), frame.assign(method=row["ref"], f1=frame["f1_r"])])[["episode", "method", "f1"]]
        got = compare(long, method, row["ref"], cmp["delta"], cmp["n_boot"], cmp["bootstrap_seed"], None, cmp["min_episodes"])
        passed = got["n"] == row["n"] and got["verdict"] == row["verdict"] and all(same_float(got[a], row[b], tol) for a, b in (("mean", "mean_d"), ("lo", "lo"), ("hi", "hi")))
        log.append(dict(cell=f"{row['campaign']}/{row['protocol']}/{row['ref']}", n=got["n"], verdict=got["verdict"], passed=bool(passed)))
        if not passed:
            raise AssertionError(f"Cổng kiểm: {row['campaign']} {row['protocol']} {row['ref']} khác bảng đã commit (n {got['n']}/{row['n']}, verdict {got['verdict']}/{row['verdict']}). DỪNG.")
    return log


def assert_loco_v4_equals_r1(diffs, cfg):
    """Ghi chú của họ D1:TRIV_LOCO_v4 (trùng hệt R1) phải đúng với dữ liệu: hiệu theo đợt trùng từng đợt ở mọi ô."""
    r1_ref, v4_ref = cfg["holm"]["families"]["R1"]["ref"], cfg["holm"]["families"]["D1:TRIV_LOCO_v4"]["ref"]
    for (campaign, protocol, ref), frame in diffs.items():
        if ref == r1_ref and not frame.equals(diffs[(campaign, protocol, v4_ref)]):
            raise AssertionError(f"TRIV_LOCO_v4 khác R1 ở {campaign} {protocol}: ghi chú trong config sai. DỪNG.")
    return True


# --- Tính ---
def family_of(cfg, table):
    return {spec["ref"]: name for name, spec in cfg["holm"]["families"].items() if spec["table"] == table}


def annotate(committed, diffs, families, cfg):
    """Bảng đã commit + cột mới. Chỉ dòng trọng số đều có p; họ Holm = ô (chiến dịch chính × giao thức) của ref thuộc families."""
    out = committed.copy()
    equal = out["weighting"].eq(cfg["weighting"]["value"])
    stats = pd.DataFrame([sign_flip_row(diffs[(r["campaign"], r["protocol"], r["ref"])]["diff"], cfg["zero_tol"]) if e else {} for r, e in zip(out.to_dict("records"), equal)], index=out.index)
    if not stats.loc[equal, "n"].astype(int).equals(out.loc[equal, "n"].astype(int)):
        raise AssertionError("n của sign-flip khác n của bảng so sánh. DỪNG.")
    for column in ("n_neg", "n_pos", "n_zero"):
        out[column] = stats[column].astype("Int64")
    out["p"], out["p_min"] = stats["p"].astype(float), stats["p_min"].astype(float)
    holm = cfg["holm"]
    in_family = equal & out["ref"].isin(families) & out["campaign"].isin(holm["campaigns"]) & out["protocol"].isin(holm["protocols"])
    out["holm_family"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out.loc[in_family, "holm_family"] = out.loc[in_family, "ref"].map(families)
    out = add_holm(out, ["holm_family"], "p", in_family)
    out["holm_reject"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out.loc[in_family, "holm_reject"] = out.loc[in_family, "p_holm"] < cfg["alpha"]["value"]
    out["agrees_with_verdict"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out.loc[in_family, "agrees_with_verdict"] = out.loc[in_family, "verdict"].isin(cfg["verdicts_reject"]) == out.loc[in_family, "holm_reject"].astype(bool)
    sizes = out.loc[in_family].groupby("holm_family")["holm_m"].agg(["min", "max", "size"])
    if not (sizes == holm["cells_per_family"]).all().all() or set(sizes.index) != set(families.values()):
        raise AssertionError(f"Họ Holm không đủ đúng {holm['cells_per_family']} ô: {sizes.to_dict()}. DỪNG.")
    return out[[*committed.columns, *NEW_COLUMNS]]


def diff_table(diffs, families, by_ref):
    frames = [frame.assign(family=families.get(ref, by_ref), campaign=campaign, protocol=protocol, ref=ref) for (campaign, protocol, ref), frame in sorted(diffs.items())]
    return pd.concat(frames, ignore_index=True)[DIFF_COLUMNS]


# --- Tổng hợp ---
def cells(table, family):
    columns = ["campaign", "protocol", "n", "mean_d", "lo", "hi", "verdict", "n_neg", "n_zero", "n_pos", "p", "p_min", "p_holm", "holm_m", "holm_reject", "agrees_with_verdict"]
    part = table.loc[table["holm_family"].eq(family).fillna(False)].sort_values(["campaign", "protocol"])
    return [plain(row) for row in part[columns].to_dict("records")]


def plain(value):
    """dict/list → JSON: NA/NaN → None, kiểu numpy → kiểu Python."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is pd.NA or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def review_match(r3):
    """Đối chiếu R3 với Review-2026-12-12 §4 NH23 ở cả hai giao thức (3 chữ số / 4 chữ số như review ghi); p_holm so sau khi làm tròn 3 chữ số với 0,031."""
    log = []
    for protocol in ("GOC", "VC"):
        for campaign, expected, how, n_neg, n in REVIEW_R3:
            row = r3.loc[r3["campaign"].eq(campaign) & r3["protocol"].eq(protocol) & r3["weighting"].eq("equal")].iloc[0]
            match = round(row["p"], 4) == expected if how == "round4" else row["p"] < expected
            if n_neg is not None:
                match = match and int(row["n_neg"]) == n_neg and int(row["n"]) == n
            log.append(dict(item=f"R3/{campaign}/{protocol}.p", value=float(row["p"]), review=("< " if how == "below" else "") + str(expected), match=bool(match)))
            log.append(dict(item=f"R3/{campaign}/{protocol}.p_holm", value=float(row["p_holm"]), review=f"≤ {REVIEW_R3_HOLM_MAX} (làm tròn 3 chữ số)", match=bool(round(row["p_holm"], 3) <= REVIEW_R3_HOLM_MAX)))
    return log


def disagreements(*tables):
    out = []
    for table in tables:
        part = table.loc[table["agrees_with_verdict"].eq(False).fillna(False)]
        out += [plain(dict(family=r["holm_family"], campaign=r["campaign"], protocol=r["protocol"], ref=r["ref"], verdict=r["verdict"], p=r["p"], p_min=r["p_min"], p_holm=r["p_holm"], n_neg=r["n_neg"], n_zero=r["n_zero"], n_pos=r["n_pos"])) for r in part.to_dict("records")]
    return out


def notes_for_review08(r1, r3, cfg, matches_review=True):
    r1_cells, r3_cells = cells(r1, "R1"), cells(r3, "R3")
    alpha = cfg["alpha"]["value"]
    r1_reject = [f"{c['campaign']}/{c['protocol']}" for c in r1_cells if c["holm_reject"]]
    r1_open = [dict(cell=f"{c['campaign']}/{c['protocol']}", n=c["n"], n_nonzero=c["n"] - c["n_zero"], p=c["p"], p_min=c["p_min"], p_holm=c["p_holm"]) for c in r1_cells if not c["holm_reject"]]
    p_is_min = all(c["p"] == c["p_min"] and c["n_pos"] == 0 for c in r1_cells)
    return dict(
        r3=f"R3: {sum(c['holm_reject'] for c in r3_cells)}/6 ô có p_holm < {alpha}; p_holm lớn nhất {max(c['p_holm'] for c in r3_cells)}. {'R3 vẫn bác, khớp §4 NH23.' if matches_review else 'Có số khác §4 NH23, xem nh23_review_diff.csv.'}",
        r1=f"R1: verdict bootstrap là \"thua\" ở {sum(c['verdict'] == 'thua' for c in r1_cells)}/6 ô, nhưng p_holm < {alpha} chỉ ở {len(r1_reject)}/6 ô ({', '.join(r1_reject)}). Các ô còn lại ghi là hạn chế.",
        r1_limitation_cells=r1_open,
        r1_conclusion="Kết luận R1 = False không đổi: R1 hỏi B1 có \"vượt\" TRIV_days_history không, và không ô nào có đợt dương.",
        r1_p_equals_p_min=p_is_min,
        r1_reason="Ở cả 6 ô, p bằng đúng p_min: mọi hiệu khác 0 đều âm. p_holm lớn ở các ô trên là do ít đợt có hiệu khác 0, không phải do có đợt ngược dấu." if p_is_min else "Có ô p khác p_min: xem bảng.",
        r1_wording="Không viết \"B1 không thua\" ở các ô này: p_holm ≥ 0,05 nghĩa là chưa đủ bằng chứng sau hiệu chỉnh.",
        old_note_fix="Ghi chú cũ chỉ nêu hai ô Russia_5 (p_Holm ≥ 0,0625). Số thật là " + ", ".join(f"{c['cell']} {c['p_holm']}" for c in r1_open) + "; hai ô Iran_5 cũng vượt 0,05.",
        p_min_text="Theo §4 NH23: với 7 đợt, p chính xác hai phía nhỏ nhất là 2/2^7 = 0,015625; với 6 đợt là 2/2^6 = 0,03125.",
        g_excess_note="p của G vượt null (QT20) không thuộc họ nào ở đây, giữ p thô, chờ review 08.",
        questions=cfg["questions_review_08"])


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Thư mục ghi (mặc định nh23_output_dir của configs/paths.json).")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cfg, w1 = load_config(), load_w1_config()
    src = {name: source_path(spec) for name, spec in cfg["sources"].items() if isinstance(spec, dict)}
    cfgs, files, b1_files, r1_inputs = r1_sources()
    d1 = cfgs["d1"]
    sources = sorted({*src.values(), *r1_inputs})
    before = sha256_files(sources)
    r1_rows, calls = r1_build(cfgs, files, b1_files, strict=not args.output_dir)
    r3_committed, r1_committed = read_table(src["r3_compare"]), read_table(src["r1_compare"])
    d3 = r3_diffs(read_table(src["r3_per_episode"]), w1, cfg)
    d1_diffs = r1_diffs(r1_rows, calls, r1_committed, d1, cfg)
    gate_log = dict(r3=gate(d3, r3_committed, w1["comparison"]["method"], w1["comparison"], cfg["gate_tol"]), r1=gate(d1_diffs, r1_committed, d1["comparison"]["method"], d1["comparison"], cfg["gate_tol"]))
    assert_loco_v4_equals_r1(d1_diffs, cfg)
    f3, f1 = family_of(cfg, "r3"), family_of(cfg, "r1")
    r3, r1 = annotate(r3_committed, d3, f3, cfg), annotate(r1_committed, d1_diffs, f1, cfg)
    diffs = pd.concat([diff_table(d3, f3, "R3"), diff_table(d1_diffs, f1, "R1")], ignore_index=True)
    log = review_match(r3)
    after = sha256_files(sources)
    if after != before:
        raise AssertionError("Tệp nguồn đổi trong lúc chạy.")
    out, out_dir = cfg["outputs"], Path(args.output_dir) if args.output_dir else ROOT / PATHS[cfg["outputs"]["dir_key"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(r3, out_dir / out["r3"])
    write_csv(r1, out_dir / out["r1"])
    write_csv(diffs, out_dir / out["episode_diff"])
    n_bad = write_review_diff(log, out_dir / "nh23_review_diff.csv")
    families = {name: dict(role=spec["role"], ref=spec["ref"], table=out[spec["table"]], cells=cells(r3 if spec["table"] == "r3" else r1, name)) for name, spec in cfg["holm"]["families"].items()}
    summary = dict(task="NH23", review=cfg["review"], locked_note=cfg["locked_note"], role=cfg["role"], alpha=cfg["alpha"], holm_rule=cfg["holm"]["rule"], holm_status=cfg["holm"]["status"], r1=families["R1"], r3=families["R3"], families_extra={name: families[name] for name in families if name not in ("R1", "R3")}, loco_v4_equals_r1=True, disagreements=disagreements(r1, r3), notes_for_review08=notes_for_review08(r1, r3, cfg, matches_review=not n_bad), review_match=log, gate=gate_log, r5_note=cfg["r5_note"], sources_sha256_before=before, sources_sha256_after=after)
    (out_dir / out["summary"]).write_text(json.dumps(plain(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    matches = config_matches_tag(PATHS["nh23_config"], cfg["tag"])
    payload = dict(task="NH23 summarize", review=cfg["review"], interpreter=f"python {platform.python_version()}", config=PATHS["nh23_config"], config_tag=cfg["tag"], config_matches_tag=matches, alpha=cfg["alpha"]["value"], zero_tol=cfg["zero_tol"], gate_tol=cfg["gate_tol"], sources_sha256_before=before, sources_sha256_after=after, sources_unchanged=True, outputs=[out[k] for k in ("r3", "r1", "episode_diff", "summary")])
    write_run_json(out_dir / out["run"], "nh23", payload, args, {}, started_utc, experiment="NH23")
    print(f"Ghi {out_dir}: R3 {len(r3)} dòng, R1 {len(r1)} dòng, {len(diffs)} hiệu theo đợt; cổng kiểm {sum(len(v) for v in gate_log.values())} ô đạt; {len(log) - n_bad}/{len(log)} số review khớp; config_matches_tag = {matches}.", flush=True)


if __name__ == "__main__":
    main()
