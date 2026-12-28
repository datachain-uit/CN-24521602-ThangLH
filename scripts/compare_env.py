"""So hai bộ kết quả reports/ sinh ở hai môi trường (bản mới trên máy của khoa, bản cũ ở tag reports-win-v1).

Bốn cổng:
- Cổng 1 (must_match, atol = 0): hai lượt trong cùng môi trường trùng tuyệt đối, kể cả β. Job dau gọi hàm này.
- Cổng 2: bảng hoặc dòng không dùng β lệch không quá 1e-9; cột chữ, số đếm và tập dòng trùng hẳn.
- Cổng 3: dòng dùng β chỉ đếm số đơn vị lệch β, đổi F1*; ĐẠT hoặc XEM LẠI, không chặn.
- Cổng 4 (lệnh verdicts): liệt kê ô đổi kết luận.
Lệnh con:
  tables   --new <reports> --old <reports cũ> [--t13-old <tệp>] → env_compare.csv; thoát khác 0 nếu cổng 2 trượt.
  verdicts --new <reports> --old <reports cũ> → env_verdicts.csv; thoát khác 0 nếu thiếu ô, thiếu tệp hoặc có bảng verdict chưa khai.
β chọn bằng Brent trên một hàm bậc thang nên chỉ trùng trong cùng một môi trường.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.t7_checkpoints import KEY_COLUMNS  # noqa: E402

TIME = ("runtime", "day_wall")  # phần đầu tên của mọi cột thời gian
HASH = "config_hash"  # không so; số dòng khác ghi ở cột config_hash_changed
SEEDS = ("leiden_seed", "seed")  # β giống nhau giữa các Leiden seed
MAX_SHARE = 0.05  # tỷ lệ đơn vị đổi F1* tối đa, quá thì xem lại
ATOL = 1e-9

# --- Bảng số của cổng 2, 3: (mẫu tên tệp, khóa, có cột β) ---
UNIT_KEYS = ["protocol", "campaign", "variant", "method", "episode", "checkpoint_type", "checkpoint_value", "seed"]
P4_KEYS = ["campaign", "episode", "checkpoint_type", "checkpoint_value"]
P5_KEYS = [*P4_KEYS, "method", "direction"]
T6B_KEYS = ["data_seed", "community_seed", "pipeline", "configuration"]
T13_RESULTS = "T13/t13_results.csv"
TABLES = [
    ("W1/w1_real_per_day.csv", ["campaign", "protocol", "mark", "episode", "day", "method", "direction", "leiden_seed"], True),
    *((f"{folder}/results_*.csv", UNIT_KEYS, True) for folder in ("P6", "VC", "T9c/VC", "T9c/B1/P6", "T9c/B1/VC")),
    ("T7/t7_results.csv", KEY_COLUMNS, True),
    (T13_RESULTS, KEY_COLUMNS, True),
    ("W1/w1_sim_per_seed.csv", ["scenario", "mode", "p1_methods", "window_day_index", "data_seed", "method", "leiden_seed"], True),
    ("T13/table2_v2.csv", ["variant", *T6B_KEYS], True),
    ("t6b/full/results_all.csv", T6B_KEYS, True),
    *((f"{folder}/p5_baselines.csv", P5_KEYS, False) for folder in ("T9_EDA_Seckin", "T9c/T9")),
    *((f"{folder}/p4_checkpoints.csv", P4_KEYS, False) for folder in ("T9_EDA_Seckin", "T9c/T9")),
    *((f"{folder}/d1_p5_presence.csv", ["protocol", *P5_KEYS], False) for folder in ("D1", "T9c/D1")),
    ("B2/b2_per_unit.csv", ["campaign", "protocol", "mode", "episode", "day", "config", "method", "leiden_seed"], False),
    ("W1/w1_valid_days.csv", ["campaign", "protocol", "episode", "day"], False),
]
COMPARE_COLUMNS = ["file", "gate", "units", "beta", "f1", "max_dev", "beta_max", "f1_max", "unexplained", "config_hash_changed", "status"]

# --- Bảng verdict của cổng 4: tệp → (khóa ô, {cột kết luận: (hiệu, cận dưới, cận trên) hoặc None}, cột tự chọn từ dữ liệu) ---
D = ("mean_d", "lo", "hi")
M = ("mean", "lo", "hi")
CI95 = ("mean_d", "ci95_low", "ci95_high")
REF = ["ref_score", "ref_direction"]
D1_SPEC = (["protocol", "campaign", "q", "method", "ref", "weighting"], {"verdict": D, "r1_statement": None}, REF)
W1_SPEC = (["campaign", "protocol", "mark", "method", "ref", "weighting"], {"verdict": D, "v4_verdict": ("v4_mean_d", None, None)}, REF)
G4_SPEC = (["mode", "campaign", "protocol", "method", "leiden_seeds"], {"verdict": M}, [])
TABLE4_SPEC = (["mode", "campaign", "protocol"], {"verdict": M}, [])
UNIT_VERDICTS = {"verdict": M, "verdict_day": ("mean_day", "lo_day", "hi_day"), "verdict_median": ("median_episode", "lo_median", "hi_median")}
T12_KEYS = ["campaign", "q", "method", "ref", "weighting"]
VERDICTS = {
    "B2/b2_compare.csv": (["pair", "mode", "protocol", "campaign"], {"verdict": D}, ["applicable", "method_choice", "ref_choice", "choice_campaigns"]),
    "B2/b2_g_excess.csv": (["mode", "protocol", "campaign", "method"], {**UNIT_VERDICTS, "verdict_median": ("median", "lo_median", "hi_median")}, ["applicable", "config"]),
    "D1/d1_compare_q25.csv": D1_SPEC,
    "T9c/D1/d1_compare_q25.csv": D1_SPEC,
    "T9c/B1/D1/d1_compare_q25.csv": D1_SPEC,
    "NH23/nh23_r1_compare_q25.csv": (D1_SPEC[0], {**D1_SPEC[1], "holm_reject": None, "agrees_with_verdict": None}, REF),
    "NH23/nh23_r3_compare.csv": (W1_SPEC[0], {**W1_SPEC[1], "holm_reject": None, "agrees_with_verdict": None}, REF),
    "W1/w1_compare.csv": W1_SPEC,
    "D2/d2_r2.csv": (["campaign", "protocol"], {"verdict": ("mean_delta", "ci_lo", "ci_hi"), "pass_campaign": None}, []),
    "G_v4/g_v4_g_excess.csv": G4_SPEC,
    "G_v4b/g_v4b_g_excess.csv": G4_SPEC,
    "G_v4/g_v4_table4.csv": TABLE4_SPEC,
    "G_v4b/g_v4b_table4.csv": TABLE4_SPEC,
    "P1_extra/p1_b1_vs_nofilter.csv": (["mode", "protocol", "campaign"], {"verdict": D}, ["applicable", "method_choice", "ref_choice"]),
    "P1_extra/p1_normalized_gain.csv": (["mode", "protocol", "campaign"], {**{f"{name}_reading": (f"{name}_diff", f"{name}_lo", f"{name}_hi") for name in ("g_exc", "g_norm")}, **{f"b1_{name}_vs0_reading": (f"{name}_b1", f"b1_{name}_vs0_lo", f"b1_{name}_vs0_hi") for name in ("g_exc", "g_norm")}}, ["triv_choice"]),
    "P6/p6_dependence.csv": (["campaign", "q", "variant", "factor", "weighting"], {"verdict": CI95, "strong_drop": None, "strong_dependence": None}, []),
    "QT19/qt19_w1_real.csv": (["campaign", "protocol", "method", "mark"], {"verdict": ("diff_b1_vs_triv_loco", "lo", "hi")}, ["triv_loco_score", "triv_loco_direction"]),
    "QT20/qt20_w1_auc.csv": (["campaign", "protocol", "score", "direction", "mark"], UNIT_VERDICTS, []),
    "QT20/qt20_w1_g_excess.csv": (["campaign", "protocol", "method", "mark"], UNIT_VERDICTS, []),
    "T12/t12_compare.csv": (T12_KEYS, {"verdict": M}, []),
    "T12/t12_compare_tiebreak.csv": (T12_KEYS, {"verdict": M, "verdict_t7": ("mean_t7", "lo_t7", "hi_t7"), "verdict_changed": None}, []),
    "T9c/B1/r5_compare_q25.csv": (["protocol", "ref", "weighting"], {"verdict": D, "usable_as_coordination_evidence": None}, REF),
    "T9c/compare_7_vs_8_q25.csv": (["source", "protocol", "version", "campaign", "q", "weighting"], {"old_verdict": ("old_mean_d", "old_lo", "old_hi"), "new_verdict": ("new_mean_d", "new_lo", "new_hi")}, ["loco_7", "loco_8"]),
    "VC/vc_compare_q25.csv": (["comparison", "campaign", "q", "weighting"], {"verdict": CI95}, ["loco_score", "loco_direction"]),
}
VERDICT_WORDS = ("verdict", "reading", "conclusion")
JSONS = ["T13/criteria.json", "NULL/null_s3b_h1c.json", "W1/w1_s4.json", "W1/w1_f_r3.json", "D2/d2_criteria.json", "QT19/qt19_s4.json"]
JSON_SKIP = ("config", "rule_as_locked")  # quy tắc và cấu hình chép lại, không phải kết luận
REVIEW_DIFFS = ["QT19/qt19_review_diff.csv", "QT20/qt20_review_diff.csv", "NH23/nh23_review_diff.csv"]
NEW_ONLY = ("W1_ext", "W1_drop", "W1_sim_ext")  # ba thí nghiệm W1 mới, không có bản cũ
SKIP = (*NEW_ONLY, "T4_EDA_Pote_German", "T8_EDA_Seckin", "T11", "T13_smoke")  # không sinh lại trong chuỗi job
VERDICT_COLUMNS = ["file", "cell", "column", "diff_old", "lo_old", "hi_old", "diff_new", "lo_new", "hi_new", "old", "new", "changed", "note"]
MISSING_NEW, MISSING_OLD = "thiếu ở bản mới", "thiếu ở bản cũ"


# --- Cổng 1, 2, 3 ---
def load(path, keys):
    frame = pd.read_csv(path, dtype={"day": str}, low_memory=False)
    if frame.duplicated(keys).any():
        raise SystemExit(f"DỪNG: {path} có dòng trùng khóa.")
    frame = frame[[c for c in frame if not c.startswith(TIME) and c != HASH]]
    return frame.set_index(keys).sort_index()


def differs(new, old, atol):
    """True ở ô lệch quá atol; hai ô cùng trống coi là trùng."""
    if not new.index.equals(old.index) or set(new) != set(old):
        raise SystemExit("DỪNG: hai bảng khác tập dòng hoặc khác cột.")
    out = {}
    for name in new:
        a, b = new[name], old[name]
        same = a.eq(b) | (a.isna() & b.isna())
        if a.dtype.kind in "iuf" and b.dtype.kind in "iuf":
            same |= (a - b).abs().le(atol)
        out[name] = ~same
    return pd.DataFrame(out)


def largest(new, old, columns):
    """Lệch tuyệt đối lớn nhất trong các cột số; không có số nào thì 0."""
    gaps = [(new[c] - old[c]).abs().max() for c in columns if new[c].dtype.kind in "iuf" and old[c].dtype.kind in "iuf"]
    return max([0.0, *(float(gap) for gap in gaps if pd.notna(gap))])


def n_units(index):
    return len(index.to_frame(index=False)[[k for k in index.names if k not in SEEDS]].drop_duplicates())


def must_match(new_csv, old_csv, keys, atol=0.0):
    """Cổng 1: atol = 0, kể cả β. Cổng 2 của bảng không có cột β: atol = 1e-9."""
    new, old = load(new_csv, keys), load(old_csv, keys)
    bad = differs(new, old, atol)
    if bad.any(axis=None):
        names = list(bad.columns[bad.any()])
        raise SystemExit(f"DỪNG: hai bảng lệch nhau, cột {names}, lệch lớn nhất {largest(new, old, names):.3g}.")
    return dict(units=n_units(new.index), max_dev=largest(new, old, list(new)))


def cross_env(new_csv, old_csv, keys, atol=ATOL):
    """Cổng 2 và 3 của bảng có f1_star và beta_*: số mới so với tag reports-win-v1."""
    new, old = load(new_csv, keys), load(old_csv, keys)
    bad, beta = differs(new, old, atol), [c for c in new if c.startswith("beta_")]
    uses_beta = new[beta].notna().any(axis=1) | old[beta].notna().any(axis=1)
    hard = bad.loc[~uses_beta]
    if hard.any(axis=None):  # cổng 2
        names = list(hard.columns[hard.any()])
        raise SystemExit(f"DỪNG: lệch ở dòng không dùng β, cột {names}, lệch lớn nhất {largest(new.loc[~uses_beta], old.loc[~uses_beta], names):.3g}.")
    soft = bad.loc[uses_beta]  # cổng 3, đếm theo đơn vị (gộp các Leiden seed)
    unit = pd.DataFrame({"beta": soft[beta].any(axis=1), "f1": soft["f1_star"], "result": soft.drop(columns=beta).any(axis=1)})
    unit = unit.groupby(level=[k for k in keys if k not in SEEDS], dropna=False).any()
    found = dict(units=len(unit), beta=int(unit["beta"].sum()), f1=int(unit["f1"].sum()), beta_max=largest(new, old, beta), f1_max=largest(new, old, ["f1_star"]), unexplained=int((unit["result"] & ~unit["beta"]).sum()))
    limit = max(1, MAX_SHARE * found["units"])
    ok = found["unexplained"] == 0 and found["f1"] <= limit
    return dict(found, max_dev=largest(new, old, [c for c in new if c not in beta]), status="ĐẠT" if ok else "XEM LẠI")


def hash_changed(new_csv, old_csv, keys):
    """Số dòng có config_hash khác bản cũ (chỉ ghi nhận); bảng không có cột này thì None."""
    frames = [pd.read_csv(path, dtype=str, keep_default_na=False).set_index(keys).sort_index() for path in (new_csv, old_csv)]
    if any(HASH not in frame for frame in frames):
        return None
    return int(frames[0][HASH].ne(frames[1][HASH]).sum())


def compare_tables(new_dir, old_dir, t13_old=None):
    """Một dòng mỗi bảng; bảng trượt vẫn so hết các bảng còn lại."""
    rows = []
    for pattern, keys, has_beta in TABLES:
        names = sorted({path.relative_to(folder).as_posix() for folder in (new_dir, old_dir) for path in folder.glob(pattern)}) if "*" in pattern else [pattern]
        for name in names or [pattern]:
            new_csv, old_csv = new_dir / name, t13_old if name == T13_RESULTS and t13_old else old_dir / name
            row = dict(file=name, gate="2, 3" if has_beta else "2")
            missing = [label for label, path in ((MISSING_NEW, new_csv), (MISSING_OLD, old_csv)) if not path.is_file()]
            try:
                if missing:
                    raise SystemExit("; ".join(missing))
                found = cross_env(new_csv, old_csv, keys) if has_beta else dict(must_match(new_csv, old_csv, keys, ATOL), status="ĐẠT")
                row.update(found, config_hash_changed=hash_changed(new_csv, old_csv, keys))
            except SystemExit as error:
                row.update(status=f"TRƯỢT: {error}")
            rows.append(row)
    return pd.DataFrame(rows, columns=COMPARE_COLUMNS)


# --- Cổng 4 ---
def read_cells(path, keys, columns):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    lost = [c for c in [*keys, *columns] if c not in frame]
    if lost:
        raise SystemExit(f"DỪNG: {path} thiếu cột {lost}.")
    if frame.duplicated(keys).any():
        raise SystemExit(f"DỪNG: {path} có ô trùng khóa.")
    return {"/".join(f"{key}={row[key]}" for key in keys): row for row in frame.to_dict("records")}


def pair_rows(name, column, new, old, stats=lambda row: {}):
    """new, old: {ô: dòng}. Ô chỉ có ở một bên ghi rõ thiếu; giá trị khác nhau thì changed = True."""
    rows = []
    for cell in dict.fromkeys([*old, *new]):
        a, b = new.get(cell), old.get(cell)
        row = dict(file=name, cell=cell, column=column, old=None if b is None else b[column], new=None if a is None else a[column], note=MISSING_NEW if a is None else MISSING_OLD if b is None else "")
        for suffix, source in (("old", b), ("new", a)):
            row.update({f"{key}_{suffix}": value for key, value in stats(source or {}).items()})
        rows.append(dict(row, changed=bool(row["note"]) or row["old"] != row["new"]))
    return rows


def table_verdicts(name, new_csv, old_csv):
    keys, verdicts, choices = VERDICTS[name]
    needed = [*verdicts, *choices, *(c for stats in verdicts.values() if stats for c in stats if c)]
    new, old, rows = read_cells(new_csv, keys, needed), read_cells(old_csv, keys, needed), []
    for column, stats in {**verdicts, **dict.fromkeys(choices)}.items():
        rows += pair_rows(name, column, new, old, lambda row, stats=stats: {key: row.get(c) for key, c in zip(("diff", "lo", "hi"), stats or ()) if c})
    return rows


def json_leaves(node, path=(), inside=False):
    """{đường dẫn khóa: giá trị} của mọi giá trị đúng/sai và mọi chuỗi nằm dưới khóa verdict, reading, conclusion."""
    if isinstance(node, (dict, list)):
        items = node.items() if isinstance(node, dict) else enumerate(node)
        out = {}
        for key, value in items:
            if key not in JSON_SKIP:
                out.update(json_leaves(value, (*path, str(key)), inside or any(word in str(key) for word in VERDICT_WORDS)))
        return out
    return {"/".join(path): dict(value=str(node))} if isinstance(node, bool) or (inside and isinstance(node, str)) else {}


def undeclared(folder):
    """Bảng có cột verdict nhưng chưa khai trong VERDICTS, hoặc bảng đã khai còn cột verdict chưa khai."""
    out = []
    for path in sorted(folder.rglob("*.csv")):
        name = path.relative_to(folder).as_posix()
        if name.split("/")[0] in SKIP or name in ("env_compare.csv", "env_verdicts.csv"):
            continue
        with path.open(encoding="utf-8") as handle:
            columns = handle.readline().strip().split(",")
        known = VERDICTS[name][1] if name in VERDICTS else ()
        lost = [c for c in columns if any(word in c for word in VERDICT_WORDS) and c not in known]
        out += [f"{name}: {lost}"] if lost else []
    return out


def compare_verdicts(new_dir, old_dir):
    """(bảng, danh sách lỗi). Lỗi: thiếu ô, thiếu tệp, bảng chưa khai."""
    rows, errors = [], [f"chưa khai cột verdict: {item}" for item in dict.fromkeys([*undeclared(new_dir), *undeclared(old_dir)])]
    for name in [*VERDICTS, *JSONS]:
        missing = [label for label, folder in ((MISSING_NEW, new_dir), (MISSING_OLD, old_dir)) if not (folder / name).is_file()]
        if missing:
            errors.append(f"{name}: {'; '.join(missing)}")
            continue
        if name in VERDICTS:
            try:
                rows += table_verdicts(name, new_dir / name, old_dir / name)
            except SystemExit as error:
                errors.append(str(error))
            continue
        new, old = (json_leaves(json.loads((folder / name).read_text(encoding="utf-8"))) for folder in (new_dir, old_dir))
        rows += pair_rows(name, "value", new, old)
    for name in REVIEW_DIFFS:
        if not (new_dir / name).is_file():
            if new_dir != old_dir:  # bản trước env-khoa-v1 chưa có tệp này nên tự so thì bỏ qua
                errors.append(f"{name}: {MISSING_NEW}")
            continue
        frame = pd.read_csv(new_dir / name, dtype=str, keep_default_na=False)
        rows += [dict(file=name, cell=row["item"], column="value", old=row["review"], new=row["value"], changed=row["match"] != "True", note="old = số ghi trong review") for row in frame.to_dict("records")]
    rows += [dict(file=path.relative_to(new_dir).as_posix(), changed=False, note="không so: thí nghiệm mới, không có bản cũ") for folder in NEW_ONLY for path in sorted((new_dir / folder).glob("*_compare.csv"))]
    table = pd.DataFrame(rows, columns=VERDICT_COLUMNS)
    errors += [f"{row['file']} {row['cell']}: {row['note']}" for row in table.loc[table["note"].isin([MISSING_NEW, MISSING_OLD])].drop_duplicates(["file", "cell"]).to_dict("records")]
    return table, errors


# --- Lệnh ---
def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["tables", "verdicts"])
    parser.add_argument("--new", required=True, help="Thư mục reports/ mới.")
    parser.add_argument("--old", required=True, help="Thư mục reports/ cũ (tag reports-win-v1).")
    parser.add_argument("--t13-old", default=None, help="tables: t13_results.csv cũ (tệp này không nằm trong git).")
    parser.add_argument("--output", default=None, help="Tệp ra; mặc định env_compare.csv hoặc env_verdicts.csv trong --new.")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        if hasattr(console, "reconfigure"):
            console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    new_dir, old_dir = Path(args.new).resolve(), Path(args.old).resolve()
    if args.command == "tables":
        table = compare_tables(new_dir, old_dir, Path(args.t13_old).resolve() if args.t13_old else None)
        failed = table.loc[table["status"].str.startswith("TRƯỢT"), "file"].tolist()
        print(table.to_string(index=False), flush=True)
    else:
        table, failed = compare_verdicts(new_dir, old_dir)
        changed = table.loc[table["changed"]]
        if len(changed):
            print(changed[["file", "cell", "column", "old", "new", "note"]].to_string(index=False), flush=True)
        print(f"{len(table)} ô, {len(changed)} ô đổi.", flush=True)
    output = Path(args.output) if args.output else new_dir / ("env_compare.csv" if args.command == "tables" else "env_verdicts.csv")
    table.to_csv(output, index=False, encoding="utf-8")
    if failed:
        raise SystemExit("TRƯỢT: " + "; ".join(failed))


if __name__ == "__main__":
    main()
