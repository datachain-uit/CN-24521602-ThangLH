"""NH29 (Review-2026-12-20 §4 NH29, §3.4, §6.6): tỷ lệ ngày theo quy tắc lấy control ("bằng", "+10") cho 8 chiến dịch.

Chỉ đọc CSV đã commit trong reports/T9c/T9; không đọc data/, không chạy lại notebook T9. Bổ sung cho cột equal_share (chỉ có quy tắc "bằng") của p2_daily_relationship.csv.
Với mỗi ngày, d = ctrl_accounts − io_accounts: "bằng" là d = 0, "+10" là d đúng bằng 10. Cổng kiểm sai thì dừng, không ghi gì.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from scripts.summarize_qt19 import PATHS, sha256_files, write_csv  # noqa: E402
from src.eval.w1 import write_run_json  # noqa: E402

T9_DIR = ROOT / "reports" / "T9c" / "T9"
SOURCES = {"daily": T9_DIR / "p2_daily_coverage.csv", "relationship": T9_DIR / "p2_daily_relationship.csv", "selection": T9_DIR / "p3_campaign_selection.csv"}
OUT_CSV, OUT_RUN = "nh29_control_rule.csv", "run.json"
PLUS = 10
TOL = 1e-12
ROLES = {"both_active": "main", "covered_c1": "supplementary"}
DEFINITIONS = {
    "d": "ctrl_accounts − io_accounts của một ngày",
    "equal": "d = 0",
    "plus10": "d = 10, đúng bằng 10, không dùng dung sai",
    "both_active": "io_accounts ≥ 1 và ctrl_accounts ≥ 1 (số chính)",
    "covered_c1": "cột covered_c1 của T9: ≥ 2 IO và ≥ 1 control (báo kèm)",
    "share": "phân số 0–1 trên số ngày của đúng chiến dịch và tập ngày",
}
COLUMNS = ["campaign", "day_scope", "role", "n_days", "n_equal", "share_equal", "n_plus10", "share_plus10", "n_other", "share_other", "n_ctrl_lt_io", "n_diff_1_9", "n_diff_gt10", "dominant_rule", "share_dominant"]


# --- Tính ---
def scope_masks(daily):
    return {"both_active": daily["io_accounts"].ge(1) & daily["ctrl_accounts"].ge(1), "covered_c1": daily["covered_c1"].astype(bool)}


def count_rules(diff):
    """Số ngày theo từng nhóm của d; n_other đếm riêng để cổng 1 đối chiếu được."""
    return dict(n_days=len(diff), n_equal=int(diff.eq(0).sum()), n_plus10=int(diff.eq(PLUS).sum()), n_other=int((~diff.isin([0, PLUS])).sum()), n_ctrl_lt_io=int(diff.lt(0).sum()), n_diff_1_9=int(diff.between(1, PLUS - 1).sum()), n_diff_gt10=int(diff.gt(PLUS).sum()))


def rule_row(campaign, scope, diff):
    row = dict(campaign=campaign, day_scope=scope, role=ROLES[scope], **count_rules(diff))
    if row["n_equal"] == row["n_plus10"]:
        raise AssertionError(f"{campaign}/{scope}: hai quy tắc có cùng {row['n_equal']} ngày, không xác định được dominant_rule. DỪNG.")
    for name in ("equal", "plus10", "other"):
        row[f"share_{name}"] = row[f"n_{name}"] / row["n_days"]
    row["dominant_rule"] = "equal" if row["n_equal"] > row["n_plus10"] else "plus10"
    row["share_dominant"] = row[f"share_{row['dominant_rule']}"]
    return row


def rule_table(daily):
    """Mỗi chiến dịch × tập ngày một dòng, giữ thứ tự chiến dịch của tệp nguồn."""
    diff, masks = daily["ctrl_accounts"] - daily["io_accounts"], scope_masks(daily)
    rows = [rule_row(campaign, scope, diff[mask & daily["campaign"].eq(campaign)]) for campaign in daily["campaign"].unique() for scope, mask in masks.items()]
    return pd.DataFrame(rows)[COLUMNS]


# --- Cổng kiểm ---
def check_sums(table):
    total = table["n_equal"] + table["n_plus10"] + table["n_other"]
    split = table["n_ctrl_lt_io"] + table["n_diff_1_9"] + table["n_diff_gt10"]
    if not (total.eq(table["n_days"]).all() and split.eq(table["n_other"]).all()):
        raise AssertionError("Cổng 1: số ngày theo quy tắc không cộng đủ n_days hoặc n_other. DỪNG.")


def matched(table, scope, reference, gate):
    """(dòng của scope, dòng đối chiếu) cùng thứ tự chiến dịch; tập chiến dịch khác nhau thì dừng."""
    ours, ref = table.loc[table["day_scope"].eq(scope)].set_index("campaign"), reference.set_index("campaign")
    if not ref.index.is_unique or set(ours.index) != set(ref.index):
        raise AssertionError(f"{gate}: tập chiến dịch khác bảng đối chiếu. DỪNG.")
    return ours, ref.loc[ours.index]


def check_relationship(table, relationship):
    ours, ref = matched(table, "both_active", relationship.loc[relationship["scope"].eq("both_active")], "Cổng 2")
    if not (ours["n_days"].eq(ref["days"]).all() and (ours["share_equal"] - ref["equal_share"]).abs().le(TOL).all()):
        raise AssertionError("Cổng 2: n_days hoặc share_equal khác p2_daily_relationship.csv. DỪNG.")


def check_selection(table, selection):
    ours, ref = matched(table, "covered_c1", selection.loc[selection["control_min"].eq(1)], "Cổng 3")
    if not ours["n_days"].eq(ref["covered_days"]).all():
        raise AssertionError("Cổng 3: n_days khác covered_days của p3_campaign_selection.csv. DỪNG.")


# --- Chạy ---
def read_sources():
    return {name: pd.read_csv(path) for name, path in SOURCES.items()}


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Thư mục ghi (mặc định nh29_output_dir của configs/paths.json).")
    return parser.parse_args(argv)


def main(argv=None):
    for console in (sys.stdout, sys.stderr):
        console.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    before = sha256_files(SOURCES.values())
    src = read_sources()
    table = rule_table(src["daily"])
    check_sums(table)
    check_relationship(table, src["relationship"])
    check_selection(table, src["selection"])
    after = sha256_files(SOURCES.values())
    if after != before:
        raise AssertionError("Cổng 4: tệp nguồn đổi trong lúc chạy. DỪNG.")
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / PATHS["nh29_output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(table, out_dir / OUT_CSV)
    gates = dict(gate1_sums=True, gate2_relationship=True, gate3_selection=True, gate4_sources_unchanged=True)
    payload = dict(task="NH29 summarize", definitions=DEFINITIONS, gate_tol=TOL, gates=gates, n_rows=len(table), sources_sha256_before=before, sources_sha256_after=after, outputs=[OUT_CSV])
    write_run_json(out_dir / OUT_RUN, "nh29", payload, args, {}, started_utc, experiment="NH29")
    print(f"Ghi {out_dir}: {len(table)} dòng; 4 cổng kiểm đạt.", flush=True)


if __name__ == "__main__":
    main()
