"""NH29 (Review-2026-12-20 §4 NH29): tỷ lệ quy tắc lấy control ("bằng", "+10"), bảng neo, phân loại d, hai tập ngày, cổng kiểm và tệp ra."""
import json

import pandas as pd
import pytest

from scripts import summarize_nh29 as nh29
from scripts.summarize_qt19 import assert_no_account_ids

# Bảng neo của prompt NH29 (Claude Project tính độc lập ở c4c4d8b): n, bằng, +10, d < 0, d 1–9.
ANCHOR = {
    "both_active": {"Catalonia": (506, 497, 0, 9, 0), "Ghana_Nigeria": (253, 251, 0, 2, 0), "Iran_5": (43, 0, 42, 0, 1), "Spain": (46, 45, 0, 1, 0), "Thailand": (101, 0, 97, 3, 1), "Armenia": (189, 4, 151, 30, 4), "Bangladesh": (432, 430, 0, 2, 0), "Russia_5": (1164, 1, 1149, 0, 14)},
    "covered_c1": {"Catalonia": (388, 379, 0, 9, 0), "Ghana_Nigeria": (182, 180, 0, 2, 0), "Iran_5": (42, 0, 41, 0, 1), "Spain": (46, 45, 0, 1, 0), "Thailand": (87, 0, 83, 3, 1), "Armenia": (113, 0, 81, 30, 2), "Bangladesh": (327, 325, 0, 2, 0), "Russia_5": (1007, 0, 995, 0, 12)},
}
# Review-2026-12-20 §4 NH29 (người review tính): % ngày "+10" ở both_active.
REVIEW_PLUS10 = {"Iran_5": 97.7, "Russia_5": 98.7, "Thailand": 96.0, "Armenia": 79.9}


@pytest.fixture(scope="module")
def src():
    return nh29.read_sources()


@pytest.fixture(scope="module")
def table(src):
    return nh29.rule_table(src["daily"])


def fake_daily(pairs):
    """pairs: (io_accounts, ctrl_accounts) mỗi ngày; covered_c1 theo định nghĩa của T9."""
    return pd.DataFrame([dict(campaign="X", io_accounts=io, ctrl_accounts=ctrl, covered_c1=io >= 2 and ctrl >= 1) for io, ctrl in pairs])


@pytest.mark.parametrize("scope", list(ANCHOR))
def test_anchor_counts(table, scope):
    part = table.loc[table["day_scope"].eq(scope)].set_index("campaign")
    got = {c: tuple(int(v) for v in part.loc[c, ["n_days", "n_equal", "n_plus10", "n_ctrl_lt_io", "n_diff_1_9"]]) for c in part.index}
    assert got == ANCHOR[scope]
    assert part["n_diff_gt10"].eq(0).all()


def test_review_shares_and_dominant_rule(table):
    main = table.loc[table["day_scope"].eq("both_active")].set_index("campaign")
    assert {c: round(100 * main.loc[c, "share_plus10"], 1) for c in REVIEW_PLUS10} == REVIEW_PLUS10
    assert set(main.index[main["dominant_rule"].eq("plus10")]) == set(REVIEW_PLUS10)


def test_classification_and_io_only_day():
    row = nh29.rule_table(fake_daily([(3, 3), (3, 12), (3, 13), (4, 14), (3, 14), (3, 2), (5, 0)])).set_index("day_scope").loc["both_active"]
    assert (row["n_days"], row["n_equal"], row["n_plus10"], row["n_other"]) == (6, 1, 2, 3)
    assert (row["n_ctrl_lt_io"], row["n_diff_1_9"], row["n_diff_gt10"]) == (1, 1, 1)
    assert row["dominant_rule"] == "plus10" and row["share_dominant"] == pytest.approx(2 / 6)


def test_single_io_day_only_in_both_active():
    rows = nh29.rule_table(fake_daily([(1, 1), (2, 2)])).set_index("day_scope")
    assert rows.loc["both_active", "n_days"] == 2 and rows.loc["covered_c1", "n_days"] == 1


def test_tie_between_rules_stops():
    with pytest.raises(AssertionError, match="hai quy tắc"):
        nh29.rule_table(fake_daily([(3, 3), (3, 13)]))


def test_gates_pass_on_committed_tables(src, table):
    nh29.check_sums(table)
    nh29.check_relationship(table, src["relationship"])
    nh29.check_selection(table, src["selection"])


@pytest.mark.parametrize("column", ["n_equal", "n_diff_1_9"])
def test_gate1_detects_change(table, column):
    bad = table.copy()
    bad.loc[0, column] += 1
    with pytest.raises(AssertionError, match="Cổng 1"):
        nh29.check_sums(bad)


@pytest.mark.parametrize("column,delta", [("days", 1), ("equal_share", 1e-9)])
def test_gate2_detects_change(src, table, column, delta):
    bad = src["relationship"].copy()
    bad.loc[bad.index[bad["scope"].eq("both_active")][0], column] += delta
    with pytest.raises(AssertionError, match="Cổng 2"):
        nh29.check_relationship(table, bad)


def test_gate3_detects_change(src, table):
    bad = src["selection"].copy()
    bad.loc[bad.index[bad["control_min"].eq(1)][0], "covered_days"] += 1
    with pytest.raises(AssertionError, match="Cổng 3"):
        nh29.check_selection(table, bad)


def test_main_writes_csv_and_run_json(tmp_path):
    nh29.main(["--output-dir", str(tmp_path)])
    assert sorted(p.name for p in tmp_path.iterdir()) == [nh29.OUT_CSV, nh29.OUT_RUN]
    out = pd.read_csv(tmp_path / nh29.OUT_CSV)
    assert len(out) == 16 and list(out.columns) == nh29.COLUMNS and assert_no_account_ids(out, nh29.OUT_CSV)
    assert list(out["campaign"].unique()) == list(ANCHOR["both_active"])
    run = json.loads((tmp_path / nh29.OUT_RUN).read_text(encoding="utf-8"))["parts"]["nh29"]
    assert all(run["gates"].values()) and run["sources_sha256_before"] == run["sources_sha256_after"]
    assert {"commit", "code_dirty", "definitions"} <= set(run)


def test_failed_gate_writes_nothing(tmp_path, monkeypatch, src):
    bad = src["selection"].assign(covered_days=src["selection"]["covered_days"] + 1)
    monkeypatch.setattr(nh29, "read_sources", lambda: {**src, "selection": bad})
    with pytest.raises(AssertionError, match="Cổng 3"):
        nh29.main(["--output-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
