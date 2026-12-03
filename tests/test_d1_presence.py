"""D1 (Review 05 §6.2): điểm số ngày hiện diện, U2, phá hòa 20 hoán vị, LOCO trên 5 điểm, ghép cặp so sánh và quy tắc R1."""
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import run_d1
from src.eval.p6_variants import io_marks, vc_marks, vc_stream
from src.eval.presence import R1_DESCRIPTIVE_REF, R1_LOCO_BLOCKED, R1_LOCO_NA, R1_LOCO_OK, R1_NOT_WIN, R1_SENSITIVITY, R1_WIN, permutation_scores, presence_baseline_scores, presence_label_stats, presence_scores, r1_statements
from src.eval.protocol_v3 import DESCRIPTIVE, INCONCLUSIVE, LOSE, WIN, loco_choice
from src.eval.seckin_protocol import EpisodeRules, baseline_scores, daily_coverage, harmonize_time, make_checkpoints, make_episodes, observed_at, oracle_top_k
from src.eval.t7_checkpoints import _rows_from_scores

START = pd.Timestamp("2020-01-01", tz="UTC")
SEEDS = list(range(20))
Mark = namedtuple("Mark", ["episode", "tau"])


def posts(rows):
    return harmonize_time(pd.DataFrame([dict(post_time=START + pd.Timedelta(days=day, minutes=minute, seconds=31), accountid=user, is_control=control, is_repost=True, reposted_postid=content, hashtags=["h"], urls=[], account_mentions=[]) for day, minute, user, control, content in rows]))


def two_episode_stream():
    """Đợt 1: ngày 0–1, đợt 2: ngày 20–21. Tài khoản a có mặt ở cả hai đợt."""
    rows = [(0, 0, "a", False, "p"), (1, 0, "a", False, "p"), (1, 1, "c", True, "p"), (20, 0, "a", False, "q"), (20, 1, "a", False, "q"), (20, 2, "b", False, "q"), (21, 0, "b", False, "q"), (21, 1, "c", True, "q"), (21, 5, "d", True, "r")]
    stream = posts(rows)
    stream["episode"] = np.where(stream["day"] < START + pd.Timedelta(days=10), 1, 2)
    return stream.sort_values("t_min", kind="stable").reset_index(drop=True)


def test_days_history_counts_previous_episodes():
    stream = two_episode_stream()
    history, current = observed_at(stream, Mark(2, START + pd.Timedelta(days=22)))
    scores = presence_scores(history, current, START + pd.Timedelta(days=22))
    assert scores.loc["a"].tolist() == [1, 3]
    assert scores.loc["b"].tolist() == [2, 2]
    assert scores.loc["c"].tolist() == [1, 2]
    assert scores.loc["d"].tolist() == [1, 1]
    assert (scores["days_episode"] <= scores["days_history"]).all()
    assert set(scores.index) == set(current["accountid"])


def test_presence_baseline_scores_keeps_old_scores():
    stream = two_episode_stream()
    tau = START + pd.Timedelta(days=22)
    history, current = observed_at(stream, Mark(2, tau))
    scores = presence_baseline_scores(history, current, tau)
    assert list(scores.columns) == ["first_seen", "actions_per_active_day", "zero_delta_repost", "days_episode", "days_history"]
    pd.testing.assert_frame_equal(scores[["first_seen", "actions_per_active_day", "zero_delta_repost"]], baseline_scores(current))


def test_u2_future_rows_blocked():
    stream = two_episode_stream()
    tau = START + pd.Timedelta(days=21)
    history, current = observed_at(stream, Mark(2, tau))
    assert history["t_min"].le(tau).all()
    assert "d" not in set(current["accountid"])
    with pytest.raises(AssertionError, match="U2"):
        presence_scores(stream, current, tau)
    with pytest.raises(AssertionError, match="U2"):
        presence_scores(history, stream.loc[stream["episode"].eq(2)], tau)


def test_presence_asserts_missing_history():
    stream = two_episode_stream()
    _, current = observed_at(stream, Mark(2, START + pd.Timedelta(days=22)))
    with pytest.raises(AssertionError):
        presence_scores(current.loc[current["accountid"].ne("b")], current)


def tied_case(n_io=4, n_ctrl=8):
    """Mọi điểm hòa; IO có ID nhỏ nhất, nên phá hòa theo ID gốc rò nhãn."""
    ids = [f"u{i:02d}" for i in range(n_io + n_ctrl)]
    labels = pd.Series([True] * n_io + [False] * n_ctrl, index=ids)
    scores = pd.DataFrame({"days_episode": 1.0, "days_history": 2.0}, index=ids)
    return scores, labels


def test_ties_mean20_independent_of_row_order_and_auc_constant():
    scores, labels = tied_case()
    first = permutation_scores(scores, labels, SEEDS)
    order = np.random.default_rng(7).permutation(len(scores))
    second = permutation_scores(scores.iloc[order], labels.iloc[order[::-1]], SEEDS)
    pd.testing.assert_frame_equal(first.sort_values(["method", "direction"]).reset_index(drop=True), second.sort_values(["method", "direction"]).reset_index(drop=True))
    assert np.allclose(first["auc"], 0.5)
    raw = oracle_top_k(scores["days_history"], labels)
    assert max(row["F1_star"] for row in raw) == 1.0
    assert (first["f1_mean20"] < 1.0).all() and (first["f1_min"] < first["f1_max"]).all()


def random_tiebreak_f1(n_io, n_ctrl, n_draws, seed):
    """F1* oracle (k tốt nhất, như oracle_top_k) khi thứ tự tài khoản là một hoán vị ngẫu nhiên đều; trả mảng n_draws giá trị."""
    rng = np.random.default_rng(seed)
    y = np.array([1] * n_io + [0] * n_ctrl)
    k = np.arange(1, n_io + n_ctrl + 1)
    return np.array([(2 * np.cumsum(rng.permutation(y)) / (k + n_io)).max() for _ in range(n_draws)])


def test_ties_ids_perfectly_correlated_with_labels():
    """Mọi điểm hòa, mọi ID của IO < ID của control (10 IO, 40 control): ID mang trọn nhãn.

    Chấm không bí danh (oracle_top_k trên ID gốc) xếp IO lên đầu nên F1* = 1, tức phá hòa theo ID rò nhãn.
    Với bí danh, f1_mean20 là trung bình F1* của 20 hoán vị, nên phải gần kỳ vọng m của phá hòa ngẫu nhiên đều.
    m và độ lệch chuẩn s của F1* ước bằng Monte Carlo 2.000 hoán vị (seed cố định 20261203).
    Ngưỡng |f1_mean20 − m| ≤ 4·s/√20: trung bình 20 hoán vị có sai số chuẩn s/√20, 4 lần sai số chuẩn chừa chỗ cho việc
    20 hoán vị hữu hạn chỉ xấp xỉ kỳ vọng (nên f1_mean20 không bất biến tuyệt đối khi đổi ID) và cho sai số Monte Carlo của m (s/√2000).
    Thêm f1_mean20 ≤ 0,9 để chắc chắn phá hòa không còn rò nhãn: với 10 IO, 40 control, m ≈ 0,39 (sàn F1 = 1/3).
    """
    n_io, n_ctrl = 10, 40
    scores, labels = tied_case(n_io, n_ctrl)
    assert all(row["F1_star"] == 1.0 for row in oracle_top_k(scores["days_history"], labels))
    found = permutation_scores(scores, labels, SEEDS)
    draws = random_tiebreak_f1(n_io, n_ctrl, 2000, 20261203)
    m, s = draws.mean(), draws.std(ddof=1)
    assert found["n_permutations"].eq(20).all()
    assert (found["f1_mean20"] <= 0.9).all()
    assert ((found["f1_mean20"] - m).abs() <= 4 * s / np.sqrt(20)).all(), (found["f1_mean20"].tolist(), m, s)


def test_permutation_scores_match_rows_from_scores():
    stream = two_episode_stream()
    tau = START + pd.Timedelta(days=22)
    history, current = observed_at(stream, Mark(2, tau))
    scores = presence_baseline_scores(history, current, tau)
    labels = ~current.groupby("accountid")["is_control"].first()
    found = permutation_scores(scores, labels, SEEDS).set_index(["method", "direction"])
    per_seed = {seed: {row["method"]: row["f1_star"] for row in _rows_from_scores(scores, labels, seed)} for seed in SEEDS}
    for (method, direction), row in found.iterrows():
        values = np.array([per_seed[seed][f"TRIV_{method}_{direction}"] for seed in SEEDS])
        assert abs(values.mean() - row["f1_mean20"]) < 1e-12 and values.min() == row["f1_min"] and values.max() == row["f1_max"]
    assert found["n_permutations"].eq(20).all()


def test_label_stats_aggregates_only():
    scores, labels = tied_case(2, 3)
    stats = presence_label_stats(scores, labels)
    assert stats["days_history_io_median"] == 2.0 and stats["days_episode_ctrl_mean"] == 1.0
    assert not any("u0" in str(value) for value in stats.values())


def p5_rows(campaigns, best):
    rows = []
    for campaign in campaigns:
        for method in ("first_seen", "actions_per_active_day", "zero_delta_repost", "days_episode", "days_history"):
            for direction in ("high", "low"):
                value = 0.9 if (method, direction) == best.get(campaign, ("first_seen", "low")) else 0.5
                rows.append(dict(campaign=campaign, method=method, direction=direction, f1_mean20=value, eligible=True))
    return pd.DataFrame(rows)


def test_loco_choice_five_scores_ignores_own_campaign():
    frame = p5_rows(["A", "B", "C"], {"A": ("days_history", "high")})
    assert loco_choice(frame, "A", score_col="f1_mean20") == ("first_seen", "low")
    changed = frame.copy()
    changed.loc[changed["campaign"].eq("A") & changed["method"].eq("days_episode"), "f1_mean20"] = 1.0
    assert loco_choice(changed, "A", score_col="f1_mean20") == ("first_seen", "low")
    assert loco_choice(frame, "B", score_col="f1_mean20")[0] in ("first_seen", "days_history")


def r1_table(days_verdict, loco_verdict):
    rows = []
    for ref, verdict in (("TRIV_days_history_high", days_verdict), ("TRIV_LOCO_v4", loco_verdict), ("TRIV_LOCO_v3", loco_verdict), ("TRIV_days_history_low", WIN)):
        for weighting in ("equal", "io_actions_episode"):
            rows.append(dict(protocol="VC", campaign="Catalonia", ref=ref, weighting=weighting, verdict=verdict))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("days_verdict, expected", [(WIN, R1_WIN), (LOSE, R1_NOT_WIN), (INCONCLUSIVE, R1_NOT_WIN), (DESCRIPTIVE, R1_NOT_WIN)])
def test_r1_days_history(days_verdict, expected):
    table = r1_table(days_verdict, WIN)
    out = r1_statements(table)
    equal = table["weighting"].eq("equal")
    assert out[equal & table["ref"].eq("TRIV_days_history_high")].eq(expected).all()
    assert out[~equal].eq(R1_SENSITIVITY).all()
    assert out[equal & table["ref"].eq("TRIV_days_history_low")].eq(R1_DESCRIPTIVE_REF).all()
    loco = out[equal & table["ref"].str.startswith("TRIV_LOCO")]
    assert loco.eq(R1_LOCO_OK if days_verdict == WIN else R1_LOCO_BLOCKED).all()


@pytest.mark.parametrize("loco_verdict", [LOSE, INCONCLUSIVE, DESCRIPTIVE])
def test_r1_loco_not_win(loco_verdict):
    table = r1_table(WIN, loco_verdict)
    out = r1_statements(table)
    assert out[table["weighting"].eq("equal") & table["ref"].str.startswith("TRIV_LOCO")].eq(R1_LOCO_NA).all()


def test_r1_rule_text_matches_config():
    d1 = json.loads((Path(__file__).resolve().parents[1] / "configs" / "d1.json").read_text(encoding="utf-8"))
    assert f"\"{R1_NOT_WIN}\"" in d1["r1"]["rule_1"]
    assert d1["primary_ref"]["method"] == "TRIV_days_history_high"


def toy_campaign():
    rules = EpisodeRules()
    rows = [(5, minute, f"i{i}", False, "p") for i, minute in enumerate([0, 1, 1, 4, 5])]
    rows += [(5, i + 2, f"c{i}", True, "p") for i in range(5)]
    rows += [(5, 9, "i0", False, "p2"), (5, 10, "i0", False, "p3"), (6, 0, "i1", False, "p"), (6, 1, "c0", True, "p"), (6, 2, "i2", False, "q"), (6, 3, "c1", True, "q")]
    rows += [(9, 0, "i0", False, "p"), (9, 1, "i1", False, "r"), (9, 1, "c0", True, "p"), (9, 2, "c2", True, "r")]
    frame = posts(rows)
    daily = daily_coverage(frame, rules)
    stream, episodes = make_episodes(frame, daily, rules, 1)
    return stream, daily, episodes, make_checkpoints(stream, episodes, rules), rules


def test_score_marks_goc_and_vc_no_accountid():
    stream, daily, episodes, checkpoints, rules = toy_campaign()
    goc = io_marks(checkpoints, [0.10, 0.25, 0.50, 1.0], [1, 3, 7])
    capped = vc_stream(stream, daily, episodes, 1, rules, 1)
    vcm = vc_marks(capped, episodes, rules, [0.10, 0.25, 0.50, 1.0], goc, [1, 3, 7])
    for protocol, source, marks in (("GOC", stream, goc), ("VC", capped, vcm)):
        rows, stats, counts = run_d1.score_marks(protocol, "Toy", source, marks, SEEDS[:3], run_d1.scorer(False), 0.25)
        frame = pd.DataFrame(rows, columns=run_d1.P5_COLUMNS)
        assert counts["n_marks"] == len(marks)
        assert set(frame["method"]) == {"first_seen", "actions_per_active_day", "zero_delta_repost", "days_episode", "days_history", "TRIV_best_v4"}
        assert not frame.astype(str).apply(lambda column: column.str.fullmatch(r"[ic]\d")).any().any()
        best = frame.loc[frame["method"].eq("TRIV_best_v4")].set_index(["episode", "checkpoint_type", "checkpoint_value"])["f1_mean20"]
        top = frame.loc[frame["method"].ne("TRIV_best_v4")].groupby(["episode", "checkpoint_type", "checkpoint_value"])["f1_mean20"].max()
        assert np.allclose(best.sort_index(), top.sort_index())
        assert all(set(stat) >= {"days_history_io_median", "days_episode_ctrl_mean"} for stat in stats)
        assert run_d1.check_marks(marks, marks.assign(protocol=protocol, method="P5_first_seen_high"), protocol, "Toy") == len(marks)


def test_compare_table_pairs_and_asserts():
    episodes = list(range(1, 7))
    tau = [f"2020-01-{day:02d}T00:00:00Z" for day in episodes]
    m = pd.DataFrame(dict(campaign="X", q=0.25, episode=episodes, method="B1_chuan", tau=tau, n_io=10, n_ctrl=10, io_actions_episode=[5, 6, 7, 8, 9, 10], f1=0.9))
    rows = []
    for e, t in zip(episodes, tau):
        for method, value in (("days_history", 0.6), ("first_seen", 0.7), ("days_episode", 0.5)):
            for direction in ("high", "low"):
                rows.append(dict(protocol="GOC", campaign="X", episode=e, checkpoint_type="io_pct", checkpoint_value=25, q=0.25, tau=t, n_io=10, n_ctrl=10, io_actions_episode=m.loc[e - 1, "io_actions_episode"], eligible=True, method=method, direction=direction, f1_mean20=value if direction == "high" else value - 0.1))
    p5 = pd.DataFrame(rows)
    d1 = json.loads((Path(__file__).resolve().parents[1] / "configs" / "d1.json").read_text(encoding="utf-8"))
    picks = {("GOC", "X", "v4"): ("first_seen", "high"), ("GOC", "X", "v3"): ("first_seen", "high")}
    table = run_d1.compare_table(p5, d1, picks, {("GOC", "X"): (m.assign(source="t12"), "t12")})
    main = table.set_index(["ref", "weighting"])
    assert main.loc[("TRIV_days_history_high", "equal"), "verdict"] == WIN and abs(main.loc[("TRIV_days_history_high", "equal"), "mean_d"] - 0.3) < 1e-12
    assert main.loc[("TRIV_days_history_high", "equal"), "r1_statement"] == R1_WIN
    assert main.loc[("TRIV_LOCO_v4", "equal"), "r1_statement"] == R1_LOCO_OK
    assert main.loc[("TRIV_days_history_low", "equal"), "mean_d"] == pytest.approx(0.4)
    assert abs(main.loc[("TRIV_days_history_high", "equal"), "floor_M"] - 2 / 3) < 1e-12
    broken = p5.assign(n_ctrl=np.where(p5["episode"].eq(3), 11, 10))
    with pytest.raises(AssertionError, match="n_ctrl"):
        run_d1.compare_table(broken, d1, picks, {("GOC", "X"): (m.assign(source="t12"), "t12")})
