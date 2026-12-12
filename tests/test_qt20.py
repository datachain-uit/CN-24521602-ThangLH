"""QT20 (Review-2026-12-12 §3.3, §4 QT20, §6.2): quy tắc đọc theo đợt, tái lập Bảng 3.3, sign-flip chính xác, AUC, so sánh đơn vị, tệp nguồn không đổi."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from scripts.summarize_qt19 import assert_no_account_ids, sha256_files
from scripts.summarize_qt20 import cell_changed, load_auc_real, load_config, load_loco_choice, load_null_real, main, source_paths
from src.eval.episode_rule import bootstrap_mean_ci, episode_values, g_excess_by_episode, read_rule, sign_flip_exact
from src.eval.protocol_v3 import compare
from src.eval.w1 import load_w1_config

CFG, W1 = load_config(), load_w1_config()
SRC = source_paths(CFG)
TOL3 = 0.0005 + 1e-9
# Bảng 3.3 chép từ review: n, n_pos, mean, lo, hi, kết luận.
TABLE_33 = [("Catalonia", "GOC", 33, 12, -0.040, -0.146, 0.072, "chưa kết luận"), ("Catalonia", "VC", 33, 32, 0.792, 0.648, 0.926, "vượt"), ("Iran_5", "GOC", 11, 3, -0.095, -0.272, 0.127, "chưa kết luận"), ("Iran_5", "VC", 11, 7, 0.177, -0.009, 0.387, "chưa kết luận"), ("Russia_5", "GOC", 7, 5, 0.170, 0.034, 0.317, "vượt"), ("Russia_5", "VC", 7, 6, 0.350, 0.142, 0.547, "vượt"), ("Thailand", "GOC", 3, 2, 0.063, -0.099, 0.196, "chỉ mô tả"), ("Thailand", "VC", 3, 3, 0.321, 0.164, 0.554, "chỉ mô tả")]


@pytest.fixture(scope="module")
def null():
    return load_null_real(SRC["null_g"], CFG, W1["methods"]["leiden_seeds"])


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("qt20")
    before = sha256_files(SRC.values())
    main(["--output-dir", str(out)])
    return out, before, sha256_files(SRC.values())


@pytest.fixture(scope="module")
def tables(run_dir):
    out = run_dir[0]
    return pd.read_csv(out / "qt20_w1_g_excess.csv"), pd.read_csv(out / "qt20_w1_auc.csv"), json.loads((out / "qt20_summary.json").read_text(encoding="utf-8"))


def cell(null, campaign, protocol, method="B1_chuan"):
    return null.loc[null["campaign"].eq(campaign) & null["protocol"].eq(protocol) & null["method"].eq(method)]


# 1, 2. Bảng 3.3 (gồm ô kiểm chứng của §6.2)
@pytest.mark.parametrize("campaign,protocol,n,n_pos,mean,lo,hi,verdict", TABLE_33)
def test_tai_lap_bang_33(null, campaign, protocol, n, n_pos, mean, lo, hi, verdict):
    found = g_excess_by_episode(cell(null, campaign, protocol))
    assert (found["n"], found["n_pos"], found["verdict"]) == (n, n_pos, verdict)
    assert [found["mean"], found["lo"], found["hi"]] == pytest.approx([mean, lo, hi], abs=TOL3)


# 3. Độ nhạy theo trung vị (§3.3)
def test_do_nhay_trung_vi(tables):
    b1 = tables[0].loc[tables[0]["method"].eq("B1_chuan")].set_index(["campaign", "protocol"])
    row = b1.loc[("Russia_5", "GOC")]
    assert row["verdict_median"] == "chưa kết luận"
    assert [row["lo_median"], row["hi_median"]] == pytest.approx([-0.049, 0.335], abs=TOL3)
    vc = b1.xs("VC", level="protocol")
    assert (vc["verdict_median"] == vc["verdict"]).all()


# 4. Câu chính: 2/3 chiến dịch chính, Iran_5 chưa kết luận
def test_cau_chinh(tables):
    head = tables[2]["headline"]
    assert (head["n_above"], head["n_main"]) == (2, 3)
    assert head["by_verdict"] == {"vượt": ["Catalonia", "Russia_5"], "chưa kết luận": ["Iran_5"], "dưới": []}


# 5. Sign-flip chính xác
@pytest.mark.parametrize("n", [10, 12])
def test_sign_flip_bang_vet_can(n):
    x = np.random.default_rng(n).normal(0.3, 1.0, n)
    brute = np.mean([abs(np.dot(signs, x)) >= abs(x.sum()) - 1e-12 for signs in itertools.product((1, -1), repeat=n)])
    assert sign_flip_exact(x) == brute
    assert sign_flip_exact(-x) == sign_flip_exact(x)


def test_sign_flip_bien():
    assert sign_flip_exact(np.arange(1, 8)) == 2 / 128
    assert sign_flip_exact(np.zeros(33)) == 1.0
    assert sign_flip_exact(np.ones(33)) == 2 / 2 ** 33


# 6. RNG khởi tạo lại cho từng ô: thứ tự ô và thứ tự dòng không ảnh hưởng
def test_thu_tu_o_khong_anh_huong(null):
    keys = [(row[0], row[1]) for row in TABLE_33]
    forward = {key: g_excess_by_episode(cell(null, *key)) for key in keys}
    backward = {key: g_excess_by_episode(cell(null.iloc[::-1], *key)) for key in reversed(keys)}
    for key in keys:
        assert forward[key]["verdict"] == backward[key]["verdict"]
        assert [forward[key][name] for name in ("mean", "lo", "hi")] == pytest.approx([backward[key][name] for name in ("mean", "lo", "hi")], abs=1e-12)


# 7. rng.choice (§6.2) và integers (protocol_v3.compare) cho cùng CI
@pytest.mark.parametrize("campaign", ["Catalonia", "Iran_5"])
def test_hai_cach_boc_mau_trung_nhau(null, campaign):
    values = episode_values(cell(null, campaign, "VC"), "value")
    per = pd.concat([pd.DataFrame(dict(episode=values.index, method="M", f1=values.to_numpy())), pd.DataFrame(dict(episode=values.index, method="R", f1=0.0))])
    other = compare(per, "M", "R", n_boot=CFG["n_boot"], seed=CFG["bootstrap_seed"])
    assert bootstrap_mean_ci(values, CFG["n_boot"], CFG["bootstrap_seed"], CFG["ci"]) == pytest.approx((other["lo"], other["hi"]), abs=1e-12)


# 8. Dưới 5 đợt chỉ mô tả nhưng vẫn xuất số
def test_duoi_5_dot_chi_mo_ta(tables):
    found = read_rule([0.5, 0.6, 0.7, 0.8], CFG)
    assert found["verdict"] == "chỉ mô tả" and found["lo"] > 0 and found["n_pos"] == 4
    assert read_rule([0.5, 0.6, 0.7, 0.8, 0.9], CFG)["verdict"] == "vượt"
    assert read_rule([-0.5, -0.6, -0.7, -0.8, -0.9], CFG)["verdict"] == "dưới"
    for table in tables[:2]:
        thailand = table.loc[table["campaign"].eq("Thailand"), ["verdict", "verdict_day", "verdict_median"]]
        assert len(thailand) and thailand.eq("chỉ mô tả").all(axis=None)


# Giá trị đợt: trung bình seed trong ngày trước, rồi trung bình các ngày (ngày nhiều dòng không nặng hơn)
def test_episode_values_gop_phan_cap():
    df = pd.DataFrame(dict(episode=[2, 1, 1, 1], day=["c", "a", "a", "b"], value=[5.0, 0.0, 1.0, 2.0]))
    assert episode_values(df, "value").to_dict() == {1: 1.25, 2: 5.0}


# 9. AUC
def test_auc(tables):
    auc, old = tables[1], pd.read_csv(SRC["auc"])
    joined = auc.merge(old.loc[old["mark"].eq("tau_end")], on=["campaign", "protocol", "score", "direction"], validate="one_to_one")
    assert len(joined) == len(auc) == 80
    assert (joined["mean"] - joined["auc_mean_episodes"]).abs().max() <= 1e-12
    half = auc.loc[auc["score"].isin(["days_episode", "days_history"])]
    assert half[["mean", "lo", "hi"]].eq(0.5).all(axis=None) and half["note"].notna().all()
    assert half.loc[half["role"].eq("main"), "verdict"].eq("chưa kết luận").all()
    volume = auc.loc[auc["score"].eq("actions_per_active_day") & auc["direction"].eq("low") & auc["role"].eq("main")]
    assert len(volume) == 6 and volume["verdict"].eq("vượt").all() and (volume["lo"] > 0.5).all()
    assert "TRIV_best" not in set(load_auc_real(SRC["per_day"], CFG)["method"])


# AUC: hai chiều là ảnh gương; vai trò chiều đọc từ w1_loco_choice.csv
def test_auc_vai_tro_chieu(tables, tmp_path):
    auc = tables[1]
    wide = auc.pivot(index=["campaign", "protocol", "score"], columns="direction", values="mean")
    assert wide["low"].to_numpy() == pytest.approx(1 - wide["high"].to_numpy(), abs=1e-12)
    volume = auc["score"].eq("actions_per_active_day")
    assert auc.loc[volume & auc["direction"].eq("low"), "direction_role"].tolist() == ["chọn bởi TRIV_LOCO-W1"] * 8
    assert auc.loc[volume & auc["direction"].eq("high"), "direction_role"].tolist() == ["đối xứng"] * 8
    assert auc.loc[~volume, "direction_role"].tolist() == ["chưa chọn chiều trước"] * 64
    notes = tables[2]["notes_for_review08"]["auc_cells"]
    assert [(item["cell"], item["direction_role"]) for item in notes] == [("Iran_5/GOC/zero_delta_repost/low", "chưa chọn chiều trước"), ("Russia_5/VC/zero_delta_repost/low", "chưa chọn chiều trước")]
    choice = pd.read_csv(SRC["loco_choice"])
    choice["same_choice"] = [False] + [True] * (len(choice) - 1)
    choice.to_csv(tmp_path / "choice.csv", index=False)
    with pytest.raises(AssertionError):
        load_loco_choice(tmp_path / "choice.csv")


# Ô đổi kết luận: (a) ba mức, khác ở bất kỳ mức nào; (b), (c) chỉ có dấu
@pytest.mark.parametrize("reading,verdict,changed", [("dưới", "chưa kết luận", True), ("vượt", "chưa kết luận", True), ("dưới", "vượt", True), ("vượt", "vượt", False), ("chưa kết luận", "chưa kết luận", False)])
def test_o_doi_cach_a(reading, verdict, changed):
    assert cell_changed("a", reading, verdict) is changed


@pytest.mark.parametrize("way", ["b", "c"])
@pytest.mark.parametrize("reading,verdict,changed", [("không vượt", "vượt", True), ("vượt", "chưa kết luận", True), ("vượt", "dưới", True), ("không vượt", "chưa kết luận", False), ("không vượt", "dưới", False), ("vượt", "vượt", False)])
def test_o_doi_cach_b_c(way, reading, verdict, changed):
    assert cell_changed(way, reading, verdict) is changed


# So sánh đơn vị (§6.6 câu 1): cách (b) là chính
def test_so_sanh_don_vi(tables):
    units = tables[2]["unit_comparison"]
    assert set(units["changed_rule"]) == {"a", "b_c"}
    assert units["primary"] == "b" and len(units["cells"]) == 6
    assert units["n_main_above_w1_vc"] == dict(n_main=3, episode_rule=2, a=2, b=2, c=3)
    assert units["changed_cells"] == dict(a=["Catalonia/GOC", "Iran_5/GOC"], b=["Russia_5/GOC"], c=["Iran_5/VC"])
    assert (units["old_3_of_4"]["n_positive"], units["old_3_of_4"]["n_campaigns"]) == (3, 4)


# 10. Tệp nguồn không đổi, không có ID tài khoản
def test_tep_nguon_va_id(run_dir, tables):
    out, before, after = run_dir
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))["parts"]["qt20"]
    assert before == after == run["sources_sha256_before"] == run["sources_sha256_after"] == tables[2]["sources_sha256_after"]
    assert all(item["match"] for item in tables[2]["review_match"])
    for name, table in zip(("g", "auc"), tables[:2]):
        assert assert_no_account_ids(table, name)
