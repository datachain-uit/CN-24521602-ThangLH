"""B2-cfg2 (Review-2026-12-12 §6.1, §6.3): configs/b2.json bản b2-v2 có đủ khóa mới, tham chiếu có thật, ô rỗng do thiết kế khớp mã."""
import importlib
import json
from pathlib import Path

from src.graph.b2_filters import na_by_design

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/b2.json").read_text(encoding="utf-8"))
SV = CFG["sv_decisions"]
ASK = "cách hiểu của SV, hỏi GVHD ở review 08"


def lookup(tree, dotted):
    for part in dotted.split("."):
        tree = tree[part]
    return tree


def dicts(node):
    """Mọi dict lồng trong config."""
    if isinstance(node, dict):
        yield node
    for child in node.values() if isinstance(node, dict) else node if isinstance(node, list) else ():
        yield from dicts(child)


def test_new_keys_are_present():
    for key in ("changes_b2_v2", "changes_b2_v3", "literature", "questions_review_08", "sensitivity.triv_loco_v4_pool4", "sensitivity.repo.insertion_order", "reporting.g_excess_rule", "reporting.compare_tests", "run_order.stages", "outputs.files.filter_counts", "outputs.files.na_cells"):
        assert lookup(CFG, key), key
    assert CFG["review"].startswith("Review-2026-12-12")
    assert [item["id"] for item in CFG["literature"]] == [61, 62]
    assert all(set(item) == {"key", "old", "new", "source"} for item in CFG["changes_b2_v2"])
    assert [item["key"] for item in CFG["changes_b2_v3"]] == ["note", "sv_decisions.coretweet_grouping", "reference_deviations.c_weekly_window", "questions_review_08"]
    assert all(set(item) == ({"key", "old", "new", "source", "reason"} if item["key"] == "sv_decisions.coretweet_grouping" else {"key", "old", "new", "source"}) for item in CFG["changes_b2_v3"])
    assert len(CFG["questions_review_08"]) == 7 and CFG["questions_review_08"][-1]["key"] == "sv_decisions.coretweet_grouping"
    grouping = SV["coretweet_grouping"]
    assert grouping["params"]["on_fail"] == "ghi nhận" and grouping["params"]["check_unique_source"] is True and "assert" not in CFG["reference_deviations"]["c_weekly_window"]["handling"]
    assert "chưa thấy chỉ số B2 nào" in grouping["diagnosis"]["note"] and len(grouping["diagnosis"]["network_effect"]["rows"]) == 16
    assert all(CFG["reference_deviations"][k]["paper_appendix"] is True and "bae7b15" in CFG["reference_deviations"][k]["cite"] for k in ("a_disparity_filter", "b_neighbor_overlap"))


def test_b2_loco_role_and_pairs():
    assert SV["b2_loco"]["role"]["B2_LOCO"] == "chỉ dùng cho so sánh B1 với baseline đơn lớp tốt nhất"
    assert SV["comparison"]["params"]["pairs"] == [["B2_coRT_LOCO", "TRIV_LOCO"], ["B2_hseq_LOCO", "TRIV_LOCO"], ["B1_chuan", "B2_LOCO"]]


def test_empty_cells_are_excluded_but_counted():
    params = SV["empty_flag_rule"]["params"]
    assert params["na_conditions"] == ["by_design", "no_flag_any_unit"]
    assert (params["in_loco"], params["in_compare"], params["in_null"], params["count_in_table"]) == (False, False, False, True)


def test_impl_functions_exist():
    impls = [d["impl"] for d in dicts(CFG) if "impl" in d]
    assert len(impls) >= 4
    for impl in impls:
        assert impl["module"] == "src.graph.b2_filters"
        assert all(callable(getattr(importlib.import_module(impl["module"]), name)) for name in impl["functions"])


def test_file_key_references_resolve():
    refs = [d for d in dicts(CFG) if "file" in d and "key" in d]
    assert refs
    for ref in refs:
        lookup(json.loads((ROOT / ref["file"]).read_text(encoding="utf-8")), ref["key"])
    assert (ROOT / CFG["reporting"]["g_excess_rule"]["config"]["file"]).is_file()


def test_statuses():
    assert not [d["status"] for d in dicts(CFG) if "hỏi GVHD ở review 07" in str(d.get("status", ""))]
    for question in CFG["questions_review_08"]:
        key = question["key"].removesuffix(".limitation")
        assert lookup(CFG, key)["status"] == ASK, key


def test_by_design_expected_matches_code():
    k_c = json.loads((ROOT / "configs/t9c/vc.json").read_text(encoding="utf-8"))["k_c"]
    campaigns, grid = CFG["campaigns_main"] + CFG["campaigns_descriptive"], CFG["methods"]["hashtag_seq"]["grid"]["L"]
    actual = {(c, p, m, L) for c in campaigns for p in CFG["protocols"]["streams"] for m in CFG["protocols"]["modes"] for L in grid if na_by_design("hashtag_seq", {"L": L}, p, k_c[c])}
    expected = SV["empty_flag_rule"]["by_design_expected"]
    assert actual == {tuple(cell) for cell in expected["cells"]} and len(actual) == len(expected["cells"]) == expected["n"] == 8
