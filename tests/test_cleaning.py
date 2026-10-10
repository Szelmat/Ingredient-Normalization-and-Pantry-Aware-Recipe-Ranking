import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cleaning import find_collapsed_fraction_candidates, fix_frac_entity_remnants


def test_frac_remnant_with_stray_space():
    assert fix_frac_entity_remnants("&frac 34 cup plain flour") == "3/4 cup plain flour"
    assert (
        fix_frac_entity_remnants("&frac 12 cup caster (superfine)")
        == "1/2 cup caster (superfine)"
    )
    assert fix_frac_entity_remnants("1 &frac 14 tsp salt") == "1 1/4 tsp salt"


def test_frac_remnant_no_op_on_clean_text():
    text = "1 1/2 cups fresh tomatoes (cut into bite-sized chunks)"
    assert fix_frac_entity_remnants(text) == text


def test_collapsed_candidates_are_flagged_not_rewritten():
    text = "12 cup chicken broth"
    assert find_collapsed_fraction_candidates(text) == ["12 cup"]
    # never auto-rewritten -- flagging must be non-destructive
    from src.cleaning import fix_frac_entity_remnants

    assert fix_frac_entity_remnants(text) == text


def test_collapsed_candidates_ignore_correct_fractions():
    # must not flag the "16" inside an already-correct "1/16 tsp."
    assert find_collapsed_fraction_candidates("1/16 tsp. salt") == []


def test_collapsed_candidates_flag_known_false_positive_shapes_too():
    # these read as candidates even though they're likely genuine whole
    assert find_collapsed_fraction_candidates("1 (16 oz.) can tomatoes") == ["16 oz"]
    assert find_collapsed_fraction_candidates("12 lb. turkey") == ["12 lb"]


def test_collapsed_candidates_skip_unrelated_two_digit_numbers():
    # "24" and "10" aren't among the 15 HTML fraction codes
    assert find_collapsed_fraction_candidates("24 oz tomatoes") == []
    assert find_collapsed_fraction_candidates("10 cups water") == []


def test_frac_remnant_expr_matches_python_version():
    import polars as pl
    from src.cleaning import fix_frac_entity_remnants_expr

    texts = [
        "&frac 34 cup plain flour",
        "1 &frac14; tsp salt",
        "&frac99 odd",
        "1/16 tsp. salt",
    ]
    fixed = (
        pl.DataFrame({"t": texts})
        .select(fix_frac_entity_remnants_expr("t"))["t"]
        .to_list()
    )
    assert fixed == [fix_frac_entity_remnants(t) for t in texts]
