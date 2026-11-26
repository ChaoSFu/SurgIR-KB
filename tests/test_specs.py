from surgir_kb.normalization.specs import (parse_curvature, parse_free_text, parse_jaw_surface, parse_length,
                                           parse_length_inch, parse_tip_profile, parse_type_statements)


def _attrs(ps):
    return {(p.attribute, p.value) for p in ps}


def test_lengths_and_conversion_kept():
    p = parse_length("3-1/4 inches", "overall_length")[0]
    assert p.value == 82.55 and p.conversion["rule"] == "inch*25.4"
    assert parse_length("18 cm", "overall_length")[0].value == 180
    assert parse_length("14,5 cm / 5 4/8\"", "overall_length")[0].value == 145
    assert parse_length("95", "overall_length") == []          # unit-less numbers are never guessed
    assert parse_length_inch('5 1/2"', "nominal_length_in")[0].value == 5.5


def test_categorical():
    assert _attrs(parse_curvature("curved")) == {("curvature", "curved")}
    assert parse_tip_profile("blunt/blunt (b/b)")[0].value == "blunt/blunt"
    a = _attrs(parse_jaw_surface("1 x 2 teeth"))
    assert ("teeth_pattern", "1x2") in a and ("toothed", True) in a
    assert ("serration_pattern", "cross") in _attrs(parse_jaw_surface("cross-serrated"))


def test_title_measurements_with_context():
    a = _attrs(parse_free_text('DEAVER Retractor, 180 mm (7"), Fig. 000, jaw depth: 66 mm, jaw width: 19 mm', "name"))
    assert ("overall_length", 180.0) in a and ("jaw_or_blade_depth", 66.0) in a and ("jaw_or_blade_width", 19.0) in a
    assert ("nominal_length_in", 7.0) in a and ("figure_size", "fig. 000") in a


def test_ambiguous_measurements_skipped():
    a = _attrs(parse_free_text('9" Langenbeck Retractor Small 3/8" x 1-1/8" Blade', "spec_title"))
    assert ("overall_length", 228.6) in a
    assert not any(k == "jaw_length" for k, _ in a)            # '1-1/8" Blade' is half of an A x B pair
    a2 = _attrs(parse_free_text("McPherson Tying Forceps Straight 4mm Long 0.3mm Tip", "spec_title"))
    assert not any(k == "overall_length" for k, _ in a2) and ("tip_width", 0.3) in a2


def test_description_only_sku_sentences_and_type_statements():
    d = ("They are available curved or straight with a ratcheted finger ring handle. The jaws of Kelly Forceps are 1/3 the "
         "length of the shanks and serrations are 1/2 the length of the jaws. This product is curved with serrated tips and a "
         "length of 5-1/2 inches.")
    ps = parse_free_text(d, "description")
    sku = {(p.attribute, p.value) for p in ps if p.extra.get("scope") != "type"}
    typ = {(p.attribute, p.value) for p in ps if p.extra.get("scope") == "type"}
    assert ("curvature", "curved") in sku and ("curvature", "straight") not in sku
    assert ("serration_extent", "half_of_jaw") in typ and ("jaw_to_shank_length_ratio", "1/3") in typ
    assert not parse_type_statements("This product is straight with serrations the entire length of the jaw.")


def test_tip_width_vs_jaw_width():
    a = _attrs(parse_free_text('Bone Lever, curved, 160 mm (6 1/4"), tip: sharp, width: 2 mm, jaw width: 6 mm', "name"))
    assert ("tip_width", 2.0) in a and ("jaw_or_blade_width", 6.0) in a and ("jaw_or_blade_width", 2.0) not in a
