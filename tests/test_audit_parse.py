from surgir_kb.audit.coverage import _rules, parse_label

R = _rules()


def P(label, ds="UFG-SIC"):
    return parse_label({"dataset": ds, "label": label, "groups": []}, R)


def test_ufg_inch_conventions():
    assert P("CLAMP CRILE CURVED 5 12")["constraints"] == {"curvature": "curved", "overall_length_in": 5.5}
    assert P("CLAMP BABCOCK 95")["constraints"]["overall_length_in"] == 9.5
    assert P("SCISSORS METZ CURVED 10 14")["constraints"]["overall_length_in"] == 10.25
    assert P("CLAMP KELLY 6")["mapping"]["canonical_type_id"] == "type:kelly_hemostatic_forceps"
    assert P("Forcep Castroviejo Suturing .12")["constraints"]["tip_or_teeth_size_mm"] == 0.12
    assert P("RETRACTOR RAKE 3 PRONG DULL")["constraints"]["prong_count"] == 3


def test_hospi_and_scope():
    assert P("6_Babcock_Tissue_Forceps", "HOSPI-Tools")["constraints"]["overall_length_in"] == 6.0
    d = P("38_Deaver_Retractor", "HOSPI-Tools")["constraints"]
    assert d.get("jaw_or_blade_width") == 38.0 and "overall_length_in" not in d
    assert P("General_Set", "HOSPI-Tools")["status_hint"] == "OUT_OF_SCOPE"
    assert P("No3_BP_Handles", "HOSPI-Tools")["constraints"].get("handle_number") == 3
