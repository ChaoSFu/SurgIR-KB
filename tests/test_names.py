from surgir_kb.normalization.names import map_to_type, normalize_name


def t(name, **kw):
    return map_to_type(name, **kw)["canonical_type_id"]


def test_eponym_requires_family_word():
    assert t("KELLY Hemostatic Forceps, curved, 140 mm") == "type:kelly_hemostatic_forceps"
    assert t("KELLY Dissecting Scissors, straight, sharp/sharp") != "type:kelly_hemostatic_forceps"
    assert t("MAYO-HEGAR Needle Holder, straight, 160 mm") == "type:mayo_hegar_needle_holder"
    assert t("MAYO Dissecting Scissors, curved") == "type:mayo_scissors"
    assert t("Crile-Wood needle holder") == "type:crile_wood_needle_holder"
    assert t("Hemostatic forceps, acc. to Crile, curved, length 14.5 cm") == "type:crile_hemostatic_forceps"


def test_abbreviations_and_spelling():
    assert "needle holder" in normalize_name("MAYO HEGAR NH 6 TCSG")
    assert t("Sklar Wescott Tenotomy Scissors") == "type:westcott_scissors"
    assert t("Large Langebeck Retractor") == "type:langenbeck_retractor"


def test_confidence_uses_eponym_field():
    m = map_to_type("Sklar Kelly Hemostatic Forceps", eponym="kelly")
    assert m["confidence"] == "high" and m["eponym_field_agrees"] is True
    assert map_to_type("Unknown widget")["status"] == "unmapped"
