from surgir_kb.parsers.pdf_catalog import associate


def test_marker_left_and_row_propagation():
    pg = {"arts": [{"sku": "11-111-11-01", "bbox": (140, 309, 199, 319), "text": "11-111-11-01", "length_text": None, "notes": [], "note_en": None, "inline_name": None},
                   {"sku": "11-111-11-02", "bbox": (216, 309, 276, 319), "text": "11-111-11-02", "length_text": None, "notes": [], "note_en": None, "inline_name": None}],
          "groups": [{"name": "Test", "range": ("11-111-11-01", "11-111-11-02"), "bbox": (47, 377, 118, 410), "length_text": "14,5 cm / 5 4/8\"", "text": ""}],
          "scales": [{"bbox": (34, 356, 42, 364), "scale": "1:2"}, {"bbox": (122, 288, 130, 296), "scale": "1:1"}],
          "images": [{"bbox": (44, 153, 123, 366), "xref": 1}, {"bbox": (141, 151, 177, 293), "xref": 2}, {"bbox": (219, 151, 257, 294), "xref": 3}],
          "lengths": []}
    a = associate(pg)
    we = {it["image"]["xref"]: it for it in a["working_end"]}
    assert we[2]["sku"] == "11-111-11-01" and we[2]["scale_source"] == "marker"
    assert we[3]["sku"] == "11-111-11-02" and we[3]["scale_source"] == "row_propagation"
    ov = a["overall"][0]
    assert ov["image"]["xref"] == 1 and ov["skus"] == ["11-111-11-01", "11-111-11-02"] and ov["status"] == "auto_geometric"
    assert a["sku_length"]["11-111-11-01"]["scope"] == "group_label"


def test_ambiguous_not_associated():
    pg = {"arts": [{"sku": "22-222-22-01", "bbox": (100, 300, 140, 310), "text": "", "length_text": None, "notes": [], "note_en": None, "inline_name": None},
                   {"sku": "22-222-22-02", "bbox": (150, 300, 190, 310), "text": "", "length_text": None, "notes": [], "note_en": None, "inline_name": None}],
          "groups": [], "lengths": [], "scales": [{"bbox": (80, 285, 88, 293), "scale": "1:1"}],
          "images": [{"bbox": (95, 150, 200, 292), "xref": 9}]}
    it = associate(pg)["working_end"][0]
    assert it["status"] == "needs_review_ambiguous" and it["sku"] is None
