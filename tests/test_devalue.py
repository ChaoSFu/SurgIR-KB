from surgir_kb.parsers.devalue import unflatten


def test_unflatten_nuxt_payload():
    flat = [["ShallowReactive", 1], {"data": 2}, ["ShallowReactive", 3], {"fetchProduct-1": 4},
            {"sku": 5, "attributes": 6, "tags": 8}, "TEST-1", {"instrument_curvature": 7}, "curved", ["Set", 7]]
    out = unflatten(flat)
    p = out["data"]["fetchProduct-1"]
    assert p["sku"] == "TEST-1" and p["attributes"]["instrument_curvature"] == "curved" and p["tags"] == ["curved"]
