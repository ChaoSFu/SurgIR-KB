

def test_runtime_info_records_python_env_without_path():
    import sys
    from surgir_bench.common import runtime_info
    pe = runtime_info()["python_env"]
    assert pe["kind"] in ("venv", "conda", "system") and len(pe["prefix_hash"]) == 12
    assert sys.prefix not in str(pe)                    # identifies the environment, never records its path
