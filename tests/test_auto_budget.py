import pytest

from moe_cache.qwen4_support import _auto_host_budget, _auto_vram_budget


@pytest.mark.parametrize(
    ("physical_gib", "commit_gib", "reserve_gib", "expected_gib"),
    [(8, 20, 5, 3), (20, 8, 5, 3), (0.875, 7.25, 5, 0), (8, 8, 1.5, 6.5)],
)
def test_auto_host_budget_uses_tighter_limit(
    physical_gib, commit_gib, reserve_gib, expected_gib
):
    gib = 1024**3
    host = {
        "available_physical_bytes": int(physical_gib * gib),
        "available_commit_bytes": int(commit_gib * gib),
    }
    assert _auto_host_budget(host, ram_reserve_gb=reserve_gib) == int(expected_gib * gib)


@pytest.mark.parametrize(("free_mib", "reserve_mib", "expected_mib"), [
    (2048, 1536, 512), (1024, 1536, 0), (2048, 0, 2048),
])
def test_auto_vram_budget_preserves_reserve(free_mib, reserve_mib, expected_mib):
    mib = 1024**2
    assert _auto_vram_budget(free_mib * mib, reserve_mib) == expected_mib * mib
