import pytest
import game.farm as mod

CASES = [
    ("growth_clock_normalize", (1,)),
    ("moisture_snapshot", (1,)),
    ("season_resource_reclaim", (1,)),
    ("offline_growth_idempotent", (1,)),
    ("permission_version_check", (1,)),
    ("harvest_transaction_rollback", (1,)),
    ("load_farm", (1,)),
    ("grow_crop", (1,)),
    ("irrigate_plot", (1,)),
    ("present_farm", (1,)),
    ("validate_farm", (1,)),
    ("metrics_farm", (1,)),
    ("audit_farm", (1,)),
    ("fallback_farm", (1,)),
    ("determinism_farm", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
