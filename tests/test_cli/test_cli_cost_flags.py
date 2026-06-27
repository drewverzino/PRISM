from src.cli import _build_parser


def test_validate_cpcv_has_cost_flags():
    p = _build_parser()
    ns = p.parse_args(["validate", "cpcv", "--cost-model", "empirical",
                       "--cost-nav", "10000000", "--participation-cap", "0.10",
                       "--db", "/tmp/x.db"])
    assert ns.cost_model == "empirical"
    assert ns.cost_nav == 10_000_000.0
    assert ns.participation_cap == 0.10
    assert ns.db == "/tmp/x.db"


def test_cost_flags_default_to_flat():
    p = _build_parser()
    ns = p.parse_args(["validate", "pbo"])
    assert ns.cost_model == "flat"
    assert ns.cost_nav is None
    assert ns.participation_cap is None
    assert ns.db is None
