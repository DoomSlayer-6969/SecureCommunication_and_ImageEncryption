import copy
import json
from pathlib import Path

import numpy as np

from belsync.config import DEFAULT_CONFIG, config_hash, get_path, load, make_rng, Run

ASSUMPTION_IDS = [f"A{i}" for i in range(1, 18)]


def test_config_loads_and_has_all_assumptions():
    cfg = load(DEFAULT_CONFIG)
    index = cfg["assumptions"]
    for aid in ASSUMPTION_IDS:
        assert aid in index, f"assumption {aid} missing from configs/default.yaml"
        entry = index[aid]
        assert entry["desc"], aid
        # every config path referenced by an assumption must resolve
        for p in entry["paths"]:
            get_path(cfg, p)


def test_hash_stable_and_sensitive():
    c1 = load(DEFAULT_CONFIG)
    c2 = load(DEFAULT_CONFIG)
    assert config_hash(c1) == config_hash(c2)
    c3 = copy.deepcopy(c1)
    c3["control"]["q"] = c3["control"]["q"] * 2
    assert config_hash(c3) != config_hash(c1)


def test_rng_deterministic():
    cfg = load(DEFAULT_CONFIG)
    a = make_rng(cfg).standard_normal(10)
    b = make_rng(cfg).standard_normal(10)
    np.testing.assert_array_equal(a, b)


def test_run_record(tmp_path: Path):
    cfg = load(DEFAULT_CONFIG)
    run = Run.start("unit", cfg)
    run.results["x"] = 1.5
    out = run.finish(tmp_path)
    rec = json.loads(out.read_text())
    assert rec["config_hash"] == config_hash(cfg)
    assert rec["seed"] == cfg["seed"]
    assert "git_commit" in rec and rec["wall_time_s"] >= 0
    assert rec["results"]["x"] == 1.5


def test_overrides_apply_without_mutating_and_reject_unknown_paths():
    cfg = load(DEFAULT_CONFIG)
    out = load(DEFAULT_CONFIG, overrides={"control.q": 1e4, "basis.omega": 2.0})
    assert out["control"]["q"] == 1e4 and out["basis"]["omega"] == 2.0
    assert cfg["control"]["q"] == load(DEFAULT_CONFIG)["control"]["q"] != 1e4  # fresh load unaffected
    import pytest
    from belsync.config import apply_overrides

    before = copy.deepcopy(cfg)
    apply_overrides(cfg, {"control.q": 5.0})
    assert cfg == before  # returns a copy, never mutates
    with pytest.raises(KeyError):
        apply_overrides(cfg, {"control.not_a_key": 1})


def test_hash_ignores_key_order():
    cfg = load(DEFAULT_CONFIG)
    reordered = {k: cfg[k] for k in reversed(list(cfg))}
    assert config_hash(reordered) == config_hash(cfg)
