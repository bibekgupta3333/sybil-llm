"""Local checks of Mix10 job isolation and failure propagation."""

import hashlib
import json

import pytest

from src.model.all_t32_benign.experiments.vertex_mix10 import Mix10Group


def manifest():
    return {a: [hashlib.sha256(a.encode()).hexdigest(), 100] for a in Mix10Group.ATTACKS}


def test_seeds_and_attacks_have_distinct_outputs():
    inputs = manifest()
    names = set()
    for seed in ("1", "2"):
        group = Mix10Group("bucket", seed, "revision", json.dumps(inputs), "pass")
        for attack, (digest, count) in inputs.items():
            name = f"model-t32m10-{attack}-seed{seed}"
            assert group.commands[name][-6:] == [name, seed, "mix10", "revision", digest, str(count)]
            names.add(name)
    assert len(names) == 8


def test_reject_duplicate_archives():
    inputs = manifest()
    inputs["dosrandom"] = inputs["gridsybil"]
    with pytest.raises(ValueError):
        Mix10Group("bucket", "1", "revision", json.dumps(inputs), "pass")


def test_failed_sibling_marks_group_failed(capsys):
    script = "import sys; print('complete'); sys.exit(int('dosrandom' in sys.argv[2]))"
    group = Mix10Group("bucket", "1", "revision", json.dumps(manifest()), script)
    with pytest.raises(SystemExit) as err:
        group.run()
    assert err.value.code == 1
    assert capsys.readouterr().out.count(" complete") == 4
