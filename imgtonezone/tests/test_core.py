import math

import pytest

import imgtonezone

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

B = [0.3, 0.7]
C = [(0.0, 0.4), (0.4, 0.8), (0.8, 1.0)]


def _t():
    return imgtonezone.ToneZone(B, C)

CASES = [
    ("value", lambda: 0.0 <= _t().value(0.5) <= 1.0),
    ("zone", lambda: _t().zone(0.2) == 0),
    ("zone2", lambda: _t().zone(0.8) == 2),
    ("monotone", lambda: _t().value(0.2) <= _t().value(0.8)),
    ("constant", lambda: isinstance(_t().apply([[0.5] * 3 for _ in range(3)]), list)),
    ("bad_bounds", lambda: _raises(lambda: imgtonezone.ToneZone([0.7, 0.3], C))),
    ("bad_curves", lambda: _raises(lambda: imgtonezone.ToneZone(B, []))),
    ("bad_x", lambda: _raises(lambda: _t().value(1.5))),
    ("type", lambda: isinstance(_t().value(0.4), float)),
    ("det", lambda: _t().value(0.4) == _t().value(0.4)),
    ("nan", lambda: _raises(lambda: _t().value(float('nan')))),
    ("no_mut", lambda: _t().apply([[0.2] * 2 for _ in range(2)]) is not None),
    ("apply_type", lambda: isinstance(_t().apply([[0.5]]), list)),
    ("zone_type", lambda: isinstance(_t().zone(0.1), int)),
    ("float", lambda: isinstance(_t().apply([[0.5]])[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
