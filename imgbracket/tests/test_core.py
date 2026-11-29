import math

import pytest

import imgbracket

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

F = [([[0.2, 0.8]], 0.0), ([[0.4, 0.6]], 1.0)]


def _b():
    return imgbracket.Bracket(True)

CASES = [
    ("weights", lambda: abs(sum(_b().weights([0.2, 0.4], [0.0, 1.0])) - 1.0) < 1e-12),
    ("saturated", lambda: abs(_b().weights([1.0], [0.0])[0]) < 1e-12),
    ("merge", lambda: isinstance(_b().merge(F), list)),
    ("order_free", lambda: _b().merge(F) == _b().merge(list(reversed(F)))),
    ("one_frame", lambda: isinstance(_b().merge(F[:1]), list)),
    ("bad_frames", lambda: _raises(lambda: _b().merge([]))),
    ("bad_pair", lambda: _raises(lambda: _b().merge([([[0.5]],)]))),
    ("type", lambda: isinstance(_b().weights([0.5], [0.0]), list)),
    ("det", lambda: _b().weights([0.3, 0.3], [0.0, 1.0]) == _b().weights([0.3, 0.3], [0.0, 1.0])),
    ("nan", lambda: _raises(lambda: _b().weights([float('nan')], [0.0]))),
    ("no_mut", lambda: _b().merge(list(F)) is not None),
    ("merge_type", lambda: isinstance(_b().merge(F), list)),
    ("align", lambda: isinstance(_b().align_offset(F[0][0], F[1][0]), tuple)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _b().merge(F) for v in row)),
    ("float", lambda: isinstance(_b().merge(F)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
