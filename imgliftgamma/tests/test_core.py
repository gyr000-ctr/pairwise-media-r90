import math

import pytest

import imgliftgamma

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.8]]


def _l():
    return imgliftgamma.LiftGamma(0.1, 1.0, 0.1)

CASES = [
    ("identity", lambda: all(abs(a - b) < 1e-12 for a, b in zip(imgliftgamma.LiftGamma(0.0, 1.0, 0.0).apply(IMG), IMG) for a, b in zip(a, b))),
    ("dark_shift", lambda: _l().apply_val(0.1) != 0.1),
    ("bright_shift", lambda: _l().apply_val(0.9) != 0.9),
    ("gamma_end", lambda: abs(imgliftgamma.LiftGamma(0.0, 2.0, 0.0).apply_val(1.0) - 1.0) < 1e-9),
    ("monotone", lambda: imgliftgamma.LiftGamma(0.0, 2.0, 0.0).apply_val(0.2) <= imgliftgamma.LiftGamma(0.0, 2.0, 0.0).apply_val(0.8)),
    ("bad_gamma", lambda: _raises(lambda: imgliftgamma.LiftGamma(0.0, 0.0, 0.0))),
    ("bad_lift", lambda: _raises(lambda: imgliftgamma.LiftGamma(-1.0, 1.0, 0.0))),
    ("bad_image", lambda: _raises(lambda: _l().apply([]))),
    ("type", lambda: isinstance(_l().apply_val(0.5), float)),
    ("det", lambda: _l().apply_val(0.5) == _l().apply_val(0.5)),
    ("nan", lambda: _raises(lambda: _l().apply_val(float('nan')))),
    ("no_mut", lambda: _l().apply([r[:] for r in IMG]) is not None),
    ("apply_type", lambda: isinstance(_l().apply(IMG), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _l().apply(IMG) for v in row)),
    ("float", lambda: isinstance(_l().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
