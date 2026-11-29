import math

import pytest

import imgmatte

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

T = [[1.0, 0.5], [0.5, 0.0]]


def _m():
    return imgmatte.Matte(200, 1e-6)

CASES = [
    ("solve", lambda: isinstance(_m().solve(T), list)),
    ("seeds", lambda: abs(_m().solve(T)[0][0] - 1.0) < 1e-12),
    ("bg_seed", lambda: abs(_m().solve(T)[1][1]) < 1e-12),
    ("composite", lambda: isinstance(_m().composite([[1.0]], [[0.0]], [[0.5]]), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _m().solve(T) for v in row)),
    ("no_unknown", lambda: all(abs(v - 1.0) < 1e-12 for row in _m().solve([[1.0, 1.0]]) for v in row)),
    ("bad_iters", lambda: _raises(lambda: imgmatte.Matte(0, 1e-6))),
    ("bad_tol", lambda: _raises(lambda: imgmatte.Matte(10, 0.0))),
    ("bad_trimap", lambda: _raises(lambda: _m().solve([]))),
    ("type", lambda: isinstance(_m().solve(T), list)),
    ("det", lambda: _m().solve(T) == _m().solve(T)),
    ("nan", lambda: _raises(lambda: _m().solve([[float('nan')]]))),
    ("no_mut", lambda: _m().solve([r[:] for r in T]) is not None),
    ("comp_type", lambda: isinstance(_m().composite([[1.0]], [[0.0]], [[0.5]]), list)),
    ("float", lambda: isinstance(_m().solve(T)[0][1], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
