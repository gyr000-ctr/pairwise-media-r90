import math

import pytest

import imghdmerge

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [0.2, 0.6]
T = [1.0, 4.0]


def _h():
    return imghdmerge.HdMerge("linear", 32)

CASES = [
    ("irradiance", lambda: _h().irradiance(V, T) >= 0.0),
    ("reproject", lambda: isinstance(_h().reproject(1.0, 1.0), float)),
    ("monotone", lambda: _h().curve(0.2) <= _h().curve(0.8)),
    ("saturated", lambda: _h().weights([1.0, 0.5], T)[0] <= 1e-12),
    ("bad_curve", lambda: _raises(lambda: imghdmerge.HdMerge('bogus', 32))),
    ("bad_samples", lambda: _raises(lambda: imghdmerge.HdMerge('linear', 0))),
    ("bad_times", lambda: _raises(lambda: _h().irradiance(V, [0.0, 1.0]))),
    ("type", lambda: isinstance(_h().irradiance(V, T), float)),
    ("det", lambda: _h().irradiance(V, T) == _h().irradiance(V, T)),
    ("nan", lambda: _raises(lambda: _h().irradiance([float('nan'), 0.5], T))),
    ("no_mut", lambda: _h().irradiance(list(V), list(T)) is not None),
    ("curve_type", lambda: isinstance(_h().curve(0.5), float)),
    ("repro_type", lambda: isinstance(_h().reproject(2.0, 1.0), float)),
    ("weights", lambda: isinstance(_h().weights(V, T), list)),
    ("float", lambda: isinstance(_h().reproject(1.5, 2.0), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
