"""Multi-frame high-dynamic-range merging: irradiance reconstruction.

Standard library only.

Physical model
--------------
A sensor records a monotone response curve ``C`` of the exposure-scaled
irradiance::

    value_i = C(irradiance * time_i)

``C`` is configurable (see :class:`HdMerge`), monotone non-decreasing and
normalised so that ``C(1) == 1`` for the built-in curves.  The sensor reading
is saturated at ``1.0``; such readings carry no information and are given
weight ``0``.

Reconstruction
--------------
Linearising every unsaturated reading with the inverse curve
``y_i = C^-1(value_i)`` yields ``y_i ~= irradiance * time_i``.  The
exposure-time-weighted least-squares estimate of the irradiance is

    minimize  sum_i w_i * (y_i - irradiance * time_i)^2
    w_i      = time_i          (0 for saturated frames)

whose closed-form solution is

    irradiance = sum_i w_i * time_i * y_i
                 -------------------------
                 sum_i w_i * time_i^2

For noiseless data (``value_i = C(E * time_i)``) this returns ``E`` exactly,
and ``reproject(E, time_i)`` reproduces every input reading.

Errors
------
All invalid inputs raise a subclass of :class:`HdMergeError` (itself a
``ValueError``).  Every exception carries a stable ``code`` attribute so the
different failure modes (illegal exposure time, illegal pixel value, unknown
curve, ...) can be told apart programmatically.
"""

from __future__ import annotations

import math

__all__ = [
    "HdMerge",
    "HdMergeError",
    "InvalidCurveError",
    "InvalidSamplesError",
    "InvalidExposureError",
    "InvalidValueError",
    "SATURATION",
]

#: Sensor full-well value.  Readings at or above it are saturated.
SATURATION = 1.0

_INF = float("inf")

#: Tolerance used when checking that a caller-supplied curve/table is
#: non-decreasing (absolute units of sensor reading).
_MONOTONE_SLACK = 1e-12

#: Upper bound on the size of a caller-supplied sample table.
_MAX_SAMPLES = 1 << 20


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class HdMergeError(ValueError):
    """Base class for every input error raised by :mod:`imghdmerge`."""

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


class InvalidCurveError(HdMergeError):
    """The response curve is unknown, non-monotone or not callable."""


class InvalidSamplesError(HdMergeError):
    """The sample count passed to :class:`HdMerge` is invalid."""


class InvalidExposureError(HdMergeError):
    """An exposure time is missing, non-numeric, non-finite or not positive."""


class InvalidValueError(HdMergeError):
    """A pixel value (or another numeric argument) is invalid."""


# ---------------------------------------------------------------------------
# Built-in response curves
# ---------------------------------------------------------------------------


def _identity(x):
    return float(x)


def _gamma_encode(x):
    return float(x) ** _GAMMA_ENCODE_POWER


def _gamma_decode(y):
    return float(y) ** _GAMMA_DECODE_POWER


_GAMMA_DECODE_POWER = 2.2
_GAMMA_ENCODE_POWER = 1.0 / _GAMMA_DECODE_POWER


def _srgb_encode(x):
    x = float(x)
    if x <= 0.0031308:
        return 12.92 * x
    return 1.055 * (x ** (1.0 / 2.4)) - 0.055


def _srgb_decode(y):
    y = float(y)
    if y <= 0.04045:
        return y / 12.92
    return ((y + 0.055) / 1.055) ** 2.4


def _make_gamma(power):
    """Return an (encode, decode) pair for ``C(x) = x ** (1 / power)``."""

    encode_power = 1.0 / power

    def encode(x):
        return float(x) ** encode_power

    def decode(y):
        return float(y) ** power

    return encode, decode


def _sample_count(samples):
    if isinstance(samples, float) and samples.is_integer():
        samples = int(samples)
    if isinstance(samples, bool) or not isinstance(samples, int):
        raise InvalidSamplesError(
            "samples must be an integer, got %r" % (type(samples).__name__,),
            code="samples.type",
        )
    if samples < 1:
        raise InvalidSamplesError(
            "samples must be at least 1, got %d" % (samples,),
            code="samples.range",
        )
    return samples


def _validation_grid(samples):
    if samples < 2:
        return (0.0, 1.0)
    return tuple(i / (samples - 1) for i in range(samples))


def _call_curve(func, x, index=None):
    try:
        y = float(func(x))
    except (ValueError, TypeError, ArithmeticError) as exc:
        where = "" if index is None else " at sample %d" % index
        raise InvalidCurveError(
            "response curve failed to evaluate%s: %s" % (where, exc),
            code="curve.evaluation",
        ) from exc
    if y != y:
        raise InvalidCurveError(
            "response curve returned NaN%s" % ("" if index is None else " at sample %d" % index),
            code="curve.nan",
        )
    return y


def _validate_custom_curve(func, samples):
    """Reject callables that are not monotone on a ``samples``-point grid."""

    grid = _validation_grid(samples)
    previous = None
    for index, x in enumerate(grid):
        y = _call_curve(func, x, index)
        if previous is not None and y < previous - _MONOTONE_SLACK:
            raise InvalidCurveError(
                "response curve must be monotonically non-decreasing "
                "(decreased between x=%r and x=%r)" % (grid[index - 1], x),
                code="curve.monotone",
            )
        previous = y
    if previous is None:  # pragma: no cover - defensive
        raise InvalidCurveError("response curve is not usable", code="curve.invalid")


def _validate_samples(samples):
    """Validate a sample table: non-empty, finite, non-negative, monotone."""

    try:
        given = list(samples)
    except TypeError as exc:
        raise InvalidCurveError(
            "a sample table must be a sequence of readings", code="curve.type"
        ) from exc
    if not 1 <= len(given) <= _MAX_SAMPLES:
        raise InvalidCurveError(
            "a sample table must hold between 1 and %d readings, got %d"
            % (_MAX_SAMPLES, len(given)),
            code="curve.samples",
        )
    table = [_call_curve(_identity, x, index) for index, x in enumerate(given)]
    for index in range(1, len(table)):
        if table[index] < table[index - 1] - _MONOTONE_SLACK:
            raise InvalidCurveError(
                "a sample table must be non-decreasing (decreased at index %d)"
                % (index,),
                code="curve.monotone",
            )
    # The table is anchored at 0 by default; a caller that supplies a
    # saturation point may start above 0 (e.g. black level).
    return table


def _table_curve(table, samples):
    """Piecewise-linear response curve from a monotone sample ``table``.

    ``table[k]`` is the sensor reading at gain ``x = k / (len(table) - 1)``,
    so the table spans ``x in [0, 1]`` and ``table[-1]`` is the reading at
    the saturation point (normally ``1.0``).  Past ``x = 1`` the final
    segment is extrapolated, keeping the curve monotone; such readings are
    saturated and therefore carry weight ``0`` anyway.

    ``samples`` is unused for tables (the table itself is the sampling); it
    is accepted so that the constructor signature is uniform.
    """

    size = len(table)
    if size == 1:

        def flat(x):
            return table[0]

        return flat
    step = 1.0 / (size - 1)

    def encode(x):
        if x <= 0.0:
            return table[0]
        position = float(x) * (size - 1)
        if position >= size - 1:
            # Extrapolate with the last segment so the curve stays monotone.
            return table[-1] + (table[-1] - table[-2]) * (position - (size - 1))
        index = int(position)
        fraction = position - index
        low = table[index]
        return low + (table[index + 1] - low) * fraction

    return encode


def _custom_inverse(func):
    """Numerically invert a monotone callable (bisection on [0, inf))."""

    def inverse(y):
        lo = 0.0
        hi = 1.0
        f_hi = _call_curve(func, hi)
        while f_hi < y:
            hi *= 2.0
            if hi > 1e300:  # pragma: no cover - curve never reaches y
                return hi
            f_hi = _call_curve(func, hi)
        # ``func`` may be flat at the beginning/end; either way the loop
        # below converges to a point whose curve value matches ``y``.
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            if mid <= lo or mid >= hi:
                break
            if _call_curve(func, mid) < y:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 4e-16 * (1.0 + hi):
                break
        return 0.5 * (lo + hi)

    return inverse


def _build_curve(curve, samples):
    """Return ``(encode, decode, name, param)`` for the requested curve."""

    if isinstance(curve, (bytes, bytearray)):
        curve = bytes(curve).decode("ascii", "replace")

    if isinstance(curve, str):
        raw = curve.strip()
        name, _, argument = raw.partition(":")
        name = name.strip().lower()
        argument = argument.strip()

        if name in ("linear", "identity"):
            return _identity, _identity, "linear", None

        if name == "gamma":
            if argument:
                try:
                    power = float(argument)
                except ValueError as exc:
                    raise InvalidCurveError(
                        "invalid gamma power %r" % (argument,), code="curve.argument"
                    ) from exc
            else:
                power = _GAMMA_DECODE_POWER
            if not (math.isfinite(power) and power > 0.0):
                raise InvalidCurveError(
                    "gamma power must be a positive finite number, got %r" % (power,),
                    code="curve.argument",
                )
            encode, decode = _make_gamma(power)
            return encode, decode, "gamma", power

        if name == "srgb":
            if argument:
                raise InvalidCurveError(
                    "the srgb response curve takes no argument", code="curve.argument"
                )
            return _srgb_encode, _srgb_decode, "srgb", None

        raise InvalidCurveError(
            "unknown response curve %r" % (raw,), code="curve.unknown"
        )

    if callable(curve):
        _validate_custom_curve(curve, samples)
        name = getattr(curve, "__name__", "custom")
        return curve, _custom_inverse(curve), str(name), None

    if isinstance(curve, (list, tuple)):
        table = _validate_samples(curve)
        encode = _table_curve(table, samples)
        return encode, _custom_inverse(encode), "samples", tuple(table)

    raise InvalidCurveError(
        "response curve must be a name, a sample table or a callable, "
        "got %r" % (type(curve).__name__,),
        code="curve.type",
    )


# ---------------------------------------------------------------------------
# Scalar validation helpers
# ---------------------------------------------------------------------------


def _as_number(x, exc_type, what, index, codes):
    """Convert ``x`` to float, raising ``exc_type`` with a stable code."""

    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise exc_type(
            "%s at index %d must be a real number, got %r"
            % (what, index, type(x).__name__),
            code=codes["type"],
        )
    value = float(x)
    if value != value:
        raise exc_type(
            "%s at index %d is NaN" % (what, index), code=codes["nan"]
        )
    if value == _INF or value == -_INF:
        raise exc_type(
            "%s at index %d is not finite" % (what, index), code=codes["infinite"]
        )
    return value


def _pixel(x, index):
    value = _as_number(
        x,
        InvalidValueError,
        "pixel value",
        index,
        {
            "type": "value.type",
            "nan": "value.nan",
            "infinite": "value.infinite",
        },
    )
    if value < 0.0:
        raise InvalidValueError(
            "pixel value at index %d must be non-negative, got %r" % (index, value),
            code="value.negative",
        )
    return value


def _time(x, index):
    value = _as_number(
        x,
        InvalidExposureError,
        "exposure time",
        index,
        {
            "type": "time.type",
            "nan": "time.nan",
            "infinite": "time.infinite",
        },
    )
    if value <= 0.0:
        raise InvalidExposureError(
            "exposure time at index %d must be positive, got %r" % (index, value),
            code="time.non-positive",
        )
    return value


def _floats(seq, count):
    """True if ``seq`` holds exactly ``count`` plain finite positive floats."""

    try:
        if type(seq) is not list or len(seq) != count:
            return False
        for x in seq:
            if type(x) is not float or not (0.0 < x < _INF):
                return False
    except TypeError:
        return False
    return True


def _sequence(seq, what, exc_type):
    if isinstance(seq, (str, bytes, bytearray, dict)) or seq is None:
        raise exc_type(
            "%s must be a sequence of numbers, got %r"
            % (what, type(seq).__name__),
            code=what + ".type",
        )
    try:
        len(seq)
        seq[0:0]
    except (TypeError, KeyError, IndexError):
        raise exc_type(
            "%s must be a sequence of numbers" % (what,), code=what + ".type"
        ) from None
    return seq


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class HdMerge:
    """Multi-frame irradiance reconstruction.

    Parameters
    ----------
    curve:
        Response curve, mapping an exposure-scaled irradiance
        ``x = irradiance * time`` to a sensor reading ``C(x)``.  One of:

        * ``"linear"`` (alias ``"identity"``) -- ``C(x) = x``;
        * ``"gamma"`` or ``"gamma:<power>"`` -- ``C(x) = x ** (1 / power)``
          with ``power`` defaulting to 2.2;
        * ``"srgb"`` -- the sRGB opto-electronic transfer function;
        * a sample table (list/tuple of readings at ``samples`` evenly spaced
          gains), interpolated linearly and validated for monotonicity;
        * any monotone callable, validated on ``samples`` samples and
          inverted numerically.

    samples:
        Number of samples used to validate an externally supplied callable
        response curve (must be a positive integer; a sample table is
        validated by its own entries and ignores this).  The built-in curves
        are closed-form and also ignore it.

    Instances are immutable and all methods are deterministic.
    """

    __slots__ = (
        "samples",
        "curve_name",
        "curve_param",
        "_f",
        "_finv",
        "_linear",
        "_plans",
    )

    saturation = SATURATION
    _plans_limit = 64

    def __init__(self, curve, samples=32):
        self.samples = _sample_count(samples)
        encode, decode, name, param = _build_curve(curve, self.samples)
        self._f = encode
        self._finv = decode
        self.curve_name = name
        self.curve_param = param
        self._linear = name == "linear" and param is None
        # Small memo of exposure lists -> (weights, norms).  The same exposure
        # tuple is normally reused for every pixel (or at least every call),
        # so this turns a per-pixel O(n) setup into a dict lookup.
        self._plans = {}

    # -- curve ---------------------------------------------------------

    def curve(self, value):
        """Evaluate the response curve at ``value`` (float)."""

        x = _as_number(
            value,
            InvalidValueError,
            "curve argument",
            0,
            {
                "type": "value.type",
                "nan": "value.nan",
                "infinite": "value.infinite",
            },
        )
        if x < 0.0:
            raise InvalidValueError(
                "curve argument must be non-negative, got %r" % (x,),
                code="value.negative",
            )
        return _call_curve(self._f, x)

    def inverse_curve(self, value):
        """Evaluate the inverse response curve at ``value`` (float)."""

        y = _as_number(
            value,
            InvalidValueError,
            "curve argument",
            0,
            {
                "type": "value.type",
                "nan": "value.nan",
                "infinite": "value.infinite",
            },
        )
        if y < 0.0:
            raise InvalidValueError(
                "curve argument must be non-negative, got %r" % (y,),
                code="value.negative",
            )
        if self._linear:
            return y
        return float(self._finv(y))

    # -- weights -------------------------------------------------------

    def weights(self, values, times):
        """Per-frame least-squares weights for ``values`` at ``times``.

        The weight of a frame is its exposure time (so that longer exposures,
        which integrate more light, count more), and exactly ``0.0`` for a
        saturated reading (``value >= 1``).  The returned list is always a
        fresh list; the inputs are never modified.
        """

        values = _sequence(values, "values", InvalidValueError)
        times = _sequence(times, "times", InvalidExposureError)
        count = len(values)
        if count != len(times):
            raise InvalidExposureError(
                "values and times must have the same length (got %d and %d)"
                % (count, len(times)),
                code="time.length-mismatch",
            )
        result = []
        for index in range(count):
            value = _pixel(values[index], index)
            exposure = _time(times[index], index)
            result.append(0.0 if value >= SATURATION else exposure)
        return result

    # -- reconstruction ------------------------------------------------

    def _plan(self, times):
        """Cached per-frame ``(weights, normalisations)`` for a float exposure list.

        With ``w_i = time_i`` (0 for saturated frames) and linearised value
        ``y_i``, the weighted least-squares solution is

            E = sum_i w_i * time_i * y_i / sum_i w_i * time_i^2

        so ``weights[i] = w_i * time_i`` and ``norms[i] = w_i * time_i^2``.
        The caller drops entries for saturated frames.  Results are memoised
        on the exposure values, which are constant across the pixels of an
        image.
        """

        key = tuple(times)
        plan = self._plans.get(key)
        if plan is not None:
            return plan
        weights = []
        norms = []
        for exposure in key:
            weight = exposure * exposure
            weights.append(weight)
            norms.append(weight * exposure)
        plan = (weights, norms)
        if len(self._plans) < self._plans_limit:
            self._plans[key] = plan
        return plan

    def irradiance(self, values, times):
        """Exposure-time-weighted least-squares irradiance (float).

        Saturated frames (``value >= 1``) are excluded (weight ``0``).  If
        every frame is saturated the irradiance is unbounded and
        ``float('inf')`` is returned.
        """

        values = _sequence(values, "values", InvalidValueError)

        # Hot path for the common case: a list of plain floats with an
        # exposure list whose plan is already memoised.  Checking the memo
        # first keeps repeated per-pixel calls down to a tuple(times) build
        # plus a dict lookup; a hit also implies the exposures were validated
        # when the plan was first built.
        if type(values) is list:
            try:
                plan = self._plans.get(tuple(times))
            except TypeError:
                plan = None
            if plan is not None and len(plan[0]) == len(values):
                return self._accumulate(values, plan)

        times = _sequence(times, "times", InvalidExposureError)
        count = len(values)
        if count != len(times):
            raise InvalidExposureError(
                "values and times must have the same length (got %d and %d)"
                % (count, len(times)),
                code="time.length-mismatch",
            )
        if count == 0:
            raise InvalidValueError(
                "at least one frame is required", code="values.empty"
            )

        if type(values) is list and _floats(times, count):
            return self._accumulate(values, self._plan(times))

        numerator = 0.0
        denominator = 0.0
        decode = self._finv
        linear = self._linear
        for index in range(count):
            exposure = times[index]
            if type(exposure) is not float:
                exposure = _time(exposure, index)
            elif exposure != exposure:
                raise InvalidExposureError(
                    "exposure time at index %d is NaN" % (index,),
                    code="time.nan",
                )
            elif exposure <= 0.0:
                raise InvalidExposureError(
                    "exposure time at index %d must be positive, got %r"
                    % (index, exposure),
                    code="time.non-positive",
                )
            elif exposure == _INF:
                raise InvalidExposureError(
                    "exposure time at index %d is not finite" % (index,),
                    code="time.infinite",
                )

            value = values[index]
            if type(value) is not float:
                value = _pixel(value, index)
            elif value != value:
                raise InvalidValueError(
                    "pixel value at index %d is NaN" % (index,),
                    code="value.nan",
                )
            elif value < 0.0:
                raise InvalidValueError(
                    "pixel value at index %d must be non-negative, got %r"
                    % (index, value),
                    code="value.negative",
                )
            elif value >= SATURATION:
                if value == _INF:
                    raise InvalidValueError(
                        "pixel value at index %d is not finite" % (index,),
                        code="value.infinite",
                    )
                continue

            linear_value = value if linear else decode(value)
            exposure_sq = exposure * exposure
            numerator += exposure_sq * linear_value
            denominator += exposure_sq * exposure

        if denominator == 0.0:
            return _INF
        return numerator / denominator

    def _accumulate(self, values, plan):
        """Evaluate the weighted LS numerator/denominator over ``values``.

        ``plan`` is a ``(weights, norms)`` pair built by :meth:`_plan`.  The
        loop rejects non-float entries, NaN, negative readings and infinities
        with the same typed errors as the general path; saturated readings
        simply contribute nothing.
        """

        weights, norms = plan
        if not self._linear:
            decode = self._finv
            return self._accumulate_curve(values, weights, norms, decode)

        saturation = SATURATION
        numerator = 0.0
        denominator = 0.0
        for index, value in enumerate(values):
            if index >= len(weights):
                break
            if type(value) is not float:
                return self._accumulate_slow(values, (weights, norms))
            if value >= saturation:
                if value == _INF:
                    raise InvalidValueError(
                        "pixel value at index %d is not finite" % (index,),
                        code="value.infinite",
                    )
                # Saturated frame: weight 0, so it adds nothing.
                continue
            if value != value:
                raise InvalidValueError(
                    "pixel value at index %d is NaN" % (index,),
                    code="value.nan",
                )
            if value < 0.0:
                raise InvalidValueError(
                    "pixel value at index %d must be non-negative, got %r"
                    % (index, value),
                    code="value.negative",
                )
            numerator += weights[index] * value
            denominator += norms[index]
        return _INF if denominator == 0.0 else numerator / denominator

    def _accumulate_slow(self, values, plan):
        """Fully validating pass over ``values`` (fallback for edge cases)."""

        weights, norms = plan
        decode = self._finv
        linear = self._linear
        saturation = SATURATION
        numerator = 0.0
        denominator = 0.0
        for index in range(len(values)):
            value = values[index]
            if type(value) is not float:
                value = _pixel(value, index)
            elif value != value:
                raise InvalidValueError(
                    "pixel value at index %d is NaN" % (index,),
                    code="value.nan",
                )
            elif value < 0.0:
                raise InvalidValueError(
                    "pixel value at index %d must be non-negative, got %r"
                    % (index, value),
                    code="value.negative",
                )
            elif value >= saturation:
                if value == _INF:
                    raise InvalidValueError(
                        "pixel value at index %d is not finite" % (index,),
                        code="value.infinite",
                    )
                continue
            numerator += weights[index] * (value if linear else decode(value))
            denominator += norms[index]
        return _INF if denominator == 0.0 else numerator / denominator

    def _accumulate_curve(self, values, weights, norms, decode):
        """Like :meth:`_accumulate` but applies the inverse response curve."""

        saturation = SATURATION
        numerator = 0.0
        denominator = 0.0
        for index, value in enumerate(values):
            if index >= len(weights):
                break
            if type(value) is not float:
                return self._accumulate_slow(values, (weights, norms))
            if value >= saturation:
                if value == _INF:
                    raise InvalidValueError(
                        "pixel value at index %d is not finite" % (index,),
                        code="value.infinite",
                    )
                continue
            if value != value:
                raise InvalidValueError(
                    "pixel value at index %d is NaN" % (index,),
                    code="value.nan",
                )
            if value < 0.0:
                raise InvalidValueError(
                    "pixel value at index %d must be non-negative, got %r"
                    % (index, value),
                    code="value.negative",
                )
            numerator += weights[index] * decode(value)
            denominator += norms[index]
        return _INF if denominator == 0.0 else numerator / denominator

    # -- forward model -------------------------------------------------

    def reproject(self, irradiance, time):
        """Reproject an irradiance through the response curve at ``time``.

        Returns ``C(irradiance * time)`` as a float, i.e. the sensor reading
        that the given irradiance would produce at the given exposure time.
        """

        level = _as_number(
            irradiance,
            InvalidValueError,
            "irradiance",
            0,
            {
                "type": "value.type",
                "nan": "value.nan",
                "infinite": "value.infinite",
            },
        )
        if level < 0.0:
            raise InvalidValueError(
                "irradiance must be non-negative, got %r" % (level,),
                code="value.negative",
            )
        exposure = _time(time, 0)
        return _call_curve(self._f, level * exposure)

    # -- convenience ---------------------------------------------------

    def merge(self, frames, times):
        """Least-squares irradiances for several frame values.

        ``frames`` is a sequence of per-frame reading sequences; the result is
        one irradiance per pixel as a list of floats.  This is the vectorised
        form of :meth:`irradiance` and is used for full images.
        """

        frames = _sequence(frames, "frames", InvalidValueError)
        times = _sequence(times, "times", InvalidExposureError)
        if len(frames) != len(times):
            raise InvalidExposureError(
                "frames and times must have the same length (got %d and %d)"
                % (len(frames), len(times)),
                code="time.length-mismatch",
            )
        if not frames:
            return []

        columns = []
        for row_index, frame in enumerate(frames):
            frame = _sequence(frame, "frame", InvalidValueError)
            columns.append(frame)
        width = len(columns[0])
        for row_index, frame in enumerate(columns):
            if len(frame) != width:
                raise InvalidValueError(
                    "all frames must have the same length (frame %d has %d, expected %d)"
                    % (row_index, len(frame), width),
                    code="values.length-mismatch",
                )

        exposure = [_time(t, i) for i, t in enumerate(times)]
        weights, norms = self._plan(exposure)

        decode = self._finv
        linear = self._linear
        result = [0.0] * width
        for pixel in range(width):
            numerator = 0.0
            denominator = 0.0
            for frame_index, frame in enumerate(columns):
                value = _pixel(frame[pixel], pixel)
                if value >= SATURATION:
                    continue
                linear_value = value if linear else decode(value)
                numerator += weights[frame_index] * linear_value
                denominator += norms[frame_index]
            result[pixel] = _INF if denominator == 0.0 else numerator / denominator
        return result
