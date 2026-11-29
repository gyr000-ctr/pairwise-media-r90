"""Exposure-bracket merging (weights + alignment), standard library only.

The public surface is :class:`Bracket`:

* ``weights(value, ev)`` turns per-frame pixel values and exposure values into
  normalised blend weights (summing to 1).
* ``align_offset(a, b)`` estimates the displacement of image *b* relative to
  image *a* (``b[y] ~= a[y - dy]``), returned as ``(dy, dx)``.
* ``merge(frames)`` blends ``(image, ev)`` pairs into one image.

Images are lists of rows (lists of floats).  A value at or above 1.0 is
considered saturated (weight 0).  Exposures are log2 values, so an exposure
``ev`` contributes a relative factor ``2 ** ev``.
"""

import math
import operator
from itertools import chain

__all__ = [
    "Bracket",
    "BracketError",
    "FrameCountError",
    "FrameFormatError",
    "FrameValueError",
    "ExposureError",
]

# Tolerance used when deciding whether a value is saturated.
_SATURATION = 1.0
# Largest shift (in pixels) searched on a row/column projection.
_MAX_SHIFT = 32
# Score penalty per pixel of displacement (periodic-content tie-break).
_SHIFT_PRIOR = 0.004
# Largest correlation window (in samples).  Long profiles are compared on a
# centred window of this size; they carry far more detail than the estimate
# needs, so this bounds the alignment cost on any image shape.
_MAX_WINDOW = 4096
# At most this many rows are folded into an image's column projection.
_MAX_PROJECTION_ROWS = 256

_add = operator.add
_mul = operator.mul


try:  # stdlib on every supported Python; keeps the projection at C speed
    from math import fsum as _fsum
except ImportError:  # pragma: no cover
    _fsum = sum


class BracketError(ValueError):
    """Base class for every input error raised by :class:`Bracket`."""


class FrameCountError(BracketError):
    """The number of frames is not usable (e.g. an empty sequence)."""


class FrameFormatError(BracketError):
    """A frame is malformed (wrong tuple shape, ragged image, ...)."""


class FrameValueError(BracketError):
    """A pixel value is not a finite number (or is negative)."""


class ExposureError(BracketError):
    """An exposure value is not a finite number."""


class Bracket:
    """Blend an exposure bracket into a single [0, 1] image."""

    def __init__(self, align=True):
        """Create a bracket merger.

        ``align`` enables per-frame translational alignment before blending.
        A falsy object disables alignment (handy when frames are pre-aligned).
        """
        self.align = bool(align)

    # ------------------------------------------------------------------ #
    # Weighting
    # ------------------------------------------------------------------ #
    def weights(self, value, ev):
        """Return normalised weights for one pixel across several frames.

        ``value`` and ``ev`` are parallel sequences, one entry per frame.
        The weight of frame *i* is

            w_i = f(value_i) * 2 ** (ev_i - max(ev))

        with ``f(v) = v * (1 - v)`` for ``0 <= v < 1`` and ``f(v) = 0`` for a
        saturated pixel (``v >= 1``).  The weights are then normalised to sum
        to 1.  If every frame is saturated (or has value 0) all weights are 0,
        since no frame carries usable information for that pixel.
        """
        if not isinstance(value, (list, tuple)):
            raise FrameValueError("value must be a sequence of pixel values")
        if not isinstance(ev, (list, tuple)):
            raise ExposureError("ev must be a sequence of exposure values")
        if len(value) != len(ev):
            raise FrameValueError(
                "value and ev must have the same length (%d != %d)"
                % (len(value), len(ev))
            )
        if not value:
            raise FrameCountError("weights() needs at least one frame")

        vals = []
        for v in value:
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise FrameValueError("pixel value is not a number: %r" % (v,))
            if not math.isfinite(v):
                raise FrameValueError("pixel value must be finite: %r" % (v,))
            if v < 0.0:
                raise FrameValueError("pixel value must be non-negative: %r" % (v,))
            vals.append(v)

        evs = []
        for e in ev:
            try:
                e = float(e)
            except (TypeError, ValueError):
                raise ExposureError("exposure is not a number: %r" % (e,))
            if not math.isfinite(e):
                raise ExposureError("exposure must be finite: %r" % (e,))
            evs.append(e)

        emax = max(evs)
        factors = [_exp2(e - emax) for e in evs]

        raw = [_pixel_weight(v) * f for v, f in zip(vals, factors)]
        total = math.fsum(raw)
        if total <= 0.0:
            return [0.0] * len(vals)
        return [w / total for w in raw]

    # ------------------------------------------------------------------ #
    # Alignment
    # ------------------------------------------------------------------ #
    def align_offset(self, a, b):
        """Estimate the translation of image *b* relative to image *a*.

        Returns ``(dy, dx)`` such that ``b[y][x]`` corresponds to
        ``a[y - dy][x - dx]``; equivalently ``b``'s content is displaced by
        ``(dy, dx)`` from ``a``'s.  The estimate is sub-pixel: each axis is
        correlated on an interior window (so a frame's exposed border cannot
        outvote the scene), then refined around the peak.

        Each axis is estimated independently from the image's row (resp.
        column) *projection*: every row is summed into one sample, so the
        profile is a 1-D view of the scene along that axis whose shape
        translates with the image.  A correlation window is taken strictly
        inside the shorter profile and compared against equally sized
        windows of the other profile, so both sides always have the same
        sample count: a shifted frame's exposed (constant) border cannot
        masquerade as structure, and noise does not get an unfair overlap
        advantage.  A flat scene yields no estimate and a zero offset.
        """
        a = _valid_image(a, "a")
        b = _valid_image(b, "b")
        if _shape(a) != _shape(b):
            raise FrameFormatError("align_offset() images must have equal shapes")

        height = len(a)
        width = len(a[0])
        dy = 0.0
        dx = 0.0

        if height > 1:
            pa = [_fsum(row) / width for row in a]
            pb = [_fsum(row) / width for row in b]
            dy = _window_shift(pa, pb, _MAX_SHIFT)

        if width > 1:
            # Accumulating the rows gives the column projection; sampling rows
            # keeps this affordable for very tall images while keeping the
            # profile's variation well above rounding level.
            step = 1 if height <= _MAX_PROJECTION_ROWS else height // _MAX_PROJECTION_ROWS
            col_a = [0.0] * width
            col_b = [0.0] * width
            for row_a, row_b in zip(a[::step], b[::step]):
                col_a = list(map(_add, col_a, row_a))
                col_b = list(map(_add, col_b, row_b))
            dx = _window_shift(col_a, col_b, _MAX_SHIFT)

        # An axis whose profile has no variation yields no estimate; leaving
        # it at zero is the only sensible answer for a flat scene.
        if dy is None:
            dy = 0.0
        if dx is None:
            dx = 0.0

        return (float(dy), float(dx))

    # ------------------------------------------------------------------ #
    # Merging
    # ------------------------------------------------------------------ #
    def merge(self, frames):
        """Blend ``(image, ev)`` pairs into a single image (list of rows).

        Frames may be given in any order: they are canonically sorted by
        exposure (and a content digest as tie-break), so the result does not
        depend on the caller's ordering.  When ``self.align`` is true each
        frame is translated onto the median-exposure reference frame before
        blending.  Saturated values never contribute weight.  If no frame
        carries weight for a pixel, the clipped mean of the frames is used.
        """
        frames = self._validate_frames(frames)

        count = len(frames)
        if count == 0:
            # Kept as a guard: _validate_frames already maps this to
            # FrameCountError, but the message stays explicit here.
            raise FrameCountError("merge() needs at least one frame")

        order = sorted(
            range(count),
            key=lambda i: (frames[i][1], _fingerprint(frames[i][0])),
        )
        frames = [frames[i] for i in order]

        if self.align and count > 1:
            frames = self._align_frames(frames)

        return self._combine(frames)

    # -- internals ------------------------------------------------------ #
    @staticmethod
    def _validate_frames(frames):
        if not isinstance(frames, (list, tuple)):
            raise FrameFormatError("frames must be a sequence of (image, ev)")
        if len(frames) == 0:
            raise FrameCountError("merge() needs at least one frame")

        result = []
        shape = None
        for index, frame in enumerate(frames):
            if not isinstance(frame, (list, tuple)) or len(frame) != 2:
                raise FrameFormatError(
                    "frame %d must be an (image, ev) pair" % index
                )
            image, ev = frame
            try:
                ev = float(ev)
            except (TypeError, ValueError):
                raise ExposureError(
                    "frame %d exposure is not a number: %r" % (index, ev)
                )
            if not math.isfinite(ev):
                raise ExposureError(
                    "frame %d exposure must be finite: %r" % (index, ev)
                )
            image = _valid_image(image, "frame %d" % index)
            current = _shape(image)
            if shape is None:
                shape = current
            elif current != shape:
                raise FrameFormatError(
                    "frame %d shape %r does not match %r"
                    % (index, current, shape)
                )
            result.append((image, ev))
        return result

    def _align_frames(self, frames):
        """Translate every frame onto the median-exposure reference frame."""
        if len(frames) < 2:
            return frames
        ref_index = (len(frames) - 1) // 2
        ref_image = frames[ref_index][0]
        aligned = []
        for image, ev in frames:
            dy, dx = self.align_offset(ref_image, image)
            aligned.append((_shift_image(image, dy, dx), ev))
        return aligned

    @staticmethod
    def _combine(frames):
        count = len(frames)

        # Relative exposure factors; the common scale cancels in the weighted
        # mean, so max-normalising also avoids overflow for huge exposures.
        emax = max(ev for _, ev in frames)
        factors = [_exp2(ev - emax) for _, ev in frames]

        if count == 1:
            image = frames[0][0]
            return [
                [0.0 if v <= 0.0 else 1.0 if v >= 1.0 else float(v) for v in row]
                for row in image
            ]

        return _combine_k([image for image, _ in frames], factors)


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def _exp2(exponent):
    """``2 ** exponent`` that underflows to 0 instead of raising."""
    try:
        return 2.0 ** exponent
    except OverflowError:  # pragma: no cover - only for extreme exposures
        return math.inf


def _pixel_weight(value):
    """Value-dependent weight: 0 at the ends, maximum in the mid-tones."""
    if value >= _SATURATION:
        return 0.0
    return value * (1.0 - value)


def _valid_image(image, name):
    """Validate an image (non-empty rows of finite, non-negative floats)."""
    if not isinstance(image, (list, tuple)) or len(image) == 0:
        raise FrameFormatError("%s image must be a non-empty sequence" % name)
    rows = []
    width = None
    for y, row in enumerate(image):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise FrameFormatError(
                "%s image row %d must be a non-empty sequence" % (name, y)
            )
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise FrameFormatError(
                "%s image is ragged at row %d (%d != %d)"
                % (name, y, len(row), width)
            )
        # Fast C-level scans: their results detect NaN/overflow and malformed
        # (non-numeric) entries cheaply.
        try:
            total = sum(row)
            low = min(row)
            high = max(row)
        except TypeError:
            raise FrameValueError(
                "%s image row %d contains a non-numeric value" % (name, y)
            )
        if not math.isfinite(total):
            raise FrameValueError(
                "%s image row %d contains a non-finite value" % (name, y)
            )
        if not (math.isfinite(low) and math.isfinite(high)) or low < 0.0:
            raise FrameValueError(
                "%s image row %d contains an invalid value" % (name, y)
            )
        rows.append(row)
    return rows


def _shape(image):
    return (len(image), len(image[0]))


def _fingerprint(image):
    """Deterministic tie-break key for two frames declared at one exposure.

    Exposures are the primary sort key; this content fingerprint only orders
    frames whose exposures are equal, which keeps merging order-independent.
    """
    first = image[0]
    last = image[-1]
    middle = image[len(image) // 2]
    return (first[0], first[-1], middle[len(middle) // 2], last[0], last[-1])


def _shift_image(image, dy, dx):
    """Sample ``image[y + dy][x + dx]`` into a new image (zero padded)."""
    dy = int(round(dy))
    dx = int(round(dx))
    if dy == 0 and dx == 0:
        return image

    height = len(image)
    width = len(image[0])
    if dx == 0:
        # Reuse rows verbatim; they are never mutated.
        zero = _zeros(width)
        out = []
        for y in range(height):
            source = y + dy
            out.append(image[source] if 0 <= source < height else zero)
        return out

    out = []
    if dx > 0:
        pad = _zeros(dx)
        for y in range(height):
            source = y + dy
            if 0 <= source < height:
                row = image[source]
                out.append(list(row[dx:]) + pad)
            else:
                out.append(_zeros(width))
    else:
        pad = _zeros(-dx)
        keep = width + dx
        for y in range(height):
            source = y + dy
            if 0 <= source < height and keep > 0:
                out.append(pad + list(image[source][:keep]))
            else:
                out.append(_zeros(width))
    return out


def _zeros(width):
    return [0.0] * width


def _search_radius(n, max_shift):
    """Shifts searched on a profile of *n* samples.

    A window strictly inside the profile is compared with equally sized
    windows displaced by up to ``radius``.  Keeping the radius near a
    quarter of the profile leaves half of it for the comparison window:
    enough samples for a stable correlation even on small images, while
    short profiles trim their search range instead of shrinking the window
    below a usable size.
    """
    return min(max_shift, max(1, n // 4))


def _window_shift(pa, pb, max_shift):
    """Sub-pixel shift of profile *pb* relative to *pa*, or ``None``.

    ``None`` means the reference window is constant, so it carries no shift
    information at all (a flat scene or a blank frame).
    """
    n = len(pa)
    if n < 4:
        return None
    radius = _search_radius(n, max_shift)
    window = n - 2 * radius
    if window < 2:
        return None
    if window > _MAX_WINDOW:
        # Compare a centred window: full resolution, bounded work.
        start = radius + (window - _MAX_WINDOW) // 2
        window = _MAX_WINDOW
    else:
        start = radius

    # The comparison window sits strictly inside the profile for both
    # images, so an edge exposed by a shifted frame's padding can never be
    # compared against image content.  Only discrete shifts fully inside the
    # profile are considered; the peak is refined interpolationally below.
    a = pa[start:start + window]
    mean_a = sum(a) / window
    ca = [v - mean_a for v in a]
    var_a = sum(map(_mul, ca, ca))
    if var_a <= 1e-18:
        return None

    scores = {}
    best_score = -math.inf
    best_shift = 0
    for shift in range(-radius + 1, radius):
        b = pb[start + shift:start + shift + window]
        mean_b = sum(b) / window
        cb = [v - mean_b for v in b]
        var_b = sum(map(_mul, cb, cb))
        if var_b <= 1e-18:
            continue
        # A mild preference for the smaller displacement resolves the
        # periodic ambiguity of regular textures (a periodic pattern matches
        # equally well several periods away, while real bracket misalignment
        # is a small, local displacement).
        score = (
            sum(map(_mul, ca, cb)) / math.sqrt(var_a * var_b)
            - _SHIFT_PRIOR * abs(shift) / radius
        )
        scores[shift] = score
        if score > best_score:
            best_score = score
            best_shift = shift

    if not scores:
        return None

    # Parabolic interpolation around the discrete peak for sub-pixel accuracy.
    left = scores.get(best_shift - 1)
    right = scores.get(best_shift + 1)
    if left is not None and right is not None:
        denominator = left - 2.0 * best_score + right
        if abs(denominator) > 1e-15:
            delta = 0.5 * (left - right) / denominator
            if -0.5 <= delta <= 0.5:
                return best_shift + delta
    return float(best_shift)


def _combine_k(images, factors):
    """Weighted mean pixel by pixel, clamped to [0, 1]."""
    height = len(images[0])
    width = len(images[0][0])
    count = len(images)

    # The hot loop runs over flat pixel sequences: one pass over the data with
    # no per-pixel unpacking, then a single re-chunk into rows.  A weighted
    # average of values in [0, 1] is itself in [0, 1], so the clamp after
    # blending is just a guard against rounding; only the fallback (all
    # weights zero) path can leave the range meaningfully.
    if count == 3:
        f0, f1, f2 = factors
        out = []
        append = out.append
        third = 1.0 / 3.0
        for v0, v1, v2 in zip(
            chain.from_iterable(images[0]),
            chain.from_iterable(images[1]),
            chain.from_iterable(images[2]),
        ):
            w0 = v0 * (1.0 - v0) * f0 if v0 < _SATURATION else 0.0
            w1 = v1 * (1.0 - v1) * f1 if v1 < _SATURATION else 0.0
            w2 = v2 * (1.0 - v2) * f2 if v2 < _SATURATION else 0.0
            total = w0 + w1 + w2
            if total > 0.0:
                value = (w0 * v0 + w1 * v1 + w2 * v2) / total
                append(value if 0.0 <= value <= 1.0 else _clamp(value))
            else:
                value = (v0 + v1 + v2) * third
                append(0.0 if value <= 0.0 else 1.0 if value >= 1.0 else value)
    else:
        flat = [chain.from_iterable(image) for image in images]
        factors = list(factors)
        out = []
        append = out.append
        for values in zip(*flat):
            total = 0.0
            numerator = 0.0
            raw = 0.0
            for value, factor in zip(values, factors):
                raw += value
                if value < _SATURATION:
                    weight = value * (1.0 - value) * factor
                    total += weight
                    numerator += weight * value
            if total > 0.0:
                blended = numerator / total
                append(blended if 0.0 <= blended <= 1.0 else _clamp(blended))
            else:
                blended = raw / count
                append(0.0 if blended <= 0.0 else 1.0 if blended >= 1.0 else blended)

    if height == 1:
        return [out]
    return [out[i : i + width] for i in range(0, len(out), width)]


def _clamp(value):
    return 0.0 if value <= 0.0 else 1.0 if value >= 1.0 else value
