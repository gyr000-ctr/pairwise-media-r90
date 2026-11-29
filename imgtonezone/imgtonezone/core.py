"""imgtonezone 核心实现：分区色调映射（区域曲线 + 边界连续）。

仅使用 Python 标准库。

设计要点：
- 区域边界把亮度区间 [0, 1] 划分为若干无缝衔接的区域；
- 每个区域给定输出范围 (lo, hi)，相邻区域曲线在边界处取值相同；
- 整体映射采用 Fritsch-Carlson 单调三次 Hermite 插值（PCHIP），
  保证边界处值相等且一阶导连续（C1），并且整体单调不减；
- 分段多项式预先展开为幂形式系数，求值只需一次 Horner 迭代，
  使 100 万像素级图像的映射保持在毫秒量级。
"""

from bisect import bisect_right

__all__ = ["ToneZone"]

# 相邻区域曲线端点衔接的容差
_CHAIN_TOL = 1e-9


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _edge_slope(h0, h1, d0, d1):
    """PCHIP 端点斜率（单侧三点公式 + 单调性限制）。"""
    m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if m * d0 <= 0.0:
        return 0.0
    if d0 * d1 < 0.0 and abs(m) > 3.0 * abs(d0):
        return 3.0 * d0
    return m


class ToneZone:
    """分区色调映射。

    bounds: 严格递增的区域边界亮度列表，每个值须在 (0, 1) 内；
            n 个边界把 [0, 1] 分成 n+1 个区域。
    curves: 长度 n+1 的 (lo, hi) 列表，给出每个区域的输出范围；
            相邻区域须满足 curves[i][1] == curves[i+1][0]（容差 1e-9），
            且每个区域 hi >= lo（整体单调不减）。
    """

    def __init__(self, bounds, curves):
        # ---- 校验区域边界（可区分的报错信息） ----
        if not isinstance(bounds, (list, tuple)):
            raise ValueError(
                "bounds must be a list or tuple of numbers, got %r" % (bounds,))
        bounds = list(bounds)
        for b in bounds:
            if not _is_num(b):
                raise ValueError("bound is not a real number: %r" % (b,))
            if not 0.0 < b < 1.0:
                raise ValueError("bound out of range (0, 1): %r" % (b,))
        for i in range(1, len(bounds)):
            if not bounds[i] > bounds[i - 1]:
                raise ValueError(
                    "bounds not strictly increasing: %r" % (bounds,))
        self._bounds = [float(b) for b in bounds]

        # ---- 校验区域曲线 ----
        if not isinstance(curves, (list, tuple)) or len(curves) == 0:
            raise ValueError("curves must be a non-empty list of (lo, hi) pairs")
        curves = list(curves)
        if len(curves) != len(bounds) + 1:
            raise ValueError(
                "curves count %d does not match zone count %d"
                % (len(curves), len(bounds) + 1))
        norm = []
        for c in curves:
            if not isinstance(c, (list, tuple)) or len(c) != 2:
                raise ValueError("curve must be a (lo, hi) pair: %r" % (c,))
            lo, hi = c
            if not (_is_num(lo) and _is_num(hi)):
                raise ValueError("curve endpoints must be real numbers: %r" % (c,))
            lo = float(lo)
            hi = float(hi)
            if hi < lo:
                raise ValueError("curve output range decreasing: %r" % (c,))
            norm.append((lo, hi))
        for i in range(1, len(norm)):
            if abs(norm[i][0] - norm[i - 1][1]) > _CHAIN_TOL:
                raise ValueError(
                    "curves discontinuous at zone boundary %d: %r vs %r"
                    % (i, norm[i - 1], norm[i]))
        self._curves = norm

        # ---- 构造 PCHIP 插值节点 ----
        xs = [0.0] + self._bounds + [1.0]
        ys = [norm[0][0]] + [c[1] for c in norm]
        n = len(xs) - 1  # 段数 == 区域数
        h = [xs[i + 1] - xs[i] for i in range(n)]
        d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n)]

        # 节点斜率（Fritsch-Carlson，保证单调）
        m = [0.0] * (n + 1)
        if n == 1:
            m[0] = m[1] = d[0]
        else:
            m[0] = _edge_slope(h[0], h[1], d[0], d[1])
            m[n] = _edge_slope(h[n - 1], h[n - 2], d[n - 1], d[n - 2])
            for i in range(1, n):
                if d[i - 1] == 0.0 or d[i] == 0.0:
                    m[i] = 0.0
                elif (d[i - 1] < 0.0) != (d[i] < 0.0):
                    m[i] = 0.0
                else:
                    w1 = 2.0 * h[i] + h[i - 1]
                    w2 = h[i] + 2.0 * h[i - 1]
                    m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

        # ---- 展开为幂形式系数：y = c0 + t*(c1 + t*(c2 + t*c3)), t = x - xs[i] ----
        coef = []
        for i in range(n):
            hi_ = h[i]
            c0 = ys[i]
            c1 = m[i]
            c2 = (-3.0 * ys[i] - 2.0 * hi_ * m[i] + 3.0 * ys[i + 1]
                  - hi_ * m[i + 1]) / (hi_ * hi_)
            c3 = (2.0 * ys[i] + hi_ * m[i] - 2.0 * ys[i + 1]
                  + hi_ * m[i + 1]) / (hi_ * hi_ * hi_)
            coef.append((c0, c1, c2, c3))

        self._xs = xs
        self._n = n
        self._coef = coef

    # ---- 内部求值 ----
    def _eval(self, x):
        xs = self._xs
        i = bisect_right(xs, x) - 1
        if i >= self._n:
            i = self._n - 1
        t = x - xs[i]
        c0, c1, c2, c3 = self._coef[i]
        return c0 + t * (c1 + t * (c2 + t * c3))

    def _check_x(self, x):
        if not _is_num(x):
            raise ValueError("x is not a real number: %r" % (x,))
        x = float(x)
        if not 0.0 <= x <= 1.0:
            raise ValueError("x out of range [0, 1]: %r" % (x,))
        return x

    # ---- 公开 API ----
    def value(self, x):
        """映射值：返回亮度 x 映射后的输出值（float）。"""
        return self._eval(self._check_x(x))

    def zone(self, x):
        """所属区域：返回亮度 x 所属区域的索引（int，从 0 开始）。"""
        x = self._check_x(x)
        return bisect_right(self._bounds, x)

    def apply(self, image):
        """对像素矩阵（可迭代的行，每行是可迭代的亮度值）逐像素映射。

        返回新的 list[list[float]]，不修改输入。
        """
        cache = {}
        eval_ = self._eval
        xs = self._xs
        n = self._n
        coef = self._coef
        bisect = bisect_right

        def f(v):
            r = cache.get(v)
            if r is None:
                if not _is_num(v):
                    raise ValueError("pixel is not a real number: %r" % (v,))
                v = float(v)
                if not 0.0 <= v <= 1.0:
                    raise ValueError("pixel out of range [0, 1]: %r" % (v,))
                i = bisect(xs, v) - 1
                if i >= n:
                    i = n - 1
                t = v - xs[i]
                c0, c1, c2, c3 = coef[i]
                r = c0 + t * (c1 + t * (c2 + t * c3))
                cache[v] = r
            return r

        return [[f(v) for v in row] for row in image]
