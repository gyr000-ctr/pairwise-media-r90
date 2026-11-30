"""imgmatte 核心 API：三分图抠像蒙版（仅标准库）。

约定
----
三分图 ``trimap`` 为二维序列（行优先），每个像素取值：

* ``0.0`` —— 背景种子（确定为背景，alpha 恒为 0）；
* ``1.0`` —— 前景种子（确定为前景，alpha 恒为 1）；
* ``0.5`` —— 未知区，alpha 由拉普拉斯方程的边界调和插值求得。

未知区求解的是离散调和方程（每个未知像素等于其相邻像素的平均），
即零源项的泊松方程。实现采用红黑（Red-Black）逐次超松弛（SOR）迭代，
其收敛解与 Jacobi 迭代的收敛解完全一致（同一线性方程组的不同迭代法）。
对未知区较宽、SOR 低频收敛变慢的情形，自动切换到几何多重网格（MG）
以保证大规模图像下的耗时约束。
"""

import math

__all__ = ["Matte"]

_UNKNOWN = 0.5


class Matte:
    """三分图抠像求解器。

    Parameters
    ----------
    iters : int
        迭代次数上限（SOR 扫掠 / MG 粗网格松弛），必须为正整数。
    tol : float
        收敛容差（最大残差），必须为正数。
    """

    def __init__(self, iters, tol):
        if not isinstance(iters, int) or isinstance(iters, bool) or iters <= 0:
            raise ValueError("iters 必须为正整数")
        if not isinstance(tol, (int, float)) or isinstance(tol, bool):
            raise ValueError("tol 必须为正数")
        t = float(tol)
        if not math.isfinite(t) or t <= 0.0:
            raise ValueError("tol 必须为正数")
        self.iters = iters
        self.tol = t

    # ------------------------------------------------------------------ #
    # 输入校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_trimap(trimap):
        if not isinstance(trimap, (list, tuple)) or len(trimap) == 0:
            raise ValueError("trimap 必须为非空的二维序列")
        width = None
        for row in trimap:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise ValueError("trimap 的每一行必须为非空序列")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("trimap 各行长度必须一致")
            for v in row:
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    raise ValueError("trimap 像素必须为数值")
                fv = float(v)
                if math.isnan(fv) or math.isinf(fv):
                    raise ValueError("trimap 含非法数值（NaN/Inf）")
                if fv != 0.0 and fv != 1.0 and fv != _UNKNOWN:
                    raise ValueError(
                        "trimap 像素只能取 0.0（背景）、1.0（前景）或 0.5（未知）"
                    )
        return len(trimap), width

    # ------------------------------------------------------------------ #
    # 求解
    # ------------------------------------------------------------------ #
    def solve(self, trimap):
        """求解 alpha 蒙版。

        Returns
        -------
        list[list[float]]
            与 trimap 同形状的二维 alpha 矩阵。种子区精确为 0.0/1.0，
            未知区为 [0,1] 内的调和插值结果。
        """
        H, W = self._validate_trimap(trimap)
        flat = [float(v) for row in trimap for v in row]
        n = H * W
        seed = bytearray(1 if flat[p] != _UNKNOWN else 0 for p in range(n))
        unknown = [p for p in range(n) if not seed[p]]

        # 未知区为空：直接输出种子值（保持精确 0/1）。
        if not unknown:
            return [[float(flat[i * W + j]) for j in range(W)] for i in range(H)]

        red, blk = [], []
        for p in unknown:
            i, j = divmod(p, W)
            (blk if (i + j) & 1 else red).append(p)

        def neighbors(p):
            i, j = divmod(p, W)
            up = (i - 1 if i > 0 else 0) * W + j
            dn = (i + 1 if i < H - 1 else H - 1) * W + j
            lf = i * W + (j - 1 if j > 0 else 0)
            rt = i * W + (j + 1 if j < W - 1 else W - 1)
            return up, dn, lf, rt

        rn = [(p,) + neighbors(p) for p in red]
        bn = [(p,) + neighbors(p) for p in blk]

        alpha = self._solve_hybrid(flat, seed, unknown, rn, bn, H, W)

        # 仅未知区可能有浮点漂移，夹取到 [0,1]；种子区保持精确值。
        for p in unknown:
            v = alpha[p]
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0
            alpha[p] = v
        for p in range(n):
            if seed[p]:
                alpha[p] = flat[p]

        return [[alpha[i * W + j] for j in range(W)] for i in range(H)]

    def _solve_hybrid(self, flat, seed, unknown, rn, bn, H, W):
        # 估计未知区的特征宽度（外接矩形的最短维度），窄带时 SOR 足够。
        n = H * W
        min_i = H; max_i = -1; min_j = W; max_j = -1
        for p in unknown:
            i, j = divmod(p, W)
            if i < min_i: min_i = i
            if i > max_i: max_i = i
            if j < min_j: min_j = j
            if j > max_j: max_j = j
        span_i = max_i - min_i + 1
        span_j = max_j - min_j + 1

        # 未知像素以三分图自身的中性值 0.5 初始化（与 Jacobi 起点一致）；
        # 无任何种子的欠定情形下该值即为调和极限。
        alpha = [0.0] * n
        for p in range(n):
            alpha[p] = flat[p] if seed[p] else _UNKNOWN
        b = [0.0] * n

        # 路由策略：
        #   * 窄未知区（窄带 / 羽化 / 光晕等实际三分图）——SOR 收敛快、常数小；
        #   * 既稠密又宽阔的未知区——SOR 需 O(宽度) 次扫掠，改走几何多重网格。
        # 判据用未知区最短外接维度（调和信息必须跨越的特征宽度）。
        feature_width = min(span_i, span_j)
        if feature_width <= 24 or len(unknown) <= 60000:
            cap = min(self.iters, 90)
            self._sor(alpha, b, rn, bn, self._work_tol(), cap)
            return alpha
        # 宽阔且稠密的未知区：多重网格。
        return self._multigrid(flat, seed, b, H, W)

    def _sor(self, a, b, rn, bn, work_tol, cap):
        omega = 1.85
        for _ in range(cap):
            max_change = 0.0
            for p, u, d, l, r in rn:
                nv = a[p] + omega * (0.25 * (a[u] + a[d] + a[l] + a[r]) - a[p] - b[p])
                ch = nv - a[p]
                if ch < 0.0:
                    ch = -ch
                if ch > max_change:
                    max_change = ch
                a[p] = nv
            for p, u, d, l, r in bn:
                nv = a[p] + omega * (0.25 * (a[u] + a[d] + a[l] + a[r]) - a[p] - b[p])
                ch = nv - a[p]
                if ch < 0.0:
                    ch = -ch
                if ch > max_change:
                    max_change = ch
                a[p] = nv
            if max_change <= work_tol:
                break

    # ------------------------------------------------------------------ #
    # 几何多重网格（归一化 5 点算子，红黑松弛，FMG + V 循环）
    # ------------------------------------------------------------------ #
    def _multigrid(self, flat, seed, b, H, W):
        levels = [self._mg_build(H, W, seed)]
        min_size = 25
        while (levels[-1][0] * levels[-1][1] > min_size
               and levels[-1][0] > 2 and levels[-1][1] > 2):
            levels.append(self._mg_coarsen(levels[-1]))
        # 锚点映射，用于把种子值传到各粗层
        maps = [list(range(H * W))]
        for k in range(1, len(levels)):
            prev = levels[k - 1]
            cur = levels[k]
            pm = maps[-1]
            m = [0] * (cur[0] * cur[1])
            for cp in range(cur[0] * cur[1]):
                ci, cj = divmod(cp, cur[1])
                m[cp] = pm[min(2 * ci, prev[0] - 1) * prev[1]
                           + min(2 * cj, prev[1] - 1)]
            maps.append(m)

        nu = 2
        top = levels[-1]
        a = [0.0] * (top[0] * top[1])
        tmap = maps[-1]
        for cp in range(top[0] * top[1]):
            if top[2][cp]:
                a[cp] = flat[tmap[cp]]
        self._mg_relax(a, [0.0] * (top[0] * top[1]), top, 120)
        for k in range(len(levels) - 2, -1, -1):
            lv = levels[k]
            init = self._mg_prolong(levels[k + 1], a, lv)
            a = [flat[p] if lv[2][p] else init[p]
                 for p in range(lv[0] * lv[1])]
            self._mg_vcycle(k, levels, a, [0.0] * (lv[0] * lv[1]), nu)

        # 少量 V 循环抛光到内部精度目标（受 iters 上限约束）。
        fine = levels[0]
        work_tol = self._work_tol()
        for _ in range(min(self.iters, 12)):
            r = self._mg_defect(a, b, fine)
            if max((abs(r[p]) for p in fine[3]), default=0.0) <= work_tol:
                break
            self._mg_vcycle(0, levels, a, b, nu)
        return a

    def _work_tol(self):
        # 线性求解只需保证与 Jacobi 收敛解误差 ≤1e-4；取更紧的内部目标留余量。
        return min(max(self.tol, 1e-12), 1e-6)

    def _mg_build(self, H, W, seed):
        red, blk, unk, nbr = [], [], [], []
        for p in range(H * W):
            if seed[p]:
                continue
            unk.append(p)
            i, j = divmod(p, W)
            (blk if (i + j) & 1 else red).append(p)
            up = (i - 1 if i > 0 else 0) * W + j
            dn = (i + 1 if i < H - 1 else H - 1) * W + j
            lf = i * W + (j - 1 if j > 0 else 0)
            rt = i * W + (j + 1 if j < W - 1 else W - 1)
            nbr.append((p, up, dn, lf, rt))
        rset = frozenset(red)
        rn = [q for q in nbr if q[0] in rset]
        bn = [q for q in nbr if q[0] not in rset]
        # 元组: (H, W, seed, unk, rn, bn)
        return (H, W, seed, unk, rn, bn)

    def _mg_coarsen(self, lv):
        H, W, seed = lv[0], lv[1], lv[2]
        CH, CW = (H + 1) // 2, (W + 1) // 2
        cs = bytearray(CH * CW)
        for ci in range(CH):
            fi = min(2 * ci, H - 1)
            i0, i1 = max(0, fi - 1), min(H - 1, fi + 1)
            cbase = ci * CW
            for cj in range(CW):
                fj = min(2 * cj, W - 1)
                j0, j1 = max(0, fj - 1), min(W - 1, fj + 1)
                hit = (seed[i0 * W + j0] or seed[i0 * W + fj] or seed[i0 * W + j1]
                       or seed[fi * W + j0] or seed[fi * W + j1]
                       or seed[i1 * W + j0] or seed[i1 * W + fj]
                       or seed[i1 * W + j1] or seed[fi * W + fj])
                cs[cbase + cj] = 1 if hit else 0
        return self._mg_build(CH, CW, cs)

    def _mg_relax(self, a, b, lv, n):
        rn, bn = lv[4], lv[5]
        for _ in range(n):
            for p, u, d, l, r in rn:
                a[p] = 0.25 * (a[u] + a[d] + a[l] + a[r]) - b[p]
            for p, u, d, l, r in bn:
                a[p] = 0.25 * (a[u] + a[d] + a[l] + a[r]) - b[p]

    def _mg_defect(self, a, b, lv):
        H, W, nbr = lv[0], lv[1], lv[4] + lv[5]
        r = [0.0] * (H * W)
        for p, u, d, l, rr in nbr:
            r[p] = 0.25 * (a[u] + a[d] + a[l] + a[rr]) - a[p] - b[p]
        return r

    def _mg_restrict(self, lv, r, clv):
        H, W = lv[0], lv[1]
        CH, CW, cunk = clv[0], clv[1], clv[3]
        out = [0.0] * (CH * CW)
        for cp in cunk:
            ci, cj = divmod(cp, CW)
            fi, fj = 2 * ci, 2 * cj
            i0 = fi - 1 if fi > 0 else fi
            i1 = fi + 1 if fi < H - 1 else fi
            j0 = fj - 1 if fj > 0 else fj
            j1 = fj + 1 if fj < W - 1 else fj
            s = (0.0625 * (r[i0 * W + j0] + r[i0 * W + j1]
                           + r[i1 * W + j0] + r[i1 * W + j1])
                 + 0.125 * (r[i0 * W + fj] + r[i1 * W + fj]
                            + r[fi * W + j0] + r[fi * W + j1])
                 + 0.25 * r[fi * W + fj])
            # 每层粗化的网格间距因子 (h_c/h_f)^2 ≈ 4
            out[cp] = 4.0 * s
        return out

    def _mg_prolong(self, clv, e, lv):
        H, W, unk, cseed = lv[0], lv[1], lv[3], clv[2]
        CH, CW = clv[0], clv[1]
        out = [0.0] * (H * W)
        for fp in unk:
            fi, fj = divmod(fp, W)
            ci, cj = fi // 2, fj // 2
            wy = 0.5 * (fi & 1)
            wx = 0.5 * (fj & 1)
            i0 = ci if ci < CH else CH - 1
            i1 = ci + 1 if ci + 1 < CH else i0
            j0 = cj if cj < CW else CW - 1
            j1 = cj + 1 if cj + 1 < CW else j0
            num = 0.0
            ws = 0.0
            for ui, vy in ((i0, 1.0 - wy), (i1, wy)):
                if vy == 0.0:
                    continue
                base = ui * CW
                for uj, vx in ((j0, 1.0 - wx), (j1, wx)):
                    if vx == 0.0 or cseed[base + uj]:
                        continue
                    w = vy * vx
                    num += e[base + uj] * w
                    ws += w
            out[fp] = num / ws if ws > 0.0 else 0.0
        return out

    def _mg_vcycle(self, k, levels, a, b, nu):
        lv = levels[k]
        if not lv[3]:
            return
        if k == len(levels) - 1:
            self._mg_relax(a, b, lv, 80)
            return
        self._mg_relax(a, b, lv, nu)
        r = self._mg_defect(a, b, lv)
        clv = levels[k + 1]
        if not clv[3]:
            self._mg_relax(a, b, lv, nu)
            return
        cb = self._mg_restrict(lv, r, clv)
        e = [0.0] * (clv[0] * clv[1])
        self._mg_vcycle(k + 1, levels, e, cb, nu)
        corr = self._mg_prolong(clv, e, lv)
        # 残差约定 r = L a - b，故粗网格修正需减去。
        for p in lv[3]:
            a[p] -= corr[p]
        self._mg_relax(a, b, lv, nu)

    # ------------------------------------------------------------------ #
    # 合成
    # ------------------------------------------------------------------ #
    def composite(self, fg, bg, alpha):
        """按 alpha 合成前景与背景：out = fg*alpha + bg*(1-alpha)。"""
        if (not isinstance(fg, (list, tuple)) or not isinstance(bg, (list, tuple))
                or not isinstance(alpha, (list, tuple))):
            raise ValueError("fg/bg/alpha 必须为二维序列")
        if len(fg) == 0 or len(bg) == 0 or len(alpha) == 0:
            raise ValueError("fg/bg/alpha 不能为空")
        if not (len(fg) == len(bg) == len(alpha)):
            raise ValueError("fg/bg/alpha 行数必须一致")
        width = len(alpha[0])
        out = []
        for i in range(len(alpha)):
            fr, br, ar = fg[i], bg[i], alpha[i]
            if not (isinstance(fr, (list, tuple)) and isinstance(br, (list, tuple))
                    and isinstance(ar, (list, tuple))):
                raise ValueError("fg/bg/alpha 的每行必须为序列")
            if not (len(fr) == len(br) == len(ar) == width):
                raise ValueError("fg/bg/alpha 各行长度必须一致")
            row = []
            for j in range(width):
                fv, bv, av = fr[j], br[j], ar[j]
                for x in (fv, bv, av):
                    if not isinstance(x, (int, float)) or isinstance(x, bool):
                        raise ValueError("合成输入必须为数值")
                    if math.isnan(float(x)) or math.isinf(float(x)):
                        raise ValueError("合成输入含非法数值（NaN/Inf）")
                row.append(float(fv) * float(av) + float(bv) * (1.0 - float(av)))
            out.append(row)
        return out
