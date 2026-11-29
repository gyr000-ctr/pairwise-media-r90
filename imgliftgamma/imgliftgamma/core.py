"""imgliftgamma 核心 API（仅标准库）。

Lift/Gamma/Gain 调色，像素值均在 [0, 1] 范围内，解析式为：

    lift  阶段:  a = lift + (1 - lift) * x          # 白点不动，只抬暗部
    gamma 阶段:  b = clamp(a, 0, 1) ** (1 / gamma)  # 端点 0、1 不动，单调
    gain  阶段:  c = (1 + gain) * b                 # 黑点不动，只调亮部
    钳制:        y = min(1.0, max(0.0, c))

分区作用（可测的区域差）：
    * lift  的绝对变化量 |lift| * (1 - x) 随 x 单调减小，x=1 时为 0；
    * gain  的绝对变化量 |gain| * x       随 x 单调增大，x=0 时为 0；
    * gamma 保持 0、1 两个端点不动且全局单调（gamma > 0）。

恒等参数为 lift=0, gamma=1, gain=0。
"""

import math


class LiftGamma:
    def __init__(self, lift, gamma, gain):
        """构造调色器。

        参数:
            lift: 暗部提升量，合法区间 (-1, 1)，0 为恒等。
            gamma: 伽马值，必须为严格大于 0 的有限数，1.0 为恒等。
            gain: 亮部增益（乘法），0 为恒等。

        非法参数抛出 ValueError，且不同参数的报错信息可区分。
        """
        if not isinstance(gamma, (int, float)) or not math.isfinite(gamma) \
                or gamma <= 0.0:
            raise ValueError("gamma must be a finite positive number")
        if not isinstance(lift, (int, float)) or not math.isfinite(lift) \
                or not (-1.0 < lift < 1.0):
            raise ValueError("lift must be a finite number in (-1, 1)")
        if not isinstance(gain, (int, float)) or not math.isfinite(gain):
            raise ValueError("gain must be a finite number")

        self.lift = float(lift)
        self.gamma = float(gamma)
        self.gain = float(gain)
        # 预算常量，降低逐像素开销
        self._inv_gamma = 1.0 / self.gamma
        self._one_minus_lift = 1.0 - self.lift
        self._gain_factor = 1.0 + self.gain
        self._identity = (self.lift == 0.0 and self.gamma == 1.0
                          and self.gain == 0.0)

    def apply_val(self, x):
        """对单个像素值应用调色，返回 float。"""
        if not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError("pixel value must be a finite number")

        if self._identity:
            return float(x)

        # lift 阶段（白点不动，只影响暗部）
        a = self.lift + self._one_minus_lift * x
        # gamma 阶段（幂运算前保证底数非负；合法 lift 下 a 本就在 [0,1]）
        if a <= 0.0:
            b = 0.0
        elif a >= 1.0:
            b = 1.0
        elif self.gamma == 1.0:
            b = a
        else:
            b = a ** self._inv_gamma
        # gain 阶段（黑点不动，只影响亮部）
        y = self._gain_factor * b
        # 钳制到 [0, 1]
        if y <= 0.0:
            return 0.0
        if y >= 1.0:
            return 1.0
        return float(y)

    def apply(self, image):
        """对整图（行的列表）应用调色，返回同形状的新 list，不改输入。"""
        if not isinstance(image, list) or len(image) == 0:
            raise ValueError("image must be a non-empty list of rows")
        for row in image:
            if not isinstance(row, list) or len(row) == 0:
                raise ValueError("image rows must be non-empty lists")

        # 恒等参数：直接做一份 float 深拷贝，跳过全部运算
        if self._identity:
            return [[float(v) for v in row] for row in image]

        lift = self.lift
        oml = self._one_minus_lift
        gf = self._gain_factor
        inv_gamma = self._inv_gamma
        pow_ = math.pow

        if self.gamma == 1.0:
            # 跳过幂运算的快速路径
            def _cell(x):
                a = lift + oml * x
                y = gf * a
                if y <= 0.0:
                    return 0.0
                if y >= 1.0:
                    return 1.0
                return float(y)
        else:
            def _cell(x):
                a = lift + oml * x
                if a <= 0.0:
                    b = 0.0
                elif a >= 1.0:
                    b = 1.0
                else:
                    b = pow_(a, inv_gamma)
                y = gf * b
                if y <= 0.0:
                    return 0.0
                if y >= 1.0:
                    return 1.0
                return float(y)

        return [[_cell(v) for v in row] for row in image]
