"""imgmatte 核心 API（初始未实现，仅标准库）。"""


class Matte:
    def __init__(self, iters, tol):
        """构造"""
        raise NotImplementedError

    def solve(self, trimap):
        """求解 alpha"""
        raise NotImplementedError

    def composite(self, fg, bg, alpha):
        """合成"""
        raise NotImplementedError
