"""imgliftgamma 核心 API（初始未实现，仅标准库）。"""


class LiftGamma:
    def __init__(self, lift, gamma, gain):
        """构造"""
        raise NotImplementedError

    def apply_val(self, x):
        """单值"""
        raise NotImplementedError

    def apply(self, image):
        """整图"""
        raise NotImplementedError
