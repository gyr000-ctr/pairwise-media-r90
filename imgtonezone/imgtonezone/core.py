"""imgtonezone 核心 API（初始未实现，仅标准库）。"""


class ToneZone:
    def __init__(self, bounds, curves):
        """构造"""
        raise NotImplementedError

    def value(self, x):
        """映射值"""
        raise NotImplementedError

    def zone(self, x):
        """所属区域"""
        raise NotImplementedError
