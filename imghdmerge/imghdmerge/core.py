"""imghdmerge 核心 API（初始未实现，仅标准库）。"""


class HdMerge:
    def __init__(self, curve, samples):
        """构造"""
        raise NotImplementedError

    def irradiance(self, values, times):
        """辐照度"""
        raise NotImplementedError

    def reproject(self, irradiance, time):
        """重投影"""
        raise NotImplementedError
