"""imgbracket 核心 API（初始未实现，仅标准库）。"""


class Bracket:
    def __init__(self, align):
        """构造"""
        raise NotImplementedError

    def weights(self, value, ev):
        """权重"""
        raise NotImplementedError

    def merge(self, frames):
        """合成"""
        raise NotImplementedError
