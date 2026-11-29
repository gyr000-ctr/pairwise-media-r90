# imgbracket

## 题面（可直接粘贴）

曝光包围合成（权重 + 对齐）。约束：每帧权重由曝光与像素值共同决定且权重和为 1（≤1e-12）；合成结果对曝光顺序不变（≤1e-12）；饱和像素权重为 0（≤1e-12）；对齐偏移与真值差 ≤1 像素；100 万像素不超过 900 ms；非法帧数可区分报错。 工作目录为仓库内的 imgbracket/。 验收：cd imgbracket && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgbracket && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现要点

`imgbracket.Bracket(align=True)` 提供三个方法（图像以“行列表”表示，像素为 `[0, 1]` 浮点数，
曝光值为 log2 相对曝光）：

- `weights(value, ev)`：每帧权重 `w_i = v_i * (1 - v_i) * 2^(ev_i - max(ev))` 后归一化，
  因此由曝光与像素值共同决定、和为 1；`v_i >= 1` 的饱和像素 `w_i = 0`。全部帧都无
  可用权重时返回全 0 列表。
- `align_offset(a, b)`：返回 `(dy, dx)` 满足 `b[y][x] ~= a[y - dy][x - dx]`。把每行（列）
  求和得到一维投影，在严格位于内部的窗口上与另一帧等长窗口做归一化互相关，再对峰值
  做抛物线插值得到亚像素位移；平坦图像（投影无变化）返回 0。
- `merge(frames)`：`frames` 为若干 `(image, ev)` 对。先按曝光排序（同时曝光用内容指纹
  作次序），从而结果与传入顺序无关；若 `align` 为真且多于 1 帧，则各帧平移对齐到
  中间曝光帧；最后逐像素取曝光加权平均并钳制到 `[0, 1]`。若无任何帧对该像素有权重，
  则退化为各帧该像素值的均值。

错误均继承 `ValueError` 且可区分：`FrameCountError`（帧数为 0）、`FrameFormatError`
（帧格式/尺寸不合法）、`FrameValueError`（像素值非法，如 NaN）、`ExposureError`
（曝光值非法）。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
