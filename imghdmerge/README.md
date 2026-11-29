# imghdmerge

## 题面（可直接粘贴）

多帧高动态合成（辐照度重建）。约束：辐照度按曝光时间加权的最小二乘求解且与解析式 ≤1e-9；重建后各帧重投影误差 ≤1e-6；饱和帧不参与（权重 0）；响应曲线可配且单调；100 万像素不超过 900 ms；非法曝光时间可区分报错。 工作目录为仓库内的 imghdmerge/。 验收：cd imghdmerge && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghdmerge && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
