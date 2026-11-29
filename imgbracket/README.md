# imgbracket

## 题面（可直接粘贴）

曝光包围合成（权重 + 对齐）。约束：每帧权重由曝光与像素值共同决定且权重和为 1（≤1e-12）；合成结果对曝光顺序不变（≤1e-12）；饱和像素权重为 0（≤1e-12）；对齐偏移与真值差 ≤1 像素；100 万像素不超过 900 ms；非法帧数可区分报错。 工作目录为仓库内的 imgbracket/。 验收：cd imgbracket && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgbracket && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
