# imgtonezone

## 题面（可直接粘贴）

分区色调（区域曲线 + 边界连续）。约束：各区曲线在边界处值相等且一阶导连续（≤1e-6）；曲线整体单调（≤1e-12）；区域划分按亮度且覆盖无缝隙（≤1e-12）；常量图不变（≤1e-12）；100 万像素不超过 700 ms；非法区域边界可区分报错。 工作目录为仓库内的 imgtonezone/。 验收：cd imgtonezone && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgtonezone && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
