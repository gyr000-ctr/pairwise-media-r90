# imgmatte

## 题面（可直接粘贴）

抠像蒙版（三分图 + 未知区求解）。约束：三分图前/背景种子区 alpha 精确 0/1（≤1e-12）；未知区 alpha 由边界调和插值求得且与 Jacobi 收敛解 ≤1e-4；alpha 与反 alpha 之和为 1（≤1e-12）；未知区为空时直接输出种子值；100 万像素不超过 900 ms；非法三分图可区分报错。 工作目录为仓库内的 imgmatte/。 验收：cd imgmatte && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgmatte && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
