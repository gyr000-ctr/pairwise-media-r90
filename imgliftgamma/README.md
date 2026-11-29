# imgliftgamma

## 题面（可直接粘贴）

Lift/Gamma/Gain 调色。约束：三参数作用与解析式 ≤1e-12；参数全 0 时恒等（≤1e-12）；lift 只影响暗部、gain 只影响亮部（可测的区域差）；gamma 单调且端点不动（≤1e-9）；输出钳制到 [0,1]；100 万像素不超过 600 ms；非法 gamma 可区分报错。 工作目录为仓库内的 imgliftgamma/。 验收：cd imgliftgamma && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgliftgamma && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
