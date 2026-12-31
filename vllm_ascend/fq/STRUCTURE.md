# 模块索引

| 职责 | 调用关系 |
|---|---|
| 注册方案 | [pipeline.py](pipeline.py) 解析目标和宿主，使用 [spec.py](spec.py) 描述单层规格，[sidecar.py](sidecar.py) 读取算法参数 |
| 单轴运算 | [quantizers/axis.py](quantizers/axis.py) 调用 [algorithms](algorithms/) 的变换和 [dtypes](dtypes/) 的目标量化 |
| 加载钩子 | [postload.py](postload.py) 选择加载时机，[injection.py](injection.py) 解析模块，[proxy.py](proxy.py) 处理权重 |
| 宿主布局 | [host.py](host.py) 对接注册方案，[codecs.py](codecs.py) 提供布局编解码，融合层按 [segments.py](segments.py) 核对分段 |
| 激活 | [act.py](act.py) 处理前向输入，[prepared.py](prepared.py) 绑定特定 W8A8 方法，[post_quant.py](post_quant.py) 处理量化后张量 |
| 外部调用 | [api.py](api.py) 暴露接入函数，[trace.py](trace.py) 记录可观测的命中 |

部署目标的版本接线位于核心包之外。修改布局或算法时，检查调用方是否使用对应入口。
