# `vllm_ascend.fq` — 设计与数据流

BF16 输入直接执行目标 QDQ。低精权重依次执行宿主解码、目标 QDQ、宿主编码，保留原算子入参契约。关闭注入时旁路，恢复时使用原始备份。重编码可能改变负零或 scale，不能假定所有宿主逐字节可逆。

## 数值契约

| 目标 | 计算规则 | 验证边界 |
|---|---|---|
| INT4 / INT8 | 权重按输出通道，激活按 token。FP16 升 FP32 后回原类型，半格取偶 | 对照 AMCT LLM 的 weight_quant 和 dynamic_per_token_quant |
| MXFP4 / MXFP8 | 默认末轴每 32 元素共享指数，元素半格向外。逐元素舍入偏移与输入同步分块 | 对照 QuantDequantMx.fake_quant。宿主打包和 NPU 默认舍入需单验 |
| HiFP4 | Torch 参考或匹配的原生算子 | 对齐块大小、尺度模式与计算精度后逐元素比较 |
| HiFP8 | 区分纯类型转换 dtype 与带权重、激活尺度的 npu_hif8 | 不可用纯转换代替带尺度的部署路径 |

参考基准为 AMCT #706 的 LLM 源码 9412aa58。对拍范围是选定张量的伪量化值，不包含整模导出。低精宿主分别记录解码值 x、目标值 y 和回读值 z，比较 y−x、z−y、z−x。直转优化必须同时验证目标值与宿主回读值。

## 消费点与算法变换

- **接线顺序**　先定位 worker 最终调用的投影或 GMM。优先在捕获前绑定真实模块。若模块被绕过，优先改 Ascend 的实际调用处。仅当该层无法暴露输入时才评估 vLLM 补丁。每个消费点只允许一处注入。
- **融合 QKV**　普通激活 QDQ 作用于共享输入一次。启用 FlatQuant 时核对三段共用同一输入变换，按对应的逆转置配对处理权重，已折叠的变换不可重复施加。参数不同则拒绝共享变换。
- **O 投影**　K 维分片先查参数是局部还是全局。局部参数直接执行。全局参数只有在左右变换的组合严格不跨分片、对角尺度和量化块均对齐时才可取本地块。否则须验证全局变换后切回本卡，未接通时报告缺口。官方 v0.30.0 的 W4A4 MXFP4 FlatQuant 使用按 TP 设计的参数，不能由此推断任意训练矩阵可切。
- **MoE**　保持路由加权与 QDQ 的先后顺序。对齐原生 GMM 输入时，在该输入已包含的加权之后注入，不重复乘。若要求另一种顺序或融合隐藏输入，重新审查接线。EP 本身不要求禁用。
- **HiFP 后端**　BF16 优先使用已注册的 quant_cy，缺失或不匹配时使用 Torch。HiFP4 显式请求限连续二维矩阵且 K 为 64 的倍数。HiFP8 纯转换先按设备对拍全部 BF16 编码，带尺度路径独立。已选算子执行失败时报告错误。

## 注入点验证

```mermaid
flowchart LR
    A[核对真实消费者] --> B[捕获前绑定]
    B --> C[清零计数并运行短请求]
    C --> D[核对回放和逐点变化]
    D -->|证据充分| E[关闭诊断并重建性能图]
    D -->|无法区分阶段| F[隔离解码或短时 Profiling]
```

执行模式跟随目标部署。权重在加载时核对写入，激活在消费点核对变化。图回放次数与点位调用次数分别统计。混合请求可能包含预填充，不能据此声称每次解码均命中。Profiling 可定位算子和调用阶段，融合后若无法对应到目标层，仍需逐点证据。

## 运行时数据流（权重轴）

```text
checkpoint (只读, 已是某种量化宿主 int8/fp8/mxfp4/mxfp8, 或 bf16)
   │  原生 loader 加载 + 原生 process_weights_after_loading
   ▼
module.weight (宿主导出, 例如 FM_FRACTAL_NZ 之前仍是 ND)
   │  权重注入（两套执行器，见「两套权重执行器」节）
   │    1. decode(weight, scale, ...)     宿主 → 高精度 (bf16/fp32)
   │    2. codec.fake_quant(decoded)      施加目标格式的 QDQ 误差
   │    3. encode(re-quantised)           写回宿主布局并核对回读值
   ▼
module.weight (仍是宿主布局, 但数值里已带目标格式误差)
   ▼
原生 kernel 消费 (与无注入时完全相同的计算路径)
```

激活轴同理，但发生在**算子边界**（`apply`/算子类 forward），每次前向一次，且每张量每边界只做一次（`_fq_act_done` 去重）。

## 分层职责

| 层 | 文件 | 回答 |
|---|---|---|
| config（spec） | `config.py` / `injection.py` | 谁/什么/哪里：模型类型、轴、宿主 layout、目标 family/bits、排除项 |
| 模型事实 | `adapters/` | 每个家族的模块名 glob、宿主 layout、cache_hook、默认排除——**轴词表单源** |
| 宿主数学 | `codecs.py` | 每个宿主 layout 的 decode/encode 对（bf16 / int8_per_channel(+asym) / int8_per_group / fp8_block32 / mxfp8 / mxfp8_in / mxfp4_packed）|
| 目标数学 | `dtypes/` | 目标 family（hifp / mxfp / int，各 4/8 bit）的 `fake_quant` |
| 注入器 | `proxy.py` | 唯一的 `inject_weight`；融合层走 `segments.py`（按段 decode/QDQ/encode）|
| 模型级遍历 | `injection.py` | `inject_model`：按 adapter 词表选点、**布局双坐标**裁决（`resolve_injection_layout`：运行时布局优先于 checkpoint 布局）|
| 专家 | `quantization/methods/fake_quant_pipeline/moe_scheme.py` | `*.experts.*` 的逐专家注入，由注册 scheme 承担 |
| 激活 | `act.py` | 算子边界的激活 QDQ（`OPERATOR_SUFFIXES` 白名单），幂等 + 必落 `#act` trace |
| 接缝 | `postload.py` | **post-load carrier**：宿主加载与准备完成后只改数据（见下节）|
| 事实记录 | `trace.py` | `weights`/`acts` 计数、`by_axis`、时间，JSON 落盘；`FQ_MARK` 统一 marker 通道 |

## 接入：两种改法，一个 carrier 接缝

接入方式只有两种（判定顺序：先非侵入，表达不了再补侵入，且只补那几处）：

| 改法 | 做法 | 权重注入走 |
|---|---|---|
| **非侵入式** | 注册量化 scheme（`configs/` + `methods/` 薄文件，`--quantization` 派发）；或 vLLM general plugin 包装 `load_weights` | scheme：`HostProfile`+`AxisQuantizer`；carrier：`api.inject_weights` → `inject_weight` |
| **侵入式** | 宿主源码最小 diff：`load_weights` 末尾一行 `postload.carry(self, spec)`，产出 diff 归档 | 同上 carrier 路径 |

**post-load carrier（`postload.py`）是两种改法共享的接缝**：`wrap_load_weights` / `install_for_worker` 把 `carry()` 挂在原生加载完成之后——宿主自己的量化声明、`process_weights_after_loading`、kernel 全部原样保留，我们只在其后**搬运数据**（读宿主存储 → 注入目标误差 → 写回同一宿主格式）。接缝选在 `worker.load_model` 的原因：该进程里 vLLM 已完整 import（无时序防护需求）、宿主准备已完成（只改数据不抢窗口）。spec 来自 `FQ_SPEC`（JSON），由 `fq.config` 校验。

历史的 entry-point plugin（`QDQProxy`）与 runtime monkeypatch 安装族已删除：前者是注册 scheme 的真子集（覆盖不了结构点与参数声明），后者的导入时序防护（就绪门/被动安装/延后线程）被 carrier 接缝的天然正确时序取代。

## 两套权重执行器（有意分工，不是重复实现）

同一份 L1 数学（`codecs`/`dtypes`/`algorithms`）之上有两套权重执行器，**int8 重编码网格不同**：

| 执行器 | 服务 | int8 重编码 | 独占能力 |
|---|---|---|---|
| `HostProfile` + `AxisQuantizer`（`host.py`） | 注册 scheme | `encode_int8_on_grid`：复用宿主标定网格、offset 感知（Ascend kernel 按 `(code-offset)*scale` 反量化，scale 是与 kernel 的契约） | int4 解包；`prepare_weights_after_loading` 宿主后处理 |
| `inject_weight`（`proxy.py` + `codecs.LAYOUTS`） | 宿主内联 / carrier | `encode_int8_fresh`：新对称网格 `amax/127`（非对称 checkpoint 由 `proxy._check_offset` 前置拒绝——guard 与 encoder 必须一起改） | MX 系列布局（mxfp8/mxfp8_in/mxfp4_packed）权重解码 |

两套的差异由 `tests/fq/test_host_int8_modes.py` 钉住；跨执行器对比前先查 INTEGRATION §4 能力矩阵，否则「两边一致」可能只是两边都没做。bf16 宿主上两套逐位一致（无 decode/encode）。

## 铁律：两个命名空间

adapter glob 要同时匹配 **checkpoint 键**（`verify --keys`）和 **运行时模块前缀**（`get_quant_method(prefix)`）——V4.1 里 `layers.6.ffn.experts.0.w1.weight` vs `language_model.model.layers.6.mlp.experts`。什么都没注入时，顺着 `registered → adapter → gqm entry → wrap → trace.weights` 查。

## 关键正确性不变式（CI 应断言）

- `trace.weights == 层数 × 轴数`，激活点只在前向后才出现；
- E8M0 必须**位转换**（`view(torch.uint8)`），数值转换会把 scale 静默清零；
- 非对称 int8（`weight_offset≠0`）用 `int8_per_channel_asym`，对称 layout 必须拒绝而非静默算错；
- 融合层各段宿主不同 → 逐段 QDQ（`segments`），段缺 codec 或块不对齐 → 拒绝，不跳过；
- 模型级注入用**运行时布局**（`adapter.layouts`），loader 内注入用 **checkpoint 布局**（`spec["layouts"]`）——`resolve_injection_layout` 统一裁决，混用是静默错。
