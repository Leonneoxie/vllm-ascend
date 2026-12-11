# `vllm_ascend.fq` — 设计与数据流

本包把「目标格式的伪量化误差」注入 vllm-ascend，但**不改变模型的存储格式与原生计算路径**。核心是一句话契约：**一次注入 = `decode(宿主权重) → QDQ(目标格式) → encode(回宿主格式)`，且 `encode(decode(w)) == w` 逐字节成立。**

## 运行时数据流（权重轴）

```text
checkpoint (只读, 已是某种量化宿主 int8/fp8/mxfp4/mxfp8, 或 bf16)
   │  原生 loader 加载
   ▼
module.weight (宿主导出, 例如 FM_FRACTAL_NZ 之前仍是 ND)
   │  proxy.inject_weight —— 唯一的注入器
   │    1. decode(weight, scale, ...)     宿主 → 高精度 (bf16/fp32)
   │    2. codec.fake_quant(decoded)      施加目标格式的 QDQ 误差
   │    3. encode(re-quantised)           写回宿主布局 (逐字节往返)
   ▼
module.weight (仍是宿主布局, 但数值里已带目标格式误差)
   ▼
原生 kernel 消费 (与无注入时完全相同的计算路径)
```

激活轴同理，但发生在**算子边界**（`apply`/算子类 forward），每次前向一次，且每张量每边界只做一次（`_fq_act_done` 去重）。

## 四层职责

| 层 | 文件 | 回答 |
|---|---|---|
| config（spec） | `config.py` / `runtime.py` | 谁/什么/哪里：模型类型、轴、宿主 layout、目标 family/bits、排除项 |
| 模型事实 | `adapters/` | 每个家族的 hook、模块名 glob、宿主 layout、默认排除——**轴词表单源** |
| 宿主数学 | `codecs.py` | 每个宿主 layout 的 decode/encode 对（bf16 / int8_per_channel(+asym) / int8_per_group / fp8_block32 / mxfp8 / mxfp8_in / mxfp4_packed）|
| 目标数学 | `dtypes/` | 目标 family（hifp / mxfp / int，各 4/8 bit）的 `fake_quant` |
| 注入器 | `proxy.py` | 唯一的 inject_weight；融合层走 `segments.py`（按段 decode/QDQ/encode）|
| 专家 | `quantization/methods/fake_quant_pipeline/moe_scheme.py` | `*.experts.*` 的逐专家注入，由注册 scheme 承担 |
| 激活 | `act.py` | 算子边界的激活 QDQ，幂等 + 必落 `#act` trace |
| 事实记录 | `trace.py` | `weights`/`acts` 计数、`by_axis`、时间，JSON 落盘 |

## 三条 non-invasive 接入路线

| | A 入口插件 | B overlay checkpoint | C runtime hook |
|---|---|---|---|
| 到达方式 | `vllm.general_plugins` 注册 + 委托原生 config | checkpoint `quantization_config` 指向我们的方法 | patch 模型 after-load hook |
| 改源码 | 0 行 | 0 行 | 1 处入口 |
| 能力 | 最高（逐层逐轴，结构点）| 同 A | 权重轴最稳 |
| `--quantization` | 显式传我们的方法 | 由 checkpoint 声明 | 不改，用原生方法 |

**选型（先看宿主）**：量化宿主（int8/fp8/mxfp4/mxfp8）→ **C**（加载期转码，最省内存且已实测）；bf16 宿主 → **A**（或 B）。三者对同一 spec 的 logprob **逐位一致**（实测 <1e-9），选路只看「能不能到达注入点」，不看正确性。

## invasive 边界

三条 non-invasive 路都不可达（融合路径无 Python 落点）时，才进入 `invasive_surgical`：只加一个 QDQ 调用 + 临时 marker，`production_ready: false`。私有 overlay 属于源码改动，隔离只限制影响面，不替代审查。

## 两条铁律（都烧过机时）

1. **两个命名空间**：adapter glob 要同时匹配 **checkpoint 键**（`verify --keys`）和 **运行时模块前缀**（`get_quant_method(prefix)`）——V4.1 里 `layers.6.ffn.experts.0.w1.weight` vs `language_model.model.layers.6.mlp.experts`。什么都没注入时，顺着 `registered → adapter → gqm entry → wrap → trace.weights` 查。
2. **`inner=None` 看起来健康**：委托式 overlay 的 inner config 没建起来时，所有线性层按「未量化」处理——服务能起、KV 能算，但没注入。信任运行前先看 mark 里的 `inner <method> -> <NativeConfig>`。

## 关键正确性不变式（CI 应断言）

- `trace.weights == 层数 × 轴数`，激活点只在前向后才出现；
- E8M0 必须**位转换**（`view(torch.uint8)`），数值转换会把 scale 静默清零；
- 非对称 int8（`weight_offset≠0`）用 `int8_per_channel_asym`，对称 layout 必须拒绝而非静默算错；
- 融合层各段宿主不同 → 逐段 QDQ（`segments`），段缺 codec 或块不对齐 → 拒绝，不跳过。