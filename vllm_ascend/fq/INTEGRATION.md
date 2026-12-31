# 接入指南：一套底座，两种改法

本文回答一个部署问题：**拿到 `vllm_ascend/fq/` 这一套代码之后，怎么把它接到 vllm-ascend 上。**

答案是两种改法，二选一（或组合）：

| 改法 | 做法 | 改动面 | 何时用 |
|---|---|---|---|
| **非侵入式** | 注册 / 继承 / 覆写。不修改 vllm-ascend 已有文件，靠扩展点接入 | 新增文件 | **默认路径**。能力能由扩展点表达时一律走这条 |
| **侵入式** | 直接改量化点位（新增或改写 vllm-ascend 里的量化实现） | 修改已有文件 | 扩展点表达不了的那部分 |

侵入式有两个用法：

* **完全侵入式**——整条链路都改写（例如整个量化方法自己实现 Linear/MoE 的 forward）；
* **补充侵入式**——非侵入部分覆盖不到的特殊点位，单独补几个（例如只有某个融合层需要额外处理）。

> 判定顺序：**先试非侵入；表达不了再补侵入，且只补那几处。**

---

## 0. 三层结构：数学 / 约定 / 注入方式

分层的唯一目的是**让「同一件事只有一种说法」**。三层职责不重叠，也不许互相串味：

| 层 | 内容 | 份数 | 谁可以改 |
|---|---|---|---|
| **L1 数学** | 目标格式 QDQ（`dtypes/`）、量化前变换（`algorithms/`）、宿主布局 encode/decode（`codecs.py`） | **一份** | 只有这里能定义数值语义 |
| **L2 公共约定** | 层计划（`spec.py`/`pipeline.py`）、checkpoint 描述（`description.py`）、模型适配（`adapters/`）、运行文档校验（`config.py`）、宿主能力矩阵（§4） | **一份** | 只有这里能定义「名字是什么意思」 |
| **L3 注入方式** | 注册 scheme / 宿主内联（共享 post-load carrier 接缝）—— 决定「代码怎么进去、在哪个窗口调用」 | 每种一份，**都很薄** | 可按需增删，不得自带 L1/L2 |

**规则**：

1. L3 只能**调用** L1/L2，不能重新实现。任何 L3 目录里出现 `class *Codec`、`def encode_*`、
   `def decode_*`、`class Rht`、`class FlatQuant` 都是错误（§5 自查会抓）。
2. L1 里同一件事若有两种合法语义，必须**并排命名 + 各自文档 + 测试钉住差异**，不许分散在两个
   文件里各写一份。现存例子：`codecs.encode_int8_fresh` vs `codecs.encode_int8_on_grid`
   （由 `tests/fq/test_host_int8_modes.py` 钉住）。
3. L2 的词表是**契约**。新增一个宿主格式 = 同时更新 `codecs.LAYOUTS`、`adapters` 的 layouts、
   以及 §4 的能力矩阵；矩阵由 `tests/fq/test_host_capability_matrix.py` 对着代码校验，
   写了不存在的名字会红。

---

## 1. 底座：`vllm_ascend/fq/`（唯一一份）

| 目录 / 文件 | 职责 | 属于 |
|---|---|---|
| `dtypes/` | 格式 codec：hifp / mxfp / int 的 decode、encode、QDQ 数学 | 底座 |
| `algorithms/` | 量化前变换：旋转（Rht/Lht/OmniQuant）、裁剪（Lac/Lwc）、FlatQuant、专家变换 | 底座 |
| `quantizers/axis.py` | 按轴的量化器：把 codec + algorithms 串成一次量化 | 底座 |
| `spec.py` / `sidecar.py` / `pipeline.py` / `description.py` | 层计划、sidecar 张量、pipeline 配置、checkpoint 布局描述 | 底座 |
| `registry.py` | 唯一的 `Registry` 类 + `DTYPE_REGISTRY` / `ALGO_REGISTRY` | 底座 |
| `proxy.py` / `segments.py` | 唯一的注入器：权重 decode→QDQ→encode；融合层逐段 QDQ | 底座 |
| `act.py` | 算子边界激活注入 + 激活观察者 | 底座 |
| `adapters/` | 模型适配描述（轴名、布局、hook 点） | 底座 |
| `config.py` | `fq-config/1` 运行文档：未知键/不支持的 target 在动权重前就失败 | 底座 |
| `injection.py` / `api.py` / `trace.py` | 宿主接线：侵入式模型注入、冻结 API、trace | 接线 |

**底座只有这一份。** 接入层不得复制其中任何代码——需要什么就 import 什么。

---

## 2. 改法一：非侵入式

### 2.2 继承 / 覆写（量化方法注册）

按 vllm-ascend 原生量化方法的结构写两个薄文件：

```
vllm_ascend/quantization/configs/<name>_config.py     # QuantizationConfig 子类 + 注册
vllm_ascend/quantization/methods/<name>/*.py          # QuantizeMethod 子类
```

里面只做「把宿主的调用翻译成底座调用」：

```python
from vllm_ascend.quantization.fake_quant_pipeline.pipeline import PipelineConfig
from vllm_ascend.fq.host import encode_int8_channel_weights        # 底座
```

**这两个文件加起来应该只有几百行。** 一旦它们开始出现 codec / 算法实现，就是抄了底座——停下来改成 import。

### 2.3 post-load carrier（不注册量化方法时）

不想接管 `--quantization` 派发时，用 carrier 在**宿主加载与准备完成之后**只改数据：

```bash
FQ_SPEC=spec.json FQ_TRACE=trace.json PYTHONPATH=<workspace> vllm serve <model>
```

`postload.install_for_worker` 把 `carry()` 挂在 `worker.load_model` 之后——该进程里 vLLM 已完整 import、宿主的量化声明与 `process_weights_after_loading` 已跑完，carrier 只重写结果张量（decode → 目标 QDQ → encode 回同一宿主格式），不替换、不重排宿主实现。当前由版本改点显式启用 worker 适配器；普通 `load_weights` 返回不保证宿主准备结束。未提供或恢复 general plugin 入口。

历史的 runtime monkeypatch 安装族（`install_from_env` / 就绪门 / 被动安装 / 延后线程）已删除：carrier 接缝的时序天然正确，不再需要那套防护。

---

## 3. 改法二：侵入式

### 3.1 完全侵入式

整个量化方法的 forward 自己实现（自定义 Linear、自定义 MoE）：

```
vllm_ascend/quantization/methods/<name>/linear_scheme.py
vllm_ascend/quantization/methods/<name>/moe_scheme.py
```

要求：**数值路径仍然调用底座**（`host.py` 的编码 / `quantizers` 的量化 / `proxy` 的注入），只把「怎么挂到宿主算子上」写成侵入式。

### 3.2 补充侵入式

非侵入已经接上了，只有个别点位表达不了——只改那几处：

```python
# 例：某个融合层各段宿主不同，非侵入的整块 QDQ 覆盖不到
from vllm_ascend.fq.segments import segment_rows, needs_per_segment_qdq
```

**补充侵入的每处都必须能单独说明「为什么非侵入表达不了」**，写在该点位的注释里。没有理由的侵入就是回归。

---

## 4. 宿主能力矩阵（L2 契约）

两族注入方式**覆盖的宿主格式不同**，重叠部分的语义也不完全相同。跨路线对比之前必须先查这张表，
否则「两边一致」可能只是两边都没做。

| 宿主存储格式 | 内联 / carrier 族（layout 名） | 注册 scheme 族（HostProfile） | int8 重编码 grid（缺省 → 声明） | 备注 |
|---|---|---|---|---|
| bf16 | `bf16` | `IdentityHostProfile` | —（无重编码；声明 grid 会被拒绝） | 两边等价 |
| int8 逐通道 | `int8_per_channel`（checkpoint 形）；`int8_per_channel_rt`（动态 W8A8 Linear prepare 后，`[in,out]` + `[out]` scale） | `Int8DynamicHostProfile` | 缺省：ckpt 形 fresh / rt 形 on_grid / scheme on_grid；**显式 `grid` 声明可双向切换**（两族共用同一 encode 函数族，同声明逐位一致，`test_grid_wiring` / `test_grid_scheme_side` 钉住） | 声明位置：carrier 侧 FQ_SPEC `grids`/`module_grids`；scheme 侧 `hosts` 条目 `grid` 键 |
| int8 逐组 | `int8_per_group` | `Int8GroupHostProfile` | 未接线（显式声明拒绝） | |
| int8 compressed-tensors | `int8_per_channel_asym` | `CompressedTensorsHostProfile` | on_grid（offset 感知）；fresh + 非零 offset 拒绝 | |
| int4 | ✗ **无 layout** | `IntHostProfile` | 未接线 | 只有 overlay 能解 int4 权重 |
| fp8 block | `fp8_block32` | `FP8BlockHostProfile` | —（非 int8 重编码；声明拒绝） | |
| mxfp8 | `mxfp8` | ✗ **委派给厂商 scheme** | — | overlay 的 `DelegatingHostProfile` 对权重轴**显式拒绝**（`does not decode weights yet`），只支持激活轴 |
| mxfp8（按输入分组） | `mxfp8_in` | ✗ 同上 | — | |
| mxfp4 packed | `mxfp4_packed` | ✗ 同上 | — | |

**读法**：

* 两族都能做的（bf16 / int8 逐通道）→ 可以跨接入方式对拍：bf16 逐位一致；int8 逐通道自 grid 声明接线（work-34 M2）后，**同一显式 grid 声明下两族逐位一致**；未声明时各自保持历史缺省（ckpt=fresh / rt=on_grid / scheme=on_grid），跨对比必须先核对 record 的 `grid_semantics`；
* 只有内联/carrier 族能做的（MX 系列权重轴）→ scheme 上跑不出权重注入，不要拿 scheme 的「无变化」当对照；
* 只有 scheme 能做的（int4、结构点 KV cache / 吸收权重）→ 内联/carrier 族无法覆盖。

矩阵不是散文：`tests/fq/test_host_capability_matrix.py` 逐格对着 `codecs.LAYOUTS` 与 `host.py`
校验，写错名字或漏登记新 layout 都会红。

---

## 5. 唯一性检查（提交前自查）

1. `grep -rn "def encode_\|def decode_\|class .*Codec" <接入层>` 应该**为空**——codec 只在 `fq/dtypes/`；
2. `grep -rn "def .*transform\|class Rht\|class FlatQuant" <接入层>` 应该**为空**——算法只在 `fq/algorithms/`；
3. 接入层每个文件都能用一句话说清「翻译了宿主的哪个调用」；
4. 同一份 codec 在仓库里只有一个定义（`fq/dtypes/`），任何第二份都是要删的拷贝。
