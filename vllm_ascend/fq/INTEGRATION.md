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
| **L3 注入方式** | overlay scheme / plugin / runtime hook —— 决定「代码怎么进去、在哪个窗口调用」 | 每种一份，**都很薄** | 可按需增删，不得自带 L1/L2 |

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
| `runtime.py` / `api.py` / `loaderhook.py` / `trace.py` | 宿主接线：wrap load_weights、experts loader、trace | 接线 |

**底座只有这一份。** 接入层不得复制其中任何代码——需要什么就 import 什么。

---

## 2. 改法一：非侵入式

### 2.1 注册（插件入口）

在 `vllm.general_plugins` 里登记一个入口函数，宿主加载插件时调用它：

```python
# vllm_ascend_fq/plugin.py
def register() -> None:
    from vllm_ascend.fq.runtime import install_from_env
    install_from_env()          # 读 FQ_SPEC，装 hook
```

配好 entry point 后，`vllm serve` 不传任何量化参数即可生效；不设 `FQ_SPEC` 时是无副作用的空操作。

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

### 2.3 运行期 hook

不想注册量化方法时，用环境变量让 hook 自己接上去：

```bash
FQ_SPEC=spec.json FQ_TRACE=trace.json PYTHONPATH=<workspace> vllm serve <model>
```

`runtime.install_from_env()` 会等到 vLLM 的 import 链走完再装（`_host_ready` + 被动安装 + 延后线程），不会在启动窗口里抢跑。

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

| 宿主存储格式 | hook / plugin 族（layout 名） | overlay 族（HostProfile） | 备注 |
|---|---|---|---|
| bf16 | `bf16` | `IdentityHostProfile` | 两边等价 |
| int8 逐通道 | `int8_per_channel` | `Int8DynamicHostProfile` | **解码同源，重编码不同**：hook 族用 `encode_int8_fresh`（新对称网格），overlay 用 `encode_int8_on_grid`（复用标定网格、offset 感知） |
| int8 逐组 | `int8_per_group` | `Int8GroupHostProfile` | |
| int8 compressed-tensors | `int8_per_channel_asym` | `CompressedTensorsHostProfile` | |
| int4 | ✗ **无 layout** | `IntHostProfile` | 只有 overlay 能解 int4 权重 |
| fp8 block | `fp8_block32` | `FP8BlockHostProfile` | |
| mxfp8 | `mxfp8` | ✗ **委派给厂商 scheme** | overlay 的 `DelegatingHostProfile` 对权重轴**显式拒绝**（`does not decode weights yet`），只支持激活轴 |
| mxfp8（按输入分组） | `mxfp8_in` | ✗ 同上 | |
| mxfp4 packed | `mxfp4_packed` | ✗ 同上 | |

**读法**：

* 两族都能做的（bf16 / int8 / fp8 block）→ 可以跨路线对拍，但 int8 要注意重编码网格不同；
* 只有 hook 族能做的（MX 系列权重轴）→ overlay 上跑不出权重注入，不要拿 overlay 的「无变化」当对照；
* 只有 overlay 能做的（int4、结构点 KV cache / 吸收权重）→ hook 族无法覆盖。

矩阵不是散文：`tests/fq/test_host_capability_matrix.py` 逐格对着 `codecs.LAYOUTS` 与 `host.py`
校验，写错名字或漏登记新 layout 都会红。

---

## 5. 唯一性检查（提交前自查）

1. `grep -rn "def encode_\|def decode_\|class .*Codec" <接入层>` 应该**为空**——codec 只在 `fq/dtypes/`；
2. `grep -rn "def .*transform\|class Rht\|class FlatQuant" <接入层>` 应该**为空**——算法只在 `fq/algorithms/`；
3. 接入层每个文件都能用一句话说清「翻译了宿主的哪个调用」；
4. 同一份 codec 在仓库里只有一个定义（`fq/dtypes/`），任何第二份都是要删的拷贝。
