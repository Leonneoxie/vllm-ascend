# 目录结构：框架仓（唯一底座）

> 本文件与 agent 仓的 `STRUCTURE.md` 成对存在：**这里是活源（source of truth）**，
> agent 仓是它的自包含交付快照。

## 1. 顶层

```
vllm-ascend/
├── vllm_ascend/fq/          ← 唯一底座（本文件 §2）
```

## 2. `vllm_ascend/fq/` — 唯一底座

| 目录 / 文件 | 职责 | 层 |
|---|---|---|
| `INTEGRATION.md` | **接入指南**：两种改法（非侵入 / 侵入）与判定顺序 | 文档 |
| `design.md` | 设计说明：数据流、四层结构、三条路线选择、不变量 | 文档 |
| `README.md` | 包级说明 | 文档 |
| `dtypes/` | **格式 codec**：hifp4/hifp8/mxfp/int 的 decode、encode、QDQ 数学；`identity.py` 恒等透传；`targets.py` 目标矩阵白名单 | 底座 |
| `algorithms/` | **量化前变换**：`rotations.py`(Rht/Lht/OmniQuant) `clipping.py`(Lac/Lwc) `flatquant.py` `expert_transforms.py` `_ops.py` `base.py` | 底座 |
| `quantizers/axis.py` | **按轴量化器**：把 codec + algorithms 串成一次量化 | 底座 |
| `registry.py` | 唯一的 `Registry` + `DTYPE_REGISTRY` / `ALGO_REGISTRY`（重复注册即报错） | 底座 |
| `spec.py` | `LayerSpec` / `CodecSpec`：单层量化计划的声明式形态 | 底座 |
| `sidecar.py` | sidecar 张量（旋转矩阵等）的加载与绑定 | 底座 |
| `host.py` | 宿主端算术：int8 逐通道/分组编码、MXFP8、FP8-block、压缩张量 hosts | 底座 |
| `pipeline.py` | `PipelineConfig`：规则/匹配器/覆盖/向导的完整解析 | 底座 |
| `description.py` | checkpoint 布局描述：producer、serve method、量化布局、host 布局 | 底座 |
| `codecs.py` | host 布局的 encode/decode 表（逐字节往返契约） | 底座 |
| `proxy.py` | **唯一注入器** `inject_weight`：decode → QDQ → encode | 底座 |
| `segments.py` | 融合层逐段 QDQ（各段宿主不同时） | 底座 |
| `act.py` | 算子边界激活注入 + 激活观察者 | 底座 |
| `adapters/` | 模型适配描述：轴名、布局、hook 点 | 底座 |
| `config.py` | `fq-config/1` 运行文档校验（未知键 / 不支持 target 在动权重前失败） | 底座 |
| `trace.py` | 注入 trace + 统一 marker 通道（`FQ_MARK`） | 接线 |
| `injection.py` | 模型级注入：`inject_model` 遍历 + spec 解析助手 + 布局双坐标裁决（`resolve_injection_layout`） | 接线 |
| `postload.py` | post-load carrier 接缝：`carry` / `wrap_load_weights` / `install_for_worker`——宿主准备完成后只改数据 | 接线 |
| `api.py` | 进程内 API：`inject_weights` / `wrap_forward` / `spec_from_env` | 接线 |
| `compat.py` | vllm/vllm-ascend 版本兼容层（`resolve_hook` / `probe_module`） | 接线 |
| `tools/` | 命令行工具：`precheck_keys` `probe_model` `verify` `dry_run` `shape_oracle` `counterfactual` `make_overlay_ckpt` `selftest` `qdq_timing_selftest` | 工具 |

**判定**：`dtypes` / `algorithms` / `quantizers` / `registry` / `spec` / `sidecar` / `host` / `pipeline` / `description` / `proxy` / `segments` / `act` / `adapters` / `config` = **能力**；
`trace` / `runtime` / `api` / `compat` = **接线**（把能力接到宿主上）。

## 3. 改法与本仓的对应关系

| 改法 | 代码在哪 | 说明 |
|---|---|---|
| 非侵入 · 继承/覆写 | 需在 `vllm_ascend/quantization/{configs,methods}/` 下新增薄文件 | 见 agent 仓 `overlay/` 示例 |
| 非侵入 · post-load carrier | `vllm_ascend/fq/postload.py`（general plugin 包装 `load_weights`，`FQ_SPEC`） | 本仓已带 |
| 侵入 · 直接改点位 | 宿主 `load_weights` 末尾一行 `postload.carry` 或点位内联 `fq.api` 调用，diff 归档 | 见 `INTEGRATION.md` §3 |

## 5. 测试

```
tests/fq/                      ← 87 用例，按路径加载（不拉 vllm/torch_npu）
├── test_format_golden.py           规范金标
├── test_hifp_golden.py             格式无关性质（零/对称/幂等/64 对齐）
├── test_format_descriptors.py      codec 描述层
├── test_fq_config.py               fq-config/1 校验
├── test_target_matrix.py           目标矩阵白名单
├── test_target_precedence.py       module_targets > axis > scope > default
├── test_int8_per_group.py          分组编码
├── test_segment_qdq.py             分段 QDQ
└── test_act_boundary.py            算子边界激活注入
```

## 6. 自查（提交前）

见 `INTEGRATION.md` §4：接入层不得出现 codec/算法定义；同一 codec 只有一个定义。
