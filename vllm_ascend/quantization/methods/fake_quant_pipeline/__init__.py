#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Host adapters for the fake-quant pipeline (LINEAR + MoE).

This package is the thin, version-specific layer (L2): it maps a parsed
``LayerSpec`` onto vllm-ascend's ``AscendLinearScheme`` / ``AscendMoEScheme``
interfaces. The math and the config schema live in the vendored core
(:mod:`vllm_ascend.quantization.fake_quant_pipeline`).

Semantics (see the overlay PLAN, section 1.2):

* weights and activations stay BF16/FP16 - we inject error, we do not store
  quantized weights;
* the weight axis is quantized ONCE, in ``process_weights_after_loading``;
* the activation axis is quantized ONCE per insertion point, with the
  ``AxisQuantizer`` cached on the layer (Linear: the forward input; MoE: the
  GMM1 input and the GMM2 input);
* learning-based stages load their state from the optional AMCT sidecar
  (:mod:`vllm_ascend.fq.sidecar`), never from a
  regenerated seed when the sidecar provides it;
* MX / grouped formats additionally require ``last_dim % (block * tp_size) == 0``.
"""

from .linear_scheme import SCHEME_NAME, FakeQuantPipelineLinearScheme
from .moe_scheme import FakeQuantPipelineMoEScheme

__all__ = ["SCHEME_NAME", "FakeQuantPipelineLinearScheme", "FakeQuantPipelineMoEScheme"]
