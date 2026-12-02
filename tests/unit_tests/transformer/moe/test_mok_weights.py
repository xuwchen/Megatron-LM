# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.moe.megakernel import (
    megakernel_fuses_shared_expert,
    prepare_megakernel_shared_expert_config,
)
from megatron.core.transformer.moe.megakernel.mok import weights
from megatron.core.transformer.transformer_config import TransformerConfig


def _mok_transformer_config(**overrides):
    values = {
        "num_layers": 2,
        "bf16": True,
        "moe_grouped_gemm": True,
        "hidden_size": 128,
        "attention_dropout": 0.0,
        "hidden_dropout": 0.0,
        "num_attention_heads": 4,
        "num_moe_experts": 8,
        "moe_ffn_hidden_size": 256,
        "moe_shared_expert_intermediate_size": 256,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
        "gated_linear_unit": True,
        "activation_func": F.silu,
        "gradient_accumulation_fusion": True,
        "moe_megakernel_backend": "mok",
    }
    values.update(overrides)
    return TransformerConfig(**values)


def test_mxfp8_shared_expert_config_expresses_bf16_module(monkeypatch, recwarn):
    original_recipe = object()
    config = SimpleNamespace(
        fp8="hybrid", fp8_param=True, quant_recipe=original_recipe, sentinel=object()
    )
    monkeypatch.setattr(weights, "_SHARED_EXPERT_BF16_WARNING_EMITTED", False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    shared_config = weights.prepare_shared_expert_config(config)

    assert shared_config is not config
    assert config.fp8 == "hybrid" and config.fp8_param
    assert shared_config.fp8 is None and not shared_config.fp8_param
    assert shared_config.quant_recipe is original_recipe
    assert shared_config.sentinel is config.sentinel
    assert len(recwarn) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {
            "moe_shared_expert_gate": True,
            "activation_func_tanh_clamp_scale": 4.0,
            "activation_func_tanh_clamp_scale_linear": 25.0,
        },
        {"fp8": "hybrid", "fp8_recipe": "mxfp8", "fp8_param": True, "moe_shared_expert_gate": True},
        {
            "fp8": "hybrid",
            "fp8_recipe": "mxfp8",
            "fp8_param": True,
            "cuda_graph_impl": "full_iteration",
            "cuda_graph_modules": [],
            "moe_layer_recompute": True,
        },
    ],
)
def test_mok_accepts_key_supported_configurations(overrides):
    assert _mok_transformer_config(**overrides).moe_megakernel_backend == "mok"


def test_shared_execution_is_independent_of_activation_and_preserves_native_precision():
    # main expresses Kimi-K3 SiTU-GLU as silu + activation_func_tanh_clamp_scale rather than
    # a distinct situlu activation; iterate over the plain-silu and the SiTU-GLU clamp configs.
    for act_overrides in (
        {},
        {"activation_func_tanh_clamp_scale": 4.0, "activation_func_tanh_clamp_scale_linear": 25.0},
    ):
        assert megakernel_fuses_shared_expert(_mok_transformer_config(**act_overrides))
        for overrides in (
            {"moe_megakernel_shared_expert_mode": "native"},
            {"moe_latent_size": 64},
            {"moe_shared_expert_intermediate_size": 512},
            {"moe_shared_expert_intermediate_size": None},
            {"tensor_model_parallel_size": 4, "sequence_parallel": True},
        ):
            config = _mok_transformer_config(
                fp8="hybrid", fp8_recipe="mxfp8", fp8_param=True, **act_overrides, **overrides
            )
            assert not megakernel_fuses_shared_expert(config)
            assert prepare_megakernel_shared_expert_config(config) is config
            assert config.fp8_param and config.fp8 == "hybrid"
    for overrides in (
        {"moe_latent_size": 64},
        {"moe_shared_expert_intermediate_size": 512},
        {"tensor_model_parallel_size": 4, "sequence_parallel": True},
    ):
        with pytest.raises(ValueError, match="Fused MOK shared execution requires"):
            _mok_transformer_config(moe_megakernel_shared_expert_mode="fused", **overrides)
    with pytest.raises(ValueError, match="must be auto, fused, or native"):
        _mok_transformer_config(moe_megakernel_shared_expert_mode="invalid")
    with pytest.raises(ValueError, match="requires sequence_parallel=True"):
        _mok_transformer_config(tensor_model_parallel_size=4)
    with pytest.raises(ValueError, match="requires expert TP=1"):
        _mok_transformer_config(expert_tensor_parallel_size=2)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"bf16": False, "fp16": True}, "FP32, FP16, and FP4 are not supported"),
        ({"fp4": "e2m1"}, "FP32, FP16, and FP4 are not supported"),
        ({"moe_grouped_gemm": False}, "moe_grouped_gemm=True"),
        (
            {"overlap_moe_expert_parallel_comm": True},
            "does not support overlap_moe_expert_parallel_comm",
        ),
        ({"gradient_accumulation_fusion": False}, "gradient_accumulation_fusion=True"),
        ({"fp8": "hybrid", "fp8_recipe": "mxfp8", "fp8_param": False}, "fp8_param=True"),
    ],
)
def test_mok_rejects_key_incompatible_configurations(overrides, error):
    with pytest.raises(ValueError, match=error):
        _mok_transformer_config(**overrides)


@pytest.mark.parametrize("cuda_graph_impl", ["local", "transformer_engine"])
def test_mok_rejects_per_layer_whole_layer_cuda_graph(cuda_graph_impl):
    with pytest.raises(ValueError, match="whole-layer CUDA Graph capture"):
        _mok_transformer_config(cuda_graph_impl=cuda_graph_impl, cuda_graph_modules=[])


@pytest.mark.parametrize("cuda_graph_impl", ["local", "transformer_engine"])
@pytest.mark.parametrize(
    "cuda_graph_modules",
    [
        [CudaGraphModule.moe],
        [CudaGraphModule.moe_router],
        [CudaGraphModule.moe_preprocess],
        [CudaGraphModule.moe_router, CudaGraphModule.moe_preprocess],
    ],
)
def test_mok_rejects_per_layer_cuda_graph_covering_moe(cuda_graph_impl, cuda_graph_modules):
    with pytest.raises(ValueError, match="moe/moe_router/moe_preprocess"):
        _mok_transformer_config(
            cuda_graph_impl=cuda_graph_impl, cuda_graph_modules=cuda_graph_modules
        )


@pytest.mark.parametrize("cuda_graph_impl", ["local", "transformer_engine"])
def test_mok_accepts_per_layer_cuda_graph_outside_moe(cuda_graph_impl):
    cuda_graph_modules = [CudaGraphModule.attn]
    config = _mok_transformer_config(
        cuda_graph_impl=cuda_graph_impl, cuda_graph_modules=cuda_graph_modules
    )

    assert config.cuda_graph_modules == cuda_graph_modules


def test_gathered_weight_view_cache_converts_scales_once_per_invalidation():
    """Scales are converted on the first consume after invalidate(), into the same tensors."""
    cache = weights.GatheredWeightViewCache()
    conversions = []
    tables = []

    def convert(scale, out=None):
        conversions.append(out is not None)
        if out is None:
            return scale.clone()
        out.copy_(scale)
        return out

    def make_table(items):
        tables.append([id(item) for item in items])
        return len(tables)

    logical = [torch.full((4,), 1, dtype=torch.uint8), torch.full((4,), 2, dtype=torch.uint8)]
    first, first_table = cache.scales("rowwise", logical, convert, make_table)
    again, again_table = cache.scales("rowwise", logical, convert, make_table)
    assert conversions == [False, False]
    assert again is first and again_table == first_table and len(tables) == 1

    # A second layout has its own tensors and table.
    column, column_table = cache.scales("columnwise", logical, convert, make_table)
    assert column is not first and column_table != first_table and len(conversions) == 4

    cache.invalidate()
    updated = [torch.full((4,), 7, dtype=torch.uint8), torch.full((4,), 9, dtype=torch.uint8)]
    refreshed, refreshed_table = cache.scales("rowwise", updated, convert, make_table)
    # Same tensors (the table stays valid), new content, converted in place.
    assert refreshed is first and refreshed_table == first_table and len(tables) == 2
    assert conversions[4:] == [True, True]
    assert [int(scale[0]) for scale in refreshed] == [7, 9]
    # The other layout is stale until its own next consume.
    assert [int(scale[0]) for scale in column] == [1, 2]
    cache.scales("columnwise", updated, convert, make_table)
    assert [int(scale[0]) for scale in column] == [7, 9]


def test_gathered_weight_view_cache_rebuilds_payload_table_on_new_addresses():
    """The payload descriptor table is reused while the payload addresses are unchanged."""
    cache = weights.GatheredWeightViewCache()
    built = []

    def make_table(payloads):
        built.append(len(payloads))
        return len(built)

    payloads = [torch.zeros(8), torch.zeros(8)]
    assert cache.payload_table("rowwise", payloads, make_table) == 1
    assert cache.payload_table("rowwise", [payloads[0].view(8), payloads[1]], make_table) == 1
    assert cache.payload_table("rowwise", [torch.zeros(8), payloads[1]], make_table) == 2
    # Layouts do not share a table.
    assert cache.payload_table("columnwise", payloads, make_table) == 3
    assert built == [2, 2, 2]
