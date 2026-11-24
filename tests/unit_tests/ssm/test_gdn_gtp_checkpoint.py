# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Checkpoint layout of the GDN/KDA ``in_proj.weight`` under GTP weight shards."""

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.dist_checkpointing import ShardedTensor
from megatron.core.ssm.gated_delta_net import common as gdn_common
from megatron.core.ssm.gated_delta_net.common import _split_in_proj_weight_for_checkpoint
from megatron.core.ssm.utils import _split_tensor_factory

# KDA with separate f/gate projections: [query, key, value]; legacy fused: five sections.
_LAYOUTS = {
    "qkv": ([12, 12, 24], ["query", "key", "value"]),
    "qkv_g_gate": ([8, 8, 16, 3, 5], ["query", "key", "value", "g", "gate"]),
}


def _gtp_weight(shard: torch.Tensor, gtp_size: int, gtp_rank: int) -> torch.Tensor:
    """A shard tensor carrying the attributes the checkpoint code reads from a GTP parameter."""
    weight = shard.clone()
    weight.gtp_remat_size = gtp_size
    weight.group = SimpleNamespace(gtp_rank=gtp_rank)
    return weight


def _gtp_patches(tp_rank: int, tp_size: int):
    return (
        patch.object(gdn_common, "HAVE_GTP", True),
        patch.object(gdn_common, "is_gtp_param", lambda weight: hasattr(weight, "group")),
        patch.object(gdn_common, "get_pg_rank", lambda group: tp_rank),
        patch.object(gdn_common, "get_pg_size", lambda group: tp_size),
        patch("torch.distributed.get_rank", lambda group: group.gtp_rank),
    )


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
@pytest.mark.parametrize(
    "tp_size, gtp_size, local_rows",
    [
        (1, 4, None),  # shards cut sections, no padding (e.g. 6144 rows over a group of 4)
        (2, 2, None),
        (1, 4, 16),  # padded: the last shard carries pad rows
        (2, 3, 20),  # padded: the last shard is padding only for the five-section layout
    ],
    ids=["tp1_gtp4", "tp2_gtp2", "tp1_gtp4_padded", "tp2_gtp3_padded"],
)
def test_gdn_in_proj_gtp_shards_save_the_non_gtp_chunks(layout, tp_size, gtp_size, local_rows):
    """Each GTP rank saves the parts of the sections it holds; together: the non-GTP chunks."""
    sections, names = _LAYOUTS[layout]
    real_rows = sum(sections)
    if local_rows is None:
        assert real_rows % gtp_size == 0
        local_rows = real_rows // gtp_size
    pad_rows = gtp_size * local_rows - real_rows
    assert pad_rows >= 0

    expected_chunks, actual_chunks = defaultdict(list), defaultdict(list)
    for tp_rank in range(tp_size):
        tp_local = (torch.arange(real_rows * 2).reshape(real_rows, 2) + 1000 * tp_rank).float()
        reference = ShardedTensor.from_rank_offsets("w", tp_local.clone(), (0, tp_rank, tp_size))
        plain = _split_in_proj_weight_for_checkpoint(
            reference, tp_local, list(sections), list(names), tp_group=None
        )
        for chunk in plain.build():
            expected_chunks[chunk.key].append(chunk)

        padded = torch.nn.functional.pad(tp_local, (0, 0, 0, pad_rows))
        for gtp_rank in range(gtp_size):
            shard = padded[gtp_rank * local_rows : (gtp_rank + 1) * local_rows].clone()
            entry = ShardedTensor.from_rank_offsets(
                "w", shard, (0, tp_rank * gtp_size + gtp_rank, tp_size * gtp_size)
            )
            weight = _gtp_weight(shard, gtp_size, gtp_rank)
            patches = _gtp_patches(tp_rank, tp_size)
            with patches[0], patches[1], patches[2], patches[3], patches[4]:
                factory = _split_in_proj_weight_for_checkpoint(
                    entry, weight, list(sections), list(names), tp_group=object()
                )
            chunks = [chunk for chunk in factory.build() if isinstance(chunk, ShardedTensor)]
            if chunks:
                # Loading puts the saved rows back and zeroes the pad rows of the live shard.
                torch.testing.assert_close(
                    factory.merge_fn([chunk.data for chunk in chunks]), shard, rtol=0, atol=0
                )
            for chunk in chunks:
                actual_chunks[chunk.key].append(chunk)

    assert actual_chunks.keys() == expected_chunks.keys()
    for key, references in expected_chunks.items():
        chunks = sorted(actual_chunks[key], key=lambda chunk: chunk.global_offset)
        global_shape, covered_rows = references[0].global_shape, 0
        for chunk in chunks:
            assert chunk.global_shape == global_shape, (key, chunk.global_shape, global_shape)
            assert chunk.global_offset == (covered_rows, 0), (key, chunk.global_offset)
            covered_rows += chunk.local_shape[0]
        assert covered_rows == global_shape[0], (key, covered_rows, global_shape)
        torch.testing.assert_close(
            torch.cat([chunk.data for chunk in chunks]),
            torch.cat([reference.data for reference in references]),
            rtol=0,
            atol=0,
        )


def test_gdn_in_proj_without_gtp_uses_the_plain_split():
    """A weight that is not GTP-sharded keeps the plain section split, GTP available or not."""
    sections, names = _LAYOUTS["qkv"]
    weight = torch.arange(sum(sections) * 2).reshape(sum(sections), 2).float()
    entry = ShardedTensor.from_rank_offsets("w", weight, (0, 0, 1))
    reference = _split_tensor_factory(entry, list(sections), list(names), 0).build()
    for have_gtp in (False, True):
        with (
            patch.object(gdn_common, "HAVE_GTP", have_gtp),
            patch.object(gdn_common, "is_gtp_param", lambda weight: False),
        ):
            chunks = _split_in_proj_weight_for_checkpoint(
                entry, weight, list(sections), list(names), tp_group=None
            ).build()
        assert [chunk.key for chunk in chunks] == [chunk.key for chunk in reference]
        for chunk, expected in zip(chunks, reference):
            assert chunk.global_shape == expected.global_shape
            assert chunk.global_offset == expected.global_offset
            torch.testing.assert_close(chunk.data, expected.data, rtol=0, atol=0)


def test_gdn_in_proj_plain_split_rejects_a_wrong_row_count():
    """Without GTP the entry must hold exactly the TP-local sections."""
    sections, names = _LAYOUTS["qkv"]
    weight = torch.zeros(sum(sections) // 2, 2)
    entry = ShardedTensor.from_rank_offsets("w", weight, (0, 0, 2))
    with patch.object(gdn_common, "HAVE_GTP", False), pytest.raises(AssertionError):
        _split_in_proj_weight_for_checkpoint(
            entry, weight, list(sections), list(names), tp_group=None
        )


def test_gdn_sharded_state_dict_splits_in_proj_through_the_gtp_aware_helper():
    """The layer hands its live in_proj weight and TP group to the split helper."""
    tp_group = object()
    in_proj = SimpleNamespace(weight=torch.empty(8, 1))
    conv1d = SimpleNamespace(state_dict=lambda *args, **kwargs: {"weight": torch.empty(4, 1, 1)})
    layer = SimpleNamespace(
        pg_collection=SimpleNamespace(tp=tp_group),
        in_proj=in_proj,
        in_proj_split_sections=(2, 2, 4),
        in_proj_split_names=["query", "key", "value"],
        conv_bias=False,
        conv_dim_local_tp=4,
        qk_dim_local_tp=1,
        v_dim_local_tp=2,
    )
    layer._save_to_state_dict = lambda state_dict, *args, **kwargs: None
    layer.named_children = lambda: (("in_proj", in_proj), ("conv1d", conv1d))
    helper_calls = []

    def wrap(state_dict, prefix, *args, **kwargs):
        return {f"{prefix}{name}": SimpleNamespace(data=t) for name, t in state_dict.items()}

    def helper(entry, weight, sections, names, group):
        helper_calls.append((entry.data, weight, sections, names, group))
        return "in_proj_factory"

    with (
        patch.object(gdn_common, "make_sharded_tensors_for_checkpoint", side_effect=wrap),
        patch.object(
            gdn_common,
            "sharded_state_dict_default",
            side_effect=lambda module, prefix, *args, **kwargs: {
                f"{prefix}weight": SimpleNamespace(data=module.weight)
            },
        ),
        patch.object(gdn_common, "_split_in_proj_weight_for_checkpoint", side_effect=helper),
        patch.object(gdn_common, "_split_tensor_factory", side_effect=lambda t, *a, **k: t),
    ):
        state_dict = gdn_common._GDNBase.sharded_state_dict(
            layer, prefix="mixer.", metadata={"dp_cp_group": object()}
        )

    assert state_dict["mixer.in_proj.weight"] == "in_proj_factory"
    assert len(helper_calls) == 1
    entry_data, weight, sections, names, group = helper_calls[0]
    assert entry_data is in_proj.weight and weight is in_proj.weight
    assert sections == [2, 2, 4] and names == ["query", "key", "value"]
    assert group is tp_group
