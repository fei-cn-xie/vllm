# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import torch
from transformers import DeepseekV4Config, Qwen3_5Config

from vllm.config import DeviceConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.models.lwd.deepseek_v4 import (
    build_deepseek_v4_edge_model,
    build_deepseek_v41_edge_model,
)
from vllm.model_executor.models.lwd.qwen3_5 import build_qwen35_edge_model
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture
def single_rank(tmp_path: Path) -> Iterator[None]:
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path / 'store'}",
            local_rank=-1,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
        yield
        destroy_model_parallel()
        destroy_distributed_environment()


def _vllm_config(tmp_path: Path, hf_config: object) -> VllmConfig:
    hf_config.save_pretrained(tmp_path)  # type: ignore[attr-defined]
    return VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), max_model_len=16),
        device_config=DeviceConfig(device="cpu"),
    )


@pytest.mark.parametrize(
    "config_type,architecture,builder",
    [
        (
            DeepseekV4Config,
            "DeepseekV4ForCausalLM",
            build_deepseek_v4_edge_model,
        ),
        (
            DeepseekV41Config,
            "DeepseekV41ForCausalLM",
            build_deepseek_v41_edge_model,
        ),
    ],
)
def test_deepseek_builders_construct_only_embed_and_head(
    tmp_path: Path,
    single_rank: None,
    config_type: type,
    architecture: str,
    builder: Callable[[VllmConfig], torch.nn.Module],
) -> None:
    hf_config = config_type(
        architectures=[architecture],
        hidden_size=4,
        vocab_size=8,
        expert_dtype="fp4",
    )
    vllm_config = _vllm_config(tmp_path, hf_config)

    with set_current_vllm_config(vllm_config):
        model = builder(vllm_config)

    module_names = {name for name, _ in model.named_modules()}
    assert "model.embed_tokens" in module_names
    assert "lm_head" in module_names
    assert not any(
        marker in name
        for name in module_names
        for marker in ("layers", "norm", "hc_head", "mtp", "moe")
    )


def test_qwen35_builder_reuses_native_multimodal_surface_without_decoder(
    tmp_path: Path,
    single_rank: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hf_config = Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config={
            "hidden_size": 4,
            "vocab_size": 8,
            "num_hidden_layers": 0,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "layer_types": [],
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 1,
            "out_hidden_size": 4,
            "patch_size": 2,
            "spatial_merge_size": 1,
            "temporal_patch_size": 1,
        },
    )
    vllm_config = _vllm_config(tmp_path, hf_config)
    monkeypatch.setattr(
        "vllm.model_executor.models.lwd.qwen3_5.cached_tokenizer_from_config",
        lambda model_config: None,
    )

    with set_current_vllm_config(vllm_config):
        model = build_qwen35_edge_model(vllm_config)

    module_names = {name for name, _ in model.named_modules()}
    assert "visual" in module_names
    assert "language_model.model.embed_tokens" in module_names
    assert "language_model.lm_head" in module_names
    assert not any(
        marker in name
        for name in module_names
        if name.startswith("language_model.")
        for marker in ("layers", "norm", "hc_head", "mtp", "mamba")
    )
    token_ids = torch.tensor([1, 3])
    assert torch.equal(
        model.embed_input_ids(token_ids),
        model.language_model.model.embed_tokens(token_ids),
    )
