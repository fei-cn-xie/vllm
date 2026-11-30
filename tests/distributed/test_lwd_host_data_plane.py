# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-neutral construction of the public LWD host data plane."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.lwd.host.ucx_io import (
    LwdBaseUcxChannelIo,
    LwdBaseUcxChannelIoConfig,
)
from vllm.distributed.lwd.lwd_types import LwdChannelType


class _Transport:
    peer_session = None

    def close(self, timeout: float = 2.0) -> None:
        pass


pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_host_io_accepts_cuda_and_npu(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = object()
    monkeypatch.setattr(
        torch,
        "device",
        lambda value: SimpleNamespace(type=value, index=None),
    )
    monkeypatch.setattr(torch, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        "vllm.distributed.lwd.host.ucx_io.open_transport",
        lambda *args, **kwargs: _Transport(),
    )
    config = LwdBaseUcxChannelIoConfig(
        op="recv",
        device=device,
        up_block_mb=1,
        down_block_mb=1,
        token=1,
    )

    io = LwdBaseUcxChannelIo(LwdChannelType.UP, stream, config)

    assert io._device.type == device
    assert io._device_index == 0
    assert io._stream is stream
    assert io._copy_stream is stream
    io.shutdown()
