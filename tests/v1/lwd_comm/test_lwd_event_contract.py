# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guard the device-independent Event construction used by LWD host transfers."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCES = (
    ROOT / "vllm" / "distributed" / "lwd" / "host" / "ucx_io.py",
    ROOT / "vllm" / "v1" / "lwd_comm" / "lwd_pinned_staging.py",
)


@pytest.mark.parametrize("source", SOURCES, ids=lambda path: path.name)
def test_torch_event_uses_current_device_context(source: Path) -> None:
    tree = ast.parse(source.read_text(encoding="utf-8"))
    offenders = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
        and node.func.attr == "Event"
        and any(keyword.arg == "device" for keyword in node.keywords)
    ]
    assert not offenders, (
        f"{source.name} passes device= to torch.Event on lines {offenders}; "
        "TorchNPU 2.10 rejects that keyword. Create the event inside the "
        "already-established device context instead."
    )
