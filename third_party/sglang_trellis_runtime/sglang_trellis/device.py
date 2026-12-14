# SPDX-License-Identifier: Apache-2.0
"""Safe GPU capability detection across NVIDIA CUDA and AMD ROCm/HIP.

Critical invariant: PyTorch ROCm on RDNA4 (e.g., RX 9060 XT gfx1200) reports
``torch.cuda.get_device_capability() == (12, 0)``, colliding with NVIDIA Blackwell SM120
(RTX PRO 6000 / RTX 5090). Every NVIDIA-specific path MUST check ``is_cuda_nvidia``
(``torch.version.hip is None``) before inspecting compute capability.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class DeviceInfo:
    kind: str               # "nvidia" | "rocm" | "cpu"
    name: str
    major: int
    minor: int
    arch_tag: str           # e.g., "sm_120", "sm_100", "gfx1200", "cpu"
    total_vram_bytes: int

    @property
    def is_nvidia(self) -> bool:
        return self.kind == "nvidia"

    @property
    def is_rocm(self) -> bool:
        return self.kind == "rocm"

    @property
    def is_sm100_family(self) -> bool:
        return self.is_nvidia and self.major == 10

    @property
    def is_sm120_family(self) -> bool:
        return self.is_nvidia and self.major == 12

    @property
    def supports_bf16(self) -> bool:
        if self.kind == "cpu":
            return True
        if self.is_rocm:
            return True
        return self.major >= 8


def detect_device(device: torch.device | str | int | None = None) -> DeviceInfo:
    """Inspect the active device safely without conflating ROCm gfx1200 with NVIDIA SM120."""
    if not torch.cuda.is_available():
        return DeviceInfo("cpu", "CPU", 0, 0, "cpu", 0)
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return DeviceInfo("cpu", "CPU", 0, 0, "cpu", 0)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    major, minor = int(props.major), int(props.minor)
    is_hip = getattr(torch.version, "hip", None) is not None
    if is_hip:
        gcn = getattr(props, "gcnArchName", f"gfx{major}{minor}0").split(":")[0]
        return DeviceInfo("rocm", props.name, major, minor, gcn, int(props.total_memory))
    return DeviceInfo("nvidia", props.name, major, minor, f"sm_{major}{minor}", int(props.total_memory))
