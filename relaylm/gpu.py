"""GPU helpers that don't need a GPU to test."""

from __future__ import annotations


def arch_supported(major: int, minor: int, arch_list: list[str]) -> bool:
    """Can a PyTorch build with these compiled architectures run on an sm_<major><minor> GPU?

    Compiled code (sm_XY) runs on any GPU with the same major version and an equal or
    higher minor version, so sm_60 code runs on a GTX 1080 Ti (sm_61). PTX (compute_XY)
    is compiled at load time for any GPU at or above XY.
    """
    for arch in arch_list:
        kind, _, digits = arch.partition("_")
        if not digits.isdigit():
            continue
        a_major, a_minor = int(digits[:-1]), int(digits[-1])
        if kind == "sm" and a_major == major and a_minor <= minor:
            return True
        if kind == "compute" and (a_major, a_minor) <= (major, minor):
            return True
    return False
