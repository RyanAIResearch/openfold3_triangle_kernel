# SPDX-License-Identifier: Apache-2.0

"""Shared activation-checkpoint first-forward detection and placeholder helpers.

Both Triangle Attention and Triangle Multiplication skip materializing
backward-only state during the initial forward pass of a non-reentrant
activation checkpoint (``torch.utils.checkpoint(use_reentrant=False)``), where
PyTorch's saved-tensors pack hook records only tensor metadata and discards
storage until recomputation runs.
"""

from __future__ import annotations

import types
from typing import Any

import torch

_PLACEHOLDER_SCALARS: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _nested_function_code(function: Any, name: str) -> types.CodeType | None:
    """Return the code object of the nested function ``name`` in ``function``."""
    for constant in getattr(getattr(function, "__code__", None), "co_consts", ()):
        if isinstance(constant, types.CodeType) and constant.co_name == name:
            return constant
    return None


def _checkpoint_first_forward_pack_code() -> types.CodeType | None:
    """Code object of ``torch.utils.checkpoint``'s non-reentrant first-forward hook.

    In PyTorch 2.10+, ``_checkpoint_hook.__init__`` defines ``pack_hook``, which
    returns an empty ``_Holder`` and records only shape, dtype, and device
    metadata while dropping the tensor itself. Recomputation packs under
    ``_recomputation_hook`` (a distinct code object) and retains the recomputed
    tensors. If PyTorch's internal layout changes, this returns ``None`` and
    callers fall back safely to computing and saving full backward state.
    """
    try:
        from torch.utils import checkpoint as torch_checkpoint

        return _nested_function_code(
            torch_checkpoint._checkpoint_hook.__init__, "pack_hook"
        )
    except (ImportError, AttributeError):
        return None


_CHECKPOINT_FIRST_FORWARD_PACK_CODE = _checkpoint_first_forward_pack_code()
_TOP_SAVED_TENSORS_DEFAULT_HOOKS = getattr(
    torch._C._autograd, "_top_saved_tensors_default_hooks", None
)
_LEN_TORCH_DISPATCH_STACK = getattr(torch._C, "_len_torch_dispatch_stack", None)


def in_nonreentrant_checkpoint_first_forward(
    *, allow_dispatch_modes: bool = True
) -> bool:
    """Whether tensors saved now go to a non-reentrant checkpoint's first forward.

    Parameters
    ----------
    allow_dispatch_modes:
        When ``False``, returns ``False`` whenever any ``TorchDispatchMode`` is
        active on the dispatch stack. Custom ops registered through
        ``torch.library.custom_op`` are intercepted by Selective Activation
        Checkpointing (SAC) ``_CachingTorchDispatchMode`` policies; disabling
        the first-forward shortcut under dispatch modes ensures SAC policies
        that cache the operator's outputs always receive materialized backward
        state.
    """
    if (
        torch.compiler.is_compiling()
        or _CHECKPOINT_FIRST_FORWARD_PACK_CODE is None
        or _TOP_SAVED_TENSORS_DEFAULT_HOOKS is None
    ):
        return False
    if (
        not allow_dispatch_modes
        and _LEN_TORCH_DISPATCH_STACK is not None
        and _LEN_TORCH_DISPATCH_STACK() > 0
    ):
        return False
    top_hooks = _TOP_SAVED_TENSORS_DEFAULT_HOOKS(False)
    if not top_hooks:
        return False
    return (
        getattr(top_hooks[0], "__code__", None) is _CHECKPOINT_FIRST_FORWARD_PACK_CODE
    )


def checkpoint_placeholder(
    reference: torch.Tensor, shape: tuple[int, ...]
) -> torch.Tensor:
    """Return a storage-free zero-stride placeholder matching ``shape``.

    Non-reentrant checkpointing verifies that initial forward and recomputation
    save the same number of tensors with matching shape, dtype, and device. A
    zero-stride view of a cached 0-D scalar satisfies that metadata check with
    zero per-call allocation while remaining non-contiguous so any accidental
    backward unpack fails closed at contiguity validation.
    """
    key = (reference.device, reference.dtype)
    scalar = _PLACEHOLDER_SCALARS.get(key)
    if scalar is None:
        scalar = torch.empty((), device=reference.device, dtype=reference.dtype)
        _PLACEHOLDER_SCALARS[key] = scalar
    return scalar.expand(shape)
