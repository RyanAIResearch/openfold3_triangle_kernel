# SPDX-License-Identifier: Apache-2.0

"""TurboPairFormer Triangle Attention facade — deterministic production path.

Online-softmax forward plus a single-reconstruction backward: each probability
tile is reconstructed once and reused for dQ, dK, dV, and dBias, with fixed
reductions and no floating-point atomics. Sequence length, head count, and batch
prefix are runtime dimensions; D is selected from the compiled Hopper
specializations. By default, the forward saves an output rounding residual
that backward uses to correct delta; calls whose backward can never read that
residual skip storing it (see "Output rounding residual" below). It is bitwise
reproducible against itself, but intentionally does not claim bitwise
alignment with the stock PyTorch floating-point path.

Contract: q is RAW (unscaled); the kernels apply 1/sqrt(D) internally.
The public wrapper validates inputs, pads supported dimensions, calls
autograd, then removes padding. Q/K/V use [*, O, H, N, D]; the forward kernel
writes [*, O, N, H, D] directly, and the wrapper returns it contiguously.
Here * is the batch prefix, O the outer index, H the attention heads, N the
query/key sequence, and D the channels per head.

The kernels read Q/K/V in either of two storage orders: contiguous
[*, O, H, N, D], or the projection layout [*, O, N, H, D] viewed as
[*, O, H, N, D] (what attention modules produce with ``transpose(-2, -3)``).
The second order is passed through without a copy, and backward writes
dQ/dK/dV in the same order, so the projection's backward needs no copy
either. Any other strides are copied once into the contiguous order.

Reading order: start at ``turbopairformer_triangle_attention`` for preparation
and output layout, then ``_TurboPairFormerTriangleAttention`` for the tensors
saved between forward and backward.
"""

from __future__ import annotations

import types
from typing import Any

import torch

from openfold3.core.utils.distributed_contract import (
    turbopairformer_distributed_execution_flag,
    validate_turbopairformer_attention_policy,
)

_PAD_HEAD_LANES = (16, 32, 64)  # Compiled storage widths; public D <= 64.
_CAPABILITY_CACHE: dict = {}
_MAX_GRID_X = 2_147_483_647
_MAX_GRID_YZ = 65_535
_SMALLEST_QUERY_BLOCK = 32
# LCM of every kernel tile axis (forward 64x64 blocks, dK/dV 64-key blocks,
# dQ/dBias 32-row query blocks and 4-outer leaves): padded sequences hit
# the exact-tiles lanes in all three kernels.
_PAD_QUANTUM = 64
_MAX_BROADCAST_PREFIX_RANK = 16

_FORWARD: Any = None
_DELTA: Any = None
_INVOCATIONS = 0
# Support verdicts depend on shape, dtype, device, and requires_grad.
# Strides are not part of this key: the facade copies unsupported strides.
_SUPPORT_CACHE: dict = {}
_SUPPORT_CACHE_LIMIT = 4096


def invocation_count() -> int:
    """Number of TurboPairFormer facade calls (routing regression lock)."""
    return _INVOCATIONS


def _forward_extension() -> Any:
    """Load the forward extension on first use and retain the module."""
    global _FORWARD
    if _FORWARD is None:
        from openfold3.core.kernels.turbopairformer.turbopairformer_triangle_forward import (  # noqa: E501
            load_extension,
        )

        _FORWARD = load_extension()
    return _FORWARD


def _delta_extension() -> Any:
    """Load the delta extension when backward first needs it."""
    global _DELTA
    if _DELTA is None:
        from openfold3.core.kernels.turbopairformer.turbopairformer_triangle_delta import (  # noqa: E501
            load_extension,
        )

        _DELTA = load_extension()
    return _DELTA


def is_turbopairformer_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    res_mask: torch.Tensor,
    pair_bias: torch.Tensor,
) -> tuple[bool, str]:
    """Return a cached support verdict without reading tensor values.

    Unsupported cases return ``(False, reason)``; the public wrapper converts
    that verdict into an exception before preparing or launching the kernels.
    """

    try:
        key = (torch.is_grad_enabled(),) + tuple(
            (tuple(tensor.shape), tensor.dtype, tensor.device, tensor.requires_grad)
            for tensor in (q, k, v, res_mask, pair_bias)
        )
    except AttributeError:
        key = None
    if key is not None:
        cached = _SUPPORT_CACHE.get(key)
        if cached is not None:
            return cached
    verdict = _is_turbopairformer_supported_uncached(q, k, v, res_mask, pair_bias)
    if key is not None:
        if len(_SUPPORT_CACHE) >= _SUPPORT_CACHE_LIMIT:
            _SUPPORT_CACHE.clear()
        _SUPPORT_CACHE[key] = verdict
    return verdict


def _is_turbopairformer_supported_uncached(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    res_mask: torch.Tensor,
    pair_bias: torch.Tensor,
) -> tuple[bool, str]:
    """Check hardware, dimensions, dtypes, and broadcasting in that order."""

    # Check tensor metadata and the Hopper device before interpreting shapes.
    named_inputs = {
        "q": q,
        "k": k,
        "v": v,
        "res_mask": res_mask,
        "pair_bias": pair_bias,
    }
    if any(not isinstance(tensor, torch.Tensor) for tensor in named_inputs.values()):
        return False, "all inputs must be torch.Tensor instances"
    if q.dtype == torch.float32:
        # Native inference has its own broadcast/layout and launch contract;
        # do not apply the BF16 training kernel's exact-tail/grid restrictions.
        from openfold3.core.kernels.turbopairformer import (
            turbopairformer_attention_fp32 as native_fp32,
        )

        return native_fp32.is_attention_fp32_supported(q, k, v, res_mask, pair_bias)
    if not q.is_cuda:
        return False, "q/k/v, res_mask, and pair_bias must be CUDA tensors"
    capability = _CAPABILITY_CACHE.get(q.device.index)
    if capability is None:
        capability = torch.cuda.get_device_capability(q.device)
        _CAPABILITY_CACHE[q.device.index] = capability
    if capability != (9, 0):
        return False, "TurboPairFormer Triangle Attention requires Hopper sm_90a"
    if q.ndim < 5:
        return False, "q must have shape [*B,O,H,N,D]"
    # Flatten the batch prefix only for launch-bound checks; O and N may differ.
    prefix = tuple(q.shape[:-4])
    outer, heads, sequence, head_dim = q.shape[-4:]
    if not prefix or any(dimension <= 0 for dimension in prefix):
        return False, "requires a positive batch prefix"
    batch = 1
    for dimension in prefix:
        batch *= int(dimension)
    if outer <= 0 or sequence <= 0:
        return False, "requires positive outer and key sequence dimensions"
    query_blocks = (int(sequence) + _SMALLEST_QUERY_BLOCK - 1) // (
        _SMALLEST_QUERY_BLOCK
    )
    if query_blocks > _MAX_GRID_YZ:
        return False, "sequence requires too many CUDA query blocks"
    if heads > _MAX_GRID_YZ:
        return False, "head count exceeds Hopper CUDA grid-y limit (65535)"
    if batch * sequence > _MAX_GRID_X or batch * outer > _MAX_GRID_X:
        return False, "flattened batch*outer/sequence exceeds CUDA grid-x limit"
    if heads < 1 or head_dim < 1 or head_dim > _PAD_HEAD_LANES[-1]:
        return False, "requires H>=1 and D<=64 (pads to lanes {16,32,64})"
    # Q/K/V share a shape; mask and bias have distinct broadcastable layouts.
    for name, tensor in {"k": k, "v": v}.items():
        if tensor.shape != q.shape:
            return False, f"{name} shape must match q"
    if any(tensor.dtype != torch.bfloat16 for tensor in (q, k, v)):
        return False, "q/k/v must be BF16"
    if res_mask.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False, "res_mask must be a floating additive mask"
    if tuple(res_mask.shape[-4:]) != (outer, 1, 1, sequence):
        return False, "res_mask tail must be (N,1,1,N)"
    if tuple(pair_bias.shape[-4:]) != (1, heads, sequence, sequence):
        return False, "pair_bias tail must be (1,H,N,N)"
    if pair_bias.dtype not in (torch.bfloat16, torch.float32):
        return False, "pair_bias must be BF16 or FP32"
    devices = {tensor.device for tensor in (q, k, v, res_mask, pair_bias)}
    if len(devices) != 1:
        return False, "q/k/v, res_mask, and pair_bias must share one device"
    for name, tensor in {"res_mask": res_mask, "pair_bias": pair_bias}.items():
        try:
            broadcast_prefix = torch.broadcast_shapes(prefix, tuple(tensor.shape[:-4]))
        except RuntimeError:
            return False, f"{name} prefix is not broadcastable to q prefix"
        if tuple(broadcast_prefix) != prefix:
            return False, f"{name} prefix must broadcast exactly to q prefix"
    bias_prefix = tuple(pair_bias.shape[:-4])
    aligned_bias_prefix = (1,) * (len(prefix) - len(bias_prefix)) + bias_prefix
    bias_requires_broadcast = any(
        source != target
        for source, target in zip(aligned_bias_prefix, prefix, strict=True)
    )
    if bias_requires_broadcast and len(prefix) > _MAX_BROADCAST_PREFIX_RANK:
        return (
            False,
            "pair_bias broadcast supports at most 16 target-prefix dimensions",
        )
    if res_mask.requires_grad:
        return False, "res_mask must not require gradients"
    return True, "supported"


# -----------------------------------------------------------------------------
# Output rounding residual: which calls store it
#
# With OPENFOLD3_SR_SHADOW=1 (the default) the forward can also store a BF16
# residual, BF16(fp32_output - float(bf16_output)), that backward adds to the
# output when it forms delta. Backward is the only reader: the residual is the
# eighth tensor saved for backward, and only
# turbopairformer_triangle_delta_shadow_out reads it. The public wrapper
# therefore picks one of three modes per call:
#
#   _RESIDUAL_COMPUTE                 store and save the residual (default).
#   _RESIDUAL_UNUSED                  autograd records no backward node for
#                                     this call, so no backward can run.
#   _RESIDUAL_CHECKPOINT_PLACEHOLDER  first forward of a non-reentrant
#                                     activation checkpoint: save a storage-free
#                                     placeholder; the recomputation that
#                                     precedes backward stores the real one.
#
# Skipping the store changes no output or LSE bit. Both extension entry points
# run the same forward kernel; the residual pointer is a runtime argument that
# only enables the residual store, and output and LSE go through the same
# arithmetic and the same round-to-nearest BF16 conversion either way
# (confirmed bitwise on H100, including NaN and infinity inputs).
# -----------------------------------------------------------------------------
_RESIDUAL_COMPUTE = "compute"
_RESIDUAL_UNUSED = "unused"
_RESIDUAL_CHECKPOINT_PLACEHOLDER = "checkpoint_placeholder"
# One 0-d tensor per (device, dtype); every placeholder is a view of it.
_RESIDUAL_PLACEHOLDER_SCALARS: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _autograd_will_record(*tensor_inputs: torch.Tensor) -> bool:
    """Whether ``autograd.Function.apply`` will record a backward node.

    This is apply's own test: it creates a node, and keeps the tensors that
    forward saves, only when grad mode is on and at least one tensor input
    requires grad. Otherwise the saved tensors are released when forward
    returns and backward never runs, so a residual would never be read. This
    covers the no-grad recycling passes, ``inference_mode``, frozen inputs, and
    the first forward of a reentrant checkpoint, which runs under ``no_grad``
    (its recomputation runs with grad enabled and stores the residual).
    """
    return torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in tensor_inputs
    )


def _nested_function_code(function: Any, name: str) -> types.CodeType | None:
    """Return the code object of the function ``name`` defined in ``function``."""
    for constant in getattr(getattr(function, "__code__", None), "co_consts", ()):
        if isinstance(constant, types.CodeType) and constant.co_name == name:
            return constant
    return None


def _checkpoint_first_forward_pack_code() -> types.CodeType | None:
    """Code of the pack hook that torch.utils.checkpoint uses in a first forward.

    In torch 2.10 and 2.12, ``_checkpoint_hook.__init__`` defines ``pack_hook``.
    It returns an empty ``_Holder`` and records only the tensor's shape, dtype
    and device; the tensor itself is dropped. Recomputation packs with
    ``_recomputation_hook``, a different code object, which keeps the tensor.
    If torch's layout differs, this returns None, and then every call inside a
    checkpoint stores its residual.
    """
    try:
        from torch.utils import checkpoint as torch_checkpoint

        return _nested_function_code(
            torch_checkpoint._checkpoint_hook.__init__, "pack_hook"
        )
    except (ImportError, AttributeError):
        return None


_CHECKPOINT_FIRST_FORWARD_PACK_CODE = _checkpoint_first_forward_pack_code()
# Returns the innermost (pack_hook, unpack_hook) pair of the default
# saved-tensors hook stack, or None when no hook is active.
_TOP_SAVED_TENSORS_DEFAULT_HOOKS = getattr(
    torch._C._autograd, "_top_saved_tensors_default_hooks", None
)


def _in_nonreentrant_checkpoint_first_forward() -> bool:
    """Whether tensors saved now go to a non-reentrant checkpoint's first forward.

    ``torch.utils.checkpoint(use_reentrant=False)`` runs the first forward
    under a saved-tensors pack hook that keeps only metadata. When backward
    first unpacks one of those saved tensors, torch reruns the checkpointed
    function with grad enabled under a different pack hook, which keeps the
    recomputed tensors by save order; backward then runs with the first
    forward's ``ctx`` and the recomputed tensors. A residual stored in the
    first forward is therefore never read: backward reads the one stored during
    recomputation.

    The check reads the hook that autograd's SavedVariable will apply to this
    call's saved tensors (the top of the default hook stack, with
    ``ignore_is_tracing=False``) and compares its pack function with torch's
    first-forward pack hook by code object identity. Recomputation,
    ``save_on_cpu`` and any other saved-tensors hook do not match, so they keep
    the residual. The first forward of a reentrant checkpoint runs under
    ``no_grad`` and is covered by ``_autograd_will_record`` instead.
    """
    if (
        _CHECKPOINT_FIRST_FORWARD_PACK_CODE is None
        or _TOP_SAVED_TENSORS_DEFAULT_HOOKS is None
    ):
        return False
    top_hooks = _TOP_SAVED_TENSORS_DEFAULT_HOOKS(False)
    if not top_hooks:
        return False
    # top_hooks is (pack_hook, unpack_hook); compare the pack hook's code.
    return (
        getattr(top_hooks[0], "__code__", None) is _CHECKPOINT_FIRST_FORWARD_PACK_CODE
    )


def _residual_placeholder(output: torch.Tensor) -> torch.Tensor:
    """Storage-free stand-in for the residual in a checkpoint first forward.

    The eighth saved slot must stay. Recomputation fills the first forward's
    saved slots in save order, and the checkpoint checks that both passes
    saved the same number of tensors and, by default, the same shape, dtype
    and device for each; ``ctx.has_shadow``, set in the first forward, selects
    the residual delta path in backward. The placeholder has the residual's
    shape, dtype and device but is a zero-stride view of one cached 0-d tensor,
    so it allocates nothing per call. It is not contiguous: if a wrong detection
    ever let backward unpack it, turbopairformer_triangle_delta_shadow_out's
    contiguity check would raise instead of returning wrong gradients.
    """
    key = (output.device, output.dtype)
    scalar = _RESIDUAL_PLACEHOLDER_SCALARS.get(key)
    if scalar is None:
        scalar = torch.empty((), device=output.device, dtype=output.dtype)
        _RESIDUAL_PLACEHOLDER_SCALARS[key] = scalar
    return scalar.expand(output.shape)


class _TurboPairFormerTriangleAttention(torch.autograd.Function):
    """Run the CUDA kernels and own the saved state for their backward pass.

    Kernel inputs have flattened batches and padded storage. Q/K/V share one
    of the two storage orders the kernels read; dQ/dK/dV come back in it.
    ``expanded_bias`` is detached; ``source_bias`` keeps the autograd edge and
    unexpanded bias shape, after any dtype conversion or sequence padding.
    ``residual_mode`` is one of the ``_RESIDUAL_*`` modes above.
    """

    @staticmethod
    def forward(  # noqa: D102
        ctx,
        q,
        k,
        v,
        mask,
        expanded_bias,
        source_bias,
        target_prefix,
        bias_prefix,
        residual_mode=_RESIDUAL_COMPUTE,
    ):
        with torch.cuda.device(q.device):
            sequence = q.shape[-2]
            # The kernel writes the PUBLIC [B, O, N, H, D] layout directly;
            # no transpose/contiguous pass on either side of autograd.
            output = torch.empty(
                (q.shape[0], q.shape[1], q.shape[3], q.shape[2], q.shape[4]),
                device=q.device,
                dtype=q.dtype,
            )
            logsumexp = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
            shadow_residual = None
            if turbopairformer_distributed_execution_flag("OPENFOLD3_SR_SHADOW"):
                if residual_mode == _RESIDUAL_COMPUTE:
                    # Save the output's rounding residual in BF16. Backward uses
                    # it alongside output and d_output when calculating delta.
                    shadow_residual = torch.empty_like(output)
                    _forward_extension().turbopairformer_triangle_forward_shadow_out(
                        q, k, v, mask, expanded_bias, output, logsumexp, shadow_residual
                    )
                else:
                    # No backward reads this call's residual, so launch the
                    # same kernel without the residual store. Output and LSE
                    # bits are the same as with the store.
                    _forward_extension().turbopairformer_triangle_forward_out(
                        q, k, v, mask, expanded_bias, output, logsumexp
                    )
                    if residual_mode == _RESIDUAL_CHECKPOINT_PLACEHOLDER:
                        # Hold the eighth saved slot for the residual that
                        # checkpoint recomputation stores before backward.
                        shadow_residual = _residual_placeholder(output)
            else:
                _forward_extension().turbopairformer_triangle_forward_out(
                    q, k, v, mask, expanded_bias, output, logsumexp
                )
        if shadow_residual is None:
            ctx.save_for_backward(q, k, v, mask, expanded_bias, output, logsumexp)
        else:
            ctx.save_for_backward(
                q, k, v, mask, expanded_bias, output, logsumexp, shadow_residual
            )
        ctx.has_shadow = shadow_residual is not None
        # The saved shadow fixes the delta path for this autograd context;
        # backward never rereads the environment to choose numerical behavior.
        # A checkpoint placeholder keeps has_shadow True: non-reentrant
        # checkpointing runs backward with this ctx and the recomputed saved
        # tensors, whose eighth entry is the real residual.
        ctx.sequence = int(sequence)
        ctx.target_prefix = tuple(int(value) for value in target_prefix)
        ctx.bias_prefix = tuple(int(value) for value in bias_prefix)
        ctx.bias_shape = tuple(source_bias.shape)
        return output

    @staticmethod
    def backward(ctx, d_output):  # noqa: D102
        # Import backward helpers when backward is first needed. These local
        # imports reuse Python's module cache; their CUDA extensions load on
        # the first kernel call.
        from openfold3.core.kernels.turbopairformer.turbopairformer_triangle_dq_dbias import (  # noqa: E501
            turbopairformer_reduce_broadcast_dbias,
            turbopairformer_triangle_sr_backward,
        )

        saved_tensors = ctx.saved_tensors
        q, k, v, mask, expanded_bias, output, logsumexp = saved_tensors[:7]
        shadow_residual = (
            saved_tensors[7] if getattr(ctx, "has_shadow", False) else None
        )
        with torch.cuda.device(q.device):
            # First form delta, the per-query reduction of d_output * output.
            # The optional residual corrects for the rounded BF16 output.
            d_output = d_output.contiguous()
            delta = torch.empty_like(logsumexp)
            if shadow_residual is not None:
                _delta_extension().turbopairformer_triangle_delta_shadow_out(
                    d_output, output, shadow_residual, delta
                )
            else:
                _delta_extension().turbopairformer_triangle_delta_out(
                    d_output, output, delta
                )
            # One reconstruction of each P/dS tile supplies all four
            # gradients. Shadow changes delta accuracy, not reconstruction count.
            d_q, d_k, d_v, per_batch_dbias = turbopairformer_triangle_sr_backward(
                q, k, v, d_output, logsumexp, delta, mask, expanded_bias
            )
            if ctx.bias_prefix == ctx.target_prefix:
                # No batch-prefix reduction is needed when bias was not
                # broadcast. Both branches return its BF16 source shape.
                d_bias = per_batch_dbias.reshape(ctx.bias_shape).to(
                    dtype=torch.bfloat16
                )
            else:
                d_bias = turbopairformer_reduce_broadcast_dbias(
                    per_batch_dbias,
                    target_prefix=ctx.target_prefix,
                    bias_prefix=ctx.bias_prefix,
                )
            if tuple(d_bias.shape) != ctx.bias_shape:
                raise RuntimeError("fixed dBias reduction returned the wrong shape")
        # The last None is for residual_mode (a str, which has no gradient).
        return d_q, d_k, d_v, None, None, d_bias, None, None, None


def _qkv_storage_order(tensor: torch.Tensor) -> str | None:
    """Name the kernel-readable storage order of a [B, O, H, N, D] tensor.

    ``"head_major"`` is contiguous [B, O, H, N, D]. ``"sequence_major"`` is a
    contiguous [B, O, N, H, D] tensor viewed as [B, O, H, N, D], which is the
    transposed projection output. Both orders require the 16-byte-aligned base
    address expected by TMA tile loads and vector copies. With H == 1 or N == 1
    both orders describe the same memory and the tensor reports ``"head_major"``.
    Returns ``None`` for any other strides or unaligned storage, so the caller
    materializes a fresh aligned contiguous copy.
    """

    if tensor.data_ptr() % 16 != 0:
        return None
    if tensor.is_contiguous():
        return "head_major"
    if tensor.transpose(-2, -3).is_contiguous():
        return "sequence_major"
    return None


def turbopairformer_triangle_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    res_mask: torch.Tensor,
    pair_bias: torch.Tensor,
) -> torch.Tensor:
    """Validate, prepare, and run Triangle Attention, then remove padding.

    Q/K/V have shape ``[*, O, H, N, D]`` with unscaled Q; output has shape
    ``[*, O, N, H, D]``. Backward reconstructs each probability tile once for
    all four gradients. The mask is additive and must not require gradients.
    """

    # 1. Validate before allocating padded or copied inputs.
    validate_turbopairformer_attention_policy()
    supported, reason = is_turbopairformer_supported(q, k, v, res_mask, pair_bias)
    if not supported:
        raise ValueError(f"unsupported TurboPairFormer case: {reason}")
    global _INVOCATIONS
    _INVOCATIONS += 1
    if q.dtype == torch.float32:
        # FP32 inference neither rounds Q/K/V/bias to BF16 nor saves the BF16
        # backward residual. The separate implementation preserves FP32 storage
        # and observes the caller's TF32 policy for its cuBLAS products.
        from openfold3.core.kernels.turbopairformer import (
            turbopairformer_attention_fp32 as native_fp32,
        )

        return native_fp32.turbopairformer_attention_fp32(q, k, v, res_mask, pair_bias)
    # 2. Convert bias and pad the head/sequence dimensions used by the kernels.
    # Hopper kernels store the bias tile as BF16. Accept the model's native
    # FP32 pair-bias contract and make the precision boundary explicit here;
    # autograd owns the inverse cast, so an FP32 source receives an FP32
    # gradient.
    if pair_bias.dtype == torch.float32:
        pair_bias = pair_bias.to(torch.bfloat16)
    batch_prefix = q.shape[:-4]
    outer = int(q.shape[-4])
    sequence = int(q.shape[-2])
    head_dim = int(q.shape[-1])

    # Head dimensions divisible by 8 run without tensor-level padding; the
    # kernels zero-extend them to a compiled storage lane during staging.
    # Other dimensions are zero-padded to the next multiple of 8, with Q
    # rescaled to preserve the intended softmax scale in exact arithmetic.
    # That BF16 rescaling can introduce rounding. Autograd tracks the
    # rescaling, padding and output slicing.
    # Only sequence is padded to a multiple of 64 below; outer is unchanged.
    # Padded keys receive -inf mask values and padded output rows are removed.
    if head_dim % 8 == 0:
        padded_head_dim = head_dim
    else:
        padded_head_dim = head_dim + (-head_dim) % 8
    head_padding = padded_head_dim - head_dim
    if head_padding:
        # Compensate for the kernel's 1/sqrt(padded_head_dim) scale to preserve
        # 1/sqrt(head_dim) in exact arithmetic, before BF16 rounding of Q.
        q = q * float(padded_head_dim / head_dim) ** 0.5
        q = torch.nn.functional.pad(q, (0, head_padding))
        k = torch.nn.functional.pad(k, (0, head_padding))
        v = torch.nn.functional.pad(v, (0, head_padding))
    # outer is a pure plane count for every kernel (decoupled from the key
    # sequence); only the key/query sequence needs tile-quantum padding.
    sequence_padding = (-sequence) % _PAD_QUANTUM
    if sequence_padding:
        pad_qkv = (0, 0, 0, sequence_padding)
        q = torch.nn.functional.pad(q, pad_qkv)
        k = torch.nn.functional.pad(k, pad_qkv)
        v = torch.nn.functional.pad(v, pad_qkv)
        pair_bias = torch.nn.functional.pad(
            pair_bias, (0, sequence_padding, 0, sequence_padding)
        )
        padded_sequence = sequence + sequence_padding
        padded_mask = res_mask.new_full(
            tuple(res_mask.shape[:-4]) + (outer, 1, 1, padded_sequence), float("-inf")
        )
        padded_mask[..., :outer, :, :, :sequence] = res_mask
        res_mask = padded_mask

    # 3. Flatten the batch prefix and keep Q/K/V in a storage order the
    # kernels read directly. Reshaping only merges the batch prefix, so it
    # stays a view for both supported orders.
    kernel_tail_shape = tuple(q.shape[-4:])
    batch = 1
    for batch_dimension in batch_prefix:
        batch *= int(batch_dimension)
    q_flat, k_flat, v_flat = (
        tensor.reshape((batch,) + kernel_tail_shape) for tensor in (q, k, v)
    )
    storage_orders = {_qkv_storage_order(t) for t in (q_flat, k_flat, v_flat)}
    if len(storage_orders) != 1 or None in storage_orders:
        # Mixed, unsupported, or unaligned strides: materialize fresh aligned
        # contiguous storage (contiguous() is a no-op on an unaligned view).
        q_flat, k_flat, v_flat = (
            tensor.clone(memory_format=torch.contiguous_format)
            if tensor.is_contiguous() and tensor.data_ptr() % 16 != 0
            else tensor.contiguous()
            for tensor in (q_flat, k_flat, v_flat)
        )
    # Materialize the mask and bias over the flattened batch prefix.
    mask_flat = (
        res_mask.expand(batch_prefix + tuple(res_mask.shape[-4:]))
        .reshape((batch,) + tuple(res_mask.shape[-4:]))
        .contiguous()
        .float()
    )
    # Detach this expanded copy: custom backward returns the bias gradient
    # through pair_bias below, with the CUDA extension's fixed reduction order.
    bias_flat = (
        pair_bias.expand(batch_prefix + tuple(pair_bias.shape[-4:]))
        .reshape((batch,) + tuple(pair_bias.shape[-4:]))
        .contiguous()
        .detach()
    )
    # Store the output rounding residual only when a backward pass can read
    # it (see "Output rounding residual" above). The choice is made here
    # because autograd.Function.forward always runs with grad mode off; the
    # tensors checked are the tensor arguments passed to apply below.
    residual_mode = _RESIDUAL_COMPUTE
    if not _autograd_will_record(
        q_flat, k_flat, v_flat, mask_flat, bias_flat, pair_bias
    ):
        residual_mode = _RESIDUAL_UNUSED
    elif _in_nonreentrant_checkpoint_first_forward():
        residual_mode = _RESIDUAL_CHECKPOINT_PLACEHOLDER
    # 4. Run custom autograd, then crop padding and restore the batch prefix.
    flat_batch_output = _TurboPairFormerTriangleAttention.apply(
        q_flat,
        k_flat,
        v_flat,
        mask_flat,
        bias_flat,
        pair_bias,
        tuple(batch_prefix),
        tuple(pair_bias.shape[:-4]),
        residual_mode,
    )
    if sequence_padding:
        flat_batch_output = flat_batch_output[:, :, :sequence, :, :]
    if head_padding:
        flat_batch_output = flat_batch_output[..., :head_dim]
    output = (
        flat_batch_output
        if flat_batch_output.is_contiguous()
        else flat_batch_output.contiguous()
    )
    return output.reshape(batch_prefix + output.shape[1:])


__all__ = [
    "invocation_count",
    "is_turbopairformer_supported",
    "turbopairformer_triangle_attention",
]
