# Copyright (c) QuantCo 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from spox._standard import InferenceError
from spox._type_system import Optional, Tensor, Type
from spox._type_system import Sequence as SpoxSequence

if TYPE_CHECKING:
    from spox._var import Var


def split_num_outputs(split: Var | None, num_outputs: int | None) -> int:
    """Number of variadic outputs of a ``Split`` node.

    Split accepts *either* the ``split`` input or the ``num_outputs`` attribute,
    but not both. The number of outputs is ``num_outputs`` if given, otherwise
    the static length of the ``split`` input.

    Raises
    ------
    InferenceError
        If both or neither of ``split`` and ``num_outputs`` are given, or if the
        number of outputs cannot be determined from a ``split`` input with an
        unknown static length.
    """
    if num_outputs is not None:
        if split is not None:
            raise InferenceError(
                "Only one of the 'split' input or the 'num_outputs' attribute "
                "may be given to Split, not both."
            )
        return num_outputs
    if split is None:
        raise InferenceError(
            "Either the 'split' input or the 'num_outputs' attribute must be "
            "given to Split."
        )
    # ``split`` is a 1-D tensor whose length equals the number of outputs.
    # Prefer the static shape and fall back to a propagated constant value.
    shape = split.type.shape if isinstance(split.type, Tensor) else None
    if shape is not None and len(shape) == 1 and isinstance(shape[0], int):
        return shape[0]
    raise InferenceError(
        "failed to determine number of 'Split' outputs. 'split' input must be a 1D tensor with static length. "
    )


def loop_erase_shape_info(typ: Type) -> Type:
    """Erases the shape information for a type, that can exists as a state variable in a Loop"""
    if isinstance(typ, Tensor):
        return Tensor(typ.dtype, None)
    elif isinstance(typ, SpoxSequence):
        if not isinstance(typ.elem_type, Tensor):
            raise InferenceError(
                f"Type {typ} not allowed for state variables in Loop operator, sequence element can only be a tensor"
            )
        return SpoxSequence(loop_erase_shape_info(typ.elem_type))
    elif isinstance(typ, Optional):
        if isinstance(typ.elem_type, Optional):
            raise InferenceError(
                f"Type {typ} not allowed for state variables in Loop operator, optionals of optionals are not allowed"
            )
        return Optional(loop_erase_shape_info(typ.elem_type))
    raise InferenceError(
        f"Type {typ} not allowed for state variables in Loop operator."
    )


def scan_body_argument_types(
    initial_state_and_scan_inputs: Sequence[Var],
    num_scan_inputs: int,
    scan_input_axes: Iterable[int] | None,
) -> list[Tensor]:
    """Input types of the body graph of a Scan node.

    Parameters
    ----------
    initial_state_and_scan_inputs
        Initial values of the N state variables followed by the M scan inputs.
    num_scan_inputs
        Number of scan inputs M.
    scan_input_axes
        Scanned axis of each scan input. Negative axes count from the back.
        Defaults to axis 0 for every scan input.

    Returns
    -------
    list[Tensor]
        One type per entry of ``initial_state_and_scan_inputs``, in the
        same order: the type of each state variable unchanged, and the type
        of each scan input with its scanned axis removed.
    """
    num_states = len(initial_state_and_scan_inputs) - num_scan_inputs
    if num_states < 0:
        raise InferenceError(
            f"number of given 'initial_state_and_scan_inputs' "
            f"(`{len(initial_state_and_scan_inputs)}`) is less than "
            f"'num_scan_inputs' (`{num_scan_inputs}`)"
        )
    states = initial_state_and_scan_inputs[:num_states]
    scan_inputs = initial_state_and_scan_inputs[num_states:]
    axes = [0] * num_scan_inputs if scan_input_axes is None else list(scan_input_axes)
    if len(axes) != num_scan_inputs:
        raise InferenceError(
            f"number of 'scan_input_axes' (`{len(axes)}`) does not match "
            f"'num_scan_inputs' (`{num_scan_inputs}`)"
        )

    arg_types = [var.unwrap_tensor() for var in states]
    for var, axis in zip(scan_inputs, axes):
        typ = var.unwrap_tensor()
        shape = typ.shape
        if shape is not None:
            rank = len(shape)
            if not -rank <= axis < rank:
                raise InferenceError(
                    f"'scan_input_axes' entry `{axis}` is out of range for "
                    f"scan input of rank `{rank}`"
                )
            dims = list(shape)
            del dims[axis]
            shape = tuple(dims)
        arg_types.append(Tensor(typ.dtype, shape))
    return arg_types
