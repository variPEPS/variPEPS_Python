from dataclasses import dataclass
from functools import partial

import h5py

import numpy as np

import jax
import jax.numpy as jnp
from jax import jit

from varipeps import varipeps_config
from varipeps.peps import PEPS_Tensor, PEPS_Unit_Cell
from varipeps.contractions import Definitions, apply_contraction
from .model import Expectation_Model
from .spiral_helpers import apply_unitary

from varipeps.utils.debug_print import debug_print

from typing import Sequence, List, Tuple, Union, Optional


@partial(jit, static_argnums=(3,))
def _two_site_workhorse(
    density_matrix_1: jnp.ndarray,
    density_matrix_2: jnp.ndarray,
    gates: Tuple[jnp.ndarray, ...],
    real_result: bool = False,
) -> List[jnp.ndarray]:
    density_matrix = jnp.tensordot(
        density_matrix_1, density_matrix_2, ((2, 3, 4, 5), (0, 1, 2, 3))
    )

    density_matrix = density_matrix.transpose((0, 2, 1, 3))

    density_matrix = density_matrix.reshape(
        density_matrix.shape[0] * density_matrix.shape[1],
        density_matrix.shape[2] * density_matrix.shape[3],
    )

    norm = jnp.trace(density_matrix)

    if real_result:
        return [
            jnp.real(jnp.tensordot(density_matrix, g, ((0, 1), (1, 0))) / norm)
            for g in gates
        ]
    else:
        return [
            jnp.tensordot(density_matrix, g, ((0, 1), (1, 0))) / norm for g in gates
        ]


def two_site_diagonal_def(
    dm1: str, traced1: str, traced2: str, dm2: str
) -> Tuple[str, Tuple[Tuple[int, ...], ...]]:
    r"""
    Join the four corners of a diagonal 2x2 network into one definition.

    Args:
      dm1 (:obj:`str`):
        Definition of the first corner with open physical legs: first those
        of the ket, then those of the bra, then six environment legs.
      traced1 (:obj:`str`):
        Definition of the corner joined to the last three environment legs of
        ``dm1`` and the first three of ``dm2``.
      traced2 (:obj:`str`):
        Definition of the corner joined to the other environment legs.
      dm2 (:obj:`str`):
        Definition of the second corner with open physical legs, with the
        same order of legs as ``dm1``.
    Returns:
      :obj:`tuple`\ (:obj:`str`, :obj:`tuple`):
        Name of the definition (tensors in the order ``dm1``, ``traced1``,
        ``traced2``, ``dm2``) and its open legs ``(ket1, bra1, ket2, bra2)``.
    """
    n1, n2 = (
        (-min(j for e in getattr(Definitions, d)["ncon_network"] for j in e) - 6) // 2
        for d in (dm1, dm2)
    )
    e1 = tuple(range(-2 * n1 - 1, -2 * n1 - 7, -1))
    e2 = tuple(range(-2 * n2 - 1, -2 * n2 - 7, -1))
    name = Definitions.join_defs(dm1, traced1, (e1[3:], (-1, -2, -3)))
    name = Definitions.join_defs(name, traced2, (e1[:3], (-4, -5, -6)))
    name = Definitions.join_defs(name, dm2, (e1, e2))
    legs = tuple(range(-1, -2 * (n1 + n2) - 1, -1))
    return name, (
        legs[:n1],
        legs[n1 : 2 * n1],
        legs[2 * n1 : 2 * n1 + n2],
        legs[2 * n1 + n2 :],
    )


def gate_factors(
    gate: jnp.ndarray, d: int, rtol: Optional[float] = None
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Operator Schmidt decomposition of a concrete two-site gate. The rank sets
    the shapes of the factors, so the gate must not be traced (inside jit a
    constant gate works) and the decomposition is not differentiated.

    Args:
      gate (:obj:`jax.numpy.ndarray`):
        Gate of shape (d d', d d') with the first site's index first.
      d (:obj:`int`):
        Dimension of the first site.
      rtol (:obj:`float`, optional):
        Singular values below ``rtol`` times the largest are dropped. If None,
        the larger dimension of the (d^2, d'^2) matrix times the machine
        epsilon of the gate's dtype (as :obj:`numpy.linalg.matrix_rank`).
    Returns:
      :obj:`tuple`\ (:obj:`jax.numpy.ndarray`, :obj:`jax.numpy.ndarray`):
        Factors ``left`` (r, d, d) and ``right`` (r, d', d') with
        ``gate[(a, b), (c, e)] = sum_k left[k, a, c] * right[k, b, e]``.
    """
    if isinstance(gate, jax.core.Tracer):
        raise ValueError("Gate factors need a concrete gate, not a traced one.")

    with jax.ensure_compile_time_eval():
        d2 = gate.shape[0] // d
        m = gate.reshape(d, d2, d, d2).transpose(0, 2, 1, 3).reshape(d * d, d2 * d2)
        u, s, vh = jnp.linalg.svd(m, full_matrices=False)
        if rtol is None:
            rtol = max(m.shape) * jnp.finfo(m.dtype).eps
        r = max(1, int(jnp.sum(s > rtol * s[0])))
        return (u[:, :r] * s[:r]).T.reshape(r, d, d), vh[:r].reshape(r, d2, d2)


def two_site_values(
    name: str,
    legs: Tuple[Tuple[int, ...], ...],
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gates: Sequence[Union[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]],
    dims: Tuple[int, int],
    real_result: Optional[bool] = None,
    disable_identity_check: bool = True,
) -> List[jnp.ndarray]:
    """
    Expectation values of two-site gates, each gate and the norm as one
    contraction of a network with open physical legs (sliced by
    :obj:`~varipeps.contractions.apply_contraction` if needed).

    A gate given as factors (see :obj:`gate_factors`) costs about its Schmidt
    rank times the norm, a matrix about the dimension of its first site
    squared times.

    Args:
      name (:obj:`str`):
        Definition of the network.
      legs (:obj:`tuple`):
        Its open legs ``(ket1, bra1, ket2, bra2)``: tuples of the indices of
        the physical legs of the first and the second site.
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays in the order of the definition.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects in the same order.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray` or :obj:`tuple`):
        Gates as matrices (first axis the Hilbert space, second the dual room)
        or as factors ``(left, right)``.
      dims (:obj:`tuple` of :obj:`int`):
        Dimension of each physical leg of the first and the second site.
      real_result (:obj:`bool`, optional):
        Whether to return real expectation values. If None, infer from gate
        Hermiticity.
      disable_identity_check (:obj:`bool`):
        Passed to :obj:`~varipeps.contractions.apply_contraction`.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        List with the calculated expectation values of each gate.
    """
    ket1, bra1, ket2, bra2 = legs
    n1, n2 = len(ket1), len(ket2)
    d1, d2 = dims
    open_legs = tuple(range(-1, -2 * (n1 + n2) - 1, -1))

    def contract(factors, tensors):
        gate_name = f"two_site_gate_{n1}_{n2}_{factors}"
        if not hasattr(Definitions, gate_name):
            Definitions.add_def(
                gate_name,
                (
                    {
                        "tensors": ["left", "right"],
                        "network": [
                            (1,) + open_legs[: 2 * n1],
                            (1,) + open_legs[2 * n1 :],
                        ],
                    }
                    if factors
                    else {"tensors": ["gate"], "network": [open_legs]}
                ),
            )
        joined = Definitions.join_defs(
            name,
            gate_name,
            (
                (bra1 + ket1 + bra2 + ket2) if factors else (bra1 + bra2 + ket1 + ket2),
                open_legs,
            ),
        )
        return apply_contraction(
            joined,
            peps_tensors,
            peps_tensor_objs,
            tensors,
            disable_identity_check=disable_identity_check,
        )

    # The identities of the norm take the network's (real) dtype, so the
    # result keeps the dtype of the old density matrix code
    network_dtype = jnp.result_type(
        *jax.tree_util.tree_leaves((peps_tensors, peps_tensor_objs))
    )
    eye_dtype = jnp.finfo(network_dtype).dtype
    norm = contract(
        True,
        [
            jnp.eye(d1**n1, dtype=eye_dtype).reshape((1,) + (d1,) * (2 * n1)),
            jnp.eye(d2**n2, dtype=eye_dtype).reshape((1,) + (d2,) * (2 * n2)),
        ],
    )

    if real_result is None:
        dim = d1**n1 * d2**n2
        real_result = all(
            jnp.allclose(m, m.T.conj())
            for m in (
                (
                    jnp.einsum(
                        "kac,kbe->abce",
                        g[0].reshape(-1, d1**n1, d1**n1),
                        g[1].reshape(-1, d2**n2, d2**n2),
                    ).reshape(dim, dim)
                    if isinstance(g, tuple)
                    else g.reshape(dim, dim)
                )
                for g in gates
            )
        )

    def value(g):
        if isinstance(g, tuple):
            return contract(
                True,
                [
                    g[0].reshape((-1,) + (d1,) * (2 * n1)),
                    g[1].reshape((-1,) + (d2,) * (2 * n2)),
                ],
            )
        return contract(
            False, [g.reshape((d1,) * n1 + (d2,) * n2 + (d1,) * n1 + (d2,) * n2)]
        )

    # In a real network, a complex gate would make every step complex:
    # contract its real and imaginary parts as real gates instead.
    real_network = not jnp.issubdtype(network_dtype, jnp.complexfloating)
    result = []
    for g in gates:
        if not real_network or not any(
            map(jnp.iscomplexobj, g if isinstance(g, tuple) else (g,))
        ):
            result.append(value(g) / norm)
            continue
        if not isinstance(g, tuple):
            re, im = g.real, g.imag
        elif not jnp.iscomplexobj(g[0]):
            re, im = (g[0], g[1].real), (g[0], g[1].imag)
        elif not jnp.iscomplexobj(g[1]):
            re, im = (g[0].real, g[1]), (g[0].imag, g[1])
        else:  # Re and Im of sum_k L_k R_k, each with twice the rank
            left = jnp.concatenate((g[0].real, g[0].imag))
            re = (left, jnp.concatenate((g[1].real, -g[1].imag)))
            im = (left, jnp.concatenate((g[1].imag, g[1].real)))
        if real_result:  # real rho: Re Tr(rho G) = Tr(rho Re G)
            result.append(value(re) / norm)
        else:
            result.append((value(re) + 1j * value(im)) / norm)

    return [jnp.real(r) for r in result] if real_result else result


def calc_two_sites_horizontal_multiple_gates(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gates: Sequence[jnp.ndarray],
    real_result: Optional[bool] = None,
) -> List[jnp.ndarray]:
    """
    Calculate the two site expectation values for two horizontal ordered PEPS
    tensor and their environment.

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        Sequence with the gates which should be applied to the PEPS tensors.
        Gates are expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room.
      real_result (:obj:`bool`, optional):
        Whether to return real expectation values. If None, infer from gate
        Hermiticity. Pass a static bool when calling under JIT.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        List with the calculated expectation values of each gate.
    """
    density_matrix_1 = apply_contraction(
        "density_matrix_two_sites_left", [peps_tensors[0]], [peps_tensor_objs[0]], []
    )

    density_matrix_2 = apply_contraction(
        "density_matrix_two_sites_right", [peps_tensors[1]], [peps_tensor_objs[1]], []
    )

    if real_result is None:
        real_result = all(jnp.allclose(g, g.T.conj()) for g in gates)

    return _two_site_workhorse(
        density_matrix_1, density_matrix_2, tuple(gates), real_result
    )


def calc_two_sites_horizontal_single_gate(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gate: jnp.ndarray,
) -> jnp.ndarray:
    """
    Calculate the two site expectation value for two horizontal ordered PEPS
    tensor and their environment.

    This function just wraps :obj:`~varipeps.expectation.two_sites.calc_two_sites_horizontal_multiple_gates`.

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        Gate which should be applied to the PEPS tensors.
        The gate is expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        Calculated expectation value of the gate.
    """
    return calc_two_sites_horizontal_multiple_gates(
        peps_tensors, peps_tensor_objs, [gate]
    )[0]


def calc_two_sites_vertical_multiple_gates(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gates: Sequence[jnp.ndarray],
    real_result: Optional[bool] = None,
) -> List[jnp.ndarray]:
    """
    Calculate the two site expectation values for two vertical ordered PEPS
    tensor and their environment.

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        Sequence with the gates which should be applied to the PEPS tensors.
        Gates are expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room.
      real_result (:obj:`bool`, optional):
        Whether to return real expectation values. If None, infer from gate
        Hermiticity. Pass a static bool when calling under JIT.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        List with the calculated expectation values of each gate.
    """
    density_matrix_1 = apply_contraction(
        "density_matrix_two_sites_top", [peps_tensors[0]], [peps_tensor_objs[0]], []
    )

    density_matrix_2 = apply_contraction(
        "density_matrix_two_sites_bottom", [peps_tensors[1]], [peps_tensor_objs[1]], []
    )

    if real_result is None:
        real_result = all(jnp.allclose(g, g.T.conj()) for g in gates)

    return _two_site_workhorse(
        density_matrix_1, density_matrix_2, tuple(gates), real_result
    )


def calc_two_sites_vertical_single_gate(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gate: jnp.ndarray,
) -> jnp.ndarray:
    """
    Calculate the two site expectation value for two vertical ordered PEPS
    tensor and their environment.

    This function just wraps :obj:`~varipeps.expectation.two_sites.calc_two_sites_vertical_multiple_gates`.

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        Gate which should be applied to the PEPS tensors.
        The gate is expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        Calculated expectation value of the gate.
    """
    return calc_two_sites_vertical_multiple_gates(
        peps_tensors, peps_tensor_objs, [gate]
    )[0]


def calc_two_sites_diagonal_top_left_bottom_right_multiple_gates(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gates: Sequence[Union[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]],
    real_result: Optional[bool] = None,
) -> List[jnp.ndarray]:
    """
    Calculate the two site expectation values for two from top left to bottom
    right diagonal ordered PEPS tensor and their environment.

    The order of the PEPS sequence have to be
    [top-left, top-right, bottom-left, bottom-right].

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray` or :obj:`tuple`):
        Sequence with the gates which should be applied to the PEPS tensors.
        Gates are expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room,
        or factors ``(left, right)`` (see :obj:`gate_factors`).
      real_result (:obj:`bool`, optional):
        Whether to return real expectation values. If None, infer from gate
        Hermiticity.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        List with the calculated expectation values of each gate.
    """
    name, legs = two_site_diagonal_def(
        "density_matrix_four_sites_top_left",
        "ctmrg_top_right",
        "ctmrg_bottom_left",
        "density_matrix_four_sites_bottom_right",
    )
    order = (0, 1, 2, 3)

    return two_site_values(
        name,
        legs,
        [peps_tensors[i] for i in order],
        [peps_tensor_objs[i] for i in order],
        gates,
        (peps_tensors[order[0]].shape[2], peps_tensors[order[-1]].shape[2]),
        real_result,
    )


def calc_two_sites_diagonal_top_left_bottom_right_single_gate(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gate: jnp.ndarray,
) -> jnp.ndarray:
    """
    Calculate the two site expectation value for two from top left to bottom
    right diagonal ordered PEPS tensor and their environment.

    The order of the PEPS sequence have to be
    [top-left, top-right, bottom-left, bottom-right].

    This function just wraps
    :obj:`~varipeps.expectation.two_sites.calc_two_sites_diagonal_top_left_bottom_right_multiple_gates`.

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        Gate which should be applied to the PEPS tensors.
        The gate is expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room.
    Returns:
      :obj:`jax.numpy.ndarray`:
        Calculated expectation value of the gate.
    """
    return calc_two_sites_diagonal_top_left_bottom_right_multiple_gates(
        peps_tensors, peps_tensor_objs, (gate,)
    )[0]


def calc_two_sites_diagonal_top_right_bottom_left_multiple_gates(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gates: Sequence[Union[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]],
    real_result: Optional[bool] = None,
) -> List[jnp.ndarray]:
    """
    Calculate the two site expectation values for two from top left to bottom
    right diagonal ordered PEPS tensor and their environment.

    The order of the PEPS sequence have to be
    [top-left, top-right, bottom-left, bottom-right].

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray` or :obj:`tuple`):
        Sequence with the gates which should be applied to the PEPS tensors.
        Gates are expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room,
        or factors ``(left, right)`` (see :obj:`gate_factors`).
      real_result (:obj:`bool`, optional):
        Whether to return real expectation values. If None, infer from gate
        Hermiticity.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        List with the calculated expectation values of each gate.
    """
    name, legs = two_site_diagonal_def(
        "density_matrix_four_sites_top_right",
        "ctmrg_bottom_right",
        "ctmrg_top_left",
        "density_matrix_four_sites_bottom_left",
    )
    order = (1, 3, 0, 2)

    return two_site_values(
        name,
        legs,
        [peps_tensors[i] for i in order],
        [peps_tensor_objs[i] for i in order],
        gates,
        (peps_tensors[order[0]].shape[2], peps_tensors[order[-1]].shape[2]),
        real_result,
    )


def calc_two_sites_diagonal_top_right_bottom_left_single_gate(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gate: jnp.ndarray,
) -> jnp.ndarray:
    """
    Calculate the two site expectation value for two from top right to bottom
    left diagonal ordered PEPS tensor and their environment.

    The order of the PEPS sequence have to be
    [top-left, top-right, bottom-left, bottom-right].

    This function just wraps
    :obj:`~varipeps.expectation.two_sites.calc_two_sites_diagonal_top_right_bottom_left_multiple_gates`.

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        Gate which should be applied to the PEPS tensors.
        The gate is expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room.
    Returns:
      :obj:`jax.numpy.ndarray`:
        Calculated expectation value of the gate.
    """
    return calc_two_sites_diagonal_top_right_bottom_left_multiple_gates(
        peps_tensors, peps_tensor_objs, (gate,)
    )[0]


def calc_two_sites_diagonal_horizontal_rectangle_multiple_gates(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gates: Sequence[Union[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]],
    real_result: Optional[bool] = None,
) -> List[jnp.ndarray]:
    """
    Calculate the two site expectation values for two from top left to the
    bottom right site of in a 2x3 horizontal rectangle ordered PEPS tensors and
    their environment.

    The order of the PEPS sequence have to be
    [top-left, top-middle, top-right, bottom-left, bottom-middle, bottom-right].

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray` or :obj:`tuple`):
        Sequence with the gates which should be applied to the PEPS tensors.
        Gates are expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room,
        or factors ``(left, right)`` (see :obj:`gate_factors`).
      real_result (:obj:`bool`, optional):
        Whether to return real expectation values. If None, infer from gate
        Hermiticity.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        List with the calculated expectation values of each gate.
    """
    name = Definitions.substitute_defs(
        "density_matrix_two_sites_horizontal_rectangle",
        {
            "top_left": "density_matrix_four_sites_top_left",
            "top_right": "ctmrg_top_right",
            "bottom_left": "ctmrg_bottom_left",
            "bottom_right": "density_matrix_four_sites_bottom_right",
        },
    )
    legs = ((-1,), (-3,), (-2,), (-4,))
    order = (1, 4, 0, 2, 3, 5)

    return two_site_values(
        name,
        legs,
        [peps_tensors[i] for i in order],
        [peps_tensor_objs[i] for i in order],
        gates,
        (peps_tensors[0].shape[2], peps_tensors[5].shape[2]),
        real_result,
    )


def calc_two_sites_diagonal_vertical_rectangle_multiple_gates(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    gates: Sequence[Union[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]],
    real_result: Optional[bool] = None,
) -> List[jnp.ndarray]:
    """
    Calculate the two site expectation values for two from top left to the
    bottom right site of in a 3x2 vertical rectangle ordered PEPS tensors and
    their environment.

    The order of the PEPS sequence have to be
    [top-left, top-right, middle-left, middle-right, bottom-left, bottom-right].

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays. Have to be the same objects as the tensor
        attribute of the `peps_tensor_obj` argument.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray` or :obj:`tuple`):
        Sequence with the gates which should be applied to the PEPS tensors.
        Gates are expected to be a matrix with first axis corresponding to
        the Hilbert space and the second axis corresponding to the dual room,
        or factors ``(left, right)`` (see :obj:`gate_factors`).
      real_result (:obj:`bool`, optional):
        Whether to return real expectation values. If None, infer from gate
        Hermiticity.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        List with the calculated expectation values of each gate.
    """
    name = Definitions.substitute_defs(
        "density_matrix_two_sites_vertical_rectangle",
        {
            "top_left": "density_matrix_four_sites_top_left",
            "top_right": "ctmrg_top_right",
            "bottom_left": "ctmrg_bottom_left",
            "bottom_right": "density_matrix_four_sites_bottom_right",
        },
    )
    legs = ((-1,), (-3,), (-2,), (-4,))
    order = (2, 3, 0, 1, 4, 5)

    return two_site_values(
        name,
        legs,
        [peps_tensors[i] for i in order],
        [peps_tensor_objs[i] for i in order],
        gates,
        (peps_tensors[0].shape[2], peps_tensors[5].shape[2]),
        real_result,
    )


@dataclass(eq=False)
class Two_Sites_Expectation_Value(Expectation_Model):
    horizontal_gates: Sequence[jnp.ndarray]
    vertical_gates: Sequence[jnp.ndarray]

    is_spiral_peps: bool = False
    spiral_unitary_operator: Optional[jnp.ndarray] = None

    def __post_init__(self) -> None:
        if isinstance(self.horizontal_gates, jnp.ndarray):
            self.horizontal_gates = (self.horizontal_gates,)

        if isinstance(self.vertical_gates, jnp.ndarray):
            self.vertical_gates = (self.vertical_gates,)

        if (
            len(self.horizontal_gates) > 0
            and len(self.vertical_gates) > 0
            and len(self.horizontal_gates) != len(self.vertical_gates)
        ):
            raise ValueError("Length of horizontal and vertical gates mismatch.")

        if self.is_spiral_peps:
            self._spiral_D, self._spiral_sigma = jnp.linalg.eigh(
                self.spiral_unitary_operator
            )

        self._result_type = (
            jnp.float64
            if all(jnp.allclose(g, g.T.conj()) for g in self.horizontal_gates)
            and all(jnp.allclose(g, g.T.conj()) for g in self.vertical_gates)
            else jnp.complex128
        )

    @partial(
        jit, static_argnums=(0,), static_argnames=("normalize_by_size", "only_unique")
    )
    def __call__(
        self,
        peps_tensors: Sequence[jnp.ndarray],
        unitcell: PEPS_Unit_Cell,
        spiral_vectors: Optional[Union[jnp.ndarray, Sequence[jnp.ndarray]]] = None,
        *,
        normalize_by_size: bool = True,
        only_unique: bool = True,
    ) -> Union[jnp.ndarray, List[jnp.ndarray]]:
        result = [
            jnp.array(0, dtype=self._result_type)
            for _ in range(max(len(self.horizontal_gates), len(self.vertical_gates)))
        ]

        if self.is_spiral_peps:
            if isinstance(spiral_vectors, jnp.ndarray):
                spiral_vectors = (spiral_vectors,)
            working_h_gates = [
                apply_unitary(
                    h,
                    jnp.array((0, 1)),
                    spiral_vectors,
                    self._spiral_D,
                    self._spiral_sigma,
                    int(np.sqrt(h.shape[0])),
                    2,
                    (1,),
                    varipeps_config.spiral_wavevector_type,
                )
                for h in self.horizontal_gates
            ]
            working_v_gates = [
                apply_unitary(
                    v,
                    jnp.array((1, 0)),
                    spiral_vectors,
                    self._spiral_D,
                    self._spiral_sigma,
                    int(np.sqrt(v.shape[0])),
                    2,
                    (1,),
                    varipeps_config.spiral_wavevector_type,
                )
                for v in self.vertical_gates
            ]
        else:
            working_h_gates = self.horizontal_gates
            working_v_gates = self.vertical_gates

        for x, iter_rows in unitcell.iter_all_rows(only_unique=only_unique):
            for y, view in iter_rows:
                if len(self.horizontal_gates) > 0:
                    horizontal_tensors_i = view.get_indices((0, slice(0, 2, None)))
                    horizontal_tensors = [
                        peps_tensors[i] for i in horizontal_tensors_i[0]
                    ]
                    horizontal_tensor_objs = view[0, :2][0]

                    step_result_horizontal = calc_two_sites_horizontal_multiple_gates(
                        horizontal_tensors,
                        horizontal_tensor_objs,
                        working_h_gates,
                        self._result_type == jnp.float64,
                    )

                    for sr_i, sr in enumerate(step_result_horizontal):
                        result[sr_i] += sr

                if len(self.vertical_gates) > 0:
                    vertical_tensors_i = view.get_indices((slice(0, 2, None), 0))
                    vertical_tensors = [
                        peps_tensors[vertical_tensors_i[0][0]],
                        peps_tensors[vertical_tensors_i[1][0]],
                    ]
                    vertical_tensor_objs = [view[0, 0][0][0], view[1, 0][0][0]]

                    step_result_vertical = calc_two_sites_vertical_multiple_gates(
                        vertical_tensors,
                        vertical_tensor_objs,
                        working_v_gates,
                        self._result_type == jnp.float64,
                    )

                    for sr_i, sr in enumerate(step_result_vertical):
                        result[sr_i] += sr

        if normalize_by_size:
            if only_unique:
                size = unitcell.get_len_unique_tensors()
            else:
                size = unitcell.get_size()[0] * unitcell.get_size()[1]
            result = [r / size for r in result]

        if len(result) == 1:
            return result[0]
        else:
            return result

    def save_to_group(self, grp: h5py.Group):
        cls = type(self)
        grp.attrs["class"] = f"{cls.__module__}.{cls.__qualname__}"

        grp_gates = grp.create_group("gates", track_order=True)
        grp_gates.attrs["len"] = max(
            len(self.horizontal_gates), len(self.vertical_gates)
        )
        grp_gates.attrs["len_horizontal"] = len(self.horizontal_gates)
        grp_gates.attrs["len_vertical"] = len(self.vertical_gates)
        for i, h_g in enumerate(self.horizontal_gates):
            grp_gates.create_dataset(
                f"horizontal_gate_{i:d}",
                data=h_g,
                compression="gzip",
                compression_opts=6,
            )
        for i, v_g in enumerate(self.vertical_gates):
            grp_gates.create_dataset(
                f"vertical_gate_{i:d}", data=v_g, compression="gzip", compression_opts=6
            )

        grp.attrs["is_spiral_peps"] = self.is_spiral_peps

        if self.is_spiral_peps:
            grp.create_dataset(
                "spiral_unitary_operator",
                data=self.spiral_unitary_operator,
                compression="gzip",
                compression_opts=6,
            )

    @classmethod
    def load_from_group(cls, grp: h5py.Group):
        if not grp.attrs["class"] == f"{cls.__module__}.{cls.__qualname__}":
            raise ValueError(
                "The HDF5 group suggests that this is not the right class to load data from it."
            )

        grp_gates = grp["gates"]
        horizontal_gates = tuple(
            jnp.asarray(grp_gates[f"horizontal_gate_{i:d}"])
            for i in range(
                grp_gates.attrs.get("len_horizontal", grp_gates.attrs["len"])
            )
        )
        vertical_gates = tuple(
            jnp.asarray(grp_gates[f"vertical_gate_{i:d}"])
            for i in range(grp_gates.attrs.get("len_vertical", grp_gates.attrs["len"]))
        )

        is_spiral_peps = grp.attrs["is_spiral_peps"]

        if is_spiral_peps:
            spiral_unitary_operator = jnp.asarray(grp["spiral_unitary_operator"])
        else:
            spiral_unitary_operator = None

        return cls(
            horizontal_gates=horizontal_gates,
            vertical_gates=vertical_gates,
            is_spiral_peps=is_spiral_peps,
            spiral_unitary_operator=spiral_unitary_operator,
        )
