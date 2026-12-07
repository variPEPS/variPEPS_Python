import dataclasses

import jax.numpy as jnp

from varipeps.peps import PEPS_Tensor
from varipeps.contractions import apply_contraction, Definitions

from .physical_indices import build_physical_contraction_indices
from .two_sites import two_site_diagonal_def, two_site_values

from typing import List, Optional, Sequence, Tuple


def _split_physical_legs(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    real_physical_dimension: int,
    num_coarse_grained_physical_indices: int,
) -> Tuple[List[jnp.ndarray], List[PEPS_Tensor]]:
    """
    Split the coarse-grained physical leg of PEPS tensors into one leg per
    physical site, also of a bra stored in the ``tensor_conj`` attribute.

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays.
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      real_physical_dimension (:obj:`int`):
        Dimension of one of the coarse-grained physical sites.
      num_coarse_grained_physical_indices (:obj:`int`):
        Number of coarse-grained physical sites of a tensor.
    Returns:
      :obj:`tuple` of :obj:`list`:
        Reshaped tensor arrays and the objects with a reshaped ``tensor_conj``.
    """

    def split(t):
        return t.reshape(
            t.shape[0],
            t.shape[1],
            *((real_physical_dimension,) * num_coarse_grained_physical_indices),
            t.shape[3],
            t.shape[4],
        )

    return [split(t) for t in peps_tensors], [
        (
            t
            if getattr(t, "tensor_conj", None) is None
            else dataclasses.replace(t, tensor_conj=split(t.tensor_conj))
        )
        for t in peps_tensor_objs
    ]


def partially_traced_four_site_defs(
    real_physical_dimension: int,
    num_coarse_grained_physical_indices: int,
    open_physical_indices: Tuple[Tuple[int], Tuple[int], Tuple[int], Tuple[int]],
) -> Tuple[str, str, str, str]:
    """
    Add the definitions of four corners of a 2x2 network whose PEPS tensors
    have coarse-grained physical legs, with the physical sites not in
    ``open_physical_indices`` traced.

    Args:
      real_physical_dimension (:obj:`int`):
        Dimension of one of the coarse-grained physical sites.
      num_coarse_grained_physical_indices (:obj:`int`):
        Number of coarse-grained physical sites of a tensor.
      open_physical_indices (:obj:`tuple` of :obj:`tuple` of :obj:`int`):
        Open physical sites (1-based) of the top-left, top-right, bottom-left
        and bottom-right tensor.
    Returns:
      :obj:`tuple` of :obj:`str`:
        Names of the definitions of the top-left, top-right, bottom-left and
        bottom-right corner.
    """
    if not all(
        all(isinstance(open_idx, int) for open_idx in tup)
        for tup in open_physical_indices
    ):
        raise TypeError(
            "All elements of each tuple must be integers (or the tuple may be empty)."
        )
    if not all(
        len(tup) <= num_coarse_grained_physical_indices for tup in open_physical_indices
    ):
        raise ValueError(
            f"At least one tuple in `open_physical_indices` {open_physical_indices} has length greater"
            f"than the number of coarse-grained physical sites {num_coarse_grained_physical_indices}"
        )
    top_left_i, top_right_i, bottom_left_i, bottom_right_i = open_physical_indices

    if any(
        not hasattr(
            Definitions,
            (
                f"partially_traced_four_site_density_matrices_{pos_name}_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{pos_idx}"
            ),
        )
        for pos_idx, pos_name in zip(
            open_physical_indices,
            ["top_left", "top_right", "bottom_left", "bottom_right"],
            strict=True,
        )
    ):

        phys_contraction_i_top_left, phys_contraction_i_conj_top_left = (
            build_physical_contraction_indices(
                site_open_physical_indices=top_left_i,
                num_coarse_grained_physical_indices=num_coarse_grained_physical_indices,
                start_contraction_at=7,
                negative_offset=0,
            )
        )

        contraction_top_left = {
            "tensors": [["tensor", "tensor_conj", "T4", "C1", "T1"]],
            "network": [
                [
                    (3, -2 * len(top_left_i) - 2)
                    + phys_contraction_i_top_left
                    + (-2 * len(top_left_i) - 5, 4),  # tensor
                    (5, -2 * len(top_left_i) - 3)
                    + phys_contraction_i_conj_top_left
                    + (-2 * len(top_left_i) - 6, 6),  # tensor_conj
                    (-2 * len(top_left_i) - 1, 5, 3, 1),  # T4
                    (1, 2),  # C1
                    (2, 4, 6, -2 * len(top_left_i) - 4),  # T1
                ]
            ],
        }
        Definitions.add_def(
            (
                f"partially_traced_four_site_density_matrices_top_left_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{top_left_i}"
            ),
            contraction_top_left,
        )

        phys_contraction_i_top_right, phys_contraction_i_conj_top_right = (
            build_physical_contraction_indices(
                site_open_physical_indices=top_right_i,
                num_coarse_grained_physical_indices=num_coarse_grained_physical_indices,
                start_contraction_at=7,
                negative_offset=0,
            )
        )

        contraction_top_right = {
            "tensors": [["tensor", "tensor_conj", "T1", "C2", "T2"]],
            "network": [
                # With rotational consistent output order (ChiE, Ket chiB, Bra chiB)
                [
                    (-2 * len(top_right_i) - 2, -2 * len(top_right_i) - 5)
                    + phys_contraction_i_top_right
                    + (4, 3),  # tensor
                    (-2 * len(top_right_i) - 3, -2 * len(top_right_i) - 6)
                    + phys_contraction_i_conj_top_right
                    + (6, 5),  # tensor_conj
                    (-2 * len(top_right_i) - 1, 3, 5, 1),  # T1
                    (1, 2),  # C2
                    (4, 6, -2 * len(top_right_i) - 4, 2),  # T2
                ]
                # Without rotational consistent output order
                # [
                #     (-2 * len(top_right_i) - 2, -2 * len(top_right_i) - 6)
                #     + phys_contraction_i_top_right
                #     + (4, 3),  # tensor
                #     (-2 * len(top_right_i) - 3, -2 * len(top_right_i) - 5)
                #     + phys_contraction_i_conj_top_right
                #     + (6, 5),  # tensor_conj
                #     (-2 * len(top_right_i) - 1, 3, 5, 1),  # T1
                #     (1, 2),  # C2
                #     (4, 6, -2 * len(top_right_i) - 4, 2),  # T2
                # ]
            ],
        }
        Definitions.add_def(
            (
                f"partially_traced_four_site_density_matrices_top_right_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{top_right_i}"
            ),
            contraction_top_right,
        )

        phys_contraction_i_bottom_left, phys_contraction_i_conj_bottom_left = (
            build_physical_contraction_indices(
                site_open_physical_indices=bottom_left_i,
                num_coarse_grained_physical_indices=num_coarse_grained_physical_indices,
                start_contraction_at=7,
                negative_offset=0,
            )
        )

        contraction_bottom_left = {
            "tensors": [["tensor", "tensor_conj", "T3", "C4", "T4"]],
            "network": [
                # With rotational consistent output order (ChiE, Ket chiB, Bra chiB)
                [
                    (3, 4)
                    + phys_contraction_i_bottom_left
                    + (
                        -2 * len(bottom_left_i) - 2,
                        -2 * len(bottom_left_i) - 5,
                    ),  # tensor
                    (5, 6)
                    + phys_contraction_i_conj_bottom_left
                    + (
                        -2 * len(bottom_left_i) - 3,
                        -2 * len(bottom_left_i) - 6,
                    ),  # tensor_conj
                    (2, -2 * len(bottom_left_i) - 1, 6, 4),  # T3
                    (2, 1),  # C4
                    (1, 5, 3, -2 * len(bottom_left_i) - 4),  # T4
                ]
                # Without rotational consistent output order
                # [
                #     (3, 4)
                #     + phys_contraction_i_bottom_left
                #     + (
                #         -2 * len(bottom_left_i) - 3,
                #         -2 * len(bottom_left_i) - 5,
                #     ),  # tensor
                #     (5, 6)
                #     + phys_contraction_i_conj_bottom_left
                #     + (
                #         -2 * len(bottom_left_i) - 2,
                #         -2 * len(bottom_left_i) - 6,
                #     ),  # tensor_conj
                #     (2, -2 * len(bottom_left_i) - 1, 6, 4),  # T3
                #     (2, 1),  # C4
                #     (1, 5, 3, -2 * len(bottom_left_i) - 4),  # T4
                # ]
            ],
        }
        Definitions.add_def(
            (
                f"partially_traced_four_site_density_matrices_bottom_left_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{bottom_left_i}"
            ),
            contraction_bottom_left,
        )

        phys_contraction_i_bottom_right, phys_contraction_i_conj_bottom_right = (
            build_physical_contraction_indices(
                site_open_physical_indices=bottom_right_i,
                num_coarse_grained_physical_indices=num_coarse_grained_physical_indices,
                start_contraction_at=7,
                negative_offset=0,
            )
        )

        contraction_bottom_right = {
            "tensors": [["tensor", "tensor_conj", "T2", "T3", "C3"]],
            "network": [
                # With rotational consistent output order (ChiE, Ket chiB, Bra chiB)
                [
                    (-2 * len(bottom_right_i) - 5, 3)
                    + phys_contraction_i_bottom_right
                    + (4, -2 * len(bottom_right_i) - 2),  # tensor
                    (-2 * len(bottom_right_i) - 6, 5)
                    + phys_contraction_i_conj_bottom_right
                    + (6, -2 * len(bottom_right_i) - 3),  # tensor_conj
                    (4, 6, 2, -2 * len(bottom_right_i) - 1),  # T2
                    (-2 * len(bottom_right_i) - 4, 1, 5, 3),  # T3
                    (1, 2),  # C3
                ]
                # Without rotational consistent output order
                # [
                #     (-2 * len(bottom_right_i) - 6, 3)
                #     + phys_contraction_i_bottom_right
                #     + (4, -2 * len(bottom_right_i) - 3),  # tensor
                #     (-2 * len(bottom_right_i) - 5, 5)
                #     + phys_contraction_i_conj_bottom_right
                #     + (6, -2 * len(bottom_right_i) - 2),  # tensor_conj
                #     (4, 6, 2, -2 * len(bottom_right_i) - 1),  # T2
                #     (-2 * len(bottom_right_i) - 4, 1, 5, 3),  # T3
                #     (1, 2),  # C3
                # ]
            ],
        }
        Definitions.add_def(
            (
                f"partially_traced_four_site_density_matrices_bottom_right_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{bottom_right_i}"
            ),
            contraction_bottom_right,
        )

    return tuple(
        f"partially_traced_four_site_density_matrices_{pos_name}_"
        f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{pos_idx}"
        for pos_idx, pos_name in zip(
            open_physical_indices,
            ["top_left", "top_right", "bottom_left", "bottom_right"],
            strict=True,
        )
    )


def partially_traced_four_site_density_matrices(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    real_physical_dimension: int,
    num_coarse_grained_physical_indices: int,
    open_physical_indices: Tuple[Tuple[int], Tuple[int], Tuple[int], Tuple[int]],
    squeeze_closed_physical_legs: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Calculate the four corners of a 2x2 network whose PEPS tensors have
    coarse-grained physical legs, with the physical sites not in
    ``open_physical_indices`` traced.

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays in the order [top-left, top-right, bottom-left,
        bottom-right].
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      real_physical_dimension (:obj:`int`):
        Dimension of one of the coarse-grained physical sites.
      num_coarse_grained_physical_indices (:obj:`int`):
        Number of coarse-grained physical sites of a tensor.
      open_physical_indices (:obj:`tuple` of :obj:`tuple` of :obj:`int`):
        Open physical sites (1-based) of the top-left, top-right, bottom-left
        and bottom-right tensor.
      squeeze_closed_physical_legs (:obj:`bool`):
        If False, corners without open sites get a ket and a bra physical leg
        of dimension one. The open physical legs of a corner are merged into
        one ket and one bra leg.
    Returns:
      :obj:`tuple` of :obj:`jax.numpy.ndarray`:
        Top-left, top-right, bottom-left and bottom-right corner.
    """
    name_top_left, name_top_right, name_bottom_left, name_bottom_right = (
        partially_traced_four_site_defs(
            real_physical_dimension,
            num_coarse_grained_physical_indices,
            open_physical_indices,
        )
    )
    peps_tensors, peps_tensor_objs = _split_physical_legs(
        peps_tensors,
        peps_tensor_objs,
        real_physical_dimension,
        num_coarse_grained_physical_indices,
    )
    t_top_left, t_top_right, t_bottom_left, t_bottom_right = peps_tensors
    t_obj_top_left, t_obj_top_right, t_obj_bottom_left, t_obj_bottom_right = (
        peps_tensor_objs
    )
    top_left_i, top_right_i, bottom_left_i, bottom_right_i = open_physical_indices

    density_top_left = apply_contraction(
        name_top_left,
        [t_top_left],
        [t_obj_top_left],
        [],
        disable_identity_check=True,
    )
    if top_left_i or not squeeze_closed_physical_legs:
        density_top_left = density_top_left.reshape(
            real_physical_dimension ** len(top_left_i),
            real_physical_dimension ** len(top_left_i),
            density_top_left.shape[-6],
            density_top_left.shape[-5],
            density_top_left.shape[-4],
            density_top_left.shape[-3],
            density_top_left.shape[-2],
            density_top_left.shape[-1],
        )

    density_top_right = apply_contraction(
        name_top_right,
        [t_top_right],
        [t_obj_top_right],
        [],
        disable_identity_check=True,
    )
    if top_right_i or not squeeze_closed_physical_legs:
        density_top_right = density_top_right.reshape(
            real_physical_dimension ** len(top_right_i),
            real_physical_dimension ** len(top_right_i),
            density_top_right.shape[-6],
            density_top_right.shape[-5],
            density_top_right.shape[-4],
            density_top_right.shape[-3],
            density_top_right.shape[-2],
            density_top_right.shape[-1],
        )

    density_bottom_left = apply_contraction(
        name_bottom_left,
        [t_bottom_left],
        [t_obj_bottom_left],
        [],
        disable_identity_check=True,
    )
    if bottom_left_i or not squeeze_closed_physical_legs:
        density_bottom_left = density_bottom_left.reshape(
            real_physical_dimension ** len(bottom_left_i),
            real_physical_dimension ** len(bottom_left_i),
            density_bottom_left.shape[-6],
            density_bottom_left.shape[-5],
            density_bottom_left.shape[-4],
            density_bottom_left.shape[-3],
            density_bottom_left.shape[-2],
            density_bottom_left.shape[-1],
        )

    density_bottom_right = apply_contraction(
        name_bottom_right,
        [t_bottom_right],
        [t_obj_bottom_right],
        [],
        disable_identity_check=True,
    )
    if bottom_right_i or not squeeze_closed_physical_legs:
        density_bottom_right = density_bottom_right.reshape(
            real_physical_dimension ** len(bottom_right_i),
            real_physical_dimension ** len(bottom_right_i),
            density_bottom_right.shape[-6],
            density_bottom_right.shape[-5],
            density_bottom_right.shape[-4],
            density_bottom_right.shape[-3],
            density_bottom_right.shape[-2],
            density_bottom_right.shape[-1],
        )

    return (
        density_top_left,
        density_top_right,
        density_bottom_left,
        density_bottom_right,
    )


def partially_traced_diagonal_two_site_values(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    real_physical_dimension: int,
    num_coarse_grained_physical_indices: int,
    open_physical_indices: Tuple[Tuple[int, ...], Tuple[int, ...]],
    gates: Sequence[jnp.ndarray],
    real_result: Optional[bool] = None,
) -> List[jnp.ndarray]:
    """
    Expectation values of gates on the open physical indices of the top-left
    and bottom-right sites of a 2x2 network, as one contraction per gate and
    one for the norm (see :obj:`~varipeps.expectation.two_sites.two_site_values`).

    Args:
      peps_tensors (:term:`sequence` of :obj:`jax.numpy.ndarray`):
        The PEPS tensor arrays in the order [top-left, top-right, bottom-left,
        bottom-right].
      peps_tensor_objs (:term:`sequence` of :obj:`~varipeps.peps.PEPS_Tensor`):
        PEPS tensor objects.
      real_physical_dimension (:obj:`int`):
        Dimension of one of the coarse-grained physical sites.
      num_coarse_grained_physical_indices (:obj:`int`):
        Number of coarse-grained physical sites of a tensor.
      open_physical_indices (:obj:`tuple`):
        Open physical sites (1-based) of the top-left and the bottom-right
        tensor; all others are traced.
      gates (:term:`sequence` of :obj:`jax.numpy.ndarray` or :obj:`tuple`):
        Gates as matrices on the open sites (top-left first) or as factors
        ``(left, right)``.
      real_result (:obj:`bool`, optional):
        Whether to return real expectation values. If None, infer from gate
        Hermiticity.
    Returns:
      :obj:`list` of :obj:`jax.numpy.ndarray`:
        List with the calculated expectation values of each gate.
    """
    top_left, top_right, bottom_left, bottom_right = partially_traced_four_site_defs(
        real_physical_dimension,
        num_coarse_grained_physical_indices,
        (open_physical_indices[0], (), (), open_physical_indices[1]),
    )
    name, legs = two_site_diagonal_def(top_left, top_right, bottom_left, bottom_right)
    peps_tensors, peps_tensor_objs = _split_physical_legs(
        peps_tensors,
        peps_tensor_objs,
        real_physical_dimension,
        num_coarse_grained_physical_indices,
    )
    return two_site_values(
        name,
        legs,
        peps_tensors,
        peps_tensor_objs,
        gates,
        (real_physical_dimension, real_physical_dimension),
        real_result,
    )


def partially_traced_horizontal_two_site_density_matrices(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    real_physical_dimension: int,
    num_coarse_grained_physical_indices: int,
    open_physical_indices: Tuple[Tuple[int], Tuple[int]],
) -> Tuple[jnp.ndarray, jnp.ndarray]:

    if not all(
        all(isinstance(open_idx, int) for open_idx in tup)
        for tup in open_physical_indices
    ):
        raise TypeError(
            "All elements of each tuple must be integers (or the tuple may be empty)."
        )
    if not all(
        len(tup) <= num_coarse_grained_physical_indices for tup in open_physical_indices
    ):
        raise ValueError(
            f"At least one tuple in `open_physical_indices` {open_physical_indices} has length greater"
            f"than the number of coarse-grained physical sites {num_coarse_grained_physical_indices}"
        )
    peps_tensors, peps_tensor_objs = _split_physical_legs(
        peps_tensors,
        peps_tensor_objs,
        real_physical_dimension,
        num_coarse_grained_physical_indices,
    )
    t_left, t_right = peps_tensors
    t_obj_left, t_obj_right = peps_tensor_objs
    left_i, right_i = open_physical_indices

    if any(
        not hasattr(
            Definitions,
            (
                f"partially_traced_horizontal_two_site_density_matrices_{pos_name}_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{pos_idx}"
            ),
        )
        for pos_idx, pos_name in zip(
            open_physical_indices, ["left", "right"], strict=True
        )
    ):

        phys_contraction_i_left, phys_contraction_i_conj_left = (
            build_physical_contraction_indices(
                site_open_physical_indices=left_i,
                num_coarse_grained_physical_indices=num_coarse_grained_physical_indices,
                start_contraction_at=11,
                negative_offset=0,
            )
        )

        contraction_left = {
            "tensors": [["tensor", "tensor_conj", "C1", "T1", "T3", "C4", "T4"]],
            "network": [
                [
                    (5, 9)
                    + phys_contraction_i_left
                    + (-2 * len(left_i) - 2, 4),  # tensor
                    (7, 10)
                    + phys_contraction_i_conj_left
                    + (-2 * len(left_i) - 3, 6),  # tensor_conj
                    (1, 3),  # C1
                    (3, 4, 6, -2 * len(left_i) - 1),  # T1
                    (2, -2 * len(left_i) - 4, 10, 9),  # T3
                    (2, 8),  # C4
                    (8, 7, 5, 1),  # T4
                ]
            ],
        }
        Definitions.add_def(
            (
                f"partially_traced_horizontal_two_site_density_matrices_left_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{left_i}"
            ),
            contraction_left,
        )

        phys_contraction_i_right, phys_contraction_i_conj_right = (
            build_physical_contraction_indices(
                site_open_physical_indices=right_i,
                num_coarse_grained_physical_indices=num_coarse_grained_physical_indices,
                start_contraction_at=11,
                negative_offset=-4,
            )
        )

        contraction_right = {
            "tensors": [["tensor", "tensor_conj", "T1", "C2", "T2", "T3", "C3"]],
            "network": [
                [
                    (-2, 8) + phys_contraction_i_right + (5, 4),  # tensor
                    (-3, 9) + phys_contraction_i_conj_right + (7, 6),  # tensor_conj
                    (-1, 4, 6, 3),  # T1
                    (3, 1),  # C2
                    (5, 7, 10, 1),  # T2
                    (-4, 2, 9, 8),  # T3
                    (2, 10),  # C3
                ]
            ],
        }
        Definitions.add_def(
            (
                f"partially_traced_horizontal_two_site_density_matrices_right_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{right_i}"
            ),
            contraction_right,
        )

    density_left = apply_contraction(
        (
            f"partially_traced_horizontal_two_site_density_matrices_left_"
            f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{left_i}"
        ),
        [t_left],
        [t_obj_left],
        [],
        disable_identity_check=True,
    )
    if left_i:
        density_left = density_left.reshape(
            real_physical_dimension ** len(left_i),
            real_physical_dimension ** len(left_i),
            density_left.shape[-4],
            density_left.shape[-3],
            density_left.shape[-2],
            density_left.shape[-1],
        )

    density_right = apply_contraction(
        (
            f"partially_traced_horizontal_two_site_density_matrices_right_"
            f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{right_i}"
        ),
        [t_right],
        [t_obj_right],
        [],
        disable_identity_check=True,
    )
    # Physical indices are at the end (ket, bra), for consistency with _two_site_workhorse
    if right_i:
        density_right = density_right.reshape(
            density_right.shape[0],
            density_right.shape[1],
            density_right.shape[2],
            density_right.shape[3],
            real_physical_dimension ** len(right_i),
            real_physical_dimension ** len(right_i),
        )

    return (
        density_left,
        density_right,
    )


def partially_traced_vertical_two_site_density_matrices(
    peps_tensors: Sequence[jnp.ndarray],
    peps_tensor_objs: Sequence[PEPS_Tensor],
    real_physical_dimension: int,
    num_coarse_grained_physical_indices: int,
    open_physical_indices: Tuple[Tuple[int], Tuple[int]],
) -> Tuple[jnp.ndarray, jnp.ndarray]:

    if not all(
        all(isinstance(open_idx, int) for open_idx in tup)
        for tup in open_physical_indices
    ):
        raise TypeError(
            "All elements of each tuple must be integers (or the tuple may be empty)."
        )
    if not all(
        len(tup) <= num_coarse_grained_physical_indices for tup in open_physical_indices
    ):
        raise ValueError(
            f"At least one tuple in `open_physical_indices` {open_physical_indices} has length greater"
            f"than the number of coarse-grained physical sites {num_coarse_grained_physical_indices}"
        )
    peps_tensors, peps_tensor_objs = _split_physical_legs(
        peps_tensors,
        peps_tensor_objs,
        real_physical_dimension,
        num_coarse_grained_physical_indices,
    )
    t_top, t_bottom = peps_tensors
    t_obj_top, t_obj_bottom = peps_tensor_objs
    top_i, bottom_i = open_physical_indices

    if any(
        not hasattr(
            Definitions,
            (
                f"partially_traced_vertical_two_site_density_matrices_{pos_name}_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{pos_idx}"
            ),
        )
        for pos_idx, pos_name in zip(
            open_physical_indices, ["top", "bottom"], strict=True
        )
    ):

        phys_contraction_i_top, phys_contraction_i_conj_top = (
            build_physical_contraction_indices(
                site_open_physical_indices=top_i,
                num_coarse_grained_physical_indices=num_coarse_grained_physical_indices,
                start_contraction_at=11,
                negative_offset=0,
            )
        )

        contraction_top = {
            "tensors": [["tensor", "tensor_conj", "C1", "T1", "C2", "T2", "T4"]],
            "network": [
                [
                    (8, -2 * len(top_i) - 2)
                    + phys_contraction_i_top
                    + (4, 5),  # tensor
                    (9, -2 * len(top_i) - 3)
                    + phys_contraction_i_conj_top
                    + (6, 7),  # tensor_conj
                    (2, 10),  # C1
                    (10, 5, 7, 1),  # T1
                    (1, 3),  # C2
                    (4, 6, -2 * len(top_i) - 4, 3),  # T2
                    (-2 * len(top_i) - 1, 9, 8, 2),  # T4
                ]
            ],
        }
        Definitions.add_def(
            (
                f"partially_traced_vertical_two_site_density_matrices_top_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{top_i}"
            ),
            contraction_top,
        )

        phys_contraction_i_bottom, phys_contraction_i_conj_bottom = (
            build_physical_contraction_indices(
                site_open_physical_indices=bottom_i,
                num_coarse_grained_physical_indices=num_coarse_grained_physical_indices,
                start_contraction_at=11,
                negative_offset=-4,
            )
        )

        contraction_bottom = {
            "tensors": [["tensor", "tensor_conj", "T2", "C3", "T3", "C4", "T4"]],
            "network": [
                [
                    (4, 5) + phys_contraction_i_bottom + (8, -2),  # tensor
                    (6, 7) + phys_contraction_i_conj_bottom + (9, -3),  # tensor_conj
                    (8, 9, 2, -4),  # T2
                    (10, 2),  # C3
                    (1, 10, 7, 5),  # T3
                    (1, 3),  # C4
                    (3, 6, 4, -1),  # T4
                ]
            ],
        }
        Definitions.add_def(
            (
                f"partially_traced_vertical_two_site_density_matrices_bottom_"
                f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{bottom_i}"
            ),
            contraction_bottom,
        )

    density_top = apply_contraction(
        (
            f"partially_traced_vertical_two_site_density_matrices_top_"
            f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{top_i}"
        ),
        [t_top],
        [t_obj_top],
        [],
        disable_identity_check=True,
    )
    if top_i:
        density_top = density_top.reshape(
            real_physical_dimension ** len(top_i),
            real_physical_dimension ** len(top_i),
            density_top.shape[-4],
            density_top.shape[-3],
            density_top.shape[-2],
            density_top.shape[-1],
        )

    density_bottom = apply_contraction(
        (
            f"partially_traced_vertical_two_site_density_matrices_bottom_"
            f"{real_physical_dimension}_{num_coarse_grained_physical_indices}_{bottom_i}"
        ),
        [t_bottom],
        [t_obj_bottom],
        [],
        disable_identity_check=True,
    )
    # Physical indices are at the end (ket, bra), for consistency with _two_site_workhorse
    if bottom_i:
        density_bottom = density_bottom.reshape(
            density_bottom.shape[0],
            density_bottom.shape[1],
            density_bottom.shape[2],
            density_bottom.shape[3],
            real_physical_dimension ** len(bottom_i),
            real_physical_dimension ** len(bottom_i),
        )

    return (
        density_top,
        density_bottom,
    )
