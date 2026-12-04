from dataclasses import dataclass
from enum import Enum, IntEnum, auto, unique

import numpy as np

import jax
from jax.tree_util import register_pytree_node_class

from typing import TypeVar, Tuple, Any, Type, NoReturn

T_VariPEPS_Config = TypeVar("T_VariPEPS_Config", bound="VariPEPS_Config")
T_CTMRG_Inner_Config = TypeVar("T_CTMRG_Inner_Config", bound="_CTMRG_Inner_Config")


@unique
class Optimizing_Methods(IntEnum):
    STEEPEST = auto()  #: Steepest gradient descent
    CG = auto()  #: Conjugate gradient method
    BFGS = auto()  #: BFGS method (unused, kept for compatibility reason)
    L_BFGS = auto()  #: L-BFGS method


@unique
class Line_Search_Methods(IntEnum):
    SIMPLE = auto()  #: Simple line search method
    ARMIJO = auto()  #: Armijo line search method
    WOLFE = auto()  #: Wolfe line search method
    HAGERZHANG = auto()  #: Hager-Zhang line search method


@unique
class Projector_Method(IntEnum):
    HALF = auto()  #: Use only half network for projector calculation
    FULL = auto()  #: Use full network for projector calculation
    FISHMAN = auto()  #: Use the Fishman method for projector calculation
    HALF_FISHMAN = auto()  #: Use the Fishman method but with half projectors as basis
    FULL_QR = (
        auto()
    )  #: Use full network for projector calculation applying the QR subspace projection
    FISHMAN_QR = (
        auto()
    )  #: Use the Fishman method applying the QR subspace projection to the two halves

    @property
    def uses_qr_isometries(self) -> bool:
        """Whether the method keeps QR subspace isometries in the tensors."""
        return self in (Projector_Method.FULL_QR, Projector_Method.FISHMAN_QR)

    @property
    def full_svd_method(self) -> "Projector_Method":
        """The method with full SVDs that a QR subspace method approximates."""
        return {
            Projector_Method.FULL_QR: Projector_Method.FULL,
            Projector_Method.FISHMAN_QR: Projector_Method.FISHMAN,
        }.get(self, self)


@unique
class Wavevector_Type(IntEnum):
    TWO_PI_POSITIVE_ONLY = auto()  #: Use interval [0, 2pi) for q vectors
    TWO_PI_SYMMETRIC = auto()  #: Use interval [-2pi, 2pi) for q vectors


@unique
class Grad_Fixed_Point_Method(IntEnum):
    ITERATIVE = auto()  #: Use iterative method to calculate gradient of CTMRG routine
    LINEAR_SOLVER = (
        auto()
    )  #: Use linear solver method to calculate gradient of CTMRG routine
    EIGEN_SOLVER = (
        auto()
    )  #: Use eigen solver method to calculate gradient of CTMRG routine


@unique
class Slurm_Restart_Mode(IntEnum):
    DISABLED = (
        auto()
    )  #: Disable automatic restart of slurm job if maximal runtime limit is reached
    WRITE_NEED_RESTART_FILE = (
        auto()
    )  #: Write file to indicate that restart is needed but no slurm scripts
    WRITE_RESTART_SCRIPT = (
        auto()
    )  #: Write slurm restart script but do not submit new slurm job
    AUTOMATIC_RESTART = auto()  #: Write restart script and start new slurm job with it


@unique
class SVD_Algorithm(IntEnum):
    DEFAULT = auto()  #: QR on GPU, divide and conquer on CPU
    QR = auto()  #: QR algorithm (gesvd)
    DIVIDE_AND_CONQUER = auto()  #: Divide and conquer (gesdd), CPU and ROCm only
    JACOBI = auto()  #: Jacobi algorithm (gesvdj), GPU only
    POLAR = auto()  #: Polar decomposition based algorithm (gesvdp), GPU only


@unique
class Contraction_Backend(IntEnum):
    JAX = auto()  #: :func:`jax.numpy.einsum` (XLA)
    TBLIS = auto()  #: tblis (:mod:`varipeps.contractions.tblis`), not on Windows
    TBLIS_COMPLEX = auto()  #: tblis for complex contractions, JAX otherwise


#: Options which are not read from the global config inside traced code, but
#: only outside of it or passed explicitly to the jitted functions (e.g. by
#: :obj:`VariPEPS_Config.make_ctmrg_config`). A change of them does not need to
#: clear the JAX caches. Options with these prefixes must never be read from
#: the global config inside traced code.
_NO_CACHE_CLEAR_PREFIXES = (
    "ad_custom_",
    "ctmrg_early_stop",
    "ctmrg_heuristic_",
    "ctmrg_increase_truncation_eps",
    "line_search_",
    "optimizer_",
    "slurm_",
    "svd_",
)
_NO_CACHE_CLEAR_OPTIONS = frozenset(
    {
        "checkpointing_ncon",
        "checkpointing_projectors",
        "ctmrg_convergence_eps",
        "ctmrg_enforce_elementwise_convergence",
        "ctmrg_fail_if_not_converged",
        "ctmrg_max_steps",
        "ctmrg_print_steps",
        "ctmrg_qr_power_iterations",
        "ctmrg_save_not_converged_state",
        "ctmrg_save_not_converged_state_dir",
        "ctmrg_truncation_eps",
        "ctmrg_multiplet_eps",
        "ctmrg_verbose_output",
        "jax_compilation_cache_memory_factor",
        "triangular_ctmrg_use_split",
    }
)


@dataclass
@register_pytree_node_class
class _CTMRG_Inner_Config:
    """
    Subset of the config used inside the jitted CTMRG routines (see
    :obj:`VariPEPS_Config.make_ctmrg_config`), so that changes of other
    options do not trigger a retracing. The options in ``_DATA_KEYS`` are
    passed as data and can change without retracing, all others are static.
    """

    ad_custom_print_steps: bool
    ad_custom_verbose_output: bool
    ad_custom_gmres_relative_eps: float
    ad_custom_gmres_krylov_subspace_size: int
    ad_custom_convergence_eps: float
    ad_custom_max_steps: int
    ad_custom_fixed_point_method: Grad_Fixed_Point_Method

    checkpointing_ncon: bool
    checkpointing_projectors: bool

    ctmrg_max_steps: int
    ctmrg_early_stop: bool
    ctmrg_early_stop_window: int
    ctmrg_early_stop_frozen_tolerance: float
    ctmrg_early_stop_fit_tolerance: float
    ctmrg_early_stop_max_measure: float
    ctmrg_early_stop_safety_factor: float
    ctmrg_print_steps: bool
    ctmrg_verbose_output: bool
    ctmrg_truncation_eps: float
    ctmrg_multiplet_eps: float
    ctmrg_full_projector_method: Projector_Method
    ctmrg_qr_power_iterations: int

    triangular_ctmrg_use_split: bool

    svd_algorithm: SVD_Algorithm
    svd_gpu_nan_fallback: bool
    svd_ad_use_lorentz_broadening: bool
    svd_ad_lorentz_broadening_eps: float
    svd_sign_fix_eps: float

    _DATA_KEYS = (
        "ad_custom_convergence_eps",
        "ad_custom_gmres_relative_eps",
        "ad_custom_max_steps",
        "ctmrg_early_stop_frozen_tolerance",
        "ctmrg_early_stop_fit_tolerance",
        "ctmrg_early_stop_max_measure",
        "ctmrg_early_stop_safety_factor",
        "ctmrg_max_steps",
        "ctmrg_truncation_eps",
        "ctmrg_multiplet_eps",
        "svd_ad_lorentz_broadening_eps",
        "svd_sign_fix_eps",
    )

    def tree_flatten(self) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        data = ({name: getattr(self, name) for name in self._DATA_KEYS},)

        aux_data = (
            {
                name: getattr(self, name)
                for name in self.__dataclass_fields__.keys()
                if name not in self._DATA_KEYS
            },
        )

        return (data, aux_data)

    @classmethod
    def tree_unflatten(
        cls: Type[T_CTMRG_Inner_Config],
        aux_data: Tuple[Any, ...],
        children: Tuple[Any, ...],
    ) -> T_CTMRG_Inner_Config:
        (aux_dict,) = aux_data
        (data_dict,) = children

        return cls(**aux_dict, **data_dict)


@dataclass
@register_pytree_node_class
class VariPEPS_Config:
    """
    Config class for varipeps module. Normally only the blow created instance
    :obj:`config` is used.

    Parameters:
      ad_custom_print_steps (:obj:`bool`):
        Print steps of fix-point iteration in custom VJP function.
      ad_custom_verbose_output (:obj:`bool`):
        Print verbose output in custom VJP function.
      ad_custom_gmres_relative_eps (:obj:`float`):
        Relative tolerance for GMRES gradient solver.
      ad_custom_gmres_krylov_subspace_size (:obj:`int`):
        Maximal size of Krylov subspace for GMRES gradient solver.
      ad_custom_convergence_eps (:obj:`float`):
        Convergence criterion for the custom VJP function.
      ad_custom_max_steps (:obj:`int`):
        Maximal number of steps for fix-pointer iteration of the custom VJP
        function.
      ad_custom_fixed_point_method (:obj:`~varipeps.config.Grad_Fixed_Point_Method`):
        Select method how the gradient of the CTMRG fixed point routine is
        calculated.
      checkpointing_ncon (:obj:`bool`):
        Enable AD checkpointing for the ncon calls.
      checkpointing_projectors (:obj:`bool`):
        Enable AD checkpointing for the the calculation of the proejctors.
      contraction_slicing_max_bytes (:obj:`int`):
        Target size in bytes for the largest intermediate of
        :func:`~varipeps.contractions.apply_contraction`, with
        ``contraction_slicing_checkpoint`` for all intermediates allocated at
        the same time. Bonds are sliced one at a time or several
        together, with the fewest flops that meet the target, at most twice
        the flops of the unsliced contraction; if no split examined meets it,
        use one with about the smallest peak found, if that is at most 3/4 of
        the unsliced one. ``0`` disables slicing. Negative (default): 256 MiB
        on CPU (``jax.default_backend() == "cpu"``), 128 MiB on other backends.
        On CPU without ``contraction_slicing_checkpoint``, only contractions with
        an intermediate above ``contraction_slicing_min_bytes`` are sliced. Read
        at trace time.
      contraction_slicing_checkpoint (:obj:`bool`):
        Recompute the intermediates of the chunks of a sliced contraction in
        reverse-mode AD instead of storing them. Without it, slicing lowers
        the memory of gradients only if one huge intermediate dominates. Read
        when a contraction is traced.
      contraction_slicing_min_bytes (:obj:`int`):
        On CPU and without ``contraction_slicing_checkpoint``, slice a
        contraction only if its largest intermediate exceeds this size in bytes
        (default 1 GiB): smaller ones cost time when sliced (and gradients may
        need more memory). CPU means ``jax.default_backend() == "cpu"`` at
        trace time (not the device of a computation placed explicitly). Read at
        trace time.
      contraction_slicing_plan_dir (:obj:`str`):
        Directory of saved slicing plans: a plan is looked up there before it
        is searched, and a searched plan is saved there, all in one HDF5 file
        ``slicing_plans.hdf5`` that concurrent jobs may share. ``""``
        (default) means the environment variable
        ``VARIPEPS_SLICING_PLAN_DIR`` if set, else ``varipeps`` in the user's
        cache directory (``$XDG_CACHE_HOME`` or ``~/.cache`` on Linux,
        ``~/Library/Caches`` on macOS, ``%LOCALAPPDATA%`` on Windows).
        ``"none"`` (also as the environment variable) keeps plans in memory
        only. Plans found in less than a second are not saved. Read at trace
        time.
      contraction_backend (:obj:`Contraction_Backend`):
        Library used for the contractions in
        :func:`~varipeps.contractions.apply_contraction`. Read at trace time.
      ctmrg_convergence_eps (:obj:`float`):
        Convergence criterion for the CTMRG routine.
      ctmrg_enforce_elementwise_convergence (:obj:`bool`):
        Enforce elementwise convergence of the CTM tensors instead of only
        convergence of the singular values of the corners.
      ctmrg_max_steps (:obj:`int`):
        Maximal number of steps for fix-pointer iteration of the CTMRG routine.
      ctmrg_early_stop (:obj:`bool`):
        Stop the forward CTMRG early if it cannot reach the convergence
        threshold within the remaining steps up to
        :obj:`VariPEPS_Config.ctmrg_max_steps`. The stop is treated like
        reaching the maximal number of steps (e.g. the truncation threshold is
        increased), so only steps are saved which would not lead to
        convergence. Only two cases are detected: A convergence measure which
        does not change any more (e.g. a fixed point up to a gauge
        transformation) and a smooth geometric convergence which is too slow.
        Non-monotonic or jumping convergence is never stopped. Disabled by
        default.
      ctmrg_early_stop_window (:obj:`int`):
        Number of the last steps used to determine the trend of the
        convergence measure.
      ctmrg_early_stop_frozen_tolerance (:obj:`float`):
        The measure counts as not changing any more if the maximal difference
        of its decadic logarithm within the window is below this value.
      ctmrg_early_stop_fit_tolerance (:obj:`float`):
        The convergence counts as smooth geometric convergence if the decadic
        logarithm of the measure deviates from a linear fit within the window
        by less than this value.
      ctmrg_early_stop_max_measure (:obj:`float`):
        The rate of a smooth geometric convergence is only used for the
        decision below this value of the convergence measure. Above, smooth
        phases can still be transients before a faster convergence.
      ctmrg_early_stop_safety_factor (:obj:`float`):
        Stop a smooth geometric convergence only if the number of steps needed
        at the current rate exceeds the remaining steps by this factor.
      ctmrg_print_steps (:obj:`bool`):
        Print steps of fix-point iteration in CTMRG routine.
      ctmrg_verbose_output (:obj:`bool`):
        Print verbose output in CTMRG routine. This includes the change of the
        singular values of the corner tensors in each step, which is invariant
        under gauge transformations of the environment.
      ctmrg_save_not_converged_state (:obj:`bool`):
        Save the input unit cell of every not converged CTMRG run to a HDF5
        file ctmrg_not_converged_<timestamp>.hdf5 in the directory
        :obj:`ctmrg_save_not_converged_state_dir`. Useful to reproduce failed
        runs, e.g. during line search.
      ctmrg_save_not_converged_state_dir (:obj:`str`):
        Directory for the files of :obj:`ctmrg_save_not_converged_state`.
        Relative paths are relative to the current working directory. The
        directory is created if it does not exist.
      ctmrg_truncation_eps (:obj:`float`):
        Value for cut off of the singular values compared to the
        biggest one. Used in the calculation of the CTMRG projectors.
      ctmrg_multiplet_eps (:obj:`float`):
        Neighboring singular values of the projector calculation belong to the
        same multiplet if their difference relative to the larger value is
        below this threshold. The truncation to the bond dimension never cuts
        through a multiplet; a multiplet at the cut is discarded completely.
      ctmrg_fail_if_not_converged (:obj:`bool`):
        Flag if the CTMRG routine should fail with an error if no convergence
        can be reached within the maximal number of steps.
        If disabled, the result converged so far is returned.
      ctmrg_full_projector_method (:obj:`~varipeps.config.Projector_Method`):
        Set which projector method should be used as default (full) projector
        method during the CTMRG routine. The square-lattice two-layer CTMRG
        supports :obj:`~varipeps.config.Projector_Method.FULL` and
        :obj:`~varipeps.config.Projector_Method.FISHMAN` and their subspace
        variants :obj:`~varipeps.config.Projector_Method.FULL_QR` and
        :obj:`~varipeps.config.Projector_Method.FISHMAN_QR`. Set the QR method
        before creating the PEPS tensors to initialize the isometries.
      ctmrg_increase_truncation_eps (:obj:`bool`):
        Flag if the CTMRG routine should try higher truncation thresholds for
        the SVD based projector methods if the routine does not converge in the
        maximum number of steps.
      ctmrg_increase_truncation_eps_factor (:obj:`float`):
        Factor by which the truncation threshold should be increased.
      ctmrg_increase_truncation_eps_max_value (:obj:`float`):
        Maximal value for the truncation threshold. Do not increase higher than
        this value.
      ctmrg_heuristic_increase_chi (:obj:`bool`):
        Flag if the CTMRG routine should try higher environment bond dimension
        for if the routine found singular values above a threshold during the
        projector calculation of the last absorption step.
      ctmrg_heuristic_increase_chi_threshold (:obj:`float`):
        Threshold for the heuristic environment bond dimension increase.
      ctmrg_heuristic_increase_chi_step_size (:obj:`int`):
        Step size for the heuristic environment bond dimension increase.
      ctmrg_heuristic_decrease_chi (:obj:`bool`):
        Flag if the CTMRG routine should try lower environment bond dimension
        for if the routine found singular values below the SVD threshold during
        the projector calculation of the last absorption step.
      ctmrg_heuristic_decrease_chi_step_size (:obj:`int`):
        Step size for the heuristic environment bond dimension decrease.
      ctmrg_qr_power_iterations (:obj:`int`):
        Number of subspace iterations per projector and CTMRG step for
        :obj:`~varipeps.config.Projector_Method.FULL_QR` and
        :obj:`~varipeps.config.Projector_Method.FISHMAN_QR`. Each iteration
        applies the full network (FULL_QR) or each half (FISHMAN_QR) and its
        adjoint once.
      ctmrg_qr_oversampling_factor (:obj:`float`):
        Relative oversampling of the FULL_QR isometries: they have
        ``max(ceil(chi * (1 + factor)), chi + ctmrg_qr_min_oversampling)``
        columns. Larger values help if the spectrum is flat or degenerate
        (symmetric states) around the truncation.
      ctmrg_qr_min_oversampling (:obj:`int`):
        Minimal absolute oversampling for both QR methods.
      ctmrg_fishman_qr_oversampling_factor (:obj:`float`):
        Relative oversampling for FISHMAN_QR, used in place of
        ``ctmrg_qr_oversampling_factor``. Each half has its own subspace
        and can require more columns than the full network.
      triangular_ctmrg_use_split (:obj:`bool`):
        Flag if the split projector method should be used in the
        triangular CTMRG.
      svd_algorithm (:obj:`SVD_Algorithm`):
        Algorithm of :obj:`jax.lax.linalg.svd` for the full SVDs. The default
        is the QR algorithm on GPU and divide and conquer on CPU. Divide and
        conquer is not available on CUDA, Jacobi and polar not on CPU. If the
        NaN check is active (always on CPU, see :obj:`svd_gpu_nan_fallback`
        for GPU) and the algorithm is not QR, a failed SVD is repeated with the
        QR algorithm.
      svd_sign_fix_eps (:obj:`float`):
        Value for numerical stability threshold in sign-fixed SVD.
      svd_ad_use_lorentz_broadening (:obj:`bool`):
        Enable Lorentz broadening in the AD rule for the SVD.
      svd_ad_lorentz_broadening_eps (:obj:`float`):
        Numerical stabilization constant in the Lorentz broadening in the
        AD rule for the SVD.
      svd_gpu_nan_fallback (:obj:`bool`):
        Check on GPU after each SVD if the result contains NaNs and recalculate
        it with the QR-based algorithm in this case. Each check is a
        :obj:`jax.lax.cond` which synchronizes device and host, so it is
        disabled by default. For batched decompositions, the check is done
        once for the whole batch. On CPU the check is always active.
      optimizer_method (:obj:`Optimizing_Methods`):
        Method used for variational optimization of the PEPS network.
      optimizer_max_steps (:obj:`int`):
        Maximal number of steps for fix-pointer iteration in optimization routine.
      optimizer_convergence_eps (:obj:`float`):
        Convergence criterion for the optimization routine.
      optimizer_fail_if_no_step_size_found (:obj:`bool`):
        Flag if the optimizer routine should fail with an error if no step size
        can be found before the gradient norm is below the convergence
        threshold. If disabled, the result converged so far is returned.
      optimizer_l_bfgs_maxlen (:obj:`int`):
        Maximal number of previous steps used for the L-BFGS method.
      optimizer_preconverge_with_half_projectors (:obj:`bool`):
        Flag if the optimizer should use only CTM half projectors for the steps
        till some converge is reached.
      optimizer_preconverge_with_half_projectors_eps (:obj:`float`):
        Convergence criterion for the preconvergence with only the half
        CTM projectors.
      optimizer_autosave_step_count (:obj:`int`):
        Step count after which the optimizer result is automatically saved.
      optimizer_random_noise_eps (:obj:`float`):
        Optimizer should try best state sofar with some random noise if
        gradient norm is below this threshold.
      optimizer_random_noise_max_retries (:obj:`int`):
        Maximal retries for optimization with random noise.
      optimizer_random_noise_relative_amplitude (:obj:`float`):
        Relative amplitude used for random noise.
      optimizer_reuse_env_eps (:obj:`float`):
        Reuse CTMRG environment of previous step if norm of gradient is below
        this threshold.
      optimizer_use_preconditioning (:obj:`bool`):
        Use (local) preconditioning method as described in
        https://arxiv.org/abs/2511.09546.
      optimizer_precond_gmres_krylov_subspace_size (:obj:`int`):
        Size of Krylov subspace built up during GMRES method for the inversion
        of the preconditioner.
      optimizer_precond_gmres_maxiter (:obj:`int`):
        Maximal number of outer iterations inside the GMRES method for the
        inversion of the preconditioner. One iteration (rough solution) is
        usually sufficient, see https://arxiv.org/abs/2511.09546.
      optimizer_precond_regularization_relative_floor (:obj:`float`):
        Lower bound for the regularization term in the preconditioner relative
        to the Rayleigh quotient of the normalized metric at the current
        tensor ``1 / <A, A>``. Zero disables the bound.
      optimizer_precond_max_relative_residual (:obj:`float`):
        Maximal relative residual ``|P x - b| / |b|`` of the GMRES solution of
        the preconditioner. JAX does not report the convergence of GMRES, so
        the residual is checked explicitly and the unpreconditioned direction
        is used above this value. A rough solution is intended (see
        https://arxiv.org/abs/2511.09546), so the default only rejects
        solutions which are not better than no solution at all.
      optimizer_use_norm_preserving_retraction (:obj:`bool`):
        Restrict each optimized tensor to the manifold of tensors with fixed
        norm 1. The tensors are normalized at the start of the optimization,
        steps are performed by a norm-preserving retraction and the tangent
        vectors of previous steps (CG, L-BFGS) are transported to the new
        point on the manifold.
      optimizer_precond_regularization_factor (:obj:`float`):
        Prefactor for regularization term in the preconditioner.
      optimizer_precond_regularization_floor (:obj:`float`):
        Floor for regularization term in the preconditioner.
      line_search_method (:obj:`Line_Search_Methods`):
        Method used for the line search routine.
      line_search_initial_step_size (:obj:`float`):
        Initial step size for the line search routine.
      line_search_reduction_factor (:obj:`float`):
        Reduction factor between two line search steps.
      line_search_max_steps (:obj:`int`):
        Maximal number of steps in the line search routine.
      line_search_armijo_const (:obj:`float`):
        Constant used in Armijo line search method.
      line_search_wolfe_const (:obj:`float`):
        Constant used in Wolfe line search method.
      line_search_use_last_step_size (:obj:`bool`):
        Flag if the line search should start from the step size of the
        previous optimizer step.
      line_search_hager_zhang_quad_step (:obj:`bool`):
        Use QuadStep method in Hager-Zhang line search to find initial
        step size.
      line_search_hager_zhang_quasi_newton_initial_step (:obj:`bool`):
        Start the Hager-Zhang line search with step size 1 if the descent
        direction is a L-BFGS direction. This skips the QuadStep estimate and
        saves one evaluation per step. Directions reset to the gradient use
        the usual initial step size.
      line_search_hager_zhang_delta (:obj:`float`):
        Constant used in Hager-Zhang line search method.
      line_search_hager_zhang_sigma (:obj:`float`):
        Constant used in Hager-Zhang line search method.
      line_search_hager_zhang_psi_0 (:obj:`float`):
        Constant used in Hager-Zhang line search method.
      line_search_hager_zhang_psi_1 (:obj:`float`):
        Constant used in Hager-Zhang line search method.
      line_search_hager_zhang_psi_2 (:obj:`float`):
        Constant used in Hager-Zhang line search method.
      line_search_hager_zhang_eps (:obj:`float`):
        Constant used in Hager-Zhang line search method.
      line_search_hager_zhang_theta (:obj:`float`):
        Constant used in Hager-Zhang line search method.
      line_search_hager_zhang_gamma (:obj:`float`):
        Constant used in Hager-Zhang line search method.
      line_search_hager_zhang_rho (:obj:`float`):
        Constant used in Hager-Zhang line search method.
      line_search_hager_zhang_eps_use_grad_norm (:obj:`bool`):
        Use norm of gradient multiplied by
        :obj:`VariPEPS_Config.line_search_hager_zhang_eps_grad_norm_factor` to
        calculate eps value in Hager-Zhang line search. If disabled, the fixed
        value from config parameter
        :obj:`VariPEPS_Config.line_search_hager_zhang_eps` is used.
      line_search_hager_zhang_eps_grad_norm_factor (:obj:`float`):
        Factor used for gradient based eps calculation. See parameter
        :obj:`VariPEPS_Config.line_search_hager_zhang_eps_use_grad_norm`
        for details.
      line_search_hager_zhang_return_best_trial (:obj:`bool`):
        If the Hager-Zhang line search ends without a step fulfilling the
        (approximate) Wolfe conditions, return the trial step with the lowest
        cost function which fulfills the sufficient decrease condition and
        lowers the cost function by more than eps instead of failing. The
        descent direction is reset afterwards since the curvature condition
        may be violated.
      line_search_hager_zhang_approx_wolfe_switch (:obj:`bool`):
        Accept steps by the approximate Wolfe conditions of the Hager-Zhang
        method only after the change of the cost function in an optimizer
        step dropped below
        :obj:`VariPEPS_Config.line_search_hager_zhang_omega` times a running
        average of the absolute cost function, or after a line search with the
        standard Wolfe conditions failed. Before, steps have to decrease the
        cost function.
      line_search_hager_zhang_omega (:obj:`float`):
        Relative change of the cost function to switch to the approximate
        Wolfe conditions.
      line_search_hager_zhang_average_decay (:obj:`float`):
        Decay factor of the running average of the absolute cost function.
      line_search_hager_zhang_stop_below_eps (:obj:`bool`):
        Stop the Hager-Zhang line search without a step as soon as the upper
        bound of the step size interval is so small that no trial step can
        decrease the cost function by more than eps. Only sensible if eps is of
        the order of the noise of the cost function.
      spiral_wavevector_type (:obj:`Wavevector_Type`):
        Type of wavevector to be used (only positive/symmetric interval/...).
      slurm_restart_mode (:obj:`Slurm_Restart_Mode`):
        Mode of operation to restart slurm job if maximal runtime is reached.
      jax_compilation_cache_memory_factor (:obj:`float`):
        Deprecated and without effect. It limited the size of the directory of
        the persistent jax compilation cache, not the memory used by compiled
        functions. The persistent cache can be enabled by the environment
        variable ``JAX_COMPILATION_CACHE_DIR``. The in-memory caches are cleared
        by the optimizer if the environment dimensions change.
    """

    # AD config
    ad_custom_print_steps: bool = False
    ad_custom_verbose_output: bool = False
    ad_custom_gmres_relative_eps: float = 1e-7
    ad_custom_gmres_krylov_subspace_size: int = 30
    ad_custom_convergence_eps: float = 1e-7
    ad_custom_max_steps: int = 75
    ad_custom_fixed_point_method: Grad_Fixed_Point_Method = (
        Grad_Fixed_Point_Method.LINEAR_SOLVER
    )
    checkpointing_ncon: bool = False
    checkpointing_projectors: bool = False
    contraction_slicing_max_bytes: int = -1
    contraction_slicing_checkpoint: bool = False
    contraction_slicing_min_bytes: int = 2**30
    contraction_slicing_plan_dir: str = ""
    contraction_backend: Contraction_Backend = Contraction_Backend.JAX

    # CTMRG routine
    ctmrg_convergence_eps: float = 1e-7
    ctmrg_enforce_elementwise_convergence: bool = True
    ctmrg_max_steps: int = 75
    ctmrg_early_stop: bool = False
    ctmrg_early_stop_window: int = 10
    ctmrg_early_stop_frozen_tolerance: float = 1e-3
    ctmrg_early_stop_fit_tolerance: float = 5e-2
    ctmrg_early_stop_max_measure: float = 1e-3
    ctmrg_early_stop_safety_factor: float = 2.0
    ctmrg_print_steps: bool = False
    ctmrg_verbose_output: bool = False
    ctmrg_save_not_converged_state: bool = False
    ctmrg_save_not_converged_state_dir: str = "ctmrg_not_converged"
    ctmrg_truncation_eps: float = 1e-12
    ctmrg_multiplet_eps: float = 1e-4
    ctmrg_fail_if_not_converged: bool = True
    ctmrg_full_projector_method: Projector_Method = Projector_Method.FISHMAN
    ctmrg_increase_truncation_eps: bool = True
    ctmrg_increase_truncation_eps_factor: float = 100.0
    ctmrg_increase_truncation_eps_max_value: float = 1e-6
    ctmrg_heuristic_increase_chi: bool = True
    ctmrg_heuristic_increase_chi_threshold: float = 1e-6
    ctmrg_heuristic_increase_chi_step_size: int = 2
    ctmrg_heuristic_decrease_chi: bool = True
    ctmrg_heuristic_decrease_chi_step_size: int = 1
    ctmrg_qr_power_iterations: int = 2
    ctmrg_qr_oversampling_factor: float = 0.2
    ctmrg_qr_min_oversampling: int = 10
    ctmrg_fishman_qr_oversampling_factor: float = 5.0

    # Triangular CTMRG routine
    triangular_ctmrg_use_split: bool = False

    # SVD
    svd_algorithm: SVD_Algorithm = SVD_Algorithm.DEFAULT
    svd_sign_fix_eps: float = 1e-1
    svd_ad_use_lorentz_broadening: bool = False
    svd_ad_lorentz_broadening_eps: float = 1e-13
    svd_gpu_nan_fallback: bool = False

    # Optimizer
    optimizer_method: Optimizing_Methods = Optimizing_Methods.L_BFGS
    optimizer_max_steps: int = 300
    optimizer_convergence_eps: float = 1e-5
    optimizer_fail_if_no_step_size_found: bool = False
    optimizer_l_bfgs_maxlen: int = 15
    optimizer_preconverge_with_half_projectors: bool = False
    optimizer_preconverge_with_half_projectors_eps: float = 1e-3
    optimizer_autosave_step_count: int = 2
    optimizer_random_noise_eps: float = 1e-4
    optimizer_random_noise_max_retries: int = 5
    optimizer_random_noise_relative_amplitude: float = 1e-1
    optimizer_reuse_env_eps: float = 1e-3
    optimizer_use_preconditioning: bool = True
    optimizer_precond_gmres_krylov_subspace_size: int = 30
    optimizer_precond_gmres_maxiter: int = 1
    optimizer_precond_regularization_relative_floor: float = 0.0
    optimizer_precond_max_relative_residual: float = 1.0
    optimizer_use_norm_preserving_retraction: bool = True
    optimizer_precond_regularization_factor: float = 1e-1
    optimizer_precond_regularization_floor: float = 1e-12

    # Line search
    line_search_method: Line_Search_Methods = Line_Search_Methods.HAGERZHANG
    line_search_initial_step_size: float = 1.0
    line_search_reduction_factor: float = 0.5
    line_search_max_steps: int = 15
    line_search_armijo_const: float = 1e-4
    line_search_wolfe_const: float = 0.9
    line_search_use_last_step_size: bool = False

    line_search_hager_zhang_quad_step: bool = True
    line_search_hager_zhang_quasi_newton_initial_step: bool = False
    line_search_hager_zhang_delta: float = 0.1
    line_search_hager_zhang_sigma: float = 0.9
    line_search_hager_zhang_psi_0: float = 0.01
    line_search_hager_zhang_psi_1: float = 0.1
    line_search_hager_zhang_psi_2: float = 2.0
    line_search_hager_zhang_eps: float = 1e-7
    line_search_hager_zhang_theta: float = 0.5
    line_search_hager_zhang_gamma: float = 0.66
    line_search_hager_zhang_rho: float = 5
    line_search_hager_zhang_eps_use_grad_norm: bool = True
    line_search_hager_zhang_eps_grad_norm_factor: float = 1e-2
    line_search_hager_zhang_return_best_trial: bool = True
    line_search_hager_zhang_approx_wolfe_switch: bool = False
    line_search_hager_zhang_omega: float = 1e-3
    line_search_hager_zhang_average_decay: float = 0.7
    line_search_hager_zhang_stop_below_eps: bool = False

    # Spiral PEPS
    spiral_wavevector_type: Wavevector_Type = Wavevector_Type.TWO_PI_POSITIVE_ONLY

    # Slurm
    slurm_restart_mode: Slurm_Restart_Mode = Slurm_Restart_Mode.WRITE_NEED_RESTART_FILE

    # JAX related settings
    jax_compilation_cache_memory_factor: float = 0.5

    def update(self, name: str, value: Any) -> NoReturn:
        self.__setattr__(name, value)

    def __setattr__(self, name: str, value: Any) -> NoReturn:
        try:
            field = self.__dataclass_fields__[name]
        except KeyError as e:
            raise KeyError(f"Unknown config option '{name}'.") from e

        if not type(value) is field.type:
            if field.type is float and type(value) is int:
                value = float(value)
            elif (
                field.type is float
                and hasattr(value, "dtype")
                and (
                    np.issubdtype(value.dtype, np.floating)
                    or np.issubdtype(value.dtype, np.integer)
                )
                and value.size == 1
            ):
                if value.ndim > 0:
                    value = value.reshape(-1)[0]
                value = float(value)
            elif (
                field.type is int
                and hasattr(value, "dtype")
                and np.issubdtype(value.dtype, np.integer)
                and value.size == 1
            ):
                if value.ndim > 0:
                    value = value.reshape(-1)[0]
                value = int(value)
            elif (
                field.type is bool
                and hasattr(value, "dtype")
                and np.isdtype(value.dtype, np.bool)
                and value.size == 1
            ):
                if value.ndim > 0:
                    value = value.reshape(-1)[0]
                value = bool(value)
            else:
                raise TypeError(
                    f"Type mismatch for option '{name}', got '{type(value)}', expected '{field.type}'."
                )

        changed = name in self.__dict__ and self.__dict__[name] != value

        super().__setattr__(name, value)

        # Many functions read the global config at trace time, but their JAX
        # caches do not depend on it. Clear the caches if an option of the
        # global config is changed, so the new value is not silently ignored
        # for functions which were traced before. This is not needed for
        # options which are never read from the global config in traced code.
        if (
            changed
            and self is globals().get("config")
            and name not in _NO_CACHE_CLEAR_OPTIONS
            and not name.startswith(_NO_CACHE_CLEAR_PREFIXES)
        ):
            jax.clear_caches()

    def update_from_config_dict(self, new_config):
        for k in self.__dataclass_fields__:
            setattr(self, k, new_config.get(k, self.__dataclass_fields__[k].default))

    def update_from_config_object(self, new_config):
        for k in self.__dataclass_fields__:
            setattr(
                self, k, getattr(new_config, k, self.__dataclass_fields__[k].default)
            )

    def make_ctmrg_config(self) -> _CTMRG_Inner_Config:
        """
        Subset of the config used inside the jitted CTMRG routines.
        """
        data = {k: getattr(self, k) for k in _CTMRG_Inner_Config.__dataclass_fields__}

        return _CTMRG_Inner_Config(**data)

    def tree_flatten(self) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        aux_data = (
            {name: getattr(self, name) for name in self.__dataclass_fields__.keys()},
        )

        return ((), aux_data)

    @classmethod
    def tree_unflatten(
        cls: Type[T_VariPEPS_Config],
        aux_data: Tuple[Any, ...],
        children: Tuple[Any, ...],
    ) -> T_VariPEPS_Config:
        (data_dict,) = aux_data

        return cls(**data_dict)


config = VariPEPS_Config()


class ConfigModuleWrapper:
    __slots__ = {
        "Optimizing_Methods",
        "Line_Search_Methods",
        "Projector_Method",
        "Wavevector_Type",
        "Grad_Fixed_Point_Method",
        "Slurm_Restart_Mode",
        "SVD_Algorithm",
        "Contraction_Backend",
        "VariPEPS_Config",
        "_CTMRG_Inner_Config",
        "config",
    }

    def __init__(self):
        for e in self.__slots__:
            setattr(self, e, globals()[e])

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in self.__slots__:
            return super().__getattr__(name)
        else:
            return getattr(self.config, name)

    def __setattr__(self, name: str, value: Any) -> NoReturn:
        if not name.startswith("__") and name not in self.__slots__:
            setattr(self.config, name, value)
        elif not hasattr(self, name):
            super().__setattr__(name, value)
        else:
            raise AttributeError(f"Attribute '{name}' is write-protected.")


wrapper = ConfigModuleWrapper()
