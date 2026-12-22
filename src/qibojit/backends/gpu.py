"""Module defining the Cupy and CuQuantum backends."""

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, DTypeLike
from qibo import Circuit
from qibo.backends import Backend
from qibo.config import log, raise_error
from qibo.gates.abstract import Gate, ParametrizedGate
from qibo.gates.gates import Unitary
from qibo.gates.measurements import M
from qibo.gates.special import CallbackGate, FusedGate
from qibo.result import CircuitResult, MeasurementOutcomes, QuantumState
from scipy import sparse
from scipy.linalg import cossin, logm, schur

from qibojit.backends.cpu import NumbaBackend
from qibojit.backends.matrices import (
    CupyMatrices,
    CustomCuQuantumMatrices,
    CustomMatrices,
)
from qibojit.custom_operators import raw_kernels
from qibojit.custom_operators.ops import measure_frequencies

if TYPE_CHECKING:
    from qibo.gates import Channel

GATE_OPS = {
    "X": "apply_x",
    "CNOT": "apply_x",
    "TOFFOLI": "apply_x",
    "Y": "apply_y",
    "Z": "apply_z",
    "CY": "apply_y",
    "CZ": "apply_z",
    "U1": "apply_z_pow",
    "CU1": "apply_z_pow",
    "SWAP": "apply_swap",
    "fSim": "apply_fsim",
    "GeneralizedfSim": "apply_fsim",
}


class CupyBackend(Backend):  # pragma: no cover
    # CI does not have GPUs

    DEFAULT_BLOCK_SIZE = 1024
    MAX_NUM_TARGETS = 7

    def __init__(self):
        super().__init__()

        import cupy as cp
        import cupy_backends
        import cupyx.scipy.sparse as cp_sparse

        self.engine = cp
        self.np_sparse = sparse
        self.cp_sparse = cp_sparse
        self.is_hip = cupy_backends.cuda.api.runtime.is_hip
        self.measure_frequencies_op = measure_frequencies
        # number of available GPUs (for multigpu)
        self.ngpus = self.engine.cuda.runtime.getDeviceCount()

        self.name = "qibojit"
        self.platform = "cupy"
        self.versions["cupy"] = self.engine.__version__

        self.supports_multigpu = True
        self.numeric_types += (
            self.int32,
            self.int64,
            self.float32,
            self.float64,
            self.complex64,
            self.complex128,
        )
        self.tensor_types = (np.ndarray, self.engine.ndarray)

        self.device = "/GPU:0"
        self.matrices = CupyMatrices(self.dtype)
        self.custom_matrices = CustomMatrices(self.dtype)
        self.custom_matrices._cast = self.matrices._cast

        try:
            if not self.engine.cuda.runtime.getDeviceCount():  # pragma: no cover
                raise RuntimeError(
                    "Cannot use ``cupy`` backend if GPU is not available."
                )
        except self.engine.cuda.runtime.CUDARuntimeError as exc:
            raise ImportError("Could not detect ``cupy`` compatible devices.") from exc

        self.kernels = (
            "apply_gate",
            "apply_x",
            "apply_y",
            "apply_z",
            "apply_z_pow",
            "apply_two_qubit_gate",
            "apply_fsim",
            "apply_swap",
        )

        # load core kernels
        self.gates = {}

        type_replacements = {
            "float32": "float",
            "float64": "double",
            "complex64": "thrust::complex<float>",
            "complex128": "thrust::complex<double>",
        }

        def kernel_loader(name, dtype):
            code = getattr(raw_kernels, name)
            code = code.replace("T", type_replacements[dtype])
            if name == "initial_state_kernel":
                body = (
                    "state[0] = 1;"
                    if dtype in ("float32", "float64")
                    else f"state[0] = {type_replacements[dtype]}(1, 0);"
                )
                code = code.replace("<BODY>", body)
            gate = self.engine.RawKernel(code, name, ("--std=c++17",))
            self.gates[f"{name}_{dtype}"] = gate

        for dtype, _ in type_replacements.items():
            for name in self.kernels:
                kernel_loader(f"{name}_kernel", dtype)
                kernel_loader(f"multicontrol_{name}_kernel", dtype)
            kernel_loader("collapse_state_kernel", dtype)
            kernel_loader("initial_state_kernel", dtype)

        # load multiqubit kernels
        name = "apply_multi_qubit_gate_kernel"
        for ntargets in range(3, self.MAX_NUM_TARGETS + 1):
            for dtype, ctype in type_replacements.items():
                code = getattr(raw_kernels, name)
                code = code.replace("T", ctype)
                code = code.replace("nsubstates", str(2**ntargets))
                code = code.replace("MAX_BLOCK_SIZE", str(self.DEFAULT_BLOCK_SIZE))
                gate = self.engine.RawKernel(code, name, ("--std=c++17",))
                self.gates[f"{name}_{dtype}_{ntargets}"] = gate

    def cast(
        self, array: ArrayLike, dtype: DTypeLike | None = None, copy: bool = False
    ) -> ArrayLike:
        """Cast an object as the array type of the current backend.

        Args:
            array (ArrayLike): Object to cast to array.
            dtype (str or type, optional): data type of ``array`` after casting.
                Options are ``"complex128"``, ``"complex64"``, ``"float64"``,
                or ``"float32"``. If ``None``, defaults to ``Backend.dtype``.
                Defaults to ``None``.
            copy (bool, optional): If ``True`` a copy of the object is created in memory.
                Defaults to ``False``.

        Returns:
            ArrayLike: ``array`` casted to ``dtype``, possibly copied in memory.
        """
        if dtype is None:
            dtype = self.dtype

        if self.cp_sparse.issparse(array):
            if dtype != array.dtype:
                return array.astype(dtype)

            return array

        if self.np_sparse.issparse(array):
            class_ = getattr(self.cp_sparse, array.__class__.__name__)

            return class_(array, dtype=dtype)

        if isinstance(array, self.engine.ndarray) and copy:
            return self.engine.copy(self.engine.asarray(array, dtype=dtype))

        return self.engine.asarray(array, dtype=dtype)

    def is_sparse(self, array: ArrayLike) -> bool:
        """Determine if a given array is a sparse tensor.

        Args:
            array (ArrayLike): array to determine the sparsity of.

        Returns:
            bool: ``True`` if ``array`` is sparse, ``False`` otherwise.
        """
        return self.cp_sparse.issparse(array) or self.np_sparse.issparse(array)

    def set_device(self, device: str) -> None:
        """Set simulation device. Works in-place.

        Args:
            device (str): Device index, *e.g.* ``/CPU:0`` for CPU, or ``/GPU:1`` for
                the second GPU in a multi-GPU environment.
        """
        if "GPU" not in device:
            raise_error(
                ValueError, f"Device {device} is not available for {self} backend."
            )
        self.device = device

    def set_dtype(self, dtype: DTypeLike | str) -> None:
        """Set data type of arrays created using the backend. Works in-place.

        Besides the standard matrices, also rebuilds the custom matrices used by the
        ``cupy`` kernels, so that both always share the backend's data type.

        Args:
            dtype (DTypeLike or str): the options are the following: ``complex128``,
                ``complex64``, ``float64``, and ``float32``.
        """
        if dtype != self.dtype:
            super().set_dtype(dtype)
            if self.custom_matrices:
                self.custom_matrices = CustomMatrices(self.dtype)
                self.custom_matrices._cast = self.matrices._cast

    def set_seed(self, seed: int) -> None:
        """Set the seed of the random number generator. Works in-place.

        Args:
            seed (int or None): seed to be set. If ``None``, seed is random.
        """
        np.random.seed(seed)
        self.engine.random.seed(seed)

    def set_threads(self, nthreads: int) -> None:
        """Set number of threads for CPU backend simulations that accept it. Works in-place.

        Args:
            nthreads (int): Number of threads.
        """
        import numba

        numba.set_num_threads(nthreads)
        self.nthreads = nthreads

    def to_numpy(self, array: ArrayLike) -> ArrayLike:
        """Convert ``array`` to a ``numpy.ndarray``.

        Args:
            array (ArrayLike): array to be converted to ``numpy.ndarray``.

        Returns:
            ArrayLike: Original array converted to ``numpy.ndarray``.
        """
        if isinstance(array, self.engine.ndarray):
            return array.get()

        if (
            isinstance(array, list)
            and array != []
            and not isinstance(array[0], (str, np.str_))
        ):
            return self.engine.asarray(array).get()

        if self.cp_sparse.issparse(array):
            return array.toarray().get()

        if self.np_sparse.issparse(array):
            return array.toarray()

        return np.asarray(array)

    ########################################################################################
    ######## Methods related to array manipulation                                  ########
    ########################################################################################

    def add_at(
        self, array_1: ArrayLike, indices: ArrayLike, array_2: ArrayLike
    ) -> ArrayLike:
        """Add ``array_2`` to ``array_1`` at specified ``indices``. Works in-place.

        Handles separate handling of real and imaginary components for complex arrays.

        Args:
            array_1 (ArrayLike): Output array to be modified.
            indices (ArrayLike): Indices at which to add elements.
            array_2 (ArrayLike): Input array with elements to add.
        """
        size = array_1.shape[0]
        if indices.size > 0:
            if self.engine.any(indices >= size) or self.engine.any(indices < -size):
                raise_error(IndexError, "Indices are out of bounds")

        a1_complex = self.engine.iscomplexobj(array_1)
        a2_complex = self.engine.iscomplexobj(array_2)

        if a1_complex or a2_complex:
            a1_real = array_1.real
            a1_imag = array_1.imag if a1_complex else self.zeros_like(array_1)
            a2_real = array_2.real
            a2_imag = array_2.imag if a2_complex else self.zeros_like(array_2)
            self.engine.add.at(a1_real, indices, a2_real)
            self.engine.add.at(a1_imag, indices, a2_imag)
        else:
            self.engine.add.at(array_1, indices, array_2)

    def block(self, arrays: ArrayLike) -> ArrayLike:
        """Assemble an array from nested lists of blocks.

        Reproduces :func:`numpy.block` with recursive calls to
        :meth:`qibo.backends.abstract.Backend.concatenate`, since ``cupy`` does not provide
        a native ``block`` function. Blocks in the innermost lists are concatenated along
        the last axis, blocks in the next level along the second-to-last axis, and so on.
        Blocks with fewer dimensions than the result are promoted by prepending axes of
        length :math:`1`.

        Args:
            arrays (ArrayLike or list): nested lists of arrays or scalars. All lists must
                be non-empty and nested to the same depth.

        Returns:
            ArrayLike: Array assembled from the given blocks.
        """
        if not isinstance(arrays, list):
            return self.engine.asarray(arrays)

        if not arrays:
            raise_error(ValueError, "Lists in ``arrays`` cannot be empty.")

        depths = []
        for elem in arrays:
            depth = 0
            while isinstance(elem, list):
                if not elem:
                    raise_error(ValueError, "Lists in ``arrays`` cannot be empty.")
                elem = elem[0]
                depth += 1
            depths.append(depth)

        if len(set(depths)) > 1:
            raise_error(
                ValueError,
                f"List depths in ``arrays`` are mismatched: found depths {depths}.",
            )

        depth = depths[0] + 1
        blocks = [self.block(elem) for elem in arrays]
        ndim = max(depth, *(len(blk.shape) for blk in blocks))
        blocks = [
            self.reshape(blk, (1,) * (ndim - len(blk.shape)) + tuple(blk.shape))
            for blk in blocks
        ]

        return self.concatenate(blocks, axis=-depth)

    def block_diag(self, *arrays: ArrayLike) -> ArrayLike:
        """Create a block diagonal array from provided ``arrays``.

        Args:
            arrays (ArrayLike): input arrays.

        Returns:
            ArrayLike: Array with ``arrays`` on the diagonal of the last two dimensions.
        """
        from cupyx.scipy.linalg import (
            block_diag,
        )

        return block_diag(*arrays)

    def coo_matrix(self, array: ArrayLike, **kwargs) -> ArrayLike:  # pragma: no cover
        """Return the sparse version of ``array`` in coordinate format.

        Also known as the ``ijv`` or ``triplet`` format.

        Args:
            array (ArrayLike): input array.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            ArrayLike: The coordinate-format version of ``array``.
        """
        return self.cp_sparse.coo_matrix(array, **kwargs)

    def cosine_sin_decomposition(
        self, array: ArrayLike, block_nrows: int, block_ncols: int
    ) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
        """Calculate the Cosine-Sine Decomposition of a unitary ``array``.

        Args:
            array (ArrayLike): unitary matrix to be decomposed.
            block_nrows (int): number of rows of the upper left block of ``array``.
            block_ncols (int): number of columns of the upper left block of ``array``.

        Returns:
            Tuple[ArrayLike, ArrayLike, ArrayLike]: Block-diagonal left unitary,
            cosine-sine matrix, and block-diagonal right unitary, in that order.
        """
        log.warning(
            "Falling back to CPU due to lack of native ``linalg.cossin`` "
            + "implementation in ``cupy``."
        )

        left, cosine_sine, right = cossin(
            self.to_numpy(array), p=block_nrows, q=block_ncols
        )

        return (
            self.cast(left, dtype=left.dtype),
            self.cast(cosine_sine, dtype=cosine_sine.dtype),
            self.cast(right, dtype=right.dtype),
        )

    def csr_matrix(self, array: ArrayLike, **kwargs) -> ArrayLike:  # pragma: no cover
        """Return the sparse version of ``array`` in compressed sparse row format.

        Args:
            array (ArrayLike): input array.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            ArrayLike: The compressed-sparse-row version of ``array``.
        """
        return self.cp_sparse.csr_matrix(array, **kwargs)

    def eig(self, array: ArrayLike, **kwargs) -> ArrayLike:
        """Compute the eigenvalues and right eigenvectors of a two-dimensional ``array``.

        Args:
            array (ArrayLike): input array.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            Tuple[ArrayLike, ArrayLike]: Tuple with, respectively, array of eigenvalues and
            array of column-stacked eigenvectors.
        """
        cp_version = self.versions["cupy"]
        cp_version = int(cp_version.split(".")[0])

        if cp_version <= 13:
            log.warning(
                "Falling back to CPU due to lack of native ``linalg.eig`` implementation in"
                + "``cupy==%s``.",
                self.versions["cupy"],
            )

            eigvals, eigvecs = np.linalg.eig(self.to_numpy(array), **kwargs)
            eigvals = self.cast(eigvals, dtype=eigvals.dtype)
            eigvecs = self.cast(eigvecs, dtype=eigvecs.dtype)

            return eigvals, eigvecs

        return super().eig(array, **kwargs)

    def eigsh(self, array: ArrayLike, **kwargs) -> ArrayLike:
        """Compute the eigenvalues and right eigenvectors of a two-dimensional sparse ``array``
        that is assumed to be Hermitian.

        Args:
            array (ArrayLike): input sparse array.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            Tuple[ArrayLike, ArrayLike]: Tuple with, respectively, array of eigenvalues and
            array of column-stacked eigenvectors.
        """
        from cupyx.scipy.sparse.linalg import eigsh

        return eigsh(array, **kwargs)

    def eigvals(self, array: ArrayLike, **kwargs) -> ArrayLike:
        """Compute the eigenvalues of a two-dimensional ``array``.

        Args:
            array (ArrayLike): input sparse array.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            ArrayLike: Array of eigenvalues.
        """
        cp_version = self.versions["cupy"]
        cp_version = int(cp_version.split(".")[0])

        if cp_version <= 13:
            log.warning(
                "Falling back to CPU due to lack of native ``linalg.eigvals`` implementation"
                + "in ``cupy==%s``.",
                self.versions["cupy"],
            )

            eigvals = np.linalg.eigvals(self.to_numpy(array), **kwargs)

            return self.cast(eigvals, dtype=eigvals.dtype)

        return super().eigvals(array, **kwargs)

    def erf(self, array: ArrayLike, **kwargs) -> float | complex | ArrayLike:
        """Calculate the element-wise error function of ``array``.

        The error function is defined as

        .. math::
            \\operatorname{erf}(z) = \\frac{2}{\\sqrt{\\pi}} \\int_{0}^{z} e^{-t^{2}} \\, dt \\, .

        Args:
            array (ArrayLike): input array.
            kwargs (optional): additional options for this function.
                For more details, see the documentation of :func:`cupyx.scipy.special.erf`.

        Returns:
            float or complex or ArrayLike: Array with the element-wise error function
            of the elements in ``array``.
        """
        from cupyx.scipy.special import erf

        return erf(array, **kwargs)

    def expm(self, array: ArrayLike) -> ArrayLike:
        """Compute the matrix exponential of an ``array``.

        Args:
            array (ArrayLike): input array.

        Returns:
            ArrayLike: The resulting matrix exponential.
        """
        if self.is_sparse(array):
            from scipy.sparse.linalg import (
                expm,
            )

            log.warning(
                "Falling back to CPU due to lack of native ``cupyx.scipy.sparse.linalg.expm``"
                + "implementation in ``cupy==%s``.",
                self.versions["cupy"],
            )
            if self.cp_sparse.issparse(array):
                # ``.get()`` returns the equivalent ``scipy.sparse`` matrix,
                # unlike ``self.to_numpy``, which densifies sparse arrays.
                array = array.get()
        else:
            from cupyx.scipy.linalg import (
                expm,
            )

        exp_matrix = expm(array)

        return self.cast(exp_matrix, dtype=exp_matrix.dtype)

    def logm(self, array: ArrayLike, **kwargs) -> ArrayLike:
        """Compute the matrix logarithm of an ``array``.

        Args:
            array (ArrayLike): input array.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            ArrayLike: The resulting matrix logarithm.
        """
        log.warning(
            "Falling back to CPU due to lack of native ``linalg.logm``"
            + "implementation in ``cupy``."
        )

        _array = self.to_numpy(array)

        return self.cast(logm(_array, **kwargs), dtype=array.dtype)

    def packbits(
        self, array: ArrayLike, axis: int | None = None, **kwargs
    ) -> ArrayLike:
        """Pack the elements of a binary-valued ``array`` into bits of an unsigned integer array.

        Args:
            array (ArrayLike): array of integers or booleans, whose elements are interpreted
                as bits according to their truth value.
            axis (int, optional): axis along which the bits are packed. If ``None``,
                ``array`` is flattened before packing. Defaults to ``None``.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            ArrayLike: Array of :math:`8`-bit unsigned integers, in which every :math:`8`
            consecutive elements of ``array`` along ``axis`` are packed into a single element,
            with zero padding if the size of ``axis`` is not a multiple of :math:`8`.
        """
        if axis is None:
            return self.engine.packbits(array, **kwargs)

        log.warning(
            "Falling back to CPU due to lack of native ``axis`` support in "
            + "``cupy.packbits``."
        )

        return self.engine.asarray(
            np.packbits(self.to_numpy(array), axis=axis, **kwargs)
        )

    def poly(self, array: ArrayLike, **kwargs) -> ArrayLike:
        """Return the coefficients of the polynomial with the given roots.

        Args:
            array (ArrayLike): roots of the polynomial, or a square matrix
                whose eigenvalues are the roots.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            ArrayLike: Polynomial coefficients, from the highest to the lowest degree.
        """
        array = self.engine.asarray(array)

        if array.ndim == 2:
            array = self.eigvals(array)

        return self.engine.poly(array, **kwargs)

    def random_choice(
        self,
        array: ArrayLike,
        size: int | tuple[int, ...] | None = None,
        replace: bool = True,
        p: ArrayLike | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> ArrayLike:
        """Generate random sample(s) from a given one-dimensional ``array``
        over the probability distribution ``p``.

        Args:
            array (ArrayLike): If a tensor, a random sample is generated from its elements.
                If an ``int``, the random sample is generated as if it were
                ``Backend.arange(array)``.
            size (int or Tuple[int, ...], optional): output shape. If ``None``,
                a single sample is returned. Defaults to ``None``.
            replace (bool, optional): If ``True``, the values in ``array`` can be
                sampled multiple times. If ``False``, values are only sampled once.
                Defaults to ``True``.
            p (ArrayLike, optional): probabilities associated with each entry in ``array``.
                If ``None``, defaults to the uniform distribution. Defaults to ``None``.
            seed (int, optional): a seed to initialize the random number generator. If ``None``,
                a random integer is chosen. Defaults to ``None``.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            ArrayLike: The generated random sample(s).
        """
        dtype = kwargs.get("dtype", self.float64)

        if size is None:
            size = 1

        _array = self.to_numpy(array)
        _prob = None if p is None else self.to_numpy(p)
        if _prob is not None:
            # renormalize: cupy->numpy float32/64 roundtrip can leave the
            # probabilities summing to slightly more/less than 1, which
            # numpy's ``choice`` rejects outright
            _prob = _prob / _prob.sum()

        if seed is not None:
            local_state = np.random.default_rng(seed) if isinstance(seed, int) else seed
            result = local_state.choice(_array, size=size, replace=replace, p=_prob)
        else:
            result = np.random.choice(_array, size=size, replace=replace, p=_prob)

        return self.cast(result, dtype=dtype)

    def repeat(
        self,
        array: ArrayLike,
        repeats: int | list[int] | tuple[int, ...],
        axis: int | None = None,
    ) -> ArrayLike:
        """Return an array with the elements of ``array`` repeated ``repeats`` times.

        Args:
            array (ArrayLike): input array.
            repeats (Union[int, List[int], Tuple[int, ...]]): the number of repetitions for each
                element. ``repeats`` is broadcasted to fit the shape of the given axis.
            axis (int, optional): axis along which to repeat values. If ``None``, use the flattened
                input ``array``, and return a flat output array. Defaults to ``None``.

        Returns:
            ArrayLike: Array with repeated elements of ``array``.
        """
        if isinstance(array, (int, float, complex)):
            array = self.engine.array(array)

        return super().repeat(array, repeats, axis)

    def roots(self, array: ArrayLike, **kwargs) -> ArrayLike:
        """Return the roots of a polynomial given its coefficients.

        Args:
            array (ArrayLike): polynomial coefficients, from the highest to the
                lowest degree.
            kwargs (optional): additional options for this function.
                For more details, see the corresponding engine's documentation.

        Returns:
            ArrayLike: Roots of the polynomial.
        """
        # coefficients from the lowest to the highest degree, without the trailing
        # zeros, since ``cupy.roots`` only supports symmetric companion matrices
        [coefficients] = self.engine.polynomial.polyutils.as_series(
            [self.engine.asarray(array)[::-1]]
        )

        if coefficients.size < 2:
            return self.engine.array([])

        if coefficients.size == 2:
            return (-coefficients[0] / coefficients[1])[None]

        companion = self.engine.polynomial.polynomial.polycompanion(coefficients)

        return self.eigvals(companion, **kwargs)

    def schur(self, array: ArrayLike, **kwargs) -> tuple[ArrayLike, ArrayLike]:
        """Compute the Schur decomposition of a square ``array``.

        The Schur decomposition of a matrix :math:`A` is :math:`A = Z \\, T \\, Z^{\\dagger}`,
        where :math:`Z` is unitary and :math:`T` is upper triangular, if the complex form
        is requested. If :math:`A` is normal, which is the case of unitary matrices,
        :math:`T` is diagonal.

        Args:
            array (ArrayLike): square input array.
            kwargs (optional): additional options for this function, such as
                ``output="complex"`` to obtain the complex Schur form for real ``array``.
                For more details, see the corresponding engine's documentation.

        Returns:
            Tuple[ArrayLike, ArrayLike]: Schur form :math:`T` and unitary matrix
            :math:`Z`, in that order.
        """
        log.warning(
            "Falling back to CPU due to lack of native ``linalg.schur`` "
            + "implementation in ``cupy``."
        )

        triangular, unitary = schur(self.to_numpy(array), **kwargs)

        return (
            self.cast(triangular, dtype=triangular.dtype),
            self.cast(unitary, dtype=unitary.dtype),
        )

    ########################################################################################
    ######## Methods related to linear algebra operations                           ########
    ########################################################################################

    def matrix_power(
        self,
        matrix: ArrayLike,
        power: float | int,
        precision_singularity: float = 1e-14,
        dtype: ArrayLike | None = None,
    ) -> ArrayLike:
        if not isinstance(power, (float, int)):
            raise_error(
                TypeError,
                f"``power`` must be either float or int, but it is type {type(power)}.",
            )

        if dtype is None:
            dtype = self.dtype

        if isinstance(power, int) and power >= 0.0:
            return self.engine.linalg.matrix_power(matrix, power)

        if power < 0.0:
            # negative powers of singular matrices via SVD
            determinant = self.det(matrix)
            if abs(determinant) < precision_singularity:
                return self._negative_power_singular_matrix(
                    matrix,
                    power,
                    precision_singularity,
                )

        from scipy.linalg import fractional_matrix_power

        log.warning(
            "Falling back to CPU due to lack of native ``linalg.fractional_matrix_power``"
            + "implementation in ``cupy==%s``.",
            self.versions["cupy"],
        )

        copied = self.to_numpy(matrix)
        copied = fractional_matrix_power(copied, power)

        return self.cast(copied, dtype=dtype)

    ########################################################################################
    ######## Methods related to the creation and manipulation of quantum objects    ########
    ########################################################################################

    def maximally_mixed_state(
        self, nqubits: int, dtype: DTypeLike | None = None
    ) -> ArrayLike:
        if dtype is None:
            dtype = self.dtype

        self._validate_nqubits(nqubits, density_matrix=True)
        n = 1 << nqubits
        state = self.identity(n, dtype=dtype)
        self.engine.cuda.stream.get_current_stream().synchronize()

        return state / n

    def zero_state(
        self,
        nqubits: int,
        density_matrix: bool = False,
        dtype: DTypeLike | None = None,
    ) -> ArrayLike:
        if dtype is None:
            dtype = self.dtype

        self._validate_nqubits(nqubits, density_matrix=density_matrix)

        # the kernel must match the dtype of ``state``, not the backend's default dtype
        kernel = self.gates.get(f"initial_state_kernel_{self.engine.dtype(dtype)}")
        if kernel is None:
            # no custom kernel for this dtype, e.g. integer dtypes
            return super().zero_state(
                nqubits, density_matrix=density_matrix, dtype=dtype
            )

        n = 1 << nqubits
        shape = n * n if density_matrix else n
        state = self.zeros(shape, dtype=dtype)
        kernel((1,), (1,), [state])
        self.engine.cuda.stream.get_current_stream().synchronize()

        return state.reshape((n, n)) if density_matrix else state

    ########################################################################################
    ######## Methods related to circuit execution                                   ########
    ########################################################################################

    def apply_gate(
        self, gate: Gate, state: ArrayLike, nqubits: int, inverse: bool = False
    ) -> ArrayLike:
        density_matrix = bool(len(state.shape) == 2)

        if density_matrix:
            return self._apply_gate_density_matrix(gate, state, nqubits, inverse)

        return self._apply_gate(gate, state, nqubits)

    def collapse_state(
        self,
        state: ArrayLike,
        qubits: tuple[int, ...] | list[int],
        shot: int,
        nqubits: int,
        normalize: bool = True,
        density_matrix: bool = False,
    ) -> ArrayLike:
        if density_matrix:
            # the CUDA kernel below assumes a flat state vector of size
            # 2**nqubits and normalizes by the L2 norm; neither is correct
            # for a (2**nqubits, 2**nqubits) density matrix, which needs the
            # generic reshape/transpose-based collapse, normalized by trace.
            return self._collapse_density_matrix(
                state, qubits, shot, nqubits, normalize
            )

        ntargets = len(qubits)
        nstates = 1 << (nqubits - ntargets)
        nblocks, block_size = self._calculate_blocks(nstates)

        shot = int(shot[0]) if hasattr(shot, "__len__") else int(shot)

        state = self.cast(state, dtype=state.dtype)
        qubits = self.cast(
            [nqubits - q - 1 for q in reversed(qubits)], dtype=self.int32
        )
        args = [state, nstates, qubits, shot, ntargets]
        kernel = self.gates.get(f"collapse_state_kernel_{self.dtype}")
        kernel((nblocks,), (block_size,), args)
        self.engine.cuda.stream.get_current_stream().synchronize()

        if normalize:
            norm = self.sqrt(self.sum(self.abs(state) ** 2))
            state = state / norm

        return state

    def execute_distributed_circuit(
        self,
        circuit: Circuit,
        initial_state: ArrayLike | None = None,
        nshots: int = 1000,
    ) -> CircuitResult | MeasurementOutcomes | QuantumState:
        import joblib

        if not circuit.queues.queues:
            circuit.queues.set(circuit.queue)

        try:
            cpu_backend = NumbaBackend()
            cpu_backend.set_dtype(self.dtype)
            ops = MultiGpuOps(self, cpu_backend, circuit)

            if initial_state is None:
                # Generate pieces for |000...0> state
                pieces = [cpu_backend.zero_state(circuit.nlocal)]
                pieces.extend(
                    cpu_backend.zeros(2**circuit.nlocal, dtype=self.dtype)
                    for _ in range(circuit.ndevices - 1)
                )
            elif isinstance(initial_state, (CircuitResult, QuantumState)):
                # TODO: Implement this
                if isinstance(initial_state.execution_result, list):
                    pieces = initial_state.execution_result
                else:
                    pieces = ops.to_pieces(initial_state.state())
            elif isinstance(initial_state, self.tensor_types):
                pieces = ops.to_pieces(initial_state)
            else:
                raise_error(
                    TypeError,
                    f"Initial state type {type(initial_state)} is not supported by "
                    + "distributed circuits.",
                )
            for gate in circuit.queue:
                if isinstance(gate, M):
                    gate.result.backend = CupyBackend()
            special_gates = iter(circuit.queues.special_queue)
            for queues in circuit.queues.queues:
                if queues:  # standard gate
                    config = circuit.queues.device_to_ids.items()
                    pool = joblib.Parallel(n_jobs=circuit.ndevices, prefer="threads")
                    pool(
                        joblib.delayed(ops.apply_gates)(pieces, queues, ids, device)
                        for device, ids in config
                    )

                else:  # special gate
                    gate = next(special_gates)
                    if isinstance(gate, tuple):  # SWAP global-local qubit
                        global_qubit, local_qubit = gate
                        pieces = ops.swap(pieces, global_qubit, local_qubit)
                    else:
                        pieces = ops.apply_special_gate(pieces, gate)

            for gate in special_gates:  # pragma: no cover
                pieces = ops.apply_special_gate(pieces, gate)

            # MultiGpuOps assembles pieces (kept as plain numpy arrays for
            # CPU-side joblib orchestration) into the final state using
            # plain numpy calls, so it comes back as a numpy array; cast it
            # to the backend's own tensor type before wrapping it in a
            # QuantumState/CircuitResult, whose generic methods assume a
            # backend-native tensor.
            state = self.cast(ops.to_tensor(pieces), dtype=self.dtype)

            if circuit.has_unitary_channel:
                # here we necessarily have `density_matrix=True`, otherwise
                # execute_circuit_repeated would have been called
                if circuit.measurements:
                    circuit._final_state = CircuitResult(
                        state, circuit.measurements, self, nshots=nshots
                    )
                    return circuit._final_state

                circuit._final_state = QuantumState(state, self)
                return circuit._final_state

            if circuit.measurements:
                circuit._final_state = CircuitResult(
                    state, circuit.measurements, self, nshots=nshots
                )
                return circuit._final_state

            circuit._final_state = QuantumState(state, self)

            return circuit._final_state

        except self.oom_error:
            raise_error(
                RuntimeError,
                "State does not fit in memory during distributed "
                "execution. Please create a new circuit with "
                "different device configuration and try again.",
            )

    ########################################################################################
    ######## Methods related to the execution and post-processing of measurements   ########
    ########################################################################################

    def calculate_frequencies(self, samples: ArrayLike) -> Counter:
        # necessary since `cupy` does not deal with strings natively
        samples = self.to_numpy(samples)
        res, counts = np.unique(samples, return_counts=True)
        return Counter(dict(zip(list(res), list(counts))))

    def calculate_probabilities(
        self,
        state: ArrayLike,
        qubits: list[int] | tuple[int, ...],
        nqubits: int,
        density_matrix: bool = False,
    ) -> ArrayLike:
        try:
            probs = super().calculate_probabilities(
                state, qubits, nqubits, density_matrix
            )
        except MemoryError:
            # fall back to CPU
            probs = super().calculate_probabilities(
                self.to_numpy(state), qubits, nqubits, density_matrix
            )

        return probs

    def sample_shots(self, probabilities: ArrayLike, nshots: int) -> ArrayLike:
        # Sample shots on CPU
        probabilities = self.to_numpy(probabilities)
        return super().sample_shots(probabilities, nshots)

    def sample_frequencies(self, probabilities: ArrayLike, nshots: int) -> ArrayLike:
        # Sample frequencies on CPU
        probabilities = self.to_numpy(probabilities)
        return super().sample_frequencies(probabilities, nshots)

    ########################################################################################
    ######## Helper methods                                                         ########
    ########################################################################################

    def apply_channel(self, channel, state, nqubits):
        density_matrix = bool(len(state.shape) == 2)
        if density_matrix:
            return self._apply_channel_density_matrix(channel, state, nqubits)

        return super().apply_channel(channel, state, nqubits)

    def _apply_channel_density_matrix(
        self,
        channel: "Channel",
        state: ArrayLike,
        nqubits: int,  # type: ignore
    ) -> ArrayLike:
        state = self.cast(state, dtype=state.dtype)
        if not channel._all_unitary_operators:
            state_copy = self.cast(state, copy=True, dtype=state.dtype)
        new_state = (1 - channel.coefficient_sum) * state
        for coeff, gate in zip(channel.coefficients, channel.gates):
            state = self.apply_gate(gate, state, nqubits)
            new_state += coeff * state
            # reset the state
            if not channel._all_unitary_operators:
                state = self.cast(state_copy, copy=True, dtype=state_copy.dtype)
            else:
                state = self.apply_gate(gate, state, nqubits, inverse=True)
        return new_state

    def _apply_fanout_gate(
        self, gate: Gate, state: ArrayLike, nqubits: int
    ) -> ArrayLike:
        from qibo import gates

        control, targets = gate.control_qubits[0], gate.target_qubits

        for target in targets:
            gate = gates.CNOT(control, target)
            matrix = self._as_custom_matrix(gate).astype(self.dtype)
            qubits = self._create_qubits_tensor(gate, nqubits)
            op = GATE_OPS.get("CNOT")
            state = self._one_qubit_base(state, nqubits, target, op, matrix, qubits)

        return state

    def _apply_gate(self, gate: Gate, state: ArrayLike, nqubits: int) -> ArrayLike:
        matrix = self._as_custom_matrix(gate).astype(self.dtype)
        qubits = self._create_qubits_tensor(gate, nqubits)
        targets = gate.target_qubits
        state = self.cast(state, dtype=state.dtype)

        if gate.name == "fanout":
            return self._apply_fanout_gate(gate, state, nqubits)

        if len(targets) == 1:
            op = GATE_OPS.get(gate.__class__.__name__, "apply_gate")
            return self._one_qubit_base(state, nqubits, *targets, op, matrix, qubits)

        if len(targets) == 2:
            op = GATE_OPS.get(gate.__class__.__name__, "apply_two_qubit_gate")
            return self._two_qubit_base(state, nqubits, *targets, op, matrix, qubits)

        return self._multi_qubit_base(state, nqubits, targets, matrix, qubits)

    def _apply_gate_density_matrix(
        self, gate: Gate, state: ArrayLike, nqubits: int, inverse: bool = False
    ) -> ArrayLike:
        name = gate.__class__.__name__
        if name in ["Y", "CY"]:
            return self._apply_ygate_density_matrix(gate, state, nqubits)

        if inverse:
            # used to reset the state when applying channels
            # see :meth:`qibojit.backend.NumpyBackend.apply_channel_density_matrix` below
            matrix = self.inv(gate.matrix(self))
            matrix = self.cast(matrix, dtype=self.dtype)
        else:
            matrix = self._as_custom_matrix(gate).astype(self.dtype)

        qubits = self._create_qubits_tensor(gate, nqubits)
        qubits_dm = qubits + nqubits
        targets = gate.target_qubits
        targets_dm = tuple(q + nqubits for q in targets)

        state = self.cast(state)
        shape = state.shape
        if len(targets) == 1:
            op = GATE_OPS.get(name, "apply_gate")
            state = self._one_qubit_base(
                state.ravel(), 2 * nqubits, *targets, op, matrix, qubits_dm
            )
            state = self._one_qubit_base(
                state, 2 * nqubits, *targets_dm, op, self.conj(matrix), qubits
            )
        elif len(targets) == 2:
            op = GATE_OPS.get(name, "apply_two_qubit_gate")
            state = self._two_qubit_base(
                state.ravel(), 2 * nqubits, *targets, op, matrix, qubits_dm
            )
            state = self._two_qubit_base(
                state, 2 * nqubits, *targets_dm, op, self.conj(matrix), qubits
            )
        else:
            state = self._multi_qubit_base(
                state.ravel(), 2 * nqubits, targets, matrix, qubits_dm
            )
            state = self._multi_qubit_base(
                state, 2 * nqubits, targets_dm, self.conj(matrix), qubits
            )

        return self.reshape(state, shape)

    def _apply_ygate_density_matrix(
        self, gate: Gate, state: ArrayLike, nqubits: int
    ) -> ArrayLike:
        matrix = self._as_custom_matrix(gate).astype(self.dtype)
        qubits = self._create_qubits_tensor(gate, nqubits)
        qubits_dm = qubits + nqubits
        targets = gate.target_qubits
        targets_dm = tuple(q + nqubits for q in targets)
        state = self.cast(state)
        shape = state.shape
        state = self._one_qubit_base(
            state.ravel(), 2 * nqubits, *targets, "apply_y", matrix, qubits_dm
        )
        # force using ``apply_gate`` kernel so that conjugate is properly applied
        state = self._one_qubit_base(
            state, 2 * nqubits, *targets_dm, "apply_gate", self.conj(matrix), qubits
        )
        return self.reshape(state, shape)

    def _as_custom_matrix(self, gate: Gate) -> ArrayLike:
        if isinstance(gate, Unitary):
            matrix = gate.parameters[0]
            if isinstance(matrix, self.engine.ndarray):
                return matrix.ravel()

        name = gate.__class__.__name__
        _matrix = getattr(self.custom_matrices, name)

        if name == "FanOut":
            matrix = _matrix(*gate.init_args)
        elif isinstance(gate, ParametrizedGate):
            if name == "GeneralizedRBS":  # pragma: no cover
                # this is tested in qibo tests
                theta = gate.init_kwargs["theta"]
                phi = gate.init_kwargs["phi"]
                matrix = _matrix(gate.init_args[0], gate.init_args[1], theta, phi)
            elif name == "Multiplexor":
                matrix = _matrix(
                    angles=gate.parameters[0], axis=gate.init_kwargs["axis"]
                )
            else:
                matrix = _matrix(*gate.parameters)
        elif isinstance(gate, FusedGate):  # pragma: no cover
            matrix = self.matrix_fused(gate)
        else:
            matrix = (
                _matrix(2 ** len(gate.target_qubits)) if callable(_matrix) else _matrix
            )

        return self.cast(matrix.ravel(), dtype=matrix.dtype)

    def _calculate_blocks(
        self, nstates: int, block_size: int = DEFAULT_BLOCK_SIZE
    ) -> tuple[int, int]:
        """Compute the number of blocks and of threads per block.

        The total number of threads is always equal to ``nstates``, give that
        the kernels are designed to execute only one out of ``nstates`` updates.
        Therefore, the number of threads per block (``block_size``) changes also
        the total number of blocks. By default, it is set to ``self.DEFAULT_BLOCK_SIZE``.
        """
        # Compute the number of blocks so that at least ``nstates`` threads are launched
        nblocks = (nstates + block_size - 1) // block_size
        if nstates < block_size:
            nblocks = 1
            block_size = nstates
        nblocks = min(nblocks, 0xFFFFFFFF // block_size)
        return nblocks, block_size

    def _create_qubits_tensor(self, gate: Gate, nqubits: int) -> ArrayLike:
        # TODO: Treat density matrices
        qubits = [nqubits - q - 1 for q in gate.control_qubits]
        qubits.extend(nqubits - q - 1 for q in gate.target_qubits)
        return self.cast(sorted(qubits), dtype=self.int32)

    def _identity_sparse(
        self,
        dims: int | list[int] | tuple[int, ...],
        dtype: DTypeLike | None = None,
        **kwargs,
    ) -> ArrayLike:
        if dtype is None:
            dtype = self.dtype

        sparsity_format = kwargs.get("format", "csr")

        return self.cp_sparse.eye(dims, dtype=dtype, format=sparsity_format, **kwargs)

    def _multi_qubit_base(
        self,
        state: ArrayLike,
        nqubits: int,
        targets: list[int] | tuple[int, ...],
        gate: Gate,
        qubits: list[int] | tuple[int, ...],
    ) -> ArrayLike:
        assert gate is not None
        if qubits is None:
            qubits = self.cast(
                sorted(nqubits - q - 1 for q in targets), dtype=self.int32
            )
        ntargets = len(targets)
        if ntargets > self.MAX_NUM_TARGETS:
            raise ValueError(
                f"Number of target qubits must be <= {self.MAX_NUM_TARGETS}"
                f" but is {ntargets}."
            )
        nactive = len(qubits)
        targets = self.cast(
            tuple(1 << (nqubits - t - 1) for t in targets[::-1]),
            dtype=self.int64,
        )
        nstates = 1 << (nqubits - nactive)
        nblocks, block_size = self._calculate_blocks(nstates)
        kernel = self.gates.get(
            f"apply_multi_qubit_gate_kernel_{self.dtype}_{ntargets}"
        )
        args = (state, nstates, gate, qubits, targets, ntargets, nactive)
        kernel((nblocks,), (block_size,), args)
        self.engine.cuda.stream.get_current_stream().synchronize()
        return state

    def _one_qubit_base(
        self,
        state: ArrayLike,
        nqubits: int,
        target: int,
        kernel: str,
        gate: Gate,
        qubits: list[int] | tuple[int, ...],
    ) -> ArrayLike:
        ncontrols = len(qubits) - 1 if qubits is not None else 0
        m = nqubits - target - 1
        tk = 1 << m
        nstates = 1 << (nqubits - ncontrols - 1)
        if kernel in ("apply_x", "apply_y", "apply_z"):
            args = (state, tk, m, nstates)
        else:
            args = (state, tk, m, nstates, gate)

        if ncontrols:
            kernel = self.gates.get(f"multicontrol_{kernel}_kernel_{self.dtype}")
            args += (qubits, ncontrols + 1)
        else:
            kernel = self.gates.get(f"{kernel}_kernel_{self.dtype}")

        nblocks, block_size = self._calculate_blocks(nstates)
        kernel((nblocks,), (block_size,), args)
        self.engine.cuda.stream.get_current_stream().synchronize()
        return state

    def _two_qubit_base(
        self,
        state: ArrayLike,
        nqubits: int,
        target1: int,
        target2: int,
        kernel: str,
        gate: Gate,
        qubits: list[int] | tuple[int, ...],
    ) -> ArrayLike:
        ncontrols = len(qubits) - 2 if qubits is not None else 0
        if target1 > target2:
            m1 = nqubits - target1 - 1
            m2 = nqubits - target2 - 1
            tk1, tk2 = 1 << m1, 1 << m2
            uk1, uk2 = tk2, tk1
        else:
            m1 = nqubits - target2 - 1
            m2 = nqubits - target1 - 1
            tk1, tk2 = 1 << m1, 1 << m2
            uk1, uk2 = tk1, tk2
        nstates = 1 << (nqubits - 2 - ncontrols)

        if kernel == "apply_swap":
            args = (state, tk1, tk2, m1, m2, uk1, uk2, nstates)
        else:
            args = (state, tk1, tk2, m1, m2, uk1, uk2, nstates, gate)
            assert state.dtype == args[-1].dtype

        if ncontrols:
            kernel = self.gates.get(f"multicontrol_{kernel}_kernel_{self.dtype}")
            args += (qubits, ncontrols + 2)
        else:
            kernel = self.gates.get(f"{kernel}_kernel_{self.dtype}")

        nblocks, block_size = self._calculate_blocks(nstates)
        kernel((nblocks,), (block_size,), args)
        self.engine.cuda.stream.get_current_stream().synchronize()
        return state


class CuQuantumBackend(CupyBackend):  # pragma: no cover
    # CI does not test for GPU

    def __init__(self):
        super().__init__()
        import cuquantum

        cuquantum_version = cuquantum.__version__.split(".")[0]
        if int(cuquantum_version) >= 25:
            from cuquantum.bindings import custatevec
        else:
            from cuquantum import custatevec

        self.cuquantum = cuquantum
        self.cusv = custatevec
        self.platform = "cuquantum"
        self.versions["cuquantum"] = self.cuquantum.__version__
        self.supports_multigpu = True
        self.handle = self.cusv.create()
        self.custom_matrices = CustomCuQuantumMatrices(self.dtype)
        self.custom_matrices._cast = self.matrices._cast

    def __del__(self):
        if hasattr(self, "cusv"):
            self.cusv.destroy(self.handle)

    def set_dtype(self, dtype: DTypeLike | str) -> None:
        if dtype in ("float32", "float64"):
            raise_error(
                NotImplementedError,
                "``CuQuantumBackend only supports data types ``complex64`` and ``complex128``.",
            )

        if dtype != self.dtype:
            super().set_dtype(dtype)
            if self.custom_matrices:
                self.custom_matrices = CustomCuQuantumMatrices(self.dtype)
                self.custom_matrices._cast = self.matrices._cast

    def get_cuda_type(self, dtype: str = "complex64") -> tuple[DTypeLike, DTypeLike]:
        if dtype not in ("complex128", "complex64"):
            raise_error(
                NotImplementedError,
                "``CuQuantumBackend only supports data types ``complex64`` and ``complex128``.",
            )

        if dtype == "complex128":
            return (
                self.cuquantum.cudaDataType.CUDA_C_64F,
                self.cuquantum.ComputeType.COMPUTE_64F,
            )

        return (
            self.cuquantum.cudaDataType.CUDA_C_32F,
            self.cuquantum.ComputeType.COMPUTE_32F,
        )

    def _one_qubit_base(
        self,
        state: ArrayLike,
        nqubits: int,
        target: int,
        kernel: str,
        gate: Gate,
        qubits: list[int] | tuple[int, ...] | None = None,
    ) -> ArrayLike:
        ntarget = 1
        target = nqubits - target - 1
        if qubits is not None:
            ncontrols = len(qubits) - 1
            controls = set(list(self.to_numpy(qubits))) ^ {target}
        else:
            ncontrols = 0
            controls = self.empty(0)
        adjoint = 0
        target = self.to_numpy([target])
        target = target.astype(np.int32)

        controls = self.to_numpy(list(controls))
        controls = controls.astype(np.int32)

        assert state.dtype == gate.dtype

        data_type, compute_type = self.get_cuda_type(state.dtype)
        if isinstance(gate, self.engine.ndarray):
            gate_ptr = gate.data.ptr
        elif isinstance(gate, np.ndarray):
            gate_ptr = gate.ctypes.data
        else:
            raise ValueError

        workspace_size = self.cusv.apply_matrix_get_workspace_size(
            self.handle,
            data_type,
            nqubits,
            gate_ptr,
            data_type,
            self.cusv.MatrixLayout.ROW,
            adjoint,
            ntarget,
            ncontrols,
            compute_type,
        )

        # check the size of external workspace
        if workspace_size > 0:
            workspace = self.engine.cuda.memory.alloc(workspace_size)
            workspace_ptr = workspace.ptr
        else:
            workspace_ptr = 0

        self.cusv.apply_matrix(
            handle=self.handle,
            sv=state.data.ptr,
            sv_data_type=data_type,
            n_index_bits=nqubits,
            matrix=gate_ptr,
            matrix_data_type=data_type,
            layout=self.cusv.MatrixLayout.ROW,
            adjoint=adjoint,
            targets=target.ctypes.data,
            n_targets=ntarget,
            controls=controls.ctypes.data,
            control_bit_values=0,
            n_controls=ncontrols,
            compute_type=compute_type,
            extra_workspace=workspace_ptr,
            extra_workspace_size_in_bytes=workspace_size,
        )

        return state

    def _two_qubit_base(
        self,
        state: ArrayLike,
        nqubits: int,
        target1: int,
        target2: int,
        kernel: str,
        gate: Gate,
        qubits: list[int] | tuple[int, ...] | None = None,
    ) -> ArrayLike:
        ntarget = 2
        target1 = nqubits - target1 - 1
        target2 = nqubits - target2 - 1
        target = np.asarray([target2, target1], dtype=self.int32)
        if qubits is not None:
            ncontrols = len(qubits) - 2
            qubits = self.to_numpy(qubits)
            controls = np.asarray(
                [i for i in qubits if i not in [target1, target2]], dtype=self.int32
            )
        else:
            ncontrols = 0
            controls = np.empty(0)

        adjoint = 0

        state = self.cast(state, dtype=self.dtype)
        gate = self.cast(gate, dtype=self.dtype)

        assert state.dtype == gate.dtype
        data_type, compute_type = self.get_cuda_type(state.dtype)

        if kernel == "apply_swap":
            n_bit_swaps = 1
            bit_swaps = [(target1, target2)]
            mask_len = ncontrols
            mask_bit_string = self.ones(ncontrols)
            mask_ordering = controls

            self.cusv.swap_index_bits(
                self.handle,
                state.data.ptr,
                data_type,
                nqubits,
                bit_swaps,
                n_bit_swaps,
                mask_bit_string,
                mask_ordering,
                mask_len,
            )
            return state

        if isinstance(gate, self.engine.ndarray):
            gate_ptr = gate.data.ptr
        elif isinstance(gate, np.ndarray):
            gate_ptr = gate.ctypes.data
        else:
            raise ValueError

        workspace_size = self.cusv.apply_matrix_get_workspace_size(
            self.handle,
            data_type,
            nqubits,
            gate_ptr,
            data_type,
            self.cusv.MatrixLayout.ROW,
            adjoint,
            ntarget,
            ncontrols,
            compute_type,
        )

        # check the size of external workspace
        if workspace_size > 0:
            workspace = self.engine.cuda.memory.alloc(workspace_size)
            workspace_ptr = workspace.ptr
        else:
            workspace_ptr = 0

        self.cusv.apply_matrix(
            self.handle,
            state.data.ptr,
            data_type,
            nqubits,
            gate_ptr,
            data_type,
            self.cusv.MatrixLayout.ROW,
            adjoint,
            target.ctypes.data,
            ntarget,
            controls.ctypes.data,
            0,
            ncontrols,
            compute_type,
            workspace_ptr,
            workspace_size,
        )

        return state

    def _multi_qubit_base(
        self,
        state: ArrayLike,
        nqubits: int,
        targets: list[int] | tuple[int, ...],
        gate: Gate,
        qubits: list[int] | tuple[int, ...] | None = None,
    ) -> ArrayLike:
        state = self.cast(state, dtype=self.dtype)
        ntarget = len(targets)
        if qubits is None:
            qubits = sorted(nqubits - q - 1 for q in targets)
        else:
            qubits = self.to_numpy(qubits)
        target = [nqubits - q - 1 for q in targets]
        target = np.asarray(target[::-1], dtype=self.int32)
        controls = np.asarray([i for i in qubits if i not in target], dtype=self.int32)
        ncontrols = len(controls)
        adjoint = 0
        gate = self.cast(gate, dtype=self.dtype)
        assert state.dtype == gate.dtype
        data_type, compute_type = self.get_cuda_type(state.dtype)

        if isinstance(gate, self.engine.ndarray):
            gate_ptr = gate.data.ptr
        elif isinstance(gate, np.ndarray):
            gate_ptr = gate.ctypes.data
        else:
            raise ValueError

        workspace_size = self.cusv.apply_matrix_get_workspace_size(
            self.handle,
            data_type,
            nqubits,
            gate_ptr,
            data_type,
            self.cusv.MatrixLayout.ROW,
            adjoint,
            ntarget,
            ncontrols,
            compute_type,
        )

        # check the size of external workspace
        if workspace_size > 0:
            workspace = self.engine.cuda.memory.alloc(workspace_size)
            workspace_ptr = workspace.ptr
        else:
            workspace_ptr = 0

        self.cusv.apply_matrix(
            self.handle,
            state.data.ptr,
            data_type,
            nqubits,
            gate_ptr,
            data_type,
            self.cusv.MatrixLayout.ROW,
            adjoint,
            target.ctypes.data,
            ntarget,
            controls.ctypes.data,
            0,
            ncontrols,
            compute_type,
            workspace_ptr,
            workspace_size,
        )

        return state

    def collapse_state(
        self,
        state: ArrayLike,
        qubits: tuple[int, ...] | list[int],
        shot: int,
        nqubits: int,
        normalize: bool = True,
        density_matrix: bool = False,
    ) -> ArrayLike:
        shot = int(shot[0]) if hasattr(shot, "__len__") else int(shot)

        state = self.cast(state, dtype=self.dtype)
        results = bin(shot).replace("0b", "")
        results = list(map(int, "0" * (len(qubits) - len(results)) + results))[::-1]
        ntarget = 1
        qubits = np.asarray([nqubits - q - 1 for q in reversed(qubits)], dtype="int32")
        data_type, _ = self.get_cuda_type(state.dtype)

        for i in range(len(results)):
            self.cusv.collapse_on_z_basis(
                self.handle,
                state.data.ptr,
                data_type,
                nqubits,
                results[i],
                [qubits[i]],
                ntarget,
                1,
            )

        if normalize:
            norm = self.engine.sqrt(
                self.engine.sum(self.engine.square(self.engine.abs(state)))
            )
            state = state / norm

        return state


class MultiGpuOps:  # pragma: no cover
    # CI does not have GPUs

    def __init__(self, backend, cpu_backend, circuit):
        self.backend = backend
        self.circuit = circuit
        self.cpu_ops = cpu_backend.ops

    def transpose_state(
        self, pieces: list | tuple, state: ArrayLike, nqubits: int, order
    ):
        original_shape = state.shape
        state = state.ravel()
        # always fall back to numba CPU backend because for ops not implemented on GPU
        state = self.cpu_ops.transpose_state(tuple(pieces), state, nqubits, order)
        return np.reshape(state, original_shape)

    def to_pieces(self, state: ArrayLike):
        nqubits = self.circuit.nqubits
        qubits = self.circuit.queues.qubits
        shape = (self.circuit.ndevices, 2**self.circuit.nlocal)
        state = np.reshape(self.backend.to_numpy(state), shape)
        pieces = [state[i] for i in range(self.circuit.ndevices)]
        new_tensor = np.zeros(shape, dtype=state.dtype)
        new_tensor = self.transpose_state(
            pieces, new_tensor, nqubits, qubits.transpose_order
        )
        for i in range(self.circuit.ndevices):
            pieces[i] = new_tensor[i]
        return pieces

    def to_tensor(self, pieces: list | tuple):
        nqubits = self.circuit.nqubits
        qubits = self.circuit.queues.qubits
        if qubits.list == list(range(self.circuit.nglobal)):
            tensor = np.concatenate([x[np.newaxis] for x in pieces], axis=0)
            tensor = np.reshape(tensor, (2**nqubits,))
        elif qubits.list == list(range(self.circuit.nlocal, self.circuit.nqubits)):
            tensor = np.concatenate([x[:, np.newaxis] for x in pieces], axis=1)
            tensor = np.reshape(tensor, (2**nqubits,))
        else:  # fall back to the transpose op
            tensor = np.zeros(2**nqubits, dtype=self.backend.dtype)
            tensor = self.transpose_state(
                pieces, tensor, nqubits, qubits.reverse_transpose_order
            )
        return tensor

    def apply_gates(self, pieces: list | tuple, queues, ids, device: str):
        """Method that is parallelized using ``joblib``."""
        for i in ids:
            device_id = int(device.split(":")[-1]) % self.backend.ngpus
            with self.backend.engine.cuda.Device(device_id):
                piece = self.backend.cast(pieces[i])
                for gate in queues[i]:
                    piece = self.backend.apply_gate(gate, piece, self.circuit.nlocal)
            pieces[i] = self.backend.to_numpy(piece)
            del piece

    def apply_special_gate(self, pieces: list | tuple, gate: Gate):
        """Executes special gates on CPU.

        Currently special gates are ``Flatten`` or ``CallbackGate``.
        This method calculates the full state vector because special gates
        are not implemented for state pieces.
        """
        # Reverse all global SWAPs that happened so far
        pieces = self.revert_swaps(pieces, reversed(gate.swap_reset))
        state = self.to_tensor(pieces)
        if isinstance(gate, CallbackGate):
            gate.apply(self.backend, state, self.circuit.nqubits)
        else:
            state = gate.apply(self.backend, state, self.circuit.nqubits)
            pieces = self.to_pieces(state)
        # Redo all global SWAPs that happened so far
        pieces = self.revert_swaps(pieces, gate.swap_reset)
        return pieces

    def swap(self, pieces: list | tuple, global_qubit, local_qubit):
        m = self.circuit.queues.qubits.reduced_global.get(global_qubit)
        m = self.circuit.nglobal - m - 1
        t = 1 << m
        for g in range(self.circuit.ndevices // 2):
            i = ((g >> m) << (m + 1)) + (g & (t - 1))
            local_eff = self.circuit.queues.qubits.reduced_local.get(local_qubit)
            self.cpu_ops.swap_pieces(
                pieces[i], pieces[i + t], local_eff, self.circuit.nlocal
            )
        return pieces

    def revert_swaps(
        self, pieces: list | tuple, swap_pairs: list[int] | tuple[int, int]
    ):
        for q1, q2 in swap_pairs:
            if q1 not in self.circuit.queues.qubits.set:
                q1, q2 = q2, q1
            pieces = self.swap(pieces, q1, q2)
        return pieces
