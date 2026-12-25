# 16. Numerical and scientific computing

> Dense linear algebra and fixed-iteration numerics fit the engine.
> The wide accumulator keeps the precision up to a condition number of roughly $10^4$, above which the fp16 rounding of the inputs sets the error floor.
> Dense factorizations and full spectral decompositions are unrolled into one static graph.
> The unrolled graphs are limited to about $n = 32$ for the factorizations and about $n = 20$ for the spectral decompositions.
> The discrete Fourier transform runs as a matrix multiply and is fp16-clean to about $N = 2048$.
> The single architectural limit is a runtime-sized output.
> Pivoting is not such a limit, since a data-dependent pivot runs when the graph is cut at the pivot selection.

The Apple Neural Engine is a dense fp16 matrix engine with a wide accumulator.
This hardware structure determines which numerical and scientific kernels run on it without a precision penalty and which kernels the architecture bars.
Dense linear algebra and fixed-iteration numerics fit.
The dense factorizations and full spectral decompositions run when unrolled into one static graph.
The discrete Fourier transform fits as a matrix multiply, whereas the fast-transform butterfly fits only as a static unroll.

## What the dense engine computes well

The three levels of dense linear algebra map onto the multiply array directly [AppleAccelerate].
A level-1 operation is a vector reduction or scaling, for which a dot product is a single contraction and an axpy or a norm is a scaled add or a reduction.
A level-2 operation is a matrix-vector product and runs as one matmul with a unit output dimension.
The matrix-matrix product of a level-3 operation is the native shape of the array.
The wide accumulator (chapter 3) stores the reduction in a register of fp32 class, so a representable sum is returned near exact.
The only quantization is the fp16 rounding of the inputs and the output.

Iterative kernels have the same precision behavior because each step is a matmul or a reduction.
Power iteration for a dominant eigenpair, a conjugate-gradient sweep for a symmetric positive-definite solve, and a fixed-cycle generalized-minimal-residual solve for a general system each fold the matrix as a constant weight and run as one program.
Since the matrix is a fixed weight, the program size does not grow with $n$.
A symmetric positive-definite solve runs unchanged from a small system up to $n = 512$ at the same relative error.
For these solvers, the wide accumulator keeps the precision up to a condition number of roughly $10^4$, above which the fp16 rounding of the inputs sets the error floor.

For a condition number at or below $10^2$, the measured relative error of the on-engine iterative solvers is near $10^{-3}$.
Power iteration returns a dominant eigenpair to about $10^{-15}$ and is limited only by the spectral gap.
This is because the iteration is a repeated matmul whose fixed point is exact in the representable range.

The accumulator that retains this precision is measured and not assumed.
A reduction is accumulated in a register of fp32 class and rounded to fp16 only at the output port, with the silicon-probe worked examples and the radix-4 fan-in derived in chapter 3.
Thus, a representable sum is returned near exact, whereas the input lanes of a cancellation-heavy reduction are rounded in radix-4 groups first.
The matrix-multiply contraction is the more accurate route for such a reduction, since it is exact to fp32 and rounded once at the output.
The compiler emits a precision warning that directs a narrow reduction toward this contraction.

## Factorizations and spectral decompositions by static unrolling

The direct factorizations of dense linear algebra run on the engine.
The assumption that they were barred misreads the static-dataflow constraint, which excludes data-dependent control flow and permits data-dependent computation.
A data-dependent value such as a pivot or a selection passes through a fixed graph when it is held by a comparison, a `select`, an `argmax`, and a matmul.
Similarly, a convergence-gated loop becomes a fixed sweep count chosen at compile time.
Thus, a factorization is expressed by unrolling its $O(n^3)$ recurrence into one static graph.
The closed-form recurrences that have no runtime branch unroll directly.

The explicit Gram-Schmidt QR, unpivoted Cholesky, and Doolittle LU run as one program up to about $n = 32$, above which the unrolled chain dominates compile time.
The full dense spectral decompositions also run.
A fixed-sweep cyclic-Jacobi eigensolver has a compile-time-fixed sweep order and closed-form rotations with no pivot and no branch.
Since this eigensolver converges in about six to ten sweeps for any symmetric input, the full symmetric eigendecomposition unrolls and runs up to about $n = 20$.
The generalized eigenproblem runs as a Cholesky factor followed by a triangular solve and the symmetric eigendecomposition.
The nonsymmetric eigenvalues are computed by an unshifted QR iteration assembled into one fused program.
The unshifted form avoids the data-dependent shifts and deflation that make the standard routine appear unportable.
The full singular-value decomposition runs as the square root of the eigendecomposition of $A^\mathrm{T} A$.
A top-$k$ singular-value decomposition of a large matrix runs as a randomized sketch followed by the on-engine QR and small-block decomposition.

Pivoting runs when the graph is cut at the pivot.
A pivoted LU is expressed as a segmented graph in which an on-engine `argmax` selects the pivot row.
The `argmax` cuts the program into segments, between which the data-dependent pivot index passes as a value instead of as a branch.
For small $n$, the measured relative error of the segmented pivoted LU is about $5 \times 10^{-4}$.

The architecture bars a runtime-sized output.
A rank-revealing or adaptive-tolerance factorization emits only the values above a tolerance, and the number of such values depends on the data.
Thus, a static program cannot emit this runtime-sized result and can only emit all $n$ values plus a mask.
This limit holds whether the arithmetic is fp16 or fp64.
Separately, fp16 limits the conditioning range to the ceiling of roughly $10^4$ given above.
The Jacobi spectral decompositions hold to a condition number of about $10^1$ to $10^2$ because the squared system $A^\mathrm{T} A$ squares the condition number.
The graph size limits $n$ for the explicit factorizations, which materialize the matrix in-graph and are thus bound by compile size at the $n = 20$ to $32$ given above.
In contrast, the iterative solvers fold the matrix as a constant weight and run unchanged to $n = 512$.

## Stencils, integration, and series

A computation with a static iteration count fits because a fixed loop is unrolled into one fused program that incurs the per-dispatch floor once for the whole sweep.
The clearest case is a partial-differential-equation stencil iterated a fixed number of times.
For a five-point stencil run thirty-two times as one fused graph, every intermediate stays resident in the working set and the dispatch floor is amortized across all thirty-two steps.
As a result, this stencil has one of the engine's widest efficiency margins over the GPU (chapter 10).
Explicit ordinary-differential-equation integration with a fixed step count, a fixed-iteration Newton solve, and a truncated power series share this form.
In each, the trip count is known at compile time, so the whole iteration becomes one static graph.

A data-dependent trip count does not run.
A loop that runs until a residual is below a tolerance, or until a step-size controller accepts a step, requires the engine to decide at runtime how many iterations to execute.
This decision is the same data-dependent control flow that bars pivoting.
Each method fits in its fixed-budget form, in which a convergence-gated loop becomes a fixed sweep count chosen at compile time to cover the worst expected input.

## Fourier transform as a matrix multiply

The discrete Fourier transform of a length-$N$ signal is a linear map and is thus a matrix multiply with a fixed Fourier matrix.

$$X_k = \sum_{n=0}^{N-1} x_n \, e^{-2\pi i k n / N}, \qquad X = W x, \qquad W_{kn} = e^{-2\pi i k n / N}$$

The matrix $W$ is a compile-time constant, so the transform runs as a single matmul that folds $W$ as a weight.
This form is given in NumPy in [listing](#lst:c16-dft-matmul).

```python
import numpy as np

def dft_matrix(N):
    # W[k, n] = exp(-2j*pi*k*n/N): the compile-time-constant Fourier matrix.
    k = np.arange(N).reshape(N, 1)
    n = np.arange(N).reshape(1, N)
    return np.exp(-2j * np.pi * k * n / N)

def dft(x):
    # The transform is one matmul X = W @ x; W folds as a fixed weight.
    # fp16-clean to about N = 2048; above that the fp16 rounding of W and x
    # dominates the wide-accumulator reduction.
    return dft_matrix(len(x)) @ x
```

Listing: The discrete Fourier transform as one matrix multiply with a compile-time-constant Fourier matrix. {#lst:c16-dft-matmul}

The arithmetic is complex, whereas the engine computes in real fp16.
Thus, each complex value is held as a real and an imaginary pair, and the complex product expands into four real multiplies and two real adds.
The wide accumulator keeps the length-$N$ reduction, so the transform is fp16-clean to about $N = 2048$.
Above this length, the fp16 rounding of the matrix entries and the input begins to dominate the result.

The fast-transform factorization gives no gain over the matmul form on this engine.
A fast Fourier transform replaces the $O(N^2)$ matmul with an $O(N \log N)$ chain of butterfly stages.
However, each stage is a complex multiply and a small data shuffle, where the shuffle is a static structure.
The butterfly fits only when fully unrolled into a static graph.
The unrolled butterfly is a deep chain of tiny operations that incurs more dispatch and accumulates more fp16 rounding than the single dense matmul.
For the transform sizes the engine handles in range, the matmul form should be used.

## Sparse and pruned operands

A sparse matrix that is a constant weight gives a speed gain in addition to a storage gain.
The engine has two independent sparsity mechanisms.
One is a compute-time zero-skip, in which the multiply array detects a zero weight and skips the multiply.
The zero-skip is driven by a scan of the weight values and thus applies to any operand with zeros regardless of its storage format.
The gain of the zero-skip appears in a compute-bound layer.
The other is a sparse stream, in which the weight is stored as a one-bit keep-mask plus the packed fp16 nonzeros.
Fewer bytes cross DRAM and the operand is reconstructed on chip, so the gain of the sparse stream appears in a bandwidth-bound layer.

For a pruned operand on the M1, the measured gain is from the sparse stream.
A convolution stack with about 63 percent zeros, streamed as a mask plus nonzeros, runs 1.55 to 1.64 times faster than the same weights stored dense.
The streamed weight file is 0.43 times the dense size.
The effective bandwidth increases from about 29.5 GB/s to the engine's weight-stream ceiling of about 47.8 GB/s.
The reconstruction is lossless apart from the fp16 rounding of the kept values, so the result matches the dense computation to a cosine of $1.0000$.
In contrast, the zero-skip mechanism gives a gain of about 1.01 times on the same bandwidth-bound stack, because skipping multiplies does not shorten a layer whose wall time is set by the DMA.
The zero-skip gain requires a compute-bound layer to be observed.
The two mechanisms are compared in [table](#tbl:c16-sparsity).

| Sparsity mechanism | What it cuts | Where it pays off | Measured M1 result |
| --- | --- | --- | --- |
| Compute-time zero-skip | multiply cycles | compute-bound layers | about 1.01x on a bandwidth-bound stack |
| Sparse weight stream | DRAM weight traffic | bandwidth-bound layers | 1.55 to 1.64x, weight file 0.43x dense |

Table: The two sparsity mechanisms on the M1, the layers in which each gives a gain, and the measured result for a pruned convolution stack with about 63 percent zeros. {#tbl:c16-sparsity}

## The Fourier transform compiled

The Fourier transform of the earlier section is written as an engine program in which the real and imaginary halves of $W$ are separate constant weights ([listing](#lst:c16-dft-graph)).

```python
# The length-N discrete Fourier transform expressed as matrix multiplies.
# X[k] = sum over n of x[n] * exp(-2*pi*i * k*n / N).
# That sum IS a matrix-vector product: X = W x, where W[k,n] = exp(-2*pi*i * k*n / N).

# 1. Form the Fourier matrix as a compile-time constant (built once, on the host).
for k in 0 .. N-1:
    for n in 0 .. N-1:
        angle  = -2 * pi * k * n / N
        Wr[k,n] = cos(angle)               # real part of the Fourier matrix
        Wi[k,n] = sin(angle)               # imaginary part

# 2. Build the transform as matmuls. The signal is held as real and
#    imaginary parts, since the hardware works in real fp16.
build graph G:
    input xr : [N] fp16                    # real part of the signal
    input xi : [N] fp16                    # imaginary part of the signal

    # Complex product (Wr + i*Wi) * (xr + i*xi) split into real arithmetic:
    Xr = matmul(Wr, xr) - matmul(Wi, xi)   # real part of the transform
    Xi = matmul(Wr, xi) + matmul(Wi, xr)   # imaginary part of the transform
    # (Equivalently one matmul over stacked real-imag pairs; same arithmetic.)

    output Xr
    output Xi

# 3. Compile once: Wr and Wi fold in as fixed constant weights, so the whole
#    transform is a single program and the per-call floor is paid one time.
program = compile(G, target = H13)         # W is a constant weight, one program
output  = run(program, xr = real(signal), xi = imag(signal))

# The wide accumulator holds the length-N reduction, so the result stays
# fp16-clean to about N = 2048.
return output
```

Listing: The length-N discrete Fourier transform as a compiled engine program in which the Fourier matrices are folded in as constant weights. {#lst:c16-dft-graph}

## Reference: what fits and what is architecture-limited

Each kernel class above either fits the engine or is architecture-limited according to the one binding constraint listed in [table](#tbl:c16-reference).

| Kernel class | On the engine | Bound |
| --- | --- | --- |
| BLAS level 1, 2, 3 (dot, axpy, gemv, gemm) | fits | fp16 conditioning, roughly $10^4$ |
| Iterative solvers (power, conjugate gradient, generalized minimal residual) | fits | fp16 conditioning, roughly $10^2$ to $10^4$ |
| PDE stencil, explicit ODE, fixed-iteration Newton, truncated series | fits | static trip count required |
| DFT as $X = W x$ | fits | fp16-clean to about $N = 2048$ |
| Dense factorizations (QR, Cholesky, unpivoted and pivoted LU) | fits as a static unroll | graph size, about $n = 32$; pivot via a segmented `argmax` |
| Full spectral decompositions (symmetric, generalized, nonsymmetric eig, SVD) | fits as a static unroll | graph size, about $n = 20$; fp16 conditioning about $10^1$ to $10^2$ |
| Rank-revealing or adaptive-tolerance factorization | architecture-limited | data-dependent output size, no static-graph form |
| Data-dependent trip count | architecture-limited | no static-graph form |
| FFT butterfly | only as a static unroll | no gain over the dense matmul |

Table: Numerical kernel classes that fit the engine or are architecture-limited and the binding constraint of each. {#tbl:c16-reference}
