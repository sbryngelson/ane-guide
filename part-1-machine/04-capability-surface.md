# 4. Capability surface

> The engine natively runs the operations that on-device perception networks are built from.
> Convolution, matrix multiply, fused attention, the normalizations, the activations, and data movement are native from the M1 onward.
> Another set of operations has no hardware path on any family, among them reduce_prod, the scatter family, and the recurrent cells.
> A network that needs one of those operations reformulates it.
> Some operations are family-gated, including the texture-engine sampler from the A14 and sin and cos from the A15.
> A capability attested at one layer is not a reachable operation.
> Three-dimensional convolution has a capability byte and still fails backend lowering on every device.
> Thus, only a compile-and-run confirms an operation.

The engine runs a fixed vocabulary of tensor operations.
This chapter summarizes the full operation-by-device table of Appendix A and states the rules for fitting work to the engine.

## What fits

The engine runs the operations that on-device perception networks are built from.
Convolution and matrix multiply are central, with the normalizations and activations around them and data-movement operations between the compute steps.

Two-dimensional convolution is native, including the transpose (deconvolution), dilated, depthwise, and grouped forms.
The per-chip limits in Appendix A bound the kernel and tensor sizes.
For eligible 3x3 stride-1 convolutions, the compiler selects a Winograd path without any caller action.
Matrix multiply and fully-connected layers are native and are folded into the convolution datapath when the operand fits the on-chip working set and tiled when it does not.
Attention is a fused operation in which scaled dot-product attention runs on the matrix-multiply and softmax path.
This fused operation is native on every family from the M1 onward and is not gated behind the texture engine.

The common normalizations (layer, instance, group, and L2) all run, as does batch normalization folded to an affine at inference.
Pooling (average, max, and L2) and the elementwise arithmetic and comparison operations are native.
The activation set contains ReLU and its variants, sigmoid, tanh, gelu, swish, softmax, erf, exp, and log.
These activations are evaluated through the lookup tables described in chapter 3.
The lookup table is a programmable piecewise-linear curve.
Chapter 26 describes how an arbitrary pointwise function is evaluated through it.
Data movement is native for reshape, flatten, expand, squeeze, transpose, concat, split, stack, constant pad, and slice, all of which are descriptor edits or DMA operations.
A reduction or transpose over a large axis switches to a tiled route at a per-chip threshold without a change to the result.

One level below the frontend intermediate language, the backend represents these operations in its `anec.*` dialect.
[Listing](#lst:c4-anec-dialect) gives the signatures for the core operations.

```mlir
// 2D conv: weights and bias fold in; rank 4 or 5; M1 kernel at most 29x29 (13x13 fp16).
anec.convolution(%input) {
    strides, dilation_rates, groups, kernel_sizes,
    explicit_padding, padding_style, weights_layout
}

// matrix multiply: contraction direction is set by the transpose flags, not by operand order.
// depth D must be 1 on both operands ("depth > 1 is not supported for MatMult inputs").
anec.matmul(%lhs, %rhs) { transpose_lhs, transpose_rhs }

// layer and group normalization are one atom: group_norm is layer_norm with num_groups > 1.
// channels must be divisible by num_groups; the output format must be Float.
anec.layer_norm(%input) { groups, epsilon, axis }   // gamma and beta fold in
```

Listing: The backend dialect signatures for convolution, matrix multiply, and normalization, with the operands and attributes that the compiler expects. {#lst:c4-anec-dialect}

The compiler uses a five-dimensional tensor layout of `N` batch, `D` depth, `C` channel, `H`, and `W`.
The maximum rank is five and transforms act only on the last four dimensions.

## Hard limits

Some operations have no hardware path on any current family.
These operations do not run on the engine and must be computed off-engine or reformulated.
The cases confirmed as unsupported on every family from the M1 through the M5 are reduce_prod, the scatter family (scatter, scatter along axis, scatter ND), mod, one_hot, non_zero, band_part, reverse_sequence, shape, sliding_windows, the logical and, or, and xor operations, the recurrent gru, lstm, and rnn cells, the inverse and hyperbolic trigonometric functions, and the random-sampling operations other than the uniform generator.
For a network that needs one of these operations, a product reduction is rewritten through log-sum-exp, a logical-and through a minimum, and a recurrent cell through an unrolled fixed-trip-count graph.

Appendix A gives the enabling chip for each operation of a second, family-gated class.
Gather on the M1 uses a software path that is valid only for a batch of one, a depth of one, and a three-element index channel, and it is rejected outside this envelope.
The texture-engine operations (resize as a hardware sampler, crop-resize, resample, affine) are absent on the M1 and are first available on the A14 generation.
Trigonometric sin and cos are native only from the A15 generation.
For the M1 and the A14, they are rejected and decomposed on the host.

[Table](#tbl:c4-op-classes) groups the operation classes by status.

| Class | Examples | Status |
| --- | --- | --- |
| Convolution | 2D, transpose, dilated, depthwise, grouped | Native, M1 onward |
| Matrix multiply, fully-connected | `matmul`, `linear` | Native, M1 onward |
| Fused attention | scaled dot-product attention | Native, M1 onward |
| Normalization | layer, instance, group, L2, batch-fold | Native, M1 onward |
| Pooling | average, max, L2 | Native, M1 onward |
| Elementwise, activation | add, mul, ReLU, sigmoid, tanh, gelu, swish, softmax | Native, M1 onward |
| Data movement | reshape, transpose, concat, split, pad, slice | Native, M1 onward |
| Product reduction | `reduce_prod` | No path on any family |
| Scan | `cumsum` | Native on the M1 through a curated runtime path |
| Scatter | scatter, scatter along axis, scatter ND | No path on any family |
| Indexing, shape | `one_hot`, `non_zero`, `shape`, `band_part` | No path on any family |
| Recurrent cells | gru, lstm, rnn | No path on any family |
| Trig, inverse and hyperbolic | tan, asin, sinh, atanh | No path on any family |
| Gather | limited software envelope | M1 (batch 1, depth 1, 3-element index) |
| Texture-engine | resize, crop-resize, resample, affine | A14 onward |
| Trig sin and cos | `sin`, `cos` | A15 onward |

Table: Operation classes by status, from native on every family through limited or family-gated paths to those with no hardware path. {#tbl:c4-op-classes}

## Type limits

As chapter 3 shows, the datapath is fp16.
An fp32, int32, or bf16 annotation is accepted at the frontend and implemented nowhere below it, so it never results in wider arithmetic on the silicon.
The compiler rejects a cast to int32 on the M1.
The bf16 type is not usable as a program input or output dtype.
A request for a wider type gains no precision because the multiply, activation tables, and output port are fp16 regardless of the request and only the accumulator is wide.

The requested dtype of an operation selects between the fp16 route and the wider-type routes ([figure](#fig:c4-dtype-route)).

```mermaid
%% caption: How a requested operation dtype routes on the engine. {#fig:c4-dtype-route}
flowchart TD
    Q{"Operation dtype<br/>requested"}
    Q -->|fp16| OK["Runs on the engine,<br/>native datapath"]
    Q -->|"fp32 / int32 / bf16"| NO["Accepted by the frontend,<br/>not implemented in the backend,<br/>never runs on the engine"]
    style OK fill:#deebe1,stroke:#3f7a4e
    style NO fill:#f1dade,stroke:#a8332f
```

## Attested is not reachable

Neither a hardware capability bit nor an operation that the compiler appears to accept guarantees a reachable, correct operation on the direct path.
A capability is attested at one layer and must be confirmed at the layer that runs the work.

Three-dimensional convolution establishes this rule, since it is advertised by a hardware capability byte and recognized by the compiler frontend and still fails backend lowering on every device mask.
The operation exists in the attestation and does not run.
The gap appears in the other direction too.
For the M1, the top-k, sort, and dynamic-slice validators are all callable, but the code generator rejects all three operations.
A capability that is advertised in a table, recognized by a frontend, or validated by a checker is a claim about one layer.
Only a compile-and-run on the target confirms the operation at the layer that executes it.

The guide reports the reachable surface instead of the advertised one.
We compiled and ran every operation marked native in Appendix A on the M1.
The advertised surface is larger by the operations that pass an earlier check and fail at code generation or backend lowering.
This account extends and partly corrects the documented convertible operation set [AppleCoreMLTools].
That set lists the operations that the public converter accepts instead of the operations that lower to the engine.

## Two compile routes

The engine has two compile routes with different capability gates, so the availability of an operation can differ between them on the same chip.
The intermediate-language route is gated by the per-operation family floor.
An operation is native when the chip family is at or above its floor and is decomposed or rejected by the compiler below that floor.
The bridge route, in which a fused layer is authored directly, is gated by the hardware-abstraction-layer feature bytes instead of the family floor ([table](#tbl:c4-gate-bytes)).
For example, the intermediate-language route gates the whole-tensor argument-maximum to the A15 generation and rejects it on the M1.
However, this operation runs correctly on the M1 through the bridge route because the feature byte that gates it is already set on the A13.
The same structure explains the cases in the other direction.
Native sin and cos have no bridge route, so they stay on the intermediate-language route and are rejected on the M1.
The rank and sort operations have a bridge route, but it is rejected at code generation on the M1.

| Capability | Gate byte | older | A13 / M1 | A14 | A15 |
| --- | --- | --- | --- | --- | --- |
| softmax | `0x815` | 0 | 1 | 1 | 1 |
| instance normalization | `0x816` | 0 | 1 | 1 | 1 |
| argument-maximum, hardware form | `0x4f2` | 0 | 1 | 1 | 1 |
| square-after-reduction fusion | `0x494` | 0 | 0 | 1 | 1 |
| texture engine | `0x81d` | 0 | 0 | 1 | 1 |
| dropout and random | `0x4a9` | 0 | 0 | 0 | 1 |
| kernel-memory streaming select | `0x48f` | 0 | 1 | 1 | 1 |

Table: The hardware-abstraction-layer feature bytes that gate the bridge-route capabilities, with the per-generation value of each. {#tbl:c4-gate-bytes}

## Confirming an operation on the target

Because attestation is not reachability, an operation is confirmed by compiling the graph to the chip target and running it.
A graph that lowers and runs on the target is reachable there.
For a graph that the compiler rejects, the rejection names the operation and the layer that refused it.

The graph is compiled against the target and run for one operation at a time before that operation is relied on ([listing](#lst:c4-confirm-op)).

```python
# Confirm one operation on a target by compiling a graph that contains ONLY
# that operation, then reading the compiler's verdict. Do not trust a
# capability byte: a byte can be set for an op that still fails to lower.

# Build the smallest legal graph that exercises the operation under test.
function one_op_graph(operation, target):
    graph G:
        input  x                                  # a dummy input of a legal shape
        output operation(x)                       # the single op we want to confirm
    return G

# Ask the compiler to lower the graph against the target. Two outcomes only:
#   - it lowers and loads        -> the op is REACHABLE on this target
#   - the compiler rejects it    -> it names the op and the layer that refused
function confirm_op(operation, target):
    G = one_op_graph(operation, target)
    try:
        P = compile(G, target = target)           # lower + load against this chip
        return NATIVE                             # reached the silicon: reachable
    catch reject as r:
        # r holds the rejecting layer and message, e.g.
        #   "Some ops are not supported on any of the specified backends"  (no path)
        #   "<op> requires family >= N"                                    (family-gated)
        report r.layer, r.message                 # the reject string IS the signal
        return REJECTED

# Worked checks against the M1 target (family H13):
status_conv = confirm_op(conv_2d,     target = H13)   # NATIVE: 2D conv lowers from M1 onward
status_sin  = confirm_op(sin,         target = H13)   # REJECTED: sin/cos are gated to A15+
status_prod = confirm_op(reduce_prod, target = H13)   # REJECTED: no hardware path on any family

# An op gated to a later family is rejected when compiled against an earlier
# target, so the target argument is how a caller checks the family floor
# before building anything on top of the operation.
```

Listing: Confirming one operation on a target by compiling a single-op graph and reading the compiler's verdict. {#lst:c4-confirm-op}

## Reference: the per-chip shape limits

The per-chip shape and kernel limits of the operations that run are read from the compiler's hardware-abstraction-layer tables.
The headline limits of the M1 and the M5 differ by a factor of four in the tensor extent and by a step in the kernel size.
Appendix A contains the full table.
[Table](#tbl:c4-shape-limits) gives the per-generation kernel and tensor shape limits.

| Limit | older | A13 / M1 | A14 | A15 | A16+ (M5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| max kernel width, default format | 29 | 29 | 32 | 32 | 32 |
| max kernel width, fp16 | 13 | 13 | 16 | 16 | 16 |
| min kernel width, large mode | 16 | 16 | 1 | 1 | 1 |
| max kernel depth | 1 | 16 | 16 | 16 | 16 |
| max tensor width, height | 16384 | 16384 | 16384 | 16384 | 65536 |
| max tensor depth | 1 | 16384 | 16384 | 16384 | 65536 |
| max tensor batch | 4096 | 65536 | 65536 | 65536 | 65536 |
| reduction-to-transpose threshold | none | 192 | 192 | 384 | 384 |
| matrix-multiply working set | 2 MB | 2 MB | 2 MB | 2 MB | 2 MB |
| has texture engine | no | no | yes | yes | yes |

Table: The per-generation kernel and tensor shape limits, decoded from the compiler's hardware-abstraction-layer tables, M1 measured. {#tbl:c4-shape-limits}

Three per-operation envelopes are hard limits that a caller encounters early.
The matrix-multiply operation requires the depth axis to be 1 on both operands.
The fully-connected operation rejects an input of rank 5 or more.
The software gather path on the M1 is valid only inside a small envelope in which the data batch and depth are 1, the index channel is 3, the index width and depth are 1, and the gather-axis count is 3.
Outside this envelope, the compiler aborts instead of falling back.

## Reference: the compile-legal envelope

The shape limits above bound the operations that run, whereas a second set of rules bounds the programs that the compiler accepts at all.
We measured these rules compile-only on the M1 by building each graph and calling the compiler inside a guard without running the result.
As a result, the layer that rejects a program is identified without provoking the firmware.
The two layers that refuse a program are a Python-side check in the frontend, which runs before anything is sent to the device, and the on-device compiler, which validates the program and returns an Espresso exception.

The maximum tensor rank is five, as in the `N, D, C, H, W` layout of the per-chip limits.
The frontend rejects a graph that builds a rank-6 tensor.
Per-operation support is narrower than the generic rank cap.
A rank-5 batched matrix multiply builds, but the on-device matrix-multiply backend rejects it.
Convolution is restricted to four-dimensional `NCHW` input.
The axis cap of $2^{14}$, the 16384 tensor extent of the M1, applies to each axis instead of to the last axis alone.
The matrix-multiply output and contraction dims, both elementwise axes, and the rank-1 length all accept 16384 and reject 16385.
The convolution input-channel and output-channel dims are not subject to this cap, as both `Cin` and `Cout` of 16385 compile.
However, the convolution input spatial axis is subject to the cap.
Size-1 dims and the rank-0 scalar are legal and compile.
A zero-size dim is the one degenerate shape that the on-device validator rejects.
Since the frontend does not pre-screen this shape, the validator rejects it as a type mismatch.

Program inputs are `fp16` or `uint8` only.
The `fp16` input is the compute type, whereas the `uint8` input supplies only the in-graph dequantization path for an integer image input and not an `add` or `matmul` directly.
The frontend rejects any other input dtype.
Weight constants can have any float numpy dtype, with `fp32` constants down-cast to `fp16`, whereas the compiler rejects integer-typed weights.
For convolution, the frontend pre-screens the kernel width and rejects a width above 15 on the M1.
As the limit table above shows, the fp16 datapath caps the width at the lower value of 13.
Thus, an fp16 kernel of width 14 or 15 is still rejected at lowering.
The kernel height is unconstrained, so a 16x3 kernel compiles and a 3x16 kernel does not.
Stride, dilation, grouped and depthwise forms, and padding wider than the input all compile, though the on-device compiler rejects an indivisible group count.

[Table](#tbl:c4-compile-envelope) lists each compile-legal probe with its result, the layer that ruled on it, and the message that the rejecting layer returns.

| Probe | Result | Layer | Compiler message |
| --- | --- | --- | --- |
| tensor rank 1 through 5 | accept | | |
| tensor rank 6 | reject | frontend | `tensor rank 6 exceeds the ANE maximum of 5` |
| batched matmul rank 5 | reject | on-device | `Some ops are not supported on any of the specified backends` |
| any axis = 16384 | accept | | |
| any axis = 16385 | reject | frontend | `exceeds ANE family 2's max dimension 16384` |
| conv `Cin` or `Cout` = 16385 | accept | | |
| size-1 dims, rank-0 scalar | accept | | |
| zero-size dim `(0, 8)` | reject | on-device | `Expected tensor<fp16,[1,8]>; got tensor<fp16,[0,8]>` |
| input dtype `fp16` | accept | | |
| input dtype `uint8` into arithmetic | reject | on-device | `Param 'y' ... got tensor<uint8,...>` |
| input dtype `fp32`, `int32`, `bf16`, `int8` | reject | frontend | `dtype must be 'fp16' or 'uint8'` |
| conv kernel width `kW` <= 15 | accept | | |
| conv kernel width `kW` = 16 | reject | frontend | `kW must be <=15` |
| conv kernel height `kH` = 16 | accept | | |
| conv indivisible groups | reject | on-device | `KernelChannels (2) != InputChannels (8) / Group (3)` |

Table: The compile-legal envelope on the M1, separating the frontend rejects from the on-device compiler rejects. {#tbl:c4-compile-envelope}
