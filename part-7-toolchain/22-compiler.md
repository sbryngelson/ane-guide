# 22. Compiler

> The compiler converts a network description into a loadable program in four phases.
> These phases are fusion to one compute operation, legalization to the hardware envelope, schedule and task-descriptor partition under the on-chip working set, and memory and direct-memory-access optimization.
> A frontend operation is lowered to one or more backend `anec.*` operations, though most lowerings are one to one.
> The bias, activation, padding, and dequantize of a convolution are absorbed into one fused operation.
> Each operation is first checked by one of 50 exported per-layer `_ANECValidate{Op}Layer` validators among 55 `_ANECValidate*` exports.
> A callable validator indicates that an operation is reachable on the direct path, though a validator that accepts does not guarantee code generation.
> For the M1, top-k, sort, dynamic-slice, and three-dimensional convolution pass validation and fail backend lowering.

## Pipeline

[Table](#tbl:c22-phases) lists the four phases of the compiler in execution order with the job of each and the passes that represent it.

| phase | job | representative passes |
| --- | --- | --- |
| 1. Fusion | collapse the graph to one fused compute operation | transpose fusion, bias and activation hoisting into conv and matmul, elementwise-copy elimination |
| 2. Legalization | make the fused graph hardware-legal | dimension and rank legalization (rank `\le 5`), kernel-memory split, multi-segment graph cuts |
| 3. Schedule and task-descriptor partition | linearize the graph and carve it into on-engine partitions | parallel-execution discovery, the greedy list scheduler, partition emission |
| 4. Memory and direct-memory-access optimization | lay out buffers and streams | bank-conflict optimization, pad optimization, width-concat, weight packing |

Table: The job and representative passes of each of the four compiler phases in execution order. {#tbl:c22-phases}

The [figure](#fig:c22-pipeline) shows the same pipeline as a dataflow from the network description through the intermediate forms to the loadable program on the engine.

```mermaid
%% caption: The compile pipeline from a network description to the loadable program. {#fig:c22-pipeline}
flowchart TB
    NET["Network<br/>description"] --> MIL["MIL"] --> ANEC["anec IR"] --> SCH["Schedule and<br/>task-descriptor partition"] --> E5["Program format<br/>.e5 and .hwx"] --> SIL["Engine silicon"]
    style ANEC fill:#dce7f2,stroke:#1f4e79
    style SIL fill:#e7ebef,stroke:#5b6b7b
```

Phase 1 collapses the whole graph to a single compute operation.
Transposes are free since each one is folded into the adjacent operation or routed to the dedicated transpose engine.
A bias add and an activation that follow a convolution or a matrix multiply are hoisted into that operation.
Thus, `conv + bias + relu` and `matmul + bias + gelu` each become one fused operation instead of three.

Phase 2 enforces the hardware envelope, in which tensor rank is capped at five and per-dimension maxima apply.
An operation whose coefficients exceed the per-buffer kernel-memory cap is tiled or split.
A graph that cannot run as one segment is cut into several segments at bridge operations.

Phase 3 converts a fused operation into on-engine work.
A greedy priority-queue list scheduler linearizes the operation-layer graph into one execution order, which it divides into task-descriptor partitions under the on-chip working-set budget.
The scheduler pops the highest-priority ready node at each step, where priority follows a fixed tie-break sequence of ring-buffer membership, branch-sibling score, merge-sibling score, the working-set-aware branch test, topological order, and raw node id.
The partition boundary is set by a memory test in which the scheduler tentatively schedules a layer and queries the peak L2 pressure over its live range.
The current partition is closed when

$$\mathrm{peak\ L2\ pressure} > \mathrm{HAL}[\mathtt{0x1b8}] \times f,$$

where $\mathrm{HAL}[\mathtt{0x1b8}]$ is the 2 MB on-chip static-memory ceiling on the M1 and $f$ is a margin fraction below one.
A partition grows until the live range of the next layer would increase the peak beyond this scaled budget.
The same 2 MB field is read by the branch decision that keeps the live set on chip.
When the endpoints of a diamond fit, the scheduler runs the branch with the larger footprint first while its peak still fits in 2 MB, so that this branch is drained before the working set grows.

Phase 4 lays out the buffers that the partitions read and write.
Here, the destination buffers are re-strided to avoid bank conflicts on the main engine, padding is folded, and the weight stream is packed.

The allocator runs alongside phases 3 and 4.
It tags every root tensor with an allocation type from a nine-state set ([Table](#tbl:c22-alloc-states)).
The allocation type records whether the tensor is resident on chip, streamed from dynamic memory, chained directly into the next operation in the on-chip cache, or held as a ring buffer.

| value | meaning |
| --- | --- |
| 0 | plain on-chip resident operand |
| 1 | streamed from dynamic memory |
| 2 | L2-chained, supplies the next operation directly in L2: the double-buffer state |
| 3 | depends on an L2 producer |
| 4 | in-place rewrite in L2 |
| 5 | in-place rewrite, L2-dependent |
| 6 | ring-buffer resident |
| 7 | ring-buffer resident, L2-dependent |
| 8 | in-place in dynamic memory |

Table: The nine allocation-type states assigned by the allocator to each root tensor, as decoded from the bit-test predicates that read them. {#tbl:c22-alloc-states}

A single-fanout producer immediately followed by a same-engine consumer with matching tile geometry is marked chainable with allocation type 2.
This allocation type is the structural form of double-buffering, in which the producer output stays on chip and supplies the consumer in place instead of making a round trip through dynamic memory.
Chainability depends on a structural pattern and not on a size threshold.
A producer and consumer are chainable only when all of the following conditions hold.
The per-chip chaining-enable bit must be set, the producer must have exactly one outgoing layer, and both ends must be the same engine class on the same engine.
The emitted tile geometry of the producer must match the declared input geometry of the consumer.
The consumer must be scheduled immediately after the producer with no other layer in the gap.
The emitted rows of the producer must cover the first tile of the consumer including overlap.
When the scheduler orders ready operations, it ranks the ring-buffer state, allocation type 6, first.

Phase 3 also discovers operations that can be co-issued on the two engines.
Two operations run concurrently only when one is a multiply-accumulate operation and the other is a planar-engine operation, since two operations on one engine cannot overlap.
The discovery disqualifies a pair when either is unscheduled, when both are the same engine class, when they are on different engines, or when they stand in a producer-consumer relation.
A pair is also disqualified when either input is chained or chainable, or when both outputs stream from dynamic memory and would serialize on the shared channel.
The resident weight of a matrix multiply is exempt from the last test and thus does not block its partner.
This filter selects the attention block, where a softmax on the planar engine is co-issued with a value matrix multiply on the multiply-accumulate array.
Chaining and co-issue are mutually exclusive.
An operation is either pipelined into its neighbor or co-issued with an independent operation on the other engine.

## Lowering one operation

The operation-converter pass lowers a frontend operation to one or more backend `anec.*` operations, though most lowerings are one to one.
A matrix multiply is lowered to `anec.matmul` with the contraction recorded as two attributes ([listing](#lst:c22-matmul-lower)).

```text
mps.MatMulOp  ->  anec.matmul
  bottoms:  2   (A, B)
  attrs:    transpose_lhs : bool
            transpose_rhs : bool
  constraints (checked before lowering):
    depth(A) == 1 and depth(B) == 1
    out_channels == channels(A)
    width(A) + pad == channels(B)
    out-channel bytes of A must fit kernel memory
```

Listing: The matrix-multiply lowering with its operands, the transpose attributes that set the contraction direction, and the pre-lowering constraints. {#lst:c22-matmul-lower}

The contraction direction is parametric, where `transpose_lhs` and `transpose_rhs` select the operands that are transposed before the product.
Due to these attributes, one backend operation covers every transposed and non-transposed matrix-multiply form.
A matrix multiply whose right-hand weight fits the on-chip working set is rewritten into a resident convolution as a single fused operation.
For a weight above the 2 MB ceiling, the operation remains a tiled matrix multiply.

A convolution is lowered in the same way and absorbs more of its neighboring operations ([listing](#lst:c22-conv-lower)).

```text
mps.Conv2DOp  ->  anec.convolution
  bottoms:  1   (+ weight and bias folded in)
  attrs:    strides
            dilation_rates
            groups
            explicit_padding / padding_style
            kernel_sizes
            weights_layout
  constraints (checked before lowering):
    filter and input rank 4 or 5
    kernel within the per-chip [min, max]
    in-channels and out-channels divisible by groups
    padded input >= kernel
```

Listing: The convolution lowering with its folded weight and bias, its attributes, and the constraints checked before lowering. {#lst:c22-conv-lower}

The bias becomes the gain-offset control of the convolution and a following activation becomes a post-operation lookup table on the same operation.
Thus, a padded, biased, activated convolution is emitted as one backend operation with the pad folded, the bias as a per-channel affine, and the activation as a 33-segment piecewise-linear table.
Similarly, a dequantize between the convolution and its activation does not become a separate operation, since a quantization scale is folded into the per-channel output multiply that precedes this table.

## Fusion rules

The MIL that the host hands over is not fused.
In this pre-fusion handoff, a biased, activated convolution is three separate operations, `conv` then `add(x=conv, y=bias_const)` then `relu`.
The collapse into one engine layer occurs entirely inside ANECompiler's `ZinIr`/`ZinMir` layer-graph stage.
The fused hardware unit is the gain-offset control (GOC), `anec.gain_offset_control`, which applies a per-channel or singular affine $y = \mathrm{gain} \cdot x + \mathrm{offset}$ at engine output.
The `ZinNEBypassLayer` container wraps a fused engine operation in a fixed seven-slot epilogue chain, whose seven slots are fixed by the argument order of its constructor ([listing](#lst:c22-nebypass)).

```mlir
ZinNEBypassLayer( engine_op,
    ZinTextureLayer,      // in-place spatial/texture remap
    ZinBroadcastLayer,    // broadcast of a fused operand
    ZinActivationLayer,   // pre-GOC activation
    ZinGOCLayer,          // the gain/offset (scale + bias) unit
    ZinActivationLayer,   // post-GOC activation
    ZinTransposeLayer,    // output transpose / layout
    ZinQuantLayer )       // output (re)quantization
```

Listing: The `ZinNEBypassLayer` constructor, whose argument order fixes the seven epilogue slots that a single engine layer can absorb. {#lst:c22-nebypass}

A convolution, matrix multiply, pool, or elementwise operation absorbs, in slot order, a texture remap, a broadcast, a pre-GOC activation, the gain-offset affine, a post-GOC activation, an output transpose, and an output requantization.
The bias-add fills the GOC offset, the scale or batch-norm gain fills the GOC gain, and the activation fills one of the two activation slots.
The offset is formed by the `ScaledEWOrEWWithConstInToGOC` pass.
An internal guard reads `"Must have 2 inputs when convert EW to GOC"`, which means that the elementwise-to-GOC rewrite requires exactly one live operand and one constant operand.
This guard separates a fusable epilogue from a fusion barrier ([Table](#tbl:c22-fusion)).

| pattern | fuses as | gating pass |
| --- | --- | --- |
| bias-add (`add` with one constant) | GOC offset | `ScaledEWOrEWWithConstInToGOC`, `ZinMirHoistGOCorActivationForConvFusion` |
| scale or batch-norm (`mul` with one constant) | GOC gain, or folded into the weights | `FoldScale`, `FoldWeightsWithScale` |
| activation (relu, leaky, clamped, swish, sigmoid, tanh, gelu) | a pre- or post-GOC activation slot; transcendentals become a palette lookup table | `MergeFusableActivationPairs`, `SimpleActivation` |
| transpose and reshape chains | the NEBypass transpose slot; symmetric pairs cancel | `CollapseTranspose`, `ZinMirNETransposeFusion` |
| dequantize | folded into the convolution weight path as `kernel_scale` or `kernel_palettized_LUT` | `CollapseQuantDequant`, `DeduplicateStandaloneDequantGOCsAcrossConcat` |
| matrix multiply or linear | rewritten to a convolution, then takes the convolution epilogue rules | `ReplaceMatmulWithConv` |
| two-live-input elementwise (`add(conv_a, conv_b)`) | does not fuse: stays a real `anec.add` engine layer (fails the one-constant guard) | barrier |
| concat | a fusion boundary unless `IsFusableConcat` qualifies it | barrier |
| scaled-dot-product attention | a hard segment cut between programs | barrier |

Table: The fusable epilogues that collapse into the producing engine layer and the barriers that keep operations as separate layers. {#tbl:c22-fusion}

A two-live-input elementwise operation is the one barrier that follows from the GOC definition.
The GOC is an affine of one tensor whose gain and offset are constants or per-channel vectors.
Thus, `add(conv_a, conv_b)` cannot be a GOC and remains a real `anec.add` engine layer that separates the two convolutions.
A trailing activation can still fill the post-GOC activation slot of the add, but the add is not removed.
Concat is a boundary unless it qualifies as fusable, whereas scaled-dot-product attention is a hard segment cut that matches the segmentation of the host.
The `ZinMir*Split` capacity passes can re-cut a fused layer that exceeds the tile or engine limit.
As a result, a fusion formed earlier can be undone downstream.

## Validator surface

A per-layer validator checks each operation before it is lowered.
The validators are a family of exported `_ANECValidate{Op}Layer` entry points with one per operation class.
An umbrella `_ANECValidateNetworkCreate` iterates the layers of a network and invokes the per-layer validator for each.
The export table has 55 symbols whose names start with `_ANECValidate`, of which 50 are per-layer `…Layer` validators and 5 are non-layer exports with the roles in [Table](#tbl:c22-nonlayer).

| non-layer export | role |
| --- | --- |
| `_ANECValidateNetworkCreate` | the umbrella oracle: a dry-run of network creation that iterates the layers and invokes each per-layer validator |
| `_ANECValidate` | the top-level wrapper for a single operation or descriptor |
| `_ANECValidateMPSModule`, `_ANECValidateMPSModuleCreate` | validate an intermediate-language module before its conversion to the backend form |
| `_ANECValidateMutableProcedureInfo` | validate a weight-editing procedure descriptor |

Table: The role of each of the five non-layer `_ANECValidate*` exports that accompany the 50 per-layer validators. {#tbl:c22-nonlayer}

Five per-layer validators have no matching descriptor constructor, since they validate computed or umbrella operations instead of directly authored layers.
These are the validators for argmin-max, global argmin-max, broadcast, cross-product, and elementwise.
The same per-layer code runs in the placement dry-run, which decides whether an operation is eligible for the engine, and in the backend legalizer during a real compile.
This shared code is why the eligibility prediction matches the compile outcome.

Each validator checks the operand count and the shape, type, and attribute envelope for its operation and emits a fixed reject string when a constraint fails.
The matrix-multiply validator requires exactly two inputs, depth one on both, an output channel count equal to the channel count of the first input, and output-channel bytes of the first input that fit kernel memory.
It rejects with `"Matrix mult. layer can only have two bottoms"`, `"depth > 1 is not supported for MatMult"`, and `"can not fit the Kmem"`.
The convolution validator checks the kernel against the per-chip bounds and checks the channel-group divisibility.
The corresponding reject strings are `"Invalid conv kernel %s = %zd, It should be in [%zd,%zd]"` and `"input/output channels should be divisible by num group"`.

A validator that gates a feature on the chip reads a per-chip support byte.
For this reason, the same operation can validate on one generation and be rejected on another ([Table](#tbl:c22-feature-gates)).

| operation | support byte | gated on |
| --- | --- | --- |
| softmax | `0x815` | rejected on the older targets |
| instance norm | `0x816` | per-chip |
| dropout, random | `0x4a9` | the A15 and later generations only |
| affine transform, resize, resample, padding mode | `0x81d` | the texture engine, absent on the M1 |
| dynamic gain-offset control | `0x814` | absent only on the smallest legacy parts |
| three-dimensional convolution | dimension and kernel-depth fields | has the capability byte yet fails backend lowering |

Table: Representative feature-gated validators with the per-chip support byte that each reads and the generation on which it is gated. {#tbl:c22-feature-gates}

Each reject string names the failed constraint.
For a target without `0x815`, a softmax returns `"Softmax is not supported by this ANE architecture"`.
A dropout without `0x4a9` returns `"Dropout layer is not supported on this architecture."` and an affine transform without the texture engine returns `"affine transform is not supported on this architecture"`.
The network-level umbrella adds checks that reject a module newer than the current schema, a bonded network that the target cannot run, a unit-name collision, or a missing conversion record.
Its reject strings include `"Bonded networks are not supported on the target"` and `"ANE internal error: Unit name \"%s\" collision during MIL to ANEC IR conversion."`.

Since every per-layer validator is an exported, user-callable symbol, an operation whose validator accepts the schema is reachable by direct network authoring.
In the compiler, the attested-is-not-reachable rule from chapter 4 means that an operation can pass its `_ANECValidate*Layer` schema check and still fail at backend lowering.
For the M1, the top-k, sort, and dynamic-slice validators accept their inputs and the operations are then rejected at code generation.
The unflatten validator also passes for the M1, yet lowering fails for every variant.
Three-dimensional convolution has its capability byte yet fails backend lowering on every device mask.
One opcode-surface gap exists below the validator layer.
The contrast-adaptive-sharpening and reverse operations have an internal validation routine but no exported per-layer validator.
As a result, they are not reachable by direct authoring at all.
An on-device sweep confirms the reachable surface given here.

Validation occurs in three distinct layers.
The outward layer is the exported `_ANECValidate*` catalog of per-layer and umbrella validators.
Behind it, the in-binary `ValidateSemantics_Impl` family has the `MatchParams` and `MatchStatus` pattern grammar from which the exported validators are generated.
Below both, an in-kernel `ZinComputeProgramValidate*` family validates the compiled program again at load for single-plane, multi-plane, uncompressed, and tiled-compressed matrix forms.

## Native layers and netplist authoring

The 50 per-layer validators pair with 45 native hardware layer descriptors for the operation classes that the engine silicon implements.
A few of these layers are always decomposed by the conversion tool and thus never reach the engine through it.
However, they are reachable by authoring the network description directly.
The fused scaled-dot-product-attention layer is one such layer, whose descriptor takes four or five inputs for the query, key, value, scale, and an optional additive mask.
Its validator rejects with `"4 or 5 bottoms must be present for SDPA"` and `"Mask format must be same as Q, K and V"`.
The one parsed parameter is the max-subtraction flag, which defaults to off and must be set on for a numerically correct softmax.
The causal-decode form is the additive-mask variant and not a separate descriptor.

The network description is a property-list document, the netplist, with schema version 1.0.10.
[Table](#tbl:c22-netplist) lists its keys, which the compiler reads verbatim, with the role of each.

| key | role |
| --- | --- |
| `Networks`, `ProcedureList` | the network names and the callable entry points |
| `Units`, `Weights` | the ordered layer list and the weight-blob files |
| `InputList`, `OutputList`, `OperationList` | the external ports and the operation order |
| `Bottom`, `Type`, `Params` | per-unit wiring, layer-type tag, and typed attributes |
| `BatchSize`, `InputChannels`, `InputDepth`, `InputHeight`, `InputWidth`, `InputInterleave` | the port shape five-tuple and the channel-interleave packing |

Table: The netplist dictionary keys that the compiler reads and the role of each. {#tbl:c22-netplist}

A layer is a unit with a `Type` tag, a `Bottom` list that wires the unit by symbol name, and a `Params` sub-dictionary of typed attributes.
The compiled program is a container with the magic `0xbeefface` and is the same image that the kernel loads.
Its text section contains the task-descriptor register-write stream and its `__KERN_N` sections store the weight coefficients.
