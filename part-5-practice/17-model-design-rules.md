# 17. Model-design rules

> A network compiles only when every operation is inside the validator limits.
> Activations are fp16, width and height are at most 16384, and channel is at most 65536.
> The convolution kernel width is at most 13.
> The arg-min and arg-max operations reduce an axis of at most 2048.
> The largest live operand of a single operation should stay under 2 MB, since a larger operand is tiled and streamed from DRAM.
> The engine pads lanes and runs slower unless channel counts are a multiple of the interleave factor and group counts divide the core count.

The validator limits are the design rules for a model.
These limits include the constraints on shape, rank, dtype, and mode that the per-operation validators enforce.
They also include the working-set threshold that determines whether a tensor stays on chip or is tiled and the channel and kernel bounds that distinguish a fast layer from a padded one.
Chapter 4 gives the operation set to which these shapes apply.

## Dtype rule

Since the datapath is fp16, every operand that a model presents to the engine is fp16.
The backend accepts the fp32, int32, and bf16 type annotations but neither implements them as wider arithmetic nor passes them to the silicon.
The M1 rejects a cast to int32, and bf16 cannot be used as a program input or output dtype.
The one widened quantity is the matrix-multiply accumulator.
This accumulator is inside the datapath and is never among the tensors that a model declares.

Weights are an exception, though they still resolve to fp16 at the compute step.
The engine accepts an int8 weight and runs it through the quantized-convolution path.
The compressed weight forms of chapter 7 are streamed in their stored width.
The activation tensors that pass between operations are fp16 for every weight form.

## Shape and rank limits

The tensor extent is bounded per axis by exact bounds of 16384 along width, 16384 along height, and 65536 along channel.
A tensor that is one element past any of these bounds is rejected at compile time.

$$W \le 16384, \quad H \le 16384, \quad C \le 65536$$

These bounds were measured on the M1 by sweeping each axis until the compile changed from accept to reject.
The boundary measured in this way matched the decompiled maximum-dimension field exactly.
For width, 16384 compiles and 16385 is rejected.
The same one-element step holds for height and for channel.

The convolution kernel has separate bounds that are narrower than the tensor bounds and are set by the kernel-format field.
For the M1, the fp16 convolution kernel width is bounded at 13, such that a kernel of width 14 is rejected.
The kernel height can be as large as 29 when the input is tall enough to hold the kernel.
A kernel taller than its input is rejected as a too-large kernel.
Stride, dilation, and padding are not rejected on the M1.
A stride outside the native set is decomposed to a large-stride path and still compiles, as do dilation up to 8 and padding up to 16.
The pooling window has a looser bound than the convolution kernel and accepts sizes of 128 and beyond, though a tile-alignment quirk rejects specific odd windows near a power-of-two boundary.

Several operations limit a reduction axis to preserve fp16 accuracy.
The arg-min and arg-max operations reduce a channel of at most 2048.
Their spatial form has the same limit of 2048 on height or width.
For either form, an extent of 2049 is rejected.
The 2048 limit is independent of the 16384 and 65536 tensor bounds and applies only to the reduction axis.

## Mode and divisibility rules

The matrix-multiply backend operation requires a contracted depth of one on both operands and rejects a depth greater than one.
The two operands are broadcast on batch and on height when one side is one.
The inner dimensions must agree, so that the left width plus padding equals the right channel count.

Grouped convolution divides both the input and the output channel count by the group count.
A group count that does not divide both channel counts is rejected.
For throughput, the group count should also divide the engine core count.
For the four cores of the M1, a group count of one, two, or four maps one neural-engine lane to one lookup-table lane.
A group count that does not divide the core count has no such one-to-one mapping and runs slower.

Channel counts should be a multiple of the interleave factor because the engine stores tensors channel-interleaved.
A channel dimension that is not a multiple of the interleave factor is padded out to one and leaves lanes unused.
The width axis is aligned to a 16-byte direct-memory-access granule, whose factor of 16 also governs the slice-tiling path.
For interleave-aligned, power-of-two channel counts, no silent padding occurs.
A fully-connected layer runs on the convolution datapath once it is rewritten as the equivalent one-by-one convolution ([listing](#lst:c17-interleave-conv)).

```python
# Tensor order is [N, D, C, H, W]; the engine stores it channel-interleaved
# and aligns the last axis to the 16-byte DMA granule.

aligned = (1, 1, 64, 56, 56)   # channels first, W = 56 fills 16-byte lanes
padded  = (1, 1, 64, 56,  1)   # singleton last axis pads out to the granule,
                               # wasting every lane but the first

# Replace a fully-connected layer with an equivalent 1x1 convolution so it
# runs on the convolution datapath. A linear y = x @ W.T over C_in -> C_out
# is the same arithmetic as a 1x1 conv over a [N, 1, C_in, 1, 1] feature map.
def linear_as_1x1_conv(x, W):
    # W: [C_out, C_in] reshaped to a 1x1 kernel [C_out, 1, C_in, 1, 1]
    kernel = W.reshape(W.shape[0], 1, W.shape[1], 1, 1)
    return conv(x, kernel, strides=[1, 1], groups=1, kernel_sizes=[1, 1])
```

Listing: Channel-interleaved tensor layout and a fully-connected layer rewritten as an equivalent one-by-one convolution. {#lst:c17-interleave-conv}

Several mode constraints are family-gated and lead to a rejection on the M1 specifically.
The symmetric and reflect padding modes require the texture engine and are unavailable on the M1, where they are decomposed or refused.
A square-after-reduction fused mode is absent on the M1 and first present on the A14.
The texture-engine sampling operations (resize as a hardware sampler, crop-resize, resample, and affine) are likewise absent on the M1 and first present on the A14.
The trigonometric sine and cosine are first present on the A15.

## Working-set rule

The principal size rule is the on-chip working set.
A tensor that fits in the on-chip static memory stays resident across the operation, whereas a tensor that exceeds this memory is split into tiles that the engine streams one at a time.
The working set is the 2 MB on-chip region.
The matrix-multiply path also bounds the output-channel footprint by a 64 KB kernel-memory budget and rejects a matrix multiply whose output channels do not fit.

Tiling preserves the result.
A reduction or transpose over an axis larger than the on-chip threshold switches to a tiled route with no change to the output.
Thus, the threshold is a boundary in performance and not in correctness.
Where latency matters, the largest live operand of a single operation should be kept under 2 MB.
For fp16, 2 MB stores about $2^{21}/2 \approx 1.05 \times 10^{6}$ elements.
As a result, a square activation with a side near 1024 is at the edge of the resident regime, and a larger activation is streamed.
This threshold is the working-set input to the cost model in chapter 18, where the roofline relation converts the resident-versus-streaming split into a latency estimate.

## Validating shapes against the design rules

The cost estimate reports the binding limit for each operation.
Thus, a shape violation or a working set above 2 MB is visible before the program is passed to the compiler.
[Listing](#lst:c17-validate) checks every layer against the rank, extent, kernel, group, interleave, and working-set rules.

```python
# Tensor order is [N, D, C, H, W]; the engine stores it channel-interleaved.
# Check every layer against the design rules before building, target = H13.

for each layer in graph G:
    # Rank rule: at most 5 axes
    if rank(layer.output) > 5:
        flag(layer, "rank above 5 rejects at compile")

    # Per-axis extent rules
    if width(layer)   > 16384:  flag(layer, "width above 16384 rejects")
    if height(layer)  > 16384:  flag(layer, "height above 16384 rejects")
    if channel(layer) > 65536:  flag(layer, "channel above 65536 rejects")

    # Convolution kernel and group rules
    if layer is conv:
        if kernel_width(layer) > 13: flag(layer, "kernel width above 13")
        if (in_channel(layer) mod groups(layer)) != 0: flag(layer, "in-channels % groups != 0")
        if (out_channel(layer) mod groups(layer)) != 0: flag(layer, "out-channels % groups != 0")
        if (core_count mod groups(layer)) != 0: warn(layer, "groups do not divide cores, slower")

    # Reduction-axis rule for arg-min / arg-max
    if layer is argmin or layer is argmax:
        if reduced_axis_extent(layer) > 2048:  flag(layer, "arg reduction axis above 2048 rejects")

    # Channel-interleave rule: pad warning, not a reject
    if (channel(layer) mod interleave_factor) != 0:
        warn(layer, "channel not interleave-aligned: pads out, wastes lanes")

    # Width DMA-granule rule: last axis aligned to 16 bytes
    if (width(layer) mod 16) != 0:
        warn(layer, "width not aligned to 16-byte DMA granule: pads to granule")

    # Working-set rule: largest live operand under 2 MB stays on-chip, else it tiles and streams
    bytes = element_count(largest_live_operand(layer)) * 2     # fp16 = 2 bytes per element
    if bytes > 2 * MB:
        warn(layer, "working set above 2 MB: tiles and streams from DRAM (slower, still correct)")

# Reshape any flagged layer before tuning; address pad/tile warnings where latency matters.
```

Listing: A check of every layer of a graph against the design rules that flags each reject and pad warning before the build. {#lst:c17-validate}

A graph that prints `validates` false, a working set above 2 MB, or nonzero channel padding is reshaped before any other tuning.
This is because a rejected shape is never run on the silicon and a padded channel leaves lanes unused on every dispatch.

## Reference: the per-operation design rules

Every validator limit that a model must satisfy is collected in [table](#tbl:c17-design-rules).

| Constraint | Limit | Consequence if exceeded |
| --- | --- | --- |
| Activation dtype | fp16 only | int32 cast and bf16 input or output rejected on M1 |
| Width axis | 16384 | 16385 rejects at compile |
| Height axis | 16384 | 16385 rejects at compile |
| Channel axis | 65536 | 65537 rejects at compile |
| Conv kernel width (fp16) | 13 | 14 rejects at compile |
| Conv kernel height | 29, input permitting | kernel taller than input rejects |
| Arg-min/arg-max reduction axis | 2048 | 2049 rejects for fp16 accuracy |
| Matrix-multiply operand depth | 1 | depth greater than 1 rejects |
| Matrix-multiply output channels | 64 KB kernel-memory budget | rejects when output channels do not fit |
| Conv group count | divides input and output channels | non-dividing count rejects |
| Conv group count, for speed | divides core count (4 on M1) | one-to-one lane mapping lost, slower |
| Channel multiple of interleave | interleave-aligned | padded out, lanes unused |
| On-chip working set | 2 MB | operand tiles and streams, no error |

Table: Per-operation validator limits that a model must satisfy and the consequence of exceeding each. {#tbl:c17-design-rules}

## Reference: the per-operation validator envelopes

The shape rules are enforced one operation at a time by the 50 per-layer validators of the `_ANECValidate<Op>Layer` family, which the compiler runs as the back-end legalizer.
The same code runs when a high-level model is segmented and when a hand-authored layer is compiled, so a validator that accepts a shape never diverges from the real compile outcome.
For the operations that a model presents most often, the binding constraint and the reject string are read from the `_ANECValidate<Op>Layer` family ([table](#tbl:c17-validators)).

| Operation | Validator | Binding constraint | Reject string |
| --- | --- | --- | --- |
| Convolution | `Conv` | kernel W, H, D each within the per-chip `[min, max]`; in-C and out-C each divisible by groups; groups within the HAL group range | `"Invalid conv kernel %s = %zd, It should be in [%zd,%zd]"`; `"input/output channels should be divisible by num group"` |
| Linear | `Linear` | exactly one input; input rank under 5 | `"Linear layer must have only one single input."`; `"ANE cannot support Linear with input rank >= 5"` |
| Matrix multiply | `MatrixMult` | exactly two inputs; depth one on both operands; output channel equals the left channel; left width plus padding equals right channel; output channel bytes fit the kernel-memory budget | `"Matrix mult. layer can only have two bottoms"`; `"depth > 1 is not supported for MatMult"`; `"can not fit the Kmem"` |
| Pooling | `Pool` | one input; window per axis under the input extent; padding under the kernel; max-pool padding negative, min-pool positive | `"Pool layer must have only one single input."`; `"Pooling mode \"%s\" is not available on this ANE architecture."` |
| Reduction | `Reduction` | one input; each axis at most 4; non-reduced output extent equals input extent, reduced output extent one; square-after-reduce requires the A14 family flag | `"Reduction layer can only have one bottom"`; `"square operation after reduction is not supported"` |
| Arg-min/arg-max | `ArgMinMax` | channel reduction at most 2048, otherwise height or width at most 2048; padding non-negative and under the kernel; equal left and right padding; pool stride in {1, 2, 4} | `"ArgMinMax left padding value should be smaller than kernel width %d, but %d is given"` |
| Layer norm | `LayerNorm` | one input; output type float; channel divisible by the group count; grouped form requires depth one | `"... does not yet support depth > 1"` |
| Softmax | `Softmax` | one input; non-empty axis set; output type float; the general full-axis form is family-gated | `"Softmax is not supported by this ANE architecture"` |
| Transpose | `Transpose` | one input; each dimension appears once; extent at most 16384 on A13 through A15 and 65536 on A16; without three-dimensional support a channel transpose must factor into {2, 3, 4, 8} with height one | `"NE Input Transpose is not supported for this arch"` |
| Concat | `Concat` | at least two inputs; every input matches the first on every non-concatenated axis; constant positive axis; matching layout | `"ANE Concat supports only supports const positive axis"`; `"both concat inputs must have the same layout"` |
| Pad | `Pad` | one input; height or width axes only, no channel or depth padding; reflect and symmetric modes require the texture engine | `"Channel padding is not supported on ANE"`; `"Architecture does not support padding mode."` |
| Broadcast | `Broadcast` | one input; broadcast only from a length-one axis; depth-axis broadcast requires a family flag absent on the M1 | `"Broadcast along depth axis is not supported on this architecture"` |
| Gather | `Gather` | index channel divisible by the interleave factor; on the M1 the software envelope requires data batch one, data depth one, index channel three, index width one, index depth one, and a gather-axes count of three | `"Cannot decompose layer on this architecture"` |
| Reshape | `Reshape` | one input; element count preserved; rank at most 5 | `"Cannot reshape a tensor of rank > 5"` |

Table: Per-operation validator constraints and reject strings read from the `_ANECValidate<Op>Layer` family. {#tbl:c17-validators}

A validator that accepts a shape does not guarantee that the operation compiles.
A second class of operations passes the schema validator and fails in the code generator below it.
This attested-is-not-reachable split is described in chapter 4.
For the M1, the sort and dynamic-slice validators accept their inputs, but the code generator rejects the lowering.
Top-k on the M1 compiles only outside a specific forbidden parameter band.
The validator predicts schema reachability, whereas only a compile-and-run on the target confirms that an operation runs.

## Reference: the channel and divisibility rules

[Table](#tbl:c17-divisibility) lists the layout and divisibility rules and the consequence of violating each.

| Rule | Constraint | Consequence |
| --- | --- | --- |
| Channel interleave | channel a multiple of the family interleave factor, found from the HAL table and the dimensions | a non-multiple pads out to one, leaving lanes unused |
| Width granule | last-axis width aligned to the 16-byte direct-memory-access granule, the times-16 quantum | misaligned width pads to the granule |
| Group-to-core ratio | active neural-engine count divisible by the group count, four cores on the M1 so groups in {1, 2, 4} | a non-dividing count loses the one-to-one core-to-lookup-table mapping and runs slower |
| Max-pool channel | input channel under the per-operation maximum-pool channel bound | a large-channel max-pool tiles |
| Unicast channel | channel at most the unicast input-channel maximum for the broadcast-to-all-cores path | above it the operation takes the multicast lowering |

Table: Layout and divisibility rules that separate a fast layer from a padded one, each with its constraint and the consequence of violating it. {#tbl:c17-divisibility}

Depthwise convolution, for which the group count equals the input channel count, is lowered to the channelwise path and is exempt from the group-to-core preference.
