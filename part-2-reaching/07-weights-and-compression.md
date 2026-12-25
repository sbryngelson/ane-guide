# 7. Weights and compression

> Four compressed weight forms are reconstructed at the multiplier input of the engine.
> For the direct route, which needs no entitlement, a form either streams its compressed bytes and gains bandwidth or folds to dense fp16 and gains none.
> The target chip sets which of the two applies.
> For the M1, the int4 lookup-table form streams at 2.37 times fp16 and structured sparsity streams at 1.55 to 1.64 times, whereas int8 and blockwise affine fold.
> For the M5, all four forms stream at 1.6 to 1.8 times fp16.
> The form is chosen by what streams on the target.
> Since the int8 fold on the M1 expands to fp16 in DRAM and yields no bandwidth gain there, int8 is used on the M1 only where its halved stored size is of use.

The weights of a compiled network are stored as a separate stream that the engine reads from DRAM on every dispatch.
The weight stream is the primary cost of any layer with low arithmetic intensity, as in most decode-shaped and projection-heavy work.
Compressed weights do more than shrink a stored file, since fewer bytes are moved in that stream.

## Compression is a bandwidth feature on the direct route

Compressed weights are passed to the engine through the direct runtime described in chapter 5 and are not gated behind an entitlement.
The compiler accepts the operations that reconstruct them without special privilege.
The reconstruction is done at the multiplier input, consistent with the fp16 datapath of chapter 3.
A compressed weight is converted back to fp16 before the multiply array, and the multiply that follows is the same fp16 multiply as for an uncompressed weight.

Compression has two distinct outcomes.
A form that *streams* is sent to the engine as its compressed bytes and decompressed on chip.
As a result, fewer bytes are moved from DRAM and a layer that was bandwidth bound runs faster.
A form that *folds* is reconstructed to a dense fp16 constant before the dispatch.
In this case, the bytes moved from DRAM are full-width fp16 and the layer has no bandwidth gain.
The outcome for a form is set by the target chip and not by the frontend.

## Compression forms

The four weight-compression forms that the engine reconstructs are the linear quantization, palettization, and pruning that the conversion tools document as a model-size feature [AppleCoreMLTools].
The per-tensor and per-channel int8 forms store one byte per element and an fp16 scale, with one scale for the whole tensor or one per output channel.
The weight is reconstructed as the scale times the byte.
The reconstruction is the affine dequantization

$$w = s\,(q - z)$$

where $q$ is the stored quantized byte, $s$ is the fp16 scale, and $z$ is the zero point.
The encode is $q = \mathrm{round}(x / s) + z$.
For the M1 generation, the zero point folds to zero and the int8 form is symmetric.
The relation thus reduces to $w = s\,q$ with $z = 0$ ([listing](#lst:c7-int8-dequant)).

```python
# affine int8 dequant, evaluated at the multiplier input
w_fp16 = scale * (q - zero_point)        # general affine form
w_fp16 = scale * q                       # M1: zero_point folds to 0, symmetric only
# q is int8 in [-127, 127]; scale is fp16, scalar or one per output channel.
```

Listing: The affine int8 dequantization evaluated at the multiplier input and the symmetric form to which it reduces on the M1. {#lst:c7-int8-dequant}

Each compressed form is declared to the compiler as one `constexpr_*` reconstruction op that is folded into the weight descriptor ([listing](#lst:c7-constexpr-ops)).
A violation of the fixed op count per form is a hard validation error.

```python
# the constexpr reconstruction op per form (one MIL op each, folded into the conv/linear weight)
constexpr_affine_dequantize(q, scale, zero_point)   # int8 affine:  w = scale * (q - zero_point)
constexpr_lut_to_dense(indices, lut)                # int4 palette: w = lut[indices]
constexpr_sparse_to_dense(mask, nonzeros)           # sparsity:     scatter into mask positions
constexpr_blockwise_shift_scale(q, scale)           # blockwise:    one scale per contiguous block
```

Listing: The one reconstruction op that declares each compressed weight form to the compiler. {#lst:c7-constexpr-ops}

The int4 lookup-table form stores a four-bit index per element into a sixteen-entry fp16 codebook.
Reconstruction is a table lookup with no arithmetic because the codebook is already fp16.
Its streaming behavior differs from that of int8 because the form is a palette instead of an arithmetic dequantization.

The packing and the decode are shown by an example with the four weights `[1.0, 0.0, 0.0, 1.0]`.
These weights index a sixteen-entry fp16 codebook whose first two slots contain `0.0` (entry 0, `0x0000`) and `1.0` (entry 1, `0x3c00`).
The index stream `[1, 0, 0, 1]` is packed as two four-bit indices per byte with the low nibble first, so the four weights occupy the two bytes `0x01` and `0x10`.
The decode reads each nibble as a table index and recovers `[1.0, 0.0, 0.0, 1.0]`.

The structured sparsity form stores a one-bit mask of the nonzero positions and the packed fp16 values of those nonzeros.
The mask takes one bit per element and the values take two bytes per surviving element, so a weight that is half zeros or more is stored in well below its dense size.
Reconstruction scatters the values back into the masked positions and is exact apart from the fp16 rounding of the kept values.
The blockwise affine form has a separate scale for each contiguous block of elements.
This scale is finer than a per-channel scale and has a lower quantization error.

## What streams on each family

[Table](#tbl:c7-streams) shows the outcome for each form on each chip generation.

| Form | M1/H13 | A14/M2 | A15/M3 and later | M5/H17s | Speedup |
| --- | --- | --- | --- | --- | --- |
| int8 (per-tensor / per-channel) | fold | stream | stream | stream | M5 1.6-1.8x; M1 folds, no stream gain |
| int4 lookup-table | stream | stream | stream | stream | M1 2.37x; M5 1.6-1.8x |
| structured sparsity | stream | stream | stream | stream | M1 1.55-1.64x at 0.43x dense bytes; M5 1.6-1.8x |
| blockwise affine | fold | fold | stream | stream | M5 1.6-1.8x; M1 and M2 fold, no stream gain |

Table: Streaming or folding to dense of each compressed weight form by chip generation, with the measured speedup. {#tbl:c7-streams}

For the M1 of the H13 generation, only the int4 lookup-table form streams natively.
As measured on the M1, a bandwidth-bound stack of one-by-one convolutions runs 2.37 times faster with int4 weights than with fp16.
This is because the four-bit indices are moved at a quarter of the fp16 byte count.
Structured sparsity also streams natively on the M1.
A convolution stack that is about sixty-three percent zeros runs 1.55 to 1.64 times faster than the same weights stored dense and has 0.43 times the dense weight bytes.
The output is bit-faithful to the dense reference apart from fp16 rounding.

The int8 and blockwise forms fold on the M1, where the accuracy cost is the per-output int8 quantization.
The int8 weight has a cosine near 1.0 with the fp16 result and a relative error near one percent to an fp32 reference.
For fp16, the relative error to the same reference is near two parts in ten thousand.

From the A14 generation, the int8 and sparse forms also stream alongside int4.
For a bandwidth-bound matmul on the M2 of the H14 generation, these two forms are measured at 0.64 and 0.54 times fp16, respectively.
For the A14 and M2, the int8 weight is dispatched as int8 and reconstructed from half the bytes.
The measured latency decreases from 0.85 times fp16 for a two-thousand-wide weight to 0.52 times fp16 for an eight-thousand-wide weight.
The saving increases as the weight grows and the stream dominates.
Blockwise affine does not stream on the A14, where it still folds, and first streams from the A15 generation.
Its measured 0.985 times fp16 on the A14 is a near-zero bandwidth gain.
For the M5 of the H17s generation, all four forms stream at a measured 1.6 to 1.8 times fp16 on bandwidth-bound layers.

The split between streaming and folding is decided in the hardware-abstraction layer.
Since every weight-bearing operation is legal on every chip, the boundary is in a set of feature bytes that the compiler reads from the per-chip table.
In that table, one master byte enables weight streaming and a cluster of per-format bytes admits each compressed form by generation.
[Table](#tbl:c7-hal-bytes) lists those feature bytes and the generation at which each switches on.

| Hardware-abstraction-layer byte | Role | M1/H13 | A14/M2 | A15/M3 | A16, A17, M5 |
| --- | --- | ---: | ---: | ---: | ---: |
| `+0x48f` | kernel-streaming master | 1 | 1 | 1 | 1 |
| `+0x528`, `+0x532`, `+0x537` | per-format gates that switch on at A14 | 0 | 1 | 1 | 1 |
| `+0x520`, `+0x523`, `+0x533`, `+0x539` | per-format gates that switch on at A15 | 0 | 0 | 1 | 1 |
| `+0x529` | palette and stride gate | 1 | 1 | 1 | 1 |

Table: The hardware-abstraction-layer feature bytes that gate compressed-weight streaming, by chip generation. {#tbl:c7-hal-bytes}

The master byte is set from the A13 generation, which allows the M1 to stream weights.
The int4 lookup-table form streams on the M1 because the palette gate is also set there.
The per-format gates for the affine int8 and blockwise forms are clear on the M1 and switch on at the A14 and A15 generations.
As a result, those two forms fold on the M1 and stream on the newer chips.
Structured sparsity streams on the M1 by a separate mechanism, since it is stored as a mask-and-values weight operand under the master byte instead of as a palettized kernel coefficient.
Here, it streams under the master gate independently of the per-format cluster.
The int8 floor at A14 is confirmed on the M2 silicon, whereas the blockwise floor at A15 is read from that gate pattern and is not yet confirmed on the intermediate silicon.

For the M1, the int8 fold saves stored size only.
The weight is half the size on disk but is expanded to a dense fp16 constant in DRAM before the data-movement step.
A weight-streaming-bound matmul thus moves full-width fp16 bytes and runs at the fp16 latency with no bandwidth gain.
The int8 weight first streams as int8 on the A14 and M2 generation.
There, it is dispatched as int8 and dequantized at the multiplier input instead of being materialized to a dense fp16 constant in DRAM.
A matmul-path measurement on the A14 and M2 shows this behavior ([table](#tbl:c7-int8-matmul)).
For a weight matrix wide enough to leave the dispatch floor, the int8 and fp16 weight streams have the same effective bandwidth relative to their stored bytes, while the int8 form moves half the bytes.

| Weight width $K=N$ | fp16 latency | int8 latency | int8 / fp16 |
| --- | ---: | ---: | ---: |
| 2048 | 0.290 ms | 0.253 ms | 0.87 |
| 4096 | 0.740 ms | 0.447 ms | 0.60 |
| 8192 | 2.610 ms | 1.351 ms | 0.52 |

Table: Latency of the int8 matmul-path weight stream and of fp16 on the A14 and M2, where the latency ratio approaches one half as the weight grows. {#tbl:c7-int8-matmul}

## Choosing a form

The compression form is chosen for each chip by what streams on it.
For the M1, structured sparsity is preferred for a weight that is half zeros or more, since it streams and is lossless apart from fp16 rounding.
The int4 lookup table is preferred otherwise, since it is the densest form that streams there.
The int8 form is reserved on the M1 for the case where sixteen levels are too coarse and is used there for its halved stored size.
For the M5 and the newer generations, every form streams and the form is chosen by accuracy per byte.

Streamed low-precision weights are safe on the layers that tolerate them because of the wide accumulator of chapter 3.
A streamed weight is reconstructed to fp16 and passed to the same fp16 multiply and wide reduction as a dense weight.
The only precision lost is the quantization of the weight.
For convolution, matrix multiply, and normalization, whose partial sums stay in range, the reduction holds and the compressed weight keeps the accuracy of the layer.
A cancellation-heavy step has no fp16-safe form, whether compressed or not, for the reason given in chapter 3.

## Patching weights in a compiled program

The weights of a compiled program can be patched in place by a host without recompiling.
Each weight tensor occupies a decoded region of the program image with a known tiling.
A convolution weight has a `0xC0`-stride layout and a matrix-multiply weight has a `0x40`-stride layout.
An edit to the weight values leaves the program descriptor unchanged.
As a result, a host can swap new weights into an already-compiled program, which makes a weight-only update inexpensive.

The driver has per-patch-mutable-buffer accounting in `ANEScheduler::pendingRequestsPerPatchMutableBuffer` that confirms the route.
A weight-value edit changes neither the operations that the descriptor names nor the buffers that it binds.
The same compiled program thus runs with the new coefficients.

## Automating the choice

The estimate classifies a layer as compute bound or bandwidth bound.
The procedure chooses a form only for a bandwidth-bound layer, for which a stream would help.
It keeps the smallest form that streams natively on the target and is within an accuracy tolerance of an fp32 reference.
The forms that stream depend on the target.
For the M1, int4 and sparse stream while int8 and blockwise fold, whereas int8 also streams for the A14 and later.
Sparsity applies only when at least half the weight is zero.
The candidates are tried in order of increasing bytes, with int4 before sparse before int8.
Here, `accuracy_error` round-trips the weight through the candidate form and compares the layer output with the fp32 reference.

```python
tolerance = 0.01    # max relative error of the layer vs an fp32 reference

def native_streams(chip):
    if chip == H13:   return [int4, sparse]       # M1: int8 and blockwise fold
    if chip >= H14:   return [int4, sparse, int8]

def choose_weight_form(layer, weights, chip):
    if not is_bandwidth_bound(layer, chip):
        return fp16
    candidates = native_streams(chip)
    if fraction_zero(weights) < 0.5:
        candidates.remove(sparse)
    for form in sorted(candidates, key=bytes_per_weight):
        if accuracy_error(form, weights, layer) <= tolerance:
            return form
    return fp16

form = choose_weight_form(layer, W, chip=H13)     # M1 -> int4 (streams, 2.37x)
program = compile(graph_with(W, form), chip=H13)
```

For the M1, the procedure chooses a folding form, int8 or blockwise, only where the halved stored size or a finer scale is of use on the matmul path and not for a stream gain.

## Reference: per-form streaming and measured cost

The values that support the streaming claims of this chapter are collected in [table](#tbl:c7-reference).

| Constant | Generation | Value |
| --- | --- | ---: |
| int4 lookup-table stream speedup | M1/H13 | 2.37x fp16 |
| Structured sparsity stream speedup | M1/H13 | 1.55-1.64x fp16 |
| Structured sparsity stored bytes | M1/H13 | 0.43x dense |
| int8 fold on M1 (stored-size saving, no stream gain) | M1/H13 | 1.0x fp16 latency |
| int8 stored size on disk | M1/H13 | 0.5x fp16 |
| int8 accuracy versus fp32 reference | M1/H13 | cosine near 1.0, relative error near 1% |
| int8 matmul latency, 2k-wide weight | A14/M2 | 0.85x fp16 |
| int8 matmul latency, 8k-wide weight | A14/M2 | 0.52x fp16 |
| int8 stream speedup | A14/M2 | 0.64x fp16 |
| Structured sparsity stream speedup | A14/M2 | 0.54x fp16 |
| Blockwise affine fold | A14/M2 | 0.985x fp16 (no stream gain) |
| All four forms stream speedup | M5/H17s | 1.6-1.8x fp16 |
| Streaming master gate | A13 | on |
| int8 per-format stream floor | A14 | confirmed on M2 silicon |
| Blockwise affine per-format stream floor | A15 | predicted, not silicon-confirmed |

Table: The per-form streaming behavior and measured cost, by chip generation. {#tbl:c7-reference}

The element types of compressed weights are a subset of the engine element-type catalog that the kernel descriptor records.
The types used in weight encoding are the integer lanes, the fp16 dense and codebook entries, and the packed palette indices.
[Table](#tbl:c7-element-types) lists those entries of the catalog.

| Element type | Width | Role in weight encoding |
| --- | ---: | --- |
| int8 | 1 byte | affine int8 lane |
| uint8 | 1 byte | affine uint8 lane |
| float16 | 2 bytes | dense weight, codebook entry, scale, and bias |
| uint4 | 4 bits | 4-bit palette index |
| int4 | 4 bits | 4-bit signed, palette-only on the M1 |
| e4m3 | 1 byte | fp8, gated off on the M1 |

Table: The entries of the engine element-type catalog used in weight encoding, with the width of each. {#tbl:c7-element-types}

Since the datapath has no int4 arithmetic lane, the four-bit value is always a palette index into the sixteen-entry fp16 codebook.
The element-type table marks int4 palette-only on the M1 for this reason.
