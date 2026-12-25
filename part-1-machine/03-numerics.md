# 3. Numerics

> The datapath is fp16 end to end with a wide accumulator of fp32 class, so representable sums are returned near exact.
> Convolution, matrix multiply, and normalization keep their precision.
> A cancellation-heavy step such as the transformer down-projection loses precision to the per-product fp16 rounding of its inputs and not to the accumulator.
> Such a step needs a wider anchor that is computed off-engine.
> The fp16 ceiling is 65504.
> A width-axis slice with a nonzero begin offset applies a fixed gain of sixteen, so a fill above 4094 overflows silently to infinity on the M1 and the A14.
> The activation lookup tables are accurate to about half a unit in the last place.
> They coerce a NaN to a clamp value and have a small origin bias that a bit-exact oracle must model.

As stated in chapter 1, computation on the engine is fp16 with a wide accumulator.
This property determines which computations keep their precision on the engine and which lose it.

## fp16 datapath

The multiply array is fp16 end to end.
An fp16 value is decoded from a sign bit, a five-bit exponent, and a ten-bit fraction as

$$x = (-1)^s \, 2^{e-15} \left(1 + \frac{m}{2^{10}}\right),$$

with a maximum finite magnitude of $65504$.
The inputs, weights, and outputs are all fp16.
The frontend accepts fp32, int32, and bf16 as type annotations that the backend does not implement, so the silicon performs no wider arithmetic for them.
The single exception in the descriptor is the bias, which may be stored as fp32 but is added in the fp16 datapath.
Compressed weights are reconstructed to fp16 before the multiplier.
An int8, int4, or palettized weight is dequantized to fp16 on the way in, so the multiply that follows is the same fp16 multiply as for an uncompressed weight.
The dequantization is affine, $w = s \, (q - z)$, where the scale $s$ is a scalar or per-output-channel, and agrees with the documented conversion-tool quantization relation [AppleCoreMLTools].
For the M1 generation, the quantization is symmetric, so $z = 0$ and $w = s \, q$.
The inverse encode is $q = \mathrm{round}(x/s) + z$.

The order of rounding in one multiply-accumulate pass is fixed.
After a weight is dequantized to fp16, the fp16 multiply runs and its products are accumulated in the wide register.
An optional per-channel scale and bias are applied in fp16, followed by an optional activation table, before the result is stored to memory as fp16.
The accumulation thus has a rounding point on each side, since the inputs are rounded to fp16 before it and the output is rounded to fp16 after it.

## Wide accumulator

The running sum between these two rounding points is not fp16.
Tiles are rounded to fp16 at the input port and results are rounded to fp16 at the output port, though the reduction between the two ports is held in a wide register of fp32 class on every ANE device.
The accumulator width is a fixed hardware property.

Representable sums are thus returned near exact.
A reduction of sixteen thousand ones is bit exact, whereas a naive fp16 running sum would stall near two thousand.
The spacing of fp16 at a partial of magnitude $p$ is $\mathrm{ulp}(p) = 2^{\lfloor \log_2 p \rfloor - 10}$, so the spacing exceeds $1$ once $p > 2048$.
An added unit increment is then at most half a step and is rounded away.

The sum of one value of 4096 followed by 1024 ones shows that the accumulator is wider than fp16 and is supplied by fp16-rounded inputs.
The exact sum is

$$[4096] + [1]\times 1024 = 5120,$$

whereas the engine returns 5116.
The engine result is between the naive fp16 result of $4096$ and the exact total.
A naive fp16 running sum returns 4096 because each added one is below half the fp16 spacing at 4096 and is rounded away.
The engine instead keeps the 1024 ones that an fp16 sum would drop.
The small deficit from the exact 5120 is the fp16 rounding of the single input tile that contains the 4096.

The discriminating test sums a cancellation triple of a large value, its negation, and a one.
For sixteen repeats of the triple near a magnitude of four thousand, the engine returns all sixteen ones intact.
An fp16 running sum that holds four thousand has a spacing of two there, so each one would be rounded away.
Since the ones survive, the accumulator is physically wider than fp16.
The first reduction stage groups the input lanes into fp16-rounded tiles of four, which supply the one wide accumulator.
For a sweep across magnitudes, the survivor count is the same whether the one precedes or follows the negation and is thus independent of the layout.
This independence shows that the hardware re-associates over a fixed lane lattice instead of the source order.
[Table](#tbl:c3-cancel-sweep) lists the survivor count for each cancellation magnitude and the fp16 spacing at that magnitude.

| Cancellation magnitude | fp16 spacing at that magnitude | Survivors of sixteen ones |
| ---: | ---: | ---: |
| 1024 | 1 | 16 |
| 3000 | 2 | 16 |
| 4090 | 2 | 16 |
| 4096 | 4 | 4 |
| 8000 | 4 | 4 |
| 16000 | 8 | 4 |
| 30000 | 16 | 4 |

Table: Survivor counts of the cancellation-threshold sweep, measured on M1/H13. The sweep fixes the first-stage tile width at four. {#tbl:c3-cancel-sweep}

The survivor count is sixteen up to a magnitude of 4090, decreases to a hard floor of exactly four at 4096, and remains four up to 30000.
The threshold is 4096 because the fp16 spacing first equals four at that magnitude.
A one that shares a four-lane tile with a rounded partial at or above 4096 is then below the in-tile rounding threshold and is lost.
The flat floor of four indicates a four-lane tile, since a triple period of three elements laid over tiles of four lanes leaves exactly four unaffected lanes out of sixteen.
A single one added next to one large resident value cannot expose the tile, because that value forces the whole wide partial onto its coarse spacing and the one is rounded away in any tile.

Both behaviors are reproduced on the engine by reducing an fp16 vector.
The cancellation probe routes a sum through a matmul with a ones vector, so the reduction is in the wide accumulator.
The slice trigger exercises the width-axis crop gain ([listing](#lst:c3-accum-probe)).

```python
# Pseudocode for the engine's wide accumulator and the width-slice saturation.
# Each reduce_via_matmul(v) runs on the engine: v is fp16, summed against a
# fp16 ones-vector so the reduction accumulates in the wide (fp32-class) register;
# the result is read back as fp16.

# (a) Cancellation probe: a large value, its negation, and ones near the threshold.
#     A naive fp16 running sum at 4000 has ulp = 2 and swallows every one.
big = 4000.0
v = ([big, -big, 1.0] * 16)               # 16 ones survive the cancellation
assert reduce_via_matmul(v) == 16.0       # engine keeps all 16; fp16 loop -> 0

#     The accumulator is wide, but the inputs still round to fp16 going in:
v = [4096.0] + [1.0] * 1024               # one tile of 4096, then 1024 ones
assert reduce_via_matmul(v) == 5116.0     # between naive-fp16 4096 and exact 5120

# (b) Width-axis slice saturation: a nonzero begin offset applies a x16 crop gain.
#     The fp16 ceiling is 65504, so 4094*16 == 65504 passes but 4096*16 overflows.
def width_slice_with_offset(value):       # slice begin offset != 0 on the width axis
    return value * 16.0                   # the fixed crop-DMA gain, then fp16 store

assert width_slice_with_offset(4094.0) == 65504.0          # at the ceiling, finite
assert width_slice_with_offset(4096.0) == float("inf")     # 65536 > 65504 -> inf
```

Listing: Probes for the cancellation behavior of the wide accumulator and for the width-slice saturation, which overflows to infinity above the fp16 ceiling. {#lst:c3-accum-probe}

## Compressed weights and the streaming gate

A compressed weight is reconstructed to fp16 before the multiply array, so the arithmetic is fp16 for every storage format.
The formats and chips differ in whether the bytes stream to the engine compressed and are decompressed on the way in, or are first folded to dense fp16 in memory.
A format that streams moves fewer bytes across the DRAM boundary, whereas a format that folds saves storage but not bandwidth.
The set of formats that stream varies across three chip generations ([table](#tbl:c3-weight-stream)).

| Format | M1 / A13 | A14 / M2 | A16 / M5 |
| --- | --- | --- | --- |
| int4 palette lookup table | stream | stream | stream |
| int8 affine | fold | stream | stream |
| sparse | stream | stream | stream |
| blockwise | fold | fold | stream |

Table: Compressed-weight formats that stream natively or fold to dense fp16, by generation. The M1 entries are measured. The A14 and M5 columns are from the per-format gate. {#tbl:c3-weight-stream}

For the M1, the int4 palette form streams natively at a measured bandwidth of about 2.37 times that of the dense weight.
A sparse weight with at least half of its values zero streams as a one-bit keep-mask with the packed fp16 nonzeros.
The int8 affine and blockwise forms are folded to dense fp16 before the data-movement step.
The fold expands the int8 weight to a dense fp16 constant in DRAM before the multiply.
Since the bytes that cross the DRAM boundary are then full-width fp16, the layer has no bandwidth gain on the M1.
For the M1, the int8 fold saves stored size only, since the weight is half the size on disk but is reconstructed to fp16 in DRAM before the data-movement step.
As a result, a weight-streaming-bound matmul moves the same bytes as fp16 and runs at the fp16 latency.
The int8 form first streams as int8 on the A14 and M2 generation, where it is dispatched as int8 and dequantized at the multiply port so that it moves half the bytes of fp16.
For a weight of 8192 by 8192, a bandwidth-bound matmul runs at about 0.52 times the fp16 latency.
The compressed-weight quantization adds error only at the input rounding.
An int8 conv weight tracks the fp16 result at a cosine near 1.0.
Its relative error with respect to an fp32 reference is near 0.6 percent, compared with about 0.02 percent for fp16.

## Where precision holds and where it is lost

Convolution, matrix multiply, and normalization keep their precision when their partial sums stay in fp16 range and their results are representable.
The reduction is performed in the wide accumulator, so the only quantization is the fp16 rounding of the inputs and the output.
Vision, audio, and encoder workloads are in this regime and run on the engine without a precision penalty.

Precision is lost on cancellation-heavy steps.
The step that fails is the transformer decoder down-projection, where a large positive and a large negative contribution nearly cancel and the result is a small difference between two large numbers.
The accumulator is wide enough to hold the partial and is not the source of the loss.
The loss is due to the per-product fp16 rounding of the inputs and weights before they enter the accumulator.
Once the operands are quantized to fp16, the cancellation amplifies that quantization into the result.
Such a step has no fp16-safe form on the engine, so its anchor has to be computed wider, on the CPU or the GPU.

## Activation functions

The nonlinear activations are evaluated by lookup tables.
Identity and plain ReLU are not table-driven, since ReLU is a max, whereas sigmoid, tanh, gelu, swish, erf, exp, and the remaining activations are routed through a piecewise-linear table of fixed knots.
The table is a piecewise-linear curve with 33 knots and is not a dense sample grid.
The input is mapped affinely onto the 32 segments between the 33 knots, where the bracketing segment is evaluated in fp16 as a slope times the input plus an intercept.
Past the table domain, the value is clamped to the end-knot asymptote.
The accuracy is set by the piecewise fit and the per-function domain.
By default, a user sigmoid is lowered to a high-precision sigmoid table instead of the plain sigmoid table.
This table has a wider domain and a finer subdivision near the linear region, so a sigmoid-heavy or attention-gate-heavy model stays accurate under fp16.

For the standard set, the worst absolute error measured on device is at the level of the fp16 storage floor.
The worst errors of sigmoid, tanh, and gelu are 0.0034, 0.0017, and 0.0059, respectively, each of which is under 0.4 percent of the function range.
The on-device value matches the fp16-rounded exact function to about half a unit in the last place.
The table adds no measurable error to the fp16 storage rounding.
The exceptions are sin, cos, and atan, which have an absolute error of up to about 0.04 to 0.12 near the seams of their argument reduction.
A model that evaluates trig directly near a magnitude of pi should fold the range upstream.

## Edge behavior a correctness oracle must model

Several edge behaviors of the fp16 datapath differ from a host IEEE reference and have to be encoded by a model that reproduces engine results bit for bit.
The engine coerces a NaN to positive infinity at the input boundary and never produces a NaN.
A NaN that is sent in and echoed through the identity $x + 0$ returns positive infinity, with the same bits as when positive infinity is sent directly.
Every downstream op then behaves as if the value had been positive infinity.
A NaN into relu or exp returns infinity, a NaN into sigmoid or tanh returns 1.0, and a NaN into erf returns 1.0.
A NaN into the maximum of two values returns infinity.
A softmax of a lane that holds a NaN assigns all the mass to that lane.
A NaN is not bit-identical to positive infinity only in the variance reduction inside layer normalization, where the NaN enters as a large finite magnitude instead of a literal infinity.
Rms normalization returns identical results for a NaN input and an infinity input.
An upstream NaN through any gate leaves the engine as a finite or infinite value and does not surface as a NaN to downstream code.

All the indeterminate forms that produce a NaN under IEEE are flushed to positive zero.
Infinity minus infinity, zero times infinity, $\mathrm{sqrt}(-1)$, $\mathrm{rsqrt}(-1)$, and $\log(-1)$ each return positive zero.

Denormals are preserved elementwise but are flushed inside the multiply-accumulate.
For the elementwise path, an fp16 denormal down to $2^{-24}$ (about $5.96 \times 10^{-8}$) echoes bit-exactly through $x + 0$ and $x \times 1$ and scales correctly.
Thus, the common assumption that the engine flushes denormals globally is false for that path.
A pair of denormals that is summed inside a matmul returns positive zero, even though the total is a representable denormal.
The flush-to-zero is thus a property of the accumulator stage and not of the whole datapath.
The M5 accumulator instead preserves denormals, so a denormal input and a product of two denormals both survive a matmul reduction unflushed.
The flush is a property of the M1 generation.
The M2 through M4 parts between the M1 and the M5 were not measured, so the generation at which the behavior changed is unknown.

The sign of a zero is discarded before a reciprocal or a reciprocal square root.
The reciprocal and the reciprocal square root of negative zero each return positive infinity where IEEE returns negative infinity, while $\mathrm{sqrt}$ of negative zero returns positive zero, where IEEE returns negative zero.
A negative zero echoes as positive zero through $x + 0$, so the engine discards the sign bit of a zero before the reciprocal path.

A few activation tables collapse a large input.
Softplus and softsign of positive infinity return positive zero, where the values should be positive infinity and a unit magnitude.
The logarithm of positive zero returns a finite sentinel of $-45440$ instead of negative infinity.
These behaviors are properties of the table approximations and are distinct from the NaN coercion above.

Softmax subtracts a hardware maximum before the exponential, so it does not overflow even when a raw exponential would.
A softmax of $[1000, 1, 2, 3]$ returns $[1, 0, 0, 0]$ and matches a wide reference, even though $\exp(1000)$ is far past the fp16 range.
A softmax of four equal values returns four quarters.
A bare $\exp$ with no max-subtraction overflows to infinity for an input near $11.094 = \ln(65504)$, so the stable route is the fused softmax instead of a hand-rolled exponential over a sum.

Rounding on the fp16 output grid is round half to even.
A tie at the midpoint between two representable fp16 values rounds to the value with an even last bit and not away from zero.
A partial of $2049$ at a grid spacing of $2$ rounds to its even neighbor $2048$.
A trailing half above the $2048$ threshold rounds the $L + 0.5$ accumulation to even.
For this case, the M5 returns $2050$ and so rounds up where the M1 rounds to even.
It is unresolved whether the wide accumulator presents a value just above $2049$ instead of an exact tie, or whether the rounding differs by generation.

Some activation tables have a small constant bias at the origin.
The decoded gelu table returns $-0.000543$ at $x = 0$, where the exact gelu is $0$.
The swish table returns $-0.001259$ at $x = 0$, where the exact swish is $0$.
The bias is below the fp16 storage floor and does not affect the per-op accuracy figures, though a bit-exact oracle has to model it.

## Saturation hazard

The fp16 maximum finite value is 65504.
The compute datapath has no fp32 margin, so a value above this maximum saturates to infinity silently.

The multiply-accumulate output stage saturates at exactly $2^{15} = 32768$, just above half the fp16 ceiling and thus earlier than the storage format.
This saturation is a property of the accumulator output port and is separate from the width-slice gain described below.
It occurs for matrix multiply, linear, and any convolution that accumulates two or more taps, for any number of accumulation terms.
The threshold is exact to the bit, since the largest fp16 value below $2^{15}$, $32752$, passes through a linear and the next fp16 value, $32768$, returns infinity.
The threshold holds for $K = 1$, for $K = 2$, and for a two-channel convolution, so it tracks the would-be output magnitude at the accumulator port.
An interior partial that exceeds $2^{15}$ overflows to infinity even when a later cancellation would have brought the final result back into range.
The paths that drive a dedicated reduction or a single elementwise multiply instead have the full fp16 range.
A reduce-sum rounds to 65504 before it overflows, whereas an elementwise multiply overflows at the true fp16 limit of 65504.
A pointwise one-by-one convolution with a single input channel passes a fill of 60000.
The lower accumulator ceiling is consistent with a multiply-accumulate datapath that has about one bit less margin than the fp16 storage format on the M1.
The guard for a matrix multiply or a multi-tap convolution is to keep the output magnitude below $2^{15}$.

A second saturation occurs for slices.
A width-axis slice with a nonzero begin offset is routed through a crop DMA that applies a fixed gain of sixteen.
A value at or below 4094 passes through bit exact, because $4094 \times 16 = 65504$ is the fp16 ceiling.
A value of 4095 or above becomes infinity, because it rounds to 4096 on the fp16 grid and $4096 \times 16 = 65536 > 65504$ is past the fp16 ceiling.
A control slice with a zero begin offset does not saturate at the same fill values, so the trigger is the nonzero width-axis offset and not the magnitude alone.
The hazard is on the width axis only, since a slice with a nonzero begin offset on the height, channel, or batch axis stays finite at the same fill values.
The saturation is measured on both the M1 generation (H13) and the A14 generation (H14).
For both generations, a fill at width offset 4094 stays finite ($4094 \times 16 = 65504$) and a fill at 4096 overflows to infinity ($4096 \times 16 = 65536$).
The non-saturating route is present on the A15 generation and later, so the immediate next family does not fix the hazard.
The guard is to avoid nonzero last-axis begin offsets on a width slice, or to route the offset onto a different axis.

## Determinism

For a fixed graph and a fixed input, the M1 engine is bit-deterministic, in that the raw fp16 output bytes are identical across reruns, across an independent recompile, and across a fresh process.
The accumulation order is fixed by the lowered program, so there is no run-to-run drift to round away.

Re-executing one compiled program on the same input returns the same fp16 bytes every time.
The measured difference is zero units in the last place over 200 repeats for a matrix multiply, a two-layer convolution, and a long reduction.
The same holds over 50 repeats for softmax, reduce-mean, and a large matrix multiply.
Compiling the same graph twice at optimization level zero, the byte-identical lowering path, produces two programs whose outputs agree to the bit, including for a tiled $[128, 1024] @ [1024, 1024]$ matrix multiply.
Running the same graph in a fresh subprocess with a new dispatch client returns the same output digest as the in-process run, so daemon and process state do not perturb the result.

The result is also independent of batch size and batch position.
A row computed alone is bit-identical to the same row computed inside a batch.
The same row placed at every position of a batch of sixteen returns sixteen identical outputs.
Row zero is invariant across batch sizes of one, two, eight, thirty-two, and one hundred twenty-eight.
Each batch element is computed identically regardless of its neighbors.

The bits change only when the math changes.
A graph written with a different association order, $(a + b) + c$ instead of $a + (b + c)$, has different fp16 rounding.
About 31 percent of the elements differ, by about one fp16 unit in the last place at that magnitude.
The maximum absolute difference is near $7.8 \times 10^{-3}$.
Each ordering is reproducible, so the difference is the ordinary fp16 non-associativity of the graph as written and not hardware nondeterminism.
Two high-level ops that lower to the same kernel agree to the bit.
Here, a dot product written as a matrix multiply returns the same bytes as the dot product written as an elementwise multiply followed by a reduce-sum, because the compiler lowered both to the same accumulation order.
Reassociation changes the bits only when the graph dictates a different order.

## Keeping a graph inside the fp16 envelope

Two numeric decisions are made before a graph is compiled.
A cancellation-heavy reduction is anchored off-engine, on the CPU or the GPU.
A nonzero begin offset is avoided on a width-axis slice, because the fixed gain of sixteen overflows a fill above 4094 to infinity.

The cancellation-heavy step is routed to a wider unit while the rest of the graph stays on the engine.
[Listing](#lst:c3-safe-graph) applies the three rules to one graph.

```python
# Keep a graph numerically safe BEFORE compiling it, by applying three rules
# to every reduction and every cropped tile in the graph.

# fp16 limits the whole datapath uses:
fp16_max         = 65504        # largest finite fp16 value; above this -> infinity
accum_out_max    = 32768        # multiply-accumulate output port saturates here
width_slice_gain = 16           # a width-axis crop with a nonzero begin offset
                                #   multiplies its values by this fixed gain

# RULE 1: route a reduction through a matmul against a ones-vector, so the
#         sum accumulates in the wide (fp32-class) accumulator and stays near exact.
#         A plain elementwise running sum rounds at every step in narrow fp16.
function safe_reduce_sum(vector v):                  # v is fp16
    ones = vector_of_ones(length(v))                 # fp16, same length as v
    return matmul(v, ones)                           # one dot product, wide accumulator

# RULE 2: a cancellation-heavy step (a large positive nearly canceling a large
#         negative) has no fp16-safe form on the engine, because the operands
#         were already rounded to fp16 before the subtract. Scale it up so the
#         small difference clears the fp16 grid, OR split it out to a wider
#         unit (CPU or GPU) and feed the result back as a graph input.
function place_cancellation_step(step):
    if is_cancellation_heavy(step):
        return compute_off_engine(step)              # wider anchor, fed back as input
    else:
        return keep_on_engine(step)                  # representable sums stay near exact

# RULE 3: keep every tile value under the limit that applies to its path,
#         so nothing saturates silently to infinity mid-graph.
function check_tile_value(value, path):
    if path == "matmul_or_multitap_conv":
        require value <= accum_out_max               # output-port ceiling, ~half fp16_max
    if path == "width_slice_with_nonzero_offset":
        require value * width_slice_gain <= fp16_max # 4094*16 == 65504 passes; 4096*16 overflows
    otherwise:
        require value <= fp16_max                    # plain elementwise / single reduction

# Assemble the safe graph: representable conv/matmul/norm stay on the engine,
# reductions go through safe_reduce_sum, the cancellation step is anchored wide.
graph G:
    input  x                                         # fp16 activations
    feats  = conv(x, weights = W)                    # representable sums, stays on engine
    pooled = safe_reduce_sum(feats)                  # RULE 1: wide-accumulator reduction
    output pooled
program P = compile(G, target = H13)                 # fp16 datapath, wide accumulator
result = dispatch(P, features)
# The cancellation-heavy down-projection (RULE 2) is computed off-engine and
# fed back as an input, never lowered into this graph.
```

Listing: The three rules that keep a graph inside the fp16 envelope before it is compiled. {#lst:c3-safe-graph}

## Reference: fp16 numeric constants

[Table](#tbl:c3-constants) lists the fp16 numeric constants, the saturation thresholds, and the activation-table error figures.

| Constant | Value |
| --- | ---: |
| fp16 maximum finite magnitude | 65504 |
| Multiply-accumulate output ceiling | 32768 |
| Width-slice crop-DMA gain | 16 |
| Width-slice finite fill ceiling | 4094 |
| Width-slice overflow fill | 4096 |
| Wide-accumulator bit-exact reduction | 16000 ones |
| Worked sum, $[4096] + [1] \times 1024$ | 5116 |
| First reduction-stage tile width | 4 lanes |
| Sigmoid worst absolute error | 0.0034 |
| Tanh worst absolute error | 0.0017 |
| Gelu worst absolute error | 0.0059 |
| Gelu origin bias at $x = 0$ | $-0.000543$ |
| Swish origin bias at $x = 0$ | $-0.001259$ |
| Trig seam absolute error (sin, cos, atan) | 0.04 to 0.12 |
| Activation table knot count | 33 |
| Sigmoid table domain clamp | $[-9.938,\ +8.320]$ |
| Exp input where output first reaches infinity | 11.094 |
| Square input where output first reaches infinity | 256 |
| int4 palette native stream speedup, M1 | 2.37x |
| int8 fold on M1 (stored-size saving, no stream gain) | 1.0x fp16 latency |
| int8 weight-stream latency, A14/M2 (8192 weight) | 0.52x fp16 |

Table: The fp16 numeric constants, measured on M1/H13. The saturation is reproduced on A14/H14. {#tbl:c3-constants}
