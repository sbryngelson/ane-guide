# 18. Optimization and the cost model

> The compiler converts a shape to a wall-time estimate in three stages.
> These stages are a cycle count, a roofline, and a fixed dispatch floor.
> Only the per-chip parameters change across the family.
> For the M1, the estimate is within plus or minus 17 percent of the five reference convolutions that were used to tune it.
> These fits use a peak of 3.25 fp16 TFLOP/s, a bandwidth of 9.0 GB/s, and a 0.23 ms floor.
> For a broader sweep, the median error is about 31 percent, so the estimate is an ordinal placement tool and not a predictor of absolute latency.
> The same model estimates latency for any of the 28 targets without the chip in hand.
> Bandwidth scales with the core count and the floor scales with the clock.
> The autotuner ranks equivalent rewrites by this estimate and preserves accuracy by default.
> For attention blocks, the gain is 3.7 to 5.3 times at cosine similarity 1.0.

The compiler estimates the latency of a layer before the layer runs.
The same model provides a latency estimate for any chip in the family ahead of dispatch and is used by a deterministic autotuner to rank equivalent graph rewrites.

## Three stages of the model

The first stage estimates the compute cycles from the operation and its dimensions.
For a convolution, the cycle count is the product of the input-channel passes, the kernel volume, and the output spatial extent, divided by the number of active compute units.
Sparsity scales this count down by the fraction of zero weights.
Pooling and elementwise operations have cycle variants of the same form.

The second stage is a roofline.
The compute time is the cycle count divided by the throughput rate, and the memory time is the operand bytes divided by the bandwidth.
The layer latency is the larger of these two times.
A layer is bandwidth-bound if its memory time exceeds its compute time and compute-bound otherwise.

The third stage converts this latency to wall time in microseconds.
The model runs at a clock near 0.8 times the maximum frequency and scales the rates by a per-chip efficiency curve.
A fixed overhead for the per-input transfer setup plus a constant dispatch cost is added, so the estimate is

$$t \approx \max\left(\frac{\mathrm{cycles}}{f},\ \frac{\mathrm{bytes}}{B}\right) + t_0$$

Here, the throughput $f = \mathrm{cores} \times 4 \times \mathrm{eff}(f) \times \mathrm{clock}$ is set by the compute-unit geometry and the efficiency curve.
The bandwidth $B$ is the DMA rate that the chip sustains across the operand stream.
For the M1, the model fits the measured convolution latencies with a peak of 3.25 fp16 TFLOP/s, a bandwidth of 9.0 GB/s, and a dispatch overhead $t_0$ of 0.23 ms.
All five reference convolutions are within plus or minus 17 percent for these values.

## Per-chip parameters

The three-stage structure is identical across the family and only its parameter values change from chip to chip.
The compute-unit count, per-cycle divisor, clock range, and efficiency curve of each target are read from the hardware abstraction table that chapter 24 decodes.
The fitted M1 and M5 values are listed in [table](#tbl:c18-chip-params).

| Quantity | Source | M1/H13 | M5/H17s |
| --- | --- | --- | --- |
| Compute units | core-count field | 4 | 16 |
| Cycle divisor | divisor field | 64 | 64 |
| Clock range | DVFS table | 0.40 to 1.43 GHz | 0.74 to 2.36 GHz |
| Efficiency | frequency curve | 1.0 | about 0.84 |
| Fitted peak | silicon anchor | 3.25 fp16 TFLOP/s | 8.9 fp16 TFLOP/s |
| Fitted bandwidth | silicon anchor | 9.0 GB/s | 57 GB/s |
| Dispatch floor | silicon anchor | 0.23 ms | 0.11 ms |

Table: Cost-model parameters that change from chip to chip, their sources, and the fitted values for the M1 and M5. {#tbl:c18-chip-params}

The M1 model sets the efficiency to 1.0, which means that the peak rate is sustained at any clock.
Later generations derate the efficiency to about 0.84 because the array cannot sustain the peak multiply rate at the higher clock ceiling.
The compute-unit count scales as 4, 16, 32, and 64 across the die variants.
Combined with the increase of the clock ceiling from 1.43 GHz to 2.36 GHz, this scaling gives an M5 theoretical peak near 5.5 times that of the M1.
The fitted peaks in the table increase by a smaller factor of about 2.7, from 3.25 to 8.9 fp16 TFLOP/s.
This is because the cost model is anchored to the rate that the array sustains instead of the theoretical product.

Bandwidth scales with the compute-unit count and not with the clock.
The M5 streams the same bandwidth-bound model at 57 GB/s, whereas the M1 streams it at 9.0 GB/s.
Since the ratio of these rates is close to the 16-to-4 core ratio, the per-chip anchor sets the bandwidth by core count and the dispatch floor by clock.
The 9.0 GB/s value is the jointly calibrated effective fit of the cost model.
The 51 GB/s single-row saturating weight-stream of chapter 9 and the roughly 40 GB/s broad-shape effective rate measure different things than this fit.
A model anchored to the M1 alone over-predicts the M5 latency by a mean of 99 percent.
This is because clock-scaling the M1 bandwidth yields about 15 GB/s and the true 57 GB/s rate is about 3.8 times larger.
For the measured M5 bandwidth, floor, and peak, four of the five reference convolutions are within 13 percent ([listing](#lst:c18-estimate-latency)).

```python
def estimate_latency(cycles, op_bytes, chip):
    # Stage 1 input: cycles = input-channel passes * kernel volume *
    #                output spatial extent / active compute units.
    # Stage 2: roofline picks the binding term.
    compute_time = cycles / chip["peak_flops"]   # f: cores * 4 * eff * clock
    memory_time  = op_bytes / chip["bandwidth"]  # B: DMA rate the chip sustains
    # Stage 3: add the fixed per-eval dispatch floor.
    return max(compute_time, memory_time) + chip["dispatch_floor"]

# Fitted M1/H13 anchors: peak 3.25 fp16 TFLOP/s, B 9.0 GB/s, floor 0.23 ms.
m1 = {"peak_flops": 3.25e12, "bandwidth": 9.0e9, "dispatch_floor": 0.23e-3}
# A small operation collapses to the dispatch floor; a large one tracks
# whichever of compute_time and memory_time binds.
```

Listing: The three-stage cost model evaluated with per-chip anchors as the larger of the compute and memory terms plus the dispatch floor. {#lst:c18-estimate-latency}

## Reading the model before dispatch

The model returns a per-chip latency estimate for an output graph without running it.
The estimate is the three-stage value described above for a named target and locates a layer on the roofline of chapter 9 ahead of time.
For chips that cannot be run locally, this estimate is the only available latency figure, since the structure is identical across all 28 targets and only the per-chip parameters differ.

The estimate for a small operation reduces to the dispatch floor, which is then the optimization target.
For the M1, an operation with a compute term under 0.23 ms gains nothing from a faster array, so the work must grow until its compute term exceeds the floor.
The estimate for a large operation follows the binding roofline term.
Whether the layer is compute-bound or bandwidth-bound decides whether shape or streaming is the control.

Fusion removes floors and intermediate round-trips.
A network run as separate dispatches incurs the floor on every dispatch and copies each intermediate back to the host and forward again.
The same network fused into one program incurs the floor once and keeps the intermediates resident.
In the model, fusing operations removes their separate $t_0$ terms and the operand bytes of the eliminated round-trips, which is why a network is compiled as one program.

## What the optimizer does

The optimizer ranks equivalent rewrites of a graph with an op-agnostic cost estimate and a deterministic autotuner.
The cost estimate is the analytic roofline-plus-floor value and is applied uniformly to every operation.
The autotuner enumerates the rewrites that compute the same result and estimates each.
It caches the measured outcomes and selects the lowest deterministically, so the same graph yields the same choice on every run.

The rewrites preserve accuracy by default.
A route rewrite that decomposes attention into a fused form is selected only when it computes the same result to within tolerance.
A rewrite that reduces precision, such as an integer-quantized weight stream, is selected only under an explicit tolerance and a speedup margin.
The default never changes the numerical result of the graph.

The reported gains follow the roofline.
For attention blocks and a full vision transformer, a fused attention route rewrite is 3.7 to 5.3 times faster at cosine similarity 1.0 because it removes per-dispatch floors and intermediate round-trips.
The optimizer is gated by the test corpus, which contains the cross-chip latency table as a regression so that a change to the model cannot silently change an estimate.

## Estimating latency and tuning a graph

The estimate locates a graph on the roofline of any target before dispatch, after which the autotuner selects the lowest-latency equivalent rewrite under an accuracy bound ([listing](#lst:c18-estimate-tune)).

```python
# Estimate latency for a named target with no hardware in hand, then tune.
# The three-stage estimate: compute_time = cycles / f, memory_time = bytes / B,
# latency = max(compute_time, memory_time) + dispatch_floor (t0).

target = H17s                                 # per-chip f, B, t0 read from the hardware table

function estimate(graph, target):
    cycles = sum over ops of compute_cycles(op)        # stage 1: per-op cycle count
    bytes  = sum over ops of operand_bytes(op)
    compute_time = cycles / f(target)                  # stage 2: roofline
    memory_time  = bytes  / B(target)
    latency = max(compute_time, memory_time) + t0(target)   # stage 3: add dispatch floor
    if   latency near t0(target):       bound = "dispatch"
    elif memory_time > compute_time:    bound = "bandwidth"
    else:                               bound = "compute"
    return latency, bound

latency, bound = estimate(G, target)
# If bound == "dispatch": batch or fuse until the compute term clears the floor;
# no faster array helps a layer pinned to the dispatch floor.

# Tune: enumerate equivalent rewrites, estimate each, keep the lowest that holds the tolerance.
best := G                                      # the unmodified graph
best_latency := latency
for each rewrite R that computes the same result as G:
    if max_abs_difference(R, G) <= tolerance:  # accuracy-preserving only (tolerance = 0 by default)
        latency_R, _ = estimate(R, target)
        if latency_R < best_latency:
            best := R
            best_latency := latency_R
# A fused-attention route rewrite is 3.7 to 5.3 times faster on attention blocks at cosine 1.0.
# Note: attention has no analytic cost form, so its estimate is absent and must be timed on device.
```

Listing: Latency estimate of a graph for a named target with no hardware, followed by the ranking of accuracy-preserving rewrites by the same estimate. {#lst:c18-estimate-tune}

A faster array does not help a layer whose latency is at the 0.23 ms floor of the M1.
Thus, a graph whose estimate prints `dispatch` is batched or fused until the compute term exceeds the floor.

## Two cost models and their coefficients

The toolchain has two cost models.
The model above is the intra-engine analytic model that the compiler uses, a cycles-to-roofline-to-wall-time chain that is fit to silicon for a per-chip latency estimate.
The second is the placement model, which is in the segmenter instead of the engine compiler and decides whether each operation runs on the engine, central processor, or graphics processor.
The placement model costs an operation with the same roofline form, `max(flops/peak, bytes/bandwidth) + launch`, but uses coarse abstract anchors in place of silicon-fit ones.

A live read of the compiler shows how the intra-engine model scores one layer.
In `ZinEnginePerf::ComputeRunTime`, the cycles of a layer are the dependency stalls plus the larger of the core compute time and the direct-memory-access and L2 transfer time.
The layer total is the execute cycles plus the overhead cycles.
The tiling choice, which is searched once and cached, is the argument that minimizes the split cost against the unsplit cost.
`CalculateExeCycles` reads a precomputed double at layer offset `+0x1e0` and saturates at 65535, the maximum of the 16-bit task-descriptor field.

The two models answer different questions at different layers.
The intra-engine model sizes and tiles work that is already assigned to the engine, whereas the placement model orders the three backends.

The live measurement validates the analytic roofline.
The measured full-call floor of about 190 microseconds is about 16 percent below the analytic per-chip anchor of 220 microseconds in the frontend.
This difference is inside the stated plus-or-minus 17 percent fit of the model.

The placement-model anchors are per-backend and not per-chip.
Each backend is costed with an abstract roofline peak and bandwidth that are read from the segmenter cost functions ([table](#tbl:c18-backend-anchors)).

| Backend | Peak (GFLOP/s) | Bandwidth (GB/s) |
| --- | ---: | ---: |
| Engine | 800 | 50 |
| Graphics processor | 120 | 40 |
| Central processor | 20 | 10 |

Table: Abstract per-backend roofline anchors that the placement model uses to order the three backends, as read from the segmenter cost functions. {#tbl:c18-backend-anchors}

These anchors are deliberately coarse.
The 800 GFLOP/s engine peak is about four times below the M1 silicon fit of 3.25 fp16 TFLOP/s, whereas the 50 GB/s engine bandwidth is above the 9 GB/s effective fit.
The two errors are in opposite directions and the net placement order is preserved.
The anchors only need to separate the engine from the graphics processor by 6.7 times and from the central processor by 40 times.
This separation holds under any single miscalibration.
Absolute latency accuracy is left to the learned per-operation layer above the anchors.

The placement model also charges a launch cost on every segment and a transfer cost on every backend crossing, so the segmenter prefers long single-backend runs.
[Table](#tbl:c18-penalties) lists both costs in the relative units of the model.

| Penalty | To the engine | To another backend |
| --- | ---: | ---: |
| Launch cost per segment | 0.05 | 0.10 |
| Transfer cost across backends | 0.09 | 0.23 |

Table: Fixed launch and transfer penalties of the placement model in the relative units of the model. {#tbl:c18-penalties}

A transfer between two operations on the same backend costs zero.
Thus, a long run kept on the engine incurs neither the per-segment launch nor the per-crossing transfer.

## Learned per-operation leaves

Above the coarse roofline, the placement model has a learned per-operation layer of 322 regression trees.
These trees form one set per platform class and compute path and map the coarse roofline ratio onto a calibrated cost in nanoseconds.
Each tree splits on a normalized feature that is built from the operation flops and bytes, and its leaf is the predicted cost.
The engine trees, which are the small roofline-form trees, return a cost that is monotone in operation cost and increases in the order of elementwise, pooling, linear, convolution, and transposed convolution.
[Table](#tbl:c18-tree-leaves) lists representative engine cost-tree leaves, from a constant-leaf elementwise operation to the largest transposed-convolution leaf.

| Operation (engine) | Tree form | Leaf cost |
| --- | --- | ---: |
| `relu` | constant leaf | 50 ns |
| `add` | constant leaf | 26.5 to 36 ns |
| `mul` | constant leaf | 40 to 80 ns |
| `reduce_sum` | constant leaf | 22 ns |
| `max_pool` | single-threshold leaf | 26 to 29 ns |
| `conv` (main tree) | seven-split learned tree | 417.7 ns to 8609.6 ns |
| `matmul` | three-threshold tree | 116.9 ns to 66408.3 ns |
| `linear` | three-threshold tree | 67 ns to 14.7 microseconds |
| `conv_transpose` | three-threshold tree | 3.5 to 37.8 microseconds |

Table: Representative learned engine cost-tree leaves in the nanosecond output of the model. {#tbl:c18-tree-leaves}

Gather, the recurrent cell, and the argument-maximum reduction have no engine tree because the placement model never places them on the engine.
These three operations are central-processor or graphics-processor placements only.

The learned leaves and the silicon-fit analytic anchors provide calibrated accuracy in different ways.
The analytic model above replaces the coarse anchors with silicon-fit ones, for which all five reference convolutions are within plus or minus 17 percent.
The placement model keeps the coarse anchors as a binning feature and adds a learned per-operation tree above them.
[Table](#tbl:c18-conv-compare) compares the coarse placement roofline and the silicon-anchored analytic estimate with the measured M1 latency for four convolutions.

| Convolution | Coarse roofline only | Analytic, h13 anchors | Measured, M1 |
| --- | ---: | ---: | ---: |
| 3x3 C256 to 256 at 28 | 1156 microseconds | 505 microseconds | 507 microseconds |
| 1x1 C512 to 512 at 32 | 671 microseconds | 511 microseconds | 444 microseconds |
| 1x1 C1024 to 1024 at 16 | 671 microseconds | 569 microseconds | 686 microseconds |
| 1x1 C2048 to 2048 at 8 | 671 microseconds | 1210 microseconds | 1047 microseconds |

Table: Coarse roofline, anchored estimate, and measured M1 latency for four convolutions. {#tbl:c18-conv-compare}

The coarse roofline does not order these four convolutions since it ties the three one-by-one convolutions.
It also classifies the memory-bound deep-narrow C2048 at 8 as compute-bound and thus predicts that this convolution is faster than measured.
The anchored analytic estimate reproduces the silicon result that the deep-narrow C2048 at 8 runs about twice as slowly as the compute-bound 3x3 C256 at 28, even though it has about 0.58 times the multiply-accumulate count.
This is because the former is bandwidth-bound at arithmetic intensity 60 and the latter is compute-bound at 466.

## Fidelity the estimate actually has

The plus-or-minus 17 percent fit holds for the five reference convolutions that were used to tune the M1 anchors and not for the estimate at large.
A broad sweep of 68 graphs across eight operation families was estimated by the cost model for the `h13` target and compared with the timed on-device per-call latency.
The median absolute error of this sweep is about 31 percent and only 11 of the 68 shapes are inside plus or minus 17 percent.
The estimate is sound as an ordinal placement tool because it identifies the binding roofline term and orders shapes correctly.
Thus, the error changes neither the backend choice nor the relative ranking that the optimizer needs.
The error is directional and concentrated in the bandwidth-bound regime, where the 9.0 GB/s anchor is below the roughly 40 GB/s effective rate that the engine sustains.
As a result, the estimate over-predicts the large-weight shapes by several times.

The cost model returns no estimate for any scaled-dot-product-attention graph because attention compiles to a segmented plan whose native sub-programs have no cost form in the analytic model.
This absence is a coverage gap of the estimate, so an attention graph must be timed on device.
