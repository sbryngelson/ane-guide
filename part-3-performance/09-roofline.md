# 9. Roofline

> A layer is compute-bound only above 141 FLOP per byte, below which the engine runs on the memory slope.
> An operation whose working set exceeds 2 MB streams its full activation from DRAM, so every working set is kept below this size.
> Every dispatch has a 0.23 ms floor, so small operations are batched or fused until their compute time exceeds it.

The Apple Neural Engine is a roofline machine [Williams2009].
Two ceilings bound its performance on any layer.
The multiply array sets the peak compute rate.
The rate at which operands stream from DRAM sets the peak bandwidth.
A layer runs at the ceiling that its arithmetic intensity meets first.
The constants below are M1 values because the M1 is the measured silicon.
Between chips of the family, the roofline has the same form and only its constants change.
These constants scale with core count and clock, which chapter 12 covers and the M5 confirms.

## Roofline ceilings and ridge point

Two figures bracket the compute ceiling, which depends on how it is measured.
The overhead-isolated matmul slope is about 12 fp16 TFLOP/s.
Since a fused matmul chain runs as one dispatch, a deeper chain has more compute for the same input and output cost.
The per-layer slope cancels that fixed cost and leaves the marginal rate.
A direct absolute measurement of one large matmul is lower, at about 4.8 fp16 TFLOP/s for a 4096-dimension matrix multiply whose call time is far above the dispatch floor.
This rate is about 87 percent of the theoretical peak of roughly 5.5 TFLOP/s.
A single conv dispatch is lower still at about 1.8 TFLOP/s, because it includes the fixed cost that the slope subtracts.

We read the M1 fp16 peak as the sequence of consistent numbers listed in [the constants table](#tbl:roofline).
The conservative headline is 1.8 TFLOP/s, the effective peak is 3.25 TFLOP/s, and the saturating ceiling is 4.8 TFLOP/s.
Apple markets the engine in int8 operations per second, with the M1 at about 11 TOPS [AppleANE].
By convention, the fp16 rate is about half of an int8 figure.
As a result, the fp16 theoretical peak is near 5.5 TFLOP/s.
One large matrix multiply runs at 4.8 TFLOP/s after it crosses the 2 MB working-set threshold.
A fused chain whose activations stay under the threshold sustains more, for which chapter 10 gives a fused steady state near 8.1 TFLOP/s.
The 5.5 TFLOP/s figure is a convention derived from the marketed int8 TOPS and is not a measured hardware ceiling.

Int8 arithmetic runs faster than fp16 arithmetic.
A measured int8 convolution runs about 1.4 times faster than the fp16 form and trends toward 2 times at scale.
The multiply array has a double-int8 mode that packs two int8 products into one multiply-accumulate, so int8 arithmetic runs at about twice the fp16 rate on the same array.
This mode is distinct from the compressed-weight path of chapter 7, in which an int8 weight is dequantized to fp16 before it enters an ordinary fp16 multiply.
The compressed-weight path saves stored bytes, whereas the double-int8 mode saves compute cycles.
Int8 arithmetic thus reduces compute cycles as well as storage.

The bandwidth ceiling is the rate at which operands cross the DRAM boundary.
Measured at the memory controller, the engine sustains about 85 GB/s of DRAM bandwidth, which the roofline below uses as its B.
A direct wall-clock measurement of weight streaming is lower.
A large matrix multiply with one output row reads each weight once and saturates at about 51 GB/s, or roughly 60 percent of the 85 GB/s ceiling.
This measurement matches the 50 GB/s internal bandwidth constant of the compiler.
A small elementwise op is slower than both figures.
A single relu stream saturates near 10 GB/s effective, because the per-dispatch overhead limits it to well below the DRAM rate.

For a layer of arithmetic intensity $I$, measured in FLOP per byte, the attainable rate is the lower of the two ceilings.

$$R(I) = \min(P,\ I\,B), \qquad P \approx 12\ \text{fp16 TFLOP/s}, \qquad B \approx 85\ \text{GB/s}$$

A layer with intensity $I$ is compute-bound when $I\,B \ge P$ and bandwidth-bound otherwise.
The two ceilings cross at the ridge point, where the arithmetic intensity equals the compute roof over the bandwidth roof.
For $12 \times 10^{12}$ over $85 \times 10^9$, the ridge point is near 141 FLOP per byte.

$$I^{*} = \frac{P}{B} = \frac{12 \times 10^{12}}{85 \times 10^9} \approx 141\ \text{FLOP/byte}$$

A kernel is compute-bound when its arithmetic intensity is above the 141 FLOP-per-byte ridge point and bandwidth-bound when it is below ([figure](#fig:c9-ridge)).

```mermaid
%% caption: How a kernel's arithmetic intensity locates it against the roofline. {#fig:c9-ridge}
flowchart TD
    K{"Arithmetic intensity<br/>vs the 141 FLOP/byte ridge point"}
    K -->|above the ridge point| CB["Compute bound,<br/>limited by the 12 fp16 TFLOP/s roof:<br/>convolution, matrix multiply"]
    K -->|below the ridge point| BB["Bandwidth bound,<br/>limited by DRAM bandwidth:<br/>autoregressive decode, tiny ops"]
    style CB fill:#deebe1,stroke:#3f7a4e
    style BB fill:#f5ecd6,stroke:#9c7b34
```

Convolutions are far to the right of the ridge point.
For a 3x3 conv at 256 channels, the arithmetic intensity is 466 FLOP per byte.
Thus, the engine is rarely limited by its DRAM ceiling on conv work.

## On-chip working-set threshold

The primary design limit is the on-chip working set, 2 MB on the M1, instead of the 141 FLOP-per-byte ridge point.
If the activation of a layer fits in the 2 MB on-chip memory, its intermediate values stay on chip and do not cross the DRAM boundary.
Once the activation exceeds 2 MB, the arithmetic intensity collapses because every layer streams its full activation in and out of DRAM.
The hardware counters show the threshold directly.
For a batch at which the activation is exactly 2 MB, a 96-layer matmul chain moved 426 MB of DRAM per dispatch, which decreased its arithmetic intensity to 60 FLOP per byte.
The rate of the same matmul decreased from 12 TFLOP/s for a 1 MB activation to about 4.8 TFLOP/s.
The working set is tuned first, because a workload that crosses 2 MB changes from compute-bound to bandwidth-bound in one step.
The working-set threshold scales with on-chip memory and is near 2 MB on the M1 and 4.72 MB on the M5.
Chapter 12 gives the per-generation values.

## Dispatch floor

Every dispatch has a fixed minimum cost that does not depend on the work it contains.
For the M1, this floor is about 0.23 ms per evaluation.
A relu, a sigmoid, an average pool, and a small convolution each take 0.23 to 0.26 ms, and a 64-element linear takes 0.23 ms.
Below the floor, neither the operation nor its size matters.
The floor is set by host dispatch and operand transfer, so almost all of the wall time of a small op is spent outside the multiply array.
In a live decomposition of a tiny model, the full-call floor is near 0.19 ms, of which about 98 percent is dispatch overhead and about 0.13 ms is the firmware round trip.
Chapter 2 gives the budget stage by stage.

The wall time of a dispatch is the fixed floor $t_0$ plus the time that the work takes at the attainable rate $R$.

$$t \approx t_0 + \frac{\text{work}}{R}, \qquad t_0 \approx 0.23\ \text{ms}$$

For small work, the second term vanishes and $t \approx t_0$, so small operations are dispatch-bound.
A layer whose compute time is under 0.23 ms gains nothing from a faster engine.
For a 16x16 spatial size, where the floor dominates, a convolution runs at 63 GFLOP/s.
For 256x256, where compute amortizes the floor, the same convolution runs at 1247 GFLOP/s.
One shape change thus gives a 20x span in rate.
Batching and fusion increase the work term until it dominates the fixed $t_0$, which amortizes the floor across more useful FLOP.

## Fusion economics

Fusing a chain of operations into one program removes the per-dispatch floor from every operation but the first, as well as the intermediate round-trips between them.
A network run as N separate dispatches incurs the 0.23 ms floor N times and copies each intermediate back to the host and forward again.
When the same network is fused into one program, the floor is incurred once and the intermediates remain in the engine's working set.
For a program with 1 MB of operand input and output, the slope measurement isolated this fixed per-dispatch cost at roughly 0.76 ms.
Fusion removes the cost from every dispatch that it eliminates, at close to no compute cost.

Depth and batch are the two controls of the amortization, which is measured directly for each.
For a stack of conv-relu layers fused into one program, the per-call latency is flat near 0.19 ms from one layer to thirty-two.
Thus, a thirty-two-layer model and a one-layer model each have one firmware round trip.
The cost charged to each operation decreases from about 222 microseconds for one layer to about 6.3 microseconds for thirty-two.
Batching the same program to 512 samples amortizes that one round trip across the batch.
The per-sample cost decreases 127-fold, from about 196 microseconds to about 1.5 microseconds.
Since a deep model on a large batch has a single round trip for all of its work, packing work into one fused program is the main way to reduce latency below the compute roof.

## Cross-device roofline

The M1 ceilings above locate a layer relative to one engine.
The same two measurements taken on three devices locate a layer relative to the whole machine.
The difference between the three rooflines is the device map.
For each device, the compute roof is measured by a saturation sweep and the bandwidth roof by a streaming sweep.
The ratio of the two roofs is the ridge point of the device, the arithmetic intensity at which a layer changes from bandwidth-bound to compute-bound.

The three ridge points are far apart ([table](#tbl:c9-perdevice)).

| Device | Compute roof (GFLOP/s) | Bandwidth roof (GB/s) | Ridge (FLOP/byte) |
| --- | ---: | ---: | ---: |
| Engine | 10191 (matmul) / 18771 (conv) | 24.1 (standalone) | 424 |
| GPU | 30862 | 229.7 | 134 |
| CPU | 1898 | 130.4 | 15 |

Table: Compute roof, bandwidth roof, and ridge point of each device, measured on the M5/H17s. The engine bandwidth is that of its standalone-activation path. {#tbl:c9-perdevice}

The engine ridge point near 424 FLOP per byte is about three times the GPU ridge point near 134 and about twenty-nine times the CPU ridge point near 15.
To be compute-bound, a layer needs roughly three times the arithmetic intensity on the engine that it needs on the GPU.
The high engine ridge point is a direct consequence of the standalone bandwidth.
The engine still delivers about 10 TFLOP/s of compute while a standalone elementwise stream moves only about 24 GB/s, so the ridge point is far to the right.

The gap between the two distinct effective bandwidths of the engine determines the regime of each workload.
A standalone elementwise or memory-bound operation streams on the activation path at roughly 24 GB/s, as measured on a relu or a reduction in isolation.
A compiled matmul streams its weights faster than the standalone activation path, though the rate depends on the measurement.
A decode GEMV at an arithmetic intensity near 1 runs at about 112 GFLOP/s, which implies a weight-direct-memory-access path near 112 GB/s.
A direct wall-clock measurement of one large single-row matrix multiply saturates lower, at the 51 GB/s established by the M1 bandwidth ceiling above.
For either measurement, the weight path is far faster than the throttled standalone activation path.

A standalone bandwidth-bound operation, a large softmax or a large elementwise op, is limited to the 24 GB/s activation path on the engine.
The GPU streams the same operation at roughly 230 GB/s, so such an op is dispatched to the GPU instead of the engine.
A standalone layer_norm runs at 18 percent of the engine's bandwidth roof and a standalone softmax at 63 percent, so dispatching them one at a time leaves the engine mostly idle.

## Fusion as a control

Fusion moves the engine's operating point to the right of its ridge point by an amount that the measurements below determine.
Fusing operations into one program keeps intermediate activations on chip and streams each weight once for reuse across the whole graph.
As a result, the effective arithmetic intensity of the program exceeds that of any single operation in it.
A real three-convolution stack fused into one program runs at an effective rate of 20718 GFLOP/s.
This rate exceeds the single-convolution saturation peak of 18771 GFLOP/s and is 110 percent of the convolution roof.
The effective arithmetic intensity of the block increases from about 1076 for one standalone convolution to about 2854 for the fused stack.
This increase moves the operating point past the ridge point into the compute-bound region.
The over-roof GEMV at 466 percent of the standalone roof is the same effect for a single compiled weight stream.
A fused convolution or attention graph runs in the compute-bound region where the engine is efficient, whereas the identical operations dispatched standalone do not.

## Locating a layer before it is built

The arithmetic intensity and the working-set size of a layer locate it on the roofline.
A layer is compute-bound by the 12 TFLOP/s roof above 141 FLOP per byte and bandwidth-bound by the 85 GB/s roof below it.
However, an activation over 2 MB is forced onto the memory slope whatever its nominal intensity.
In this case, the working set must shrink before any other tuning helps.
The 0.23 ms dispatch floor is a latency that a small op cannot beat, so the developer batches or fuses small ops until their compute time exceeds the floor.

The static estimate below takes the shape of a layer and returns its bound and the control that moves it.

```python
# Locate a layer against the roofline BEFORE building it, from its shape alone,
# with no hardware in hand. Three numbers decide where it falls and which
# control moves it.

# M1 roofline constants (see the constants table below):
P            = 12e12    # compute roof, fp16 FLOP per second
B            = 85e9     # bandwidth roof, bytes per second
ridge_point  = 141      # P / B, in FLOP per byte: the compute-vs-bandwidth crossover
working_cap  = 2e6      # on-chip working set, in bytes: above this it streams from DRAM
t0           = 0.00023  # per-dispatch floor, in seconds (~0.23 ms), paid no matter the work

# Count the layer's work and the bytes it must move, from its shape.
function arithmetic_intensity(layer):
    return total_flops(layer) / dram_bytes(layer)        # FLOP per byte

# Classify the layer and name the control it needs.
function place_layer(layer):
    intensity    = arithmetic_intensity(layer)
    working_set  = activation_bytes(layer)               # live intermediate size
    work_seconds = total_flops(layer) / attainable_rate(intensity)
    latency      = t0 + work_seconds                     # t ~= t0 + work / R(I)

    # The working-set threshold dominates: above it, intensity collapses regardless.
    if working_set > working_cap:
        return ("bandwidth", "shrink the working set: reshape or split below 2 MB")

    # Below the dispatch floor the op size does not matter at all.
    if work_seconds < t0:
        return ("dispatch", "batch or fuse until the compute clears the 0.23 ms floor")

    # Otherwise the ridge point decides which roof binds.
    if intensity >= ridge_point:
        return ("compute", "near the 12 TFLOP/s roof: no tuning needed")
    else:
        return ("bandwidth", "compress the weights or fuse to raise the intensity")

# attainable_rate is the lower of the two roofs at this intensity.
function attainable_rate(intensity):
    return min(P, intensity * B)                         # R(I) = min(P, I*B)

# Worked placement of a 3x3 convolution, 256 channels:
(bound, lever) = place_layer(conv_3x3_256ch)
# intensity ~= 466 FLOP/byte  -> well right of the 141 ridge point
# working_set < 2 MB          -> not on the memory slope
# bound == "compute", lever  == "no tuning needed"

# A layer that comes back "bandwidth" or with a working set above 2 MB is
# reshaped, batched, or fused before any other tuning, because no clock-rate
# advantage helps a layer pinned to the memory slope.
```

## Reference: the M1 roofline constants

| Constant | Symbol | M1/H13 value |
| --- | --- | ---: |
| Compute roof, overhead-isolated matmul slope | $P$ | 12 fp16 TFLOP/s |
| Compute roof, saturating large matmul | | 4.8 fp16 TFLOP/s |
| Effective peak the analytic model is fit to | | 3.25 fp16 TFLOP/s |
| Convolution end-to-end ceiling | | 1.8 TFLOP/s |
| int8 over fp16 compute rate | | 1.4 to 2 times |
| Bandwidth roof, DRAM ceiling | $B$ | 85 GB/s |
| Bandwidth roof, saturating weight-stream wall clock | | 51 GB/s |
| Standalone activation-stream rate | | 24 GB/s |
| Single-relu effective stream | | 10 GB/s |
| Roofline ridge point | $I^{*}$ | 141 FLOP/byte |
| On-chip working-set threshold | | 2 MB |
| Per-dispatch floor, slope method | $t_0$ | 0.23 ms |
| Per-dispatch floor, measured tiny model | | 0.19 ms |
| Fused per-dispatch cost, 1 MB operands | | 0.76 ms |

Table: M1 roofline constants and the symbol used for each in this chapter. {#tbl:roofline}
