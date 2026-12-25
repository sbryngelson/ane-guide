# 10. Power and efficiency

> For every workload class measured, the engine draws less power than the GPU, including the classes for which the GPU is faster.
> For the M1, the engine has 2 to 14 times the energy efficiency of the GPU.
> Since the advantage holds across the M1, M2, and M5, it is a property of the fixed-function fp16 datapath and not of one chip.

The 2 to 14 times envelope is a ratio of throughput per watt, where the power is the idle-subtracted total-package power.
The upper end of the envelope is set by a stack of sixteen 3x3 convolutions.
For this stack on the M1, the engine runs at 2063 GFLOP/s per watt and the GPU at 142.
The engine is thus 14.5 times as efficient as the GPU while also running about 2 times faster.
For the same stack on the M5, the engine runs at 2289 GFLOP/s per watt and the GPU at 175, so the engine is 13 times as efficient.

The engine remains the more efficient device for workloads on which it is slower than the GPU.
For a large square matrix multiply with inner dimension 4096, the M1 GPU is about 2 times faster in raw throughput.
However, the engine computes that workload at 4.4 watts and the GPU at 32.5 watts, which makes the engine 4.0 times as efficient.
Across these classes, the engine draws single-digit watts and the GPU draws tens of watts.

## Watt-complete map

The map covers the workload classes from which a perception or encoder deployment is built.
Convolution is measured as a single 3x3 layer and as a sixteen-deep resnet-style stack.
The three matrix-multiply sizes are a dispatch-bound floor, a bandwidth-bound mid size, and a compute-bound 4096 square.
The two attention lengths are a short vision-transformer sequence and a longer 512 sequence.
The normalization family is represented by layer norm, rms norm, and group norm.
The scientific kernels are a discrete Fourier transform as a matrix multiply, a five-point stencil, and a fixed-iteration linear solve.

Only the classes with notable efficiency results are tabulated below, with the ratio for each chip generation.

| Workload | Engine GFLOP/s/W | GPU GFLOP/s/W | Ratio | Silicon |
| --- | ---: | ---: | ---: | --- |
| Conv-resnet stack (16x 3x3) | 2063 | 142 | 14.5x | M1/H13 |
| Conv-resnet stack (16x 3x3) | 2289 | 175 | 13x | M5/H17s |
| Large square GEMM (inner 4096) | 4.4 W | 32.5 W | 4.0x | M1/H13 |
| Five-point stencil (fused) | n/a | n/a | 49x | M5/H17s |
| Workload-class envelope | n/a | n/a | 2 to 14x | M1/H13 |

Table: Engine versus GPU energy efficiency across workloads and chip generations, in GFLOP/s/W or absolute watts. {#tbl:c10-headline}

The large square GEMM row of [table](#tbl:c10-headline) reports absolute package power instead of throughput per watt.
This is because the GPU has the higher raw throughput for that workload, whereas the engine draws fewer watts to compute it.
The efficiency advantage is largest for the convolution stack and the fused multi-step stencil.
Here, the engine sustains its compute at low power, whereas the GPU spends proportionally more power to keep its units supplied.
The advantage is smaller for the small normalization reductions, which both devices finish in well under a millisecond with per-watt numbers close to a tie.
The advantage is also smaller for the large 4096 square matrix multiply.
For this workload, the GPU is better in speed and in fp16 accuracy, though the absolute draw of the engine remains lower.
The engine is the less efficient device only in the trivial dispatch-bound region of the 256-inner matrix multiply.
There, the FLOP count is too small to matter and the better choice is the device with the lowest call overhead.

## Two-generation result

We run the same sixteen-class harness on an M1 and on an M5 and take the package power from hardware instrumentation on both.
For both chips, the engine is the more efficient device for every substantial workload class.
For the convolution stack, the engine is 14.5 times as efficient as the GPU on the M1 and 13 times as efficient on the M5.
A third run on the M2, an A14 part, is between these two generations and has the same pattern.
For the convolution stack on the M2, the engine runs at 2234.6 GFLOP/s per watt and the GPU at 172.8, so the engine is 12.9 times as efficient.
The engine rail never exceeds about 6 watts, whereas the GPU draws 13 to 21 watts for the same classes.

The per-class efficiency rows for the M2 have the same split as the M1 and M5 maps ([table](#tbl:c10-m2)).

| Workload | Engine GFLOP/s/W | GPU GFLOP/s/W | Energy ratio (GPU over engine) |
| --- | ---: | ---: | ---: |
| GEMM floor (M=64, K=256, N=256) | 11.4 | 16.6 | 0.7x |
| GEMM bandwidth (M=128, K=1024, N=1024) | 298.2 | 129.9 | 2.3x |
| GEMM compute (M=256, K=4096, N=4096) | 773.3 | 213.7 | 3.6x |
| Conv single (C=64, 32x32, k=3) | 25.1 | 31.4 | 0.8x |
| Conv resnet stack (C=256, 32x32, k=3, d=16) | 2234.6 | 172.8 | 12.9x |
| Attention ViT (S=197) | 480.8 | 120.2 | 4.0x |
| Attention long sequence (S=512) | 567.4 | 150.1 | 3.8x |
| Five-point stencil (256x256, 32 steps) | 37.6 | 0.8 | 47.8x |

Table: Per-class engine versus GPU efficiency on the M2, an A14 part, with the total-package energy ratio. {#tbl:c10-m2}

The widest margin of the engine on the M2 is in the real-model rows.
For a full twelve-layer ViT-B/16 forward, the engine uses 67.9 millijoules per inference and the GPU uses 714.3, for a 10.5 times energy advantage.
For a ResNet-18 forward, the engine uses 2.6 millijoules per inference and the GPU uses 22.3, and the energy advantage is 8.5 times.
Both models also run 1.7 to 4 times faster on the engine.
For the M1, the engine draws under 2.3 watts at its compute roof and uses roughly 0.5 picojoules per FLOP in its fixed-function datapath.

The advantage is larger for the older M1 because that chip is more bandwidth-limited.
The effective stream rate is roughly 10 GB/s for the M1 and roughly 57 GB/s for the M5.
Due to the smaller memory bandwidth, the M1 GPU spends proportionally more power to lead on raw throughput.
For a sustained 256-channel 3x3 convolution on the M1, the engine runs at 643 GFLOP/s per watt and draws 1.78 watts, whereas the rail reads about zero at idle.
The 1.78 watt figure is the canonical short-run draw for this workload.
A longer 176 second run of the same convolution in chapter 31 settles slightly lower at about 1.66 watts.
Thus, the two figures do not disagree and are the same workload measured over different durations.

## Rail-off idle floor

The engine reads about zero milliwatts at idle, and this reading is a property of the power-state machine and not a measurement artifact.
Until a job arrives, the firmware keeps the engine in the fully gated state `ANE_POWER_STATE_ALL_OFF`, in which every domain is off.
Since power-up is lazy and job-triggered, the engine is at `ALL_OFF` and brings up its base domain only on the first call.
The engine transitions through `ANE_POWER_STATE_BASE_PS_ON_WAIT` before the compute sets are gated in.
The idle state is rail-off, so there is no clock-gated but powered idle floor.

The M1 engine has five independently gated power domains.
The base domain is for the control and front-end fabric and is brought up first.
Each of the other four domains is the compute set of one ANE cluster.
Dynamic power-gating is on by default and collapses the compute sets back toward `ALL_OFF` between jobs.
As a result, no rail power is drawn while the engine is idle.
If dynamic power-gating is disabled, the sets stay powered between jobs, which raises the idle power and lowers the per-job latency.
Thermal management and voltage are handled outside the engine.
The firmware image has no thermal, temperature, or throttle path, so those decisions are made in the system-on-chip power manager.
Due to the rail-off idle, the efficiency map subtracts a flat zero for the engine baseline, whereas a nonzero idle draw is subtracted for the GPU and CPU baselines.

## Power scales with utilization

The idle rail reads zero, whereas the dispatch floor draws about 0.9 watts.
Above the floor, the draw increases with the fraction of the multiply array that a workload keeps active.
We trace this curve with a twenty-point sweep on an M1 Max, read at the root power sampler.
A dispatch-floor matrix multiply draws about 0.9 watts, a compute-bound 1024 by 4096 fp16 matrix multiply draws about 4.3 watts, and its int8 form draws about 5.8 watts.
Utilization alone thus sets a roughly fivefold range of draw, though the draw also depends on the regime.
A bandwidth-bound matrix multiply that mostly streams a large weight draws about 1.4 watts.
A convolution draws about 1.3 watts because its lowering leaves part of the array idle.
An elementwise operation draws almost nothing on the engine rail.
The efficiency is highest at the fp16 compute optimum, near 2.68 trillion operations per watt or about 0.37 picojoules per FLOP.
The cost increases to about 22 picojoules per FLOP at the dispatch floor, which is a further reason to amortize work past the floor.
Even to the root sampler, the engine exposes only the power reading and a binary on-or-off state and provides no frequency or voltage telemetry.
Thus, the draw is observable but the sequence of operating points behind it is not.

## Sustained load holds one clock state

The efficiency figures above are warmup measurements and do not show whether the engine stays in its power state under minutes of continuous load.
We test this with a chain of eight 1024-square fp16 matrix multiplies, run as one program in a low-overhead zero-copy loop.
Each call takes about 2.11 milliseconds, roughly ten times the dispatch floor, so the loop is compute-bound.
For a continuous run of 210 seconds and 98,092 calls on the M1, the throughput curve is flat.
The whole-run median is 2109.6 microseconds.
The start bucket reads 2153 microseconds and the end bucket, 205 seconds later, reads 2143 microseconds.
The per-five-second bucket medians vary by about 4 percent in a non-monotonic band that is sampling noise and not thermal decay.
The engine rail is sampled read-only at a five-second cadence and stays at about 5.5 watts for the whole run.
The start, middle, and end thirds read 5530, 5522, and 5391 milliwatts, respectively, so the drift is under 3 percent.
Thermal pressure reads Nominal on every sample, and the engine never leaves its single clock state.
The steady draw is set by the utilization of the workload, as described in the previous section.
Thus, the M1 engine does not throttle for this workload over 3.5 minutes and remains at one clock state.

The first-call latency is set at the boundaries of a burst ([table](#tbl:c10-phases)).

| Phase | Behavior on the M1 |
| --- | --- |
| Warmup | About a three-call ramp: call 1 about 7.6 ms (3.6x steady), call 2 about 4.6 ms, call 3 within 13 percent of steady, then flat at about 2.15 ms. |
| Steady state | Flat at about 8.1 TFLOP/s and about 5.5 W for 3.5 minutes, p50 2110 microseconds, p99 only 36 percent over p50. |
| Sub-second idle | A modest first-call penalty of 1.2x to 1.7x, then the next call is back to steady. |
| Multi-second idle | The first call after a 5-second gap costs about 260 ms, roughly 123x the steady p50, then the very next call returns to about 2.1 ms. |

Table: Sustained-load phases on the M1, with the warmup and idle re-wake costs that the flat steady state hides. {#tbl:c10-phases}

The idle re-wake penalty is the consequence of the rail-off idle described above.
Once the idle time exceeds a few seconds, the compute sets are gated fully off.
The first call after the gap incurs a one-time cold re-wake of tens to hundreds of milliseconds before the engine returns to its steady state on the following call.
This cost is incurred by the first call of each active burst.
Thus, latency-sensitive code that must answer immediately after an idle gap should keep the engine warm with a sub-second dispatch cadence or a low-cost keep-alive call.

Direct samples of the engine rail on the M1 confirm that the average power follows utilization.
The idle engine draws about 0 milliwatts, whereas a sustained batch-of-512 hot loop draws about 1.48 watts.
A single-call loop draws about 755 milliwatts, or about half the hot-loop figure, because a single small call leaves the engine idle for most of the dispatch window.

## Compression as an energy control

Streaming a weight in a narrower format reduces the energy per inference, even though the instantaneous power is roughly constant.
For a bandwidth-bound 4096-inner matrix multiply on the M2, the engine draws between 2.06 and 2.59 watts across the fp16, int8, int4, and sparse formats.
Of these formats, the sparse stream draws the most watts.
The energy per inference still decreases for the narrower formats because the latency decreases faster than the power increases ([table](#tbl:c10-formats)).

| Weight format | Engine power | Latency | Energy per inference | Versus fp16 energy |
| --- | ---: | ---: | ---: | ---: |
| fp16 | 2.18 W | 0.690 ms | 1.50 mJ | 1.00x |
| int8 | 2.06 W | 0.431 ms | 0.89 mJ | 0.59x |
| int4 | 2.29 W | 0.270 ms | 0.62 mJ | 0.41x |
| Sparse (about 32 percent dense) | 2.59 W | 0.330 ms | 0.86 mJ | 0.57x |

Table: Power, latency, and energy per inference across weight formats on a bandwidth-bound matrix multiply, M2. {#tbl:c10-formats}

For this part, an int4 weight stream computes the same answer at 0.41 times the fp16 energy, which corresponds to a 2.4 times energy reduction at equal work.
There is no efficiency-versus-latency tradeoff to weigh because the narrower format is both faster and more efficient.

## Where the lead comes from

The efficiency advantage persists where the GPU is faster on latency because of the fp16 datapath.
A narrow multiply and a fixed-function pipeline move and compute far fewer bits per result than a general-purpose vector unit.
Thus, the engine uses less energy to compute the same answer wherever the math stays in its precision range.

## Reading a layer's energy off its shape

The efficiency of a workload follows from its location on the roofline.
A layer that is compute-bound on the engine uses its energy in the fixed-function multiply array.
In this regime, the throughput per watt of the engine exceeds that of the GPU by the wide margins in the map above.
A layer on the memory slope, or below the dispatch floor, uses its energy to move bytes or on call overhead.
For such a layer, the efficiency advantage decreases toward a tie.

The energy regime can thus be determined from a shape at design time.
The work and the bytes are counted, the bound is taken, and the region of the map that contains the layer is looked up.

```python
# Estimate the energy of one layer before any hardware is in hand.
# A 3x3 stride-1 convolution, 256 channels, on a 56 by 56 feature map.

given layer L = conv_3x3(input = [1, 256, 56, 56], stride = 1)
given target chip = H13            # M1; peak and bandwidth come from its roofline

# 1. Count the work the layer does and the bytes it must move.
flops = total multiply_adds in L           # arithmetic operations
bytes = weight_bytes(L) + input_bytes(L) + output_bytes(L)

# 2. Locate the layer on the roofline of the chosen chip.
peak      = compute_peak(chip)             # operations per second the array can sustain
bandwidth = memory_bandwidth(chip)         # bytes per second from on-chip and DRAM
floor     = dispatch_floor(chip)           # fixed per-call overhead, about 0.23 ms on H13

compute_time = flops / peak                # time if the array is the limit
memory_time  = bytes / bandwidth           # time if moving bytes is the limit
latency      = max(compute_time, memory_time) + floor

if compute_time >= memory_time:  regime = "compute"     # array busy, most efficient regime
else:                            regime = "bandwidth"    # moving bytes, efficiency lead narrows
if latency is dominated by floor:  regime = "dispatch"  # call overhead, leads converge

# 3. Energy = power drawn in that regime, times how long the layer runs.
power  = sustained_power(chip, regime)     # e.g. about 1.78 W compute-bound on H13
energy = power * latency

# 4. Amortized versus per-call: a layer called once pays the full floor,
#    a layer called many times spreads that fixed floor across the calls.
energy_per_call_standalone = power * (max(compute_time, memory_time) + floor)
energy_per_call_amortized  = power * (max(compute_time, memory_time) + floor / number_of_calls)

return regime, latency, energy_per_call_standalone, energy_per_call_amortized
```

A layer that prints `compute` is in the region where the convolution-stack figures apply, up to 2063 GFLOP/s per watt on the M1.
A layer that prints `dispatch` or `bandwidth` is closer to the tie of the small-reduction and trivial-matmul regions.

## Reference: engine versus GPU efficiency constants

[Table](#tbl:c10-constants) lists every figure quoted in this chapter.

| Quantity | Value | Silicon |
| --- | ---: | --- |
| Convolution-stack efficiency, engine | 2063 GFLOP/s/W | M1/H13 |
| Convolution-stack efficiency, GPU | 142 GFLOP/s/W | M1/H13 |
| Convolution-stack efficiency ratio | 14.5x | M1/H13 |
| Convolution-stack efficiency, engine | 2289 GFLOP/s/W | M5/H17s |
| Convolution-stack efficiency, GPU | 175 GFLOP/s/W | M5/H17s |
| Convolution-stack efficiency ratio | 13x | M5/H17s |
| Convolution-stack efficiency, engine | 2234.6 GFLOP/s/W | M2/H14 |
| Convolution-stack efficiency, GPU | 172.8 GFLOP/s/W | M2/H14 |
| Convolution-stack efficiency ratio | 12.9x | M2/H14 |
| Sustained 3x3 convolution efficiency | 643 GFLOP/s/W | M1/H13 |
| Engine power, sustained convolution | 1.78 W | M1/H13 |
| Engine power, sustained convolution | ~3.8 W | M2/H14 |
| Engine power, compute-bound GEMM | ~5.9 W | M2/H14 |
| Large 4096 GEMM, engine power | 4.4 W | M1/H13 |
| Large 4096 GEMM, GPU power | 32.5 W | M1/H13 |
| Large 4096 GEMM efficiency ratio | 4.0x | M1/H13 |
| Five-point stencil efficiency ratio (fused) | 49x | M5/H17s |
| Five-point stencil efficiency ratio (fused) | 47.8x | M2/H14 |
| ViT-B/16 forward energy, engine versus GPU | 67.9 against 714.3 mJ/inf, 10.5x | M2/H14 |
| ResNet-18 forward energy, engine versus GPU | 2.6 against 22.3 mJ/inf, 8.5x | M2/H14 |
| int4 weight stream energy versus fp16 | 0.41x at equal work | M2/H14 |
| Workload-class efficiency envelope | 2 to 14x | M1/H13 |
| Engine rail, upper bound on the measured classes | ~6 W | M2/H14 |
| Idle engine power | ~0 W (rail-off) | M1/H13 |
| Engine rail, sustained batch-of-512 hot loop | ~1.48 W | M1/H13 |
| Engine rail, single-call loop | ~755 mW | M1/H13 |
| Effective stream rate, M1 | ~10 GB/s | M1/H13 |
| Effective stream rate, M5 | ~57 GB/s | M5/H17s |

Table: The power and efficiency constants of this chapter, with the silicon each was measured on. {#tbl:c10-constants}
