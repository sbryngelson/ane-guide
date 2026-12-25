# 20. Datapath and MAC geometry

> For the M1, the multiply-accumulate array has four cores with an eight-deep accumulator file each.
> Every geometry constant is read from a per-chip hardware-abstraction table.
> The lane width is eight output channels per cycle for the int8 fast path and four for the default fp16 path.
> Output channels are the dimension that is split across cores and across accumulator passes.
> Each core reduces its input through a radix-4 tree of fp16-rounded tiles into one wide running accumulator of fp32 class that is rounded to fp16 only at the output port.
> The firmware contains no convolution, Winograd, or systolic code and consists only of the real-time kernel and the tile, kernel, and output direct-memory-access plumbing.

The array is a set of cores, accumulators, and lanes whose dimensions are constants in the compiler and in a per-chip hardware-abstraction table.
The compiler supplies the array by re-basing direct-memory-access engines per tile.
These dimensions, and the roofline that follows from them, are given in [table](#tbl:c20-geometry).

## Geometry constants

| quantity | table offset | M1 value | scope |
| --- | --- | --- | --- |
| core count | `0x238` | 4 | per die variant |
| accumulator budget per core | `0x0c` | 8 | all chips |
| accumulator-split granule | `0x230` | 64 | all chips |
| performance cycle divisor | `0x228` | 64 | A12 and later |
| output channels per cycle, fp16 | accessor table | 4 | architectural |
| output channels per cycle, int8 | accessor table | 8 | architectural |
| patch-width floor, log2 | `0x400` | 4 | M1 |
| patch-width cap, log2 | `0x410` | 9 | M1 |
| working-set cap | `0x1b8` | 2 MB | M1 |

Table: The geometry constants of the multiply-accumulate array, with the hardware-abstraction-table offset, the M1 value, and the scope over which each constant holds. {#tbl:c20-geometry}

The performance model of the compiler reads the array geometry from these fields of the per-chip hardware-abstraction table.
The core count is keyed to the die and not to the generation.
The M1 has four cores, the M5 generation has sixteen, and small reference variants have one.
The four-core figure decoded for the M1 counts physical compute sets, as the per-core power-rail step confirms below.
The 16-core count that Apple publishes per chip and that the I/O registry also reports is a different quantity [AppleANE].
The accumulator budget is eight on every chip and is the depth of the accumulator file per core in work units.
An operation fits single-buffered when its accumulator demand is at most eight.
An operation fits double-buffered when twice its demand is at most eight, so double-buffering holds up to a demand of four.

## Output channels per cycle and the lane width

Two accessors of the performance model set the lane width ([table](#tbl:c20-lane-accessors)).

| accessor | returns | selected by |
| --- | --- | --- |
| `GetNumOutputChannelsPerCycle` | 8 (int8 fast path), 4 (fp16 default), 2 or 1 (narrow modes) | data type and mode |
| `GetNumOutputChannelsPerAccumulator` | 8 / 4 / 2 / 1 (table below) | source-patch size |

Table: The two lane-width accessors of the performance model, with the values that each returns and the input that selects the value. {#tbl:c20-lane-accessors}

The second accessor selects by source-patch size among four per-accumulator channel counts that are each stored at a separate hardware-abstraction-table offset ([table](#tbl:c20-oc-per-acc)).

| HAL offset | output channels per accumulator | selected when |
| --- | --- | --- |
| `0x3a8` | 8 | tiny-source mode (small-source-mode field reads 2) |
| `0x3b0` | 4 | small-source mode (small-source-mode field reads 1) |
| `0x3b8` | 2 | default, format 3 / fp16-packed |
| `0x3c0` | 1 | default, non-format-3 and not half-work-unit |

Table: Output channels per physical accumulator slot, with the hardware-abstraction-table offset of each value and the source-patch size that selects it. {#tbl:c20-oc-per-acc}

The four values are separate fields of the hardware-abstraction table at offsets `0x3a8`, `0x3b0`, `0x3b8`, and `0x3c0`.
`GetNumOutputChannelsPerAccumulator` returns the value that the source-patch mode of the operation selects.
The values are uniform across every chip in the set, so the multiplexing law is architectural and not per-die.
`ComputeSmallSourceMode` sets the source-patch mode by classifying an operation as default, small, or tiny from a comparison of the output tensor dimensions with the kernel.
Tiny mode requires a source of at least 2 that fits the field at `0x338`, which has a value of 4 for the M1.

The lane width is the column dimension of the systolic tile.
`GetNumOutputChannelsPerCycle` sets the per-cycle count to eight for the int8 fast path, four for the default fp16 path, and two or one for narrow modes.
One core streams an input patch and emits up to that many output channels per cycle, where the eight-wide case is double-int8 mode.
`GetNumOutputChannelsPerAccumulator` sets how many output channels time-share one physical accumulator slot.
A tiny input patch underuses the array spatially, so the compiler packs eight output channels onto one accumulator to keep the multipliers busy.
For a large patch, each output channel has a separate accumulator.

## Radix-4 reduction and wide accumulator

The reduction that supplies one accumulator has two stages.
In the first stage, input lanes are grouped into tiles of four and each tile is rounded to fp16.
The fp16-rounded tiles are accumulated in a single wide running accumulator of fp32 class, for which the rounding back to fp16 is deferred to the output port.

The fan-in of four is a measured value and is not read from the table.
We reduce `[+B, -B, +1]` triples repeated sixteen times, for which the true sum is sixteen.
The reduction returns sixteen survivors below a partial magnitude of 4096 and saturates to exactly four survivors for every `B` at or above 4096.
The saturation count of four is the signature of a radix-4 tile.
Once a tile has a partial at or above 4096, the unit increments that share the tile are below half of the fp16 spacing and are lost.
The three-element triple period beats against the four-lane tile and leaves four lanes unaffected.
The threshold is 4096 because the fp16 spacing first equals four there.
The result is independent of layout, since the `[+B, -B, +1]` and `[+B, +1, -B]` orderings return byte-identical values.
Thus, the hardware reduction order is a fixed lattice over lane index.

The cross-tile accumulator is wider than fp16.
A reduction of one value of 4096 followed by 1024 ones returns 5116, which is between the naive-fp16 result of 4096 and the exact 5120.
Next to a partial of 8192, sixteen unit increments all survive, whereas an fp16 accumulator would drop most of them.
The radix-4 first stage is consistent with the eight-work-unit accumulator file, since four input lanes plus margin fit the per-core budget.

## Output-channel-group tiling

The compiler tiles output channels into output-channel groups sized to the accumulator file.
`ComputeMaxOcgSize` derives the group size from the accumulator budget, the kernel-element count, and a per-format byte cap as

$$\mathrm{OCG} = \min\!\left( \mathrm{floor\_pow2}\!\left( \frac{8}{k_W \, k_H \, k_D} \right), \; \mathrm{byte\_cap} \right),$$

where the byte cap is 32, 16, or 8 bytes per kernel element depending on the weight format.
The cap is read from the hardware-abstraction table at offset `0x388`, `0x390`, or `0x398`.
In compiler terms, `ComputeMaxOcgSize` reads the accumulator budget at field `0x0c` and divides it by the kernel-element count.
The quotient is rounded down to a power of two and clamped to the per-format byte cap ([listing](#lst:c20-ocg-size)).

```python
# ComputeMaxOcgSize: output-channel-group size for one pass
acc_per_oc = GetNumOutputChannelsPerAccumulator(mode)   # 1, 2, 4, or 8
budget     = floor_pow2( HAL[0x0c] / (kW * kH * kD) )    # HAL[0x0c] = 8 accumulators
byte_cap   = HAL[ocg_cap_offset(format)] / (kW * kH * kD)   # 0x388/0x390/0x398 = 32/16/8 B/elem
OCG        = min( ComputeMaxOcg(budget, acc_per_oc), byte_cap )
```

Listing: The output-channel-group size that the compiler computes for one pass from the accumulator budget, kernel-element count, and per-format byte cap. {#lst:c20-ocg-size}

A 1-by-1 convolution has a kernel-element count of one and thus admits a large group.
A 3-by-3 convolution has a kernel-element count of nine, so its group is roughly nine times smaller and it needs more passes over the input.
The compiler reduces this accumulator pressure by selecting Winograd for dense 3-by-3 stride-1 convolutions, since the transform decreases the effective kernel-element count.

Once the output-channel count exceeds one output-channel group, the array re-streams the input for a second pass.
The number of passes is

$$\mathrm{OCG\ passes} = \left\lceil \frac{C_{out}}{\mathrm{OCG}} \right\rceil .$$

For a 1-by-1 fp16 convolution at a 32-by-32 spatial size, the per-layer slope has a super-linear jump in cost between output-channel counts of 192 and 256.
For this 1.33-fold increase in arithmetic, the cost per layer increases roughly threefold, from 20 microseconds to 61 microseconds.
The cost step is the pass count incrementing from one to two as the group cap is reached.
For a 3-by-3 convolution, the same threshold occurs at fewer output channels per pass, matching the nine-fold accumulator pressure.

## Winograd selection gate

The eligibility gate `CanUseWinogradMode` is a fixed conjunction of conditions that must all hold ([table](#tbl:c20-winograd-gate)).

| condition | meaning |
| --- | --- |
| `HAL[0x680]` bit 0 set | the per-chip Winograd-enable bit, present on the M1 |
| kernel underlying type not 5, not 2, not unity | the format is Winograd-eligible and the weights are not 1-by-1 or identity |
| tensor format not 12 | the input format class is eligible |
| one kernel axis equals 3 | the transformed axis is fixed at 3, so 3-by-3 only |
| the orthogonal kernel axis is below 6 | the input-tile width of the larger tile is 6 |
| no third (depth) kernel extent | two-dimensional convolution |
| unit stride | input and output extents are consistent with stride 1 |
| `OCG x kH x kW x kD x 2` clears the work threshold | enough work to amortize the transform |

Table: The conditions of the Winograd eligibility gate, each of which must hold for the mode to be considered. {#tbl:c20-winograd-gate}

The axis-equals-3 and orthogonal-axis-below-6 conditions restrict the supported tile set to two forms.
The form $F(2 \times 2, 3 \times 3)$ has an output tile of 2 and an input tile of 4, and the form $F(4 \times 4, 3 \times 3)$ has an output tile of 4 and an input tile of 6.
The work threshold on the term $\mathrm{OCG} \times k_H \times k_W \times k_D \times 2$ depends on precision.
The threshold is 32 for work-unit modes 1 and 2, 8 for a non-float kernel, and 16 for a float kernel.
The compiler uses the higher float threshold as a guard against the precision cost of the $F(4 \times 4, 3 \times 3)$ transform, since the float convolution must clear a larger work threshold before the transform is taken.
No accumulator widening is tied to Winograd.
Instead, the eligibility and threshold gating provide the precision safety.

An eligible convolution is not necessarily run in Winograd mode.
When the gate passes, Winograd is taken only when it beats both direct convolution and accumulator-double-buffering.
The decision is made by a cost-model comparison that reads the same accumulator and lane-width accessors.
Winograd is rejected when the convolution uses unicast, when the weight is sparse, or when double-buffering the accumulator file already saturates the array.
Sparse weights have a separate datapath and skip zeros.
Since the transform matrices are in the engine, the compiler sets a single `winograd_mode` config field and the input, filter, and output transforms run inside the engine datapath.
The textbook $F(2 \times 2, 3 \times 3)$ and $F(4 \times 4, 3 \times 3)$ forms describe the behavior.
However, the coefficients are resident in hardware and are not recoverable from the program.

## Four-core granule

Output channels are the dimension that the compiler splits across cores.
`ZinMirNECoreAssignment` builds a strided round-robin map in which core $k$ owns output channels $\{k, k + N, k + 2N, \ldots\}$ for a core count $N$.
For the four cores of the M1, channel $c$ is on core

$$\mathrm{core}(c) = c \bmod 4 .$$

The developer does not set the active-core count, which is instead set by `GetNumNeededNEsNextPow2` ([listing](#lst:c20-core-map)).
The compiler computes the count from the output-channel count and the group size and rounds it up to the next power of two before writing it into the task descriptor.

```python
# ZinMirNECoreAssignment: strided round-robin channel-to-core map (M1: num_nes = 4)
def core(c, num_nes):
    return c % num_nes                       # channel c -> core c mod 4 on the M1

# OCG passes and active-core count, both driven by C_out and the OCG size
def ocg_passes(c_out, ocg):
    return ceil(c_out / ocg)                 # input re-streamed once per pass

def cores_needed(c_out, ocg, num_nes):       # num_nes = HAL[0x238] = 4 on the M1
    return min(num_nes, next_pow2(ceil(c_out / ocg)))
```

Listing: The strided round-robin channel-to-core map with the pass count and the active-core count, which are both set by the output-channel count and the group size. {#lst:c20-core-map}

[Table](#tbl:c20-core-scaling) reports the measured throughput as the active-core count increases from one to four.
The throughput scales nearly linearly, in integer multiples of the single-core rate.

| output channels | cores lit | throughput, GMAC/s | ratio to one core |
| --- | --- | --- | --- |
| 1 | 1 | 3.8 | 1.00 |
| 2 | 2 | 7.6 | 2.00 |
| 3 | 3 | 11.4 | 3.00 |
| 4 | 4 | 15.4 | 4.05 |

Table: Measured throughput as the active-core count increases from one to four. {#tbl:c20-core-scaling}

We drive a single 1-by-1 convolution at each output-channel count below the core count, in a dispatch loop that per-dispatch overhead pins at a fixed rate.
The sustained throughput increases in exact integer multiples of the single-core rate.
Each added core performs the multiply-accumulates of one more output channel in the same wall time.
The power rail confirms the count independently.
The engine draws a step of about 10 milliwatts per added core over an always-on floor of about 800 milliwatts.
This draw matches the firmware, which has one always-on base domain and four independently power-gated compute sets with one set per core.

A live capture of the compiler during a real M1 compile records the geometry that the compiler costs against ([table](#tbl:c20-live-geometry)).

| quantity | live M1 value |
| --- | --- |
| clusters costed | 1 |
| active engines costed (`GetTotalNumberOfActiveNEs`) | 8 |
| candidate split geometries speculated | 1, 4, and 16 engines |
| kernel-memory budget | 64 units |
| fixed per-layer overhead | 44 cycles |

Table: Costed-geometry constants captured live during an M1 compile, with the active-engine count and the candidate split geometries. {#tbl:c20-live-geometry}

The compiler costs against 8 active engines, whereas the I/O registry reports 16 cores for the M1.
The costed geometry of 8 active engines on 1 cluster is internal to the model and is neither the registry core count nor the four physical compute sets that the power rail confirms above.
The model also sets a 64-unit kernel-memory budget that weight residency must fit under and a 44-cycle fixed per-layer overhead that is added to the execute cycles of every layer.

[Figure](#fig:c20-datapath) shows the full datapath from top to bottom, from the output-channel groups through the four cores to the accumulator of each core and its radix-4 reduction.

```mermaid
%% caption: The multiply-accumulate datapath, with output-channel groups tiled across four cores, each core holding a wide accumulator fed by a radix-4 reduction tree. {#fig:c20-datapath}
flowchart TB
  Cout["Output channels C_out"] --> OCG["Output-channel groups, size OCG = min(floor_pow2(8 / kW kH kD), byte_cap)"]
  OCG -->|"round-robin: channel c to core c mod 4"| Cores
  subgraph Cores["Four cores on the M1"]
    direction LR
    C0["Core 0"]
    C1["Core 1"]
    C2["Core 2"]
    C3["Core 3"]
  end
  C0 --> A0["Accumulator file, 8 deep, double-buffered to demand 4"]
  A0 --> RT["Radix-4 reduction tree, fp16-rounded tiles of four"]
  RT --> WA["Wide running accumulator, fp32 class"]
  WA --> OUT["Output port, rounds to fp16"]
```

## Roofline from the geometry

Peak fp16 throughput is the product of the core count, lane width, and clock.
For a lane width written as output channels per cycle, the peak rate of multiply-accumulate operations is

$$P_{\mathrm{MAC}} = \mathrm{cores} \times \mathrm{lanes} \times f,$$

and the floating-point rate is twice that, since one multiply-accumulate is two floating-point operations.
For the M1, the best fp16 mode is four cores times four output channels per cycle.
The int8 fast path doubles the lane width to eight.
For a large 1-by-1 convolution with all four cores saturated, the measured rate is about 3.48 trillion multiply-accumulates per second, or about 7 fp16 TFLOP/s at the engine output.
This rate is above the 4.8 fp16 TFLOP/s large-matmul saturating ceiling of chapter 9 because the convolution stays under the 2 MB working-set threshold and remains compute-bound.
The rate is below the overhead-subtracted roofline anchor of 12 fp16 TFLOP/s.
At that rate, the full-saturation power of about 4.7 watts is on the convolution power anchor and within 0.3 watts of the 4.4-watt large-matrix-multiply anchor, so the rail readings are calibrated.

The frontend does not use that doubled lane width.
The int8 compile flag quantizes the weights and leaves the multiply-accumulate in fp16.
Thus, the flag halves the streamed weight bytes and the eight-channel int8 compute path is unused.
A 3-by-3 convolution at 256 input and output channels and a square matmul both run within a few percent of fp16.
The int8 path is about 1.5 times faster only where the weight is large enough to stream from main memory, which occurs near a 4096-by-4096 weight at a batch of 256 or more.

The working-set cap bounds the roofline at the memory edge.
The largest single operand that stays on chip is 2 MB.
A larger operand is tiled and streamed from main memory, which adds traffic and moves the workload onto the bandwidth side of the roofline.

## Task descriptor that holds the geometry

The compiler accesses the array through a per-partition task descriptor, which is a flat register image organized into seven register groups.
Each group is serialized into the address-value pairs that the firmware writes.
For the M1, the descriptor has the version-10 layout, which is one of fourteen versioned descriptor structs that the compiler builds and selects by chip family.
[Table](#tbl:c20-descriptor-groups) lists the seven register groups of that layout.

| group | register count | address base | contents |
| --- | --- | --- | --- |
| kernel and common | 34 | `0x5500` | kernel-DMA enable, format, stride, common config, task type, output transpose, network id |
| dimensions | 19 | none | input and output width, height, depth, channels, group count, broadcast, transpose, interleave, output-channel-group size |
| tile DMA | 69 | `0x4d00` | the three tile-DMA engines: enable, cache hints, base-address halves, row, channel, depth, group strides, format, wrap |
| elementwise, planar engine, padding | 30 | `0x4100` | elementwise and planar-engine config, padding mode, planar-engine index |
| L2 and texture | 14 | `0x4500` | L2 source and result config, texture mode, source dimensions |
| kernel format and op mode | 11 | `0x4900` | op mode, kernel alignment, sparse and palette flags, padding constant, bias and post-scale enables |
| L2 result | 21 | `0x5100` | L2-result base, strides, wrap, result format |

Table: The seven register groups of the version-10 task descriptor, each with its register count, address base, and contents. {#tbl:c20-descriptor-groups}

The field widths of the dimension group encode the per-axis caps directly.
Input width, height, and depth are 15-bit fields masked `0x7fff`, whereas the channel fields are 17-bit fields masked `0x1ffff`.
Thus, the maximum of a channel axis is 131071 and the maximum of a spatial axis is 32767.
The output-channel-group size is a 3-bit field.
The active-core count is the 3-bit `ActiveNE` field, which records how many cores the task runs on and is set from the shape by `GetNumNeededNEsNextPow2`.

A fused convolution folds its per-channel affine and its activation into four separate kernel-coefficient streams.
Each stream is a distinct sub-buffer with a separate base offset and a relocation slot that the loader patches at load.
Each of the four streams has a relocation register ([table](#tbl:c20-coeff-streams)).

| stream | relocation register | role |
| --- | --- | --- |
| bias | `0x1554` | the per-channel additive offset |
| post-scale | `0x1558` | the per-channel output multiply, where a dequantize scale folds |
| palette lookup | `0x155c` | the palettized-weight lookup table |
| activation lookup | `0x1560` | the 33-segment piecewise-linear activation table |

Table: The four kernel-coefficient streams that a fused convolution emits, each with the relocation register that the loader patches and the role of the stream. {#tbl:c20-coeff-streams}

Thus, a convolution with batch normalization and a following activation remains one operation.
The scale and bias fold into the post-scale and bias streams, whereas the activation runs as the activation-lookup stream.
One fused operation streams all four coefficient banks alongside its weights.

## Cross-source corroboration

Apple's neural-engine patents, analyzed in Maynard Handley's AArch64-Explore vol. 7 (ANE), independently describe the accumulator and output-channel-group geometry that this chapter decodes from the compiler.
The patents describe a 256-by-8-by-32-byte accumulator with eight storage channels per multiply-accumulator, splittable into two four-channel halves, with a per-pass channel interleave.
This description matches the eight-deep accumulator file, the demand-four double-buffering, and the output-channel-group tiling derived here.
The rasterizer loop manager of the patents is the kernel-rasterizer unit.
Their account of descriptors held in a configuration queue and switched in order is the register-write task descriptor of chapter 23.
The two derivations are independent, since one is read from the shipped compiler and the live engine and the other from the patent record.

The patents describe a configurable design that spans many parts.
Thus, the absolute counts there, a 256-wide multiply-accumulator array and an eight-core organization, are family ceilings and not M1 figures.
The per-chip core count read from the hardware-abstraction table, four for the M1, is the value that holds for a given part.
