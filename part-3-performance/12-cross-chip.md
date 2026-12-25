# 12. Across the chip family

> An M(n) chip has the H(n+12) ANE architecture.
> Thus, M1 is H13 and M5 is H17.
> A network that compiles and runs on one generation also compiles and runs on the others.
> Only a per-target data table changes between the targets that the one compiler binary builds.
> The only chip-to-chip variation is in the fp16 numerics at a unit in the last place.
> A network targets the generation that its operation set needs.
> Per-chip verification is then needed only for the cancellation-sensitive reductions and the width-axis slices.

## Naming rule

The M-series engine and the contemporaneous A-series engine are the same architecture under two product names whose numbers differ by a fixed offset.
An M(n) chip has the H(n+12) ANE architecture, which we write as $M(n) \rightarrow H(n+12)$.
Thus, M1 is H13, M2 is H14, M3 is H15, M4 is H16, and M5 is H17.
The A-series anchor is one generation over, such that the A13 and the M1 share H13 and the A17 and the M5 share H17.

The core count and the clock are the quantities that scale across the generations ([table](#tbl:c12-family)).

| Chip | A-series anchor | ANE architecture | NE cores | Clock |
| --- | --- | --- | --- | --- |
| M1 | A13 | H13 | 4 (base), 8 (Pro and Max) | ~1.14 GHz |
| M2 | A14 | H14g | 4 (base), 8 (Pro and Max), 32 (Max-class) | measured |
| M3 | A15 | H15 | 4 (base), predicted | predicted |
| M4 | A16 | H16 | 4 (base), predicted | predicted |
| M5 | A17 | H17s | 16 | ~1.89 GHz |

Table: The A-series anchor, engine architecture string, core count, and clock of each M-series chip. {#tbl:c12-family}

The M1 (H13), M2 (a Pro reporting H14g), and M5 (H17s) rows are measured on physical silicon.
The base core counts of the M3 and M4 rows are decompile-derived from the per-family device tables, and their clocks are predicted; neither chip is individually measured.
The A15/M3 generation is the one rail that remains unmeasured.
The M2 is the measured part in the middle of the sequence.
For this part, a seeded classifier trains to the M1 test accuracy to the digit and the four fp16 axes match the M1 bit for bit.
A watt-complete device map of the M2 also reproduces the M1 and M5 shape.
Thus, the A14 is numerically identical to the A13 on every axis measured.
The fuller silicon-to-target table, the board-type sequence, and the full set of 28 compiler targets are given in a later chapter [AppleANE].

The naming rule is read from the device tables and is confirmed on the measured parts.
The live M1 reports the architecture string h13g of the Pro and Max variant of H13.
The M5 compiles to the H17 target and resolves the H17s variant on disk.
The system frameworks corroborate the sequence, since the on-device video upscaler includes exactly the five targets H13 through H17 of the five Mac generations M1 through M5.
The target that a network needs can thus be named by generation without probing the silicon.

## What holds across the family

A network that compiles and runs on one generation compiles and runs on the others.
This is because the compiler is a single binary that constructs any target on demand.
Thus, the program format, operation legality, and datapath are shared, whereas a per-target data table is the only part that changes.

The operation limits are properties of the family and not of one chip.
The operations with no hardware path on any current part, such as the product reduction, scatter family, and recurrent cells, are absent on every generation from the M1 through the M5.
Each gated operation is unlocked at a known generation and remains available in every later one.
The texture-engine sampler operations are unlocked at the A14 and native sin and cos at the A15.
A network that avoids the gated operations runs on every generation, whereas a network that uses them runs from its unlock generation forward.
No operation that the M1 can compute is missing on the M5 because the operation set of each newer engine is a superset of the previous one.

Each later generation adds capabilities over the one before it until the additions stop ([table](#tbl:c12-caps)).

| Generation | Capability added |
| --- | --- |
| A13 (M1) | three-dimensional convolution, the sixteen-deep kernel, native softmax, layer norm, all reductions, and fused attention |
| A14 (M2) | the texture-engine samplers (resize, crop-resize, resample, affine, hardware gather) and cross-die addressing |
| A15 (M3) | native sin and cos, the dropout and random path, and global argument-min and argument-max |
| A16 (M4) | the tensor dimension limit rises from 16384 to 65536, and the fp16 kernel-width ceiling rises from 13 to 15 |
| A17 (M5) | no operation over A16; the NE-core count scales |

Table: The single capability that each engine generation adds, as read from the per-target capability bytes. {#tbl:c12-caps}

The A17 and A18 add no operation over the A16.
These three generations have identical dimension limits, the same texture engine, and the same legal operation set.
The NE-core count, which scales the throughput, is the only difference between them.
The dimension limit is not a single number per chip.
For the M2, the spatial and contraction extents are capped at 16384, whereas the channel-axis cap of 65536 is exactly four times this spatial cap.
Thus, the limit is a property of the axis that an operation uses and not of the tensor.

The newer parts increase the core count and the clock but do not change the programming model.
The core count is 4 on the M1, 8 on its Pro and Max variant, and 16 on the M5.
Across that span, the operating clock increases from roughly 1.14 GHz to roughly 1.89 GHz.
The fp16 datapath, the wide accumulator, and the form of the roofline are unchanged across the family.
The M5 measurements confirm the scaling.
For the fused-chain probe on the same network with no source change, the M5 runs at about 19.6 fp16 TFLOP/s on the matmul slope and about 14.3 fp16 TFLOP/s on the convolution peak.
For comparison, the roofline saturation peak in Chapter 9 is 18.8 TFLOP/s.
A single large matmul above the dispatch floor runs at about 9.5 fp16 TFLOP/s on the M5, whereas its M1 analog runs at 4.8.
The M5 engine streams weights over two DRAM read channels at about 145 GB/s, or near three times the 51 GB/s of the M1.
These peaks are set by the larger core count and the higher clock, whereas the datapath, the metric on which the generations compare, is unchanged.
The working-set threshold scales with the larger 16-core on-chip memory and increases from near 2 MB on the M1 to a measured 4.72 MB on the M5.

## One thing that varies

The fp16 numerics are the single property that differs from chip to chip.
The accumulator width is uniform across every engine and the compiler text is identical.
Thus, a cross-chip value difference can only come from a data-selected codegen route that changes the order in which fp16 operations combine.
This data-selected codegen surface is limited.
Most route changes are a numerical no-op because the wide accumulator absorbs the reordering.
The remaining route changes are at a unit in the last place and are set by tiling-boundary alignment.

The scale of the variation is measured by training the same seeded convolutional classifier on the M1, M2, and M5.
The test accuracies of 0.9080, 0.9080, and 0.9070, respectively, are each deterministic across repeated runs.
The M1 and M5 accuracies differ by one test sample in a thousand, whereas the M2 accuracy equals the M1 accuracy exactly.
Thus, the entire fp16 training drift is at the A17 generation and is not spread across the family.
The M1 and the M2 are numerically identical and the gap appears only at the M5.
This real and negligible gap is the drift of sub-unit-in-the-last-place fp16 differences that compound over a few hundred training steps.
All ten cross-silicon predictions extracted from the device tables were confirmed on the M5.
These predictions cover throughput, the working-set threshold, operation limits, the texture engine, and fp16 slice behavior.
The one finite-to-infinity axis is a slice saturation that occurs on the M1, for which the M5 takes the non-saturating route as predicted.

## fp16 divergence axes

The data-selected codegen surface reduces to four axes.
Three of these axes are at most a unit in the last place, whereas the fourth is a finite-to-infinity saturation that occurs on the older parts ([table](#tbl:c12-axes)).

| Axis | Mechanism | Effect | Magnitude |
| --- | --- | --- | --- |
| Slice saturation | A width-axis slice with a nonzero offset routes through a fixed-point crop that multiplies by sixteen | A source value above 4094 saturates to plus or minus infinity, since 4094 times sixteen is the 65504 fp16 ceiling | finite to infinity |
| Reduction then square fusion | A reduction immediately followed by a square or multiply can fuse, removing one intermediate rounding step | Drops one fp16 rounding step | at most one unit in the last place |
| Reduction route | A reduction selects a transpose route or a reshape route by an extent threshold, 192 on the older parts and 384 from the M3 | Reorders partial sums | numerical no-op, the wide accumulator absorbs it |
| Tiling granularity | The partial-sum tile alignment is set by the patch and core-count fields, granularity near 128 | A sum off a tile boundary loses one rounding increment | at most one unit in the last place |

Table: The four fp16 cross-chip divergence axes with the codegen route that each selects and its bounded magnitude. {#tbl:c12-axes}

The saturation axis is the only one that changes a finite value into an infinity.
This axis is magnitude-gated and triggers only when a width-offset slice contains a value above 4094.
The threshold measured on the M1 is exact.
Here, a width-offset slice is finite at 4094 and is plus or minus infinity at 4100, whereas the zero-offset control is finite even at 60000.
The M2 saturates bit-identically to the M1, which corrects the earlier reading that the non-saturating route is introduced at the A14.
The saturation persists through the A14, whereas the M5 takes the non-saturating route.
The reduction-then-square fusion never manifests on silicon.
The M1, M2, and M5 all measure the unfused result, which makes this axis uniform across the family.
As a result, a divergence is predictable from a small set of fields without running every chip.
A reduction or normalization denominator can differ by at most one unit in the last place where the tiling or route fields differ.
A width-offset slice has saturation risk only when its values can exceed 4094.

## Targeting and per-chip verification

Once the generation that a network requires is chosen from its operation set, the program runs on every part at and above that generation.
Only the numerics that can differ between chips need per-chip verification.
These numerics are the cancellation-sensitive reductions, the variance and normalization denominators, and any width-axis slice whose values can exceed the saturation bound.
Everything else is portable by construction, as the same source has the same operation legality on every part and is faster on the newer silicon by the core and clock scaling.

## Compiling for a target generation

The compiler constructs any target from its per-chip table.
A program is thus compiled for the oldest generation that it must support, its *floor generation*, and runs unchanged on every part at and above that generation.
A static estimate for a target returns the core-and-clock scaling of that target without the silicon.

We set the floor generation in the compiler options and estimate for the newer targets to read the core-and-clock speedup.

```c
/* The target generation is held in the compiler options as a TargetArchitecture string, */
/* so the same source compiles for whatever floor the network must support.            */
e5rt_e5_compiler_options_create(&options);
e5rt_e5_compiler_options_set_custom_ane_compiler_options(options, "TargetArchitecture=h13");
e5rt_e5_compiler_compile(compiler, model_path, options, &library);  /* M1 floor, runs M1..M5 */

/* Then the same drive: retain the function, build the op, and dispatch on a stream. */
e5rt_program_library_retain_program_function(library, fn_name, &function);
e5rt_precompiled_compute_op_create_options_create_with_program_function(&op_opts, function);
e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options(&op, op_opts);
e5rt_execution_stream_encode_operation(stream, op);
e5rt_execution_stream_execute_sync(stream);
```

A network compiled to `h13` runs on every generation from the M1 through the M5.
An estimate of the same graph for `h17s` returns the M5 scaling without an M5 in hand.

## Reference: per-family scaling constants

The constants of this chapter are collected in [table](#tbl:c12-constants).

| Quantity | Value | Silicon |
| --- | --- | --- |
| Naming rule | $M(n) \rightarrow H(n+12)$ | family-wide |
| NE cores | 4 (base), 8 (Pro and Max) | M1/H13 |
| NE cores | 16 | M5/H17s |
| Operating clock | ~1.14 GHz | M1/H13 |
| Operating clock | ~1.89 GHz | M5/H17s |
| Matmul-slope peak | about 19.6 fp16 TFLOP/s | M5/H17s |
| Single-program matmul peak | about 9.5 fp16 TFLOP/s | M5/H17s |
| Convolution peak | about 14.3 fp16 TFLOP/s | M5/H17s |
| M5 convolution peak versus M1 projected fp16 peak | near 5x | M5/H17s |
| Working-set threshold | near 2 MB | M1/H13 |
| Working-set threshold | 4.72 MB | M5/H17s |
| DRAM weight-stream bandwidth | about 145 GB/s, two read channels | M5/H17s |
| Texture-engine sampler unlock | A14 generation | family-wide |
| Native sin and cos unlock | A15 generation | family-wide |
| Tensor dimension limit raised, 16384 to 65536 | A16 generation | family-wide |
| Kernel-width ceiling raised, 13 to 15 | A16 generation | family-wide |
| M2 spatial and contraction extent cap | 16384 | M2/H14 |
| M2 channel-axis extent cap | 65536 | M2/H14 |
| Cross-generation training parity | 0.9080, 0.9080, 0.9070 | M1/H13, M2/H14, M5/H17s |
| fp16 cross-chip divergence bound | one unit in the last place | family-wide |
| fp16 slice-saturation threshold | source above 4094 to infinity | M1/H13, M2/H14 |
| Number of fp16 divergence axes | four | family-wide |
| Cross-silicon prediction pass | ten of ten | M5/H17s |

Table: The per-family scaling constants and the values that determine cross-generation behavior, with the silicon on which each was measured. {#tbl:c12-constants}

Part IV considers the workloads that run on the engine instead of the engine in isolation.
