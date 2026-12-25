# 35. Per-family code generation

> One compiler binary lowers a network for every Neural Engine generation.
> The generations differ in per-chip data and not in lowering code.
> A `MinimumFamily<N>` trait declares native operation support at one of four floors, F0 through F4, and no operation has a floor above F4.
> Crop-resize, resample, `sin`, `cos`, and the global arg-reductions are the only operations that the M1 decomposes and the M5 runs natively.

A single build of one compiler binary targets every Neural Engine generation and lowers a network for the M1 and for the M5.
The emitted programs differ through the family enum and the per-chip hardware-abstraction parameter blob of chapter 24.

## One binary, eight families

The compiler enumerates the eight generations as the `mlir::anec::Family` values of [listing](#lst:c35-family).

```cpp
mlir::anec::Family = {
  A11Legacy = 0, A12 = 1, A13 = 2, A14 = 3,
  A15 = 4, A16 = 5, A17 = 6, A18 = 7
}
```

Listing: The eight-value family enumeration from which the compiler keys per-generation operation legality. {#lst:c35-family}

The M1 compiles as `A13` (index 2) and the M5 compiles as `A17` (index 6).
The operation support of `A17` is a strict superset of that of `A13`.
Two string parsers build the per-target objects from the target name.
`CreateTargetFromString` constructs the `ZinIrTarget` instance and `CreateHalFromString` constructs the matching `ZinIrHalParameters` blob.
Both parsers branch on the string length and on the first characters compared as little-endian shorts.
The compared values are `0x3168` for "h1", `0x3074` for "t0", `0x396d` for "m9", and `0x316d` for "m1".

The numeric hardware version is mapped to the family enum by `ANEFamilyToMLIR`, a fixed `unordered_map<int, Family>`.
[Table](#tbl:c35-fammap) gives its data table decoded from key to value.

| Hardware version | Family index | Targets |
| --- | --- | --- |
| 1 | A11Legacy (0) | `h11` |
| 3 | A12 (1) | `h12` |
| 4 | A13 (2) | `h13`, `h13g`, `t1` |
| 5 | A14 (3) | `h14`, `h14g`, `h14c` |
| 6 | A15 (4) | `h15`, `h15g`, `h15c` |
| 8 | A15 (4) | `h16`, `h16g`, `h16c`, `h16s` |
| 7 | A16 (5) | `h17`, `h17a`, `h17g`, `h17c`, `h17d` |
| 9 | A17 (6) | `h17s` |
| 10 | A17 (6) | `h18` |

Table: The hardware-version-to-family map read from the `ANEFamilyToMLIR` data table, with the targets that resolve to each family. {#tbl:c35-fammap}

This table has two collisions that the compiler must guard.
Hardware versions 6 and 8 both resolve to family A15, so `h16` and the A16-tier parts compile with A15-family operation legality.
Hardware versions 9 and 10 both resolve to family A17, and thus `h18` uses A17-family operation legality.
This hardware-version key is a third numbering, distinct from the cpusubtype of the archTable below and from the descriptor generation the cpusubtype selects.
It governs operation legality rather than serialization, so the generation-to-family identifications elsewhere in this chapter follow the archTable and not this map.
The family enum drives only the `MinimumFamily<N>` operation legality, whereas code generation, the numeric limits, and the cost model are driven by the per-target hardware-abstraction blob.
A suffixed target such as `h17s` thus selects a distinct `ZinIrTarget` object with its own descriptor generation, core count, and cost curves, even when other targets resolve to the same family enum value.
The hardware-version-to-family table is read directly from binary data.
The per-target hardware-version value is partly inferred, since the per-target hardware-version getter is virtual and is not present in the readable decompilation.
The two anchors `h13` to A13 and `h17s` to A17 are confirmed by the live measurement campaign.

Since the lowering code is shared, the per-family split is in two locations, namely an operation trait that declares a minimum family for native support and the hardware-abstraction blob.
This blob is a fixed-size per-target structure whose field values select the route that a shared lowering pattern takes.

## Operation floors: the minimum-family trait

[Table](#tbl:c35-floors) gives the four minimum-family floors and representative operations at each.

| Floor | Native on | Representative operations |
| --- | --- | --- |
| F0 | all 8 families | convolution, deconvolution, matmul, pooling, all elementwise, reshape, transpose, concat, sigmoid, tanh, relu, gelu, swish, quantize, dequantize |
| F2 (A13+) | A13 through A18 | softmax, layer-norm, instance-norm, batch-norm, all reductions, resize, scaled dot-product attention, `erf`, `exp2`, `rsqrt`, `sqrt`, tile, space-to-channel |
| F3 (A14+) | A14 through A18 | crop-resize, resample |
| F4 (A15+) | A15 through A18 | `sin`, `cos`, global arg-min and arg-max |

Table: The four minimum-family floors, the families each is native on, and representative operations at each floor. {#tbl:c35-floors}

The `MinimumFamily<N>` trait on each backend operation declares native operation support and is the operation-side member of the two capability gates that chapter 24 defines.
An operation is natively legal only inside a region whose family index is at least `N`.
Below that floor, the compiler decomposes the operation into a sequence of supported operations.
The floors are set by this trait and not by the dynamic-legality registration.
This is because `addDynamicallyLegalOp` wraps only the eight region operations and four texture-gated operations, whereas every backend operation has the `MinimumFamily<N>` impl.
The trait is on 88 compute operations, of which 52 are at F0, 31 at F2, two at F3, and three at F4.
For the M1 and M5, these operation floors are measured on physical silicon, whereas the M3, M4, and upper-tier figures are decompile-derived and predicted from the per-chip tables.

No operation in the decoded compute-op floor table has a floor above F4, so almost nothing is exclusive to `A16`, `A17`, or `A18`.
The upper-tier generations instead add Neural Engine cores.
The one exception is a small set of `MinimumFamily<N>` template instantiations at N=5, N=6, and N=7.
These include the fp8-bearing operations, which stay inert below H18 (chapter 36).
Softmax, layer-norm, all reductions, resize, and scaled dot-product attention have their floor at `A13` and thus run natively on the M1.

The two oldest families, `A11Legacy` and `A12`, have a more constrained instruction set with no native reshape, broadcast, or divide.
Reshape, squeeze, expand-dims, and broadcast all share `ConvertToReshape<Op, Family>` and `ConvertBroadcast<Family>`.
For A13 and above, these rewrites emit a plain native `anec::Reshape` or `anec::Broadcast`, whereas for the two legacy families reshape is lowered to `anec::Flatten`.
The compile aborts through `verifyCompatibilityWithFlatten` when the layout does not reduce to a pure flatten.
A squeeze or expand-dims on the two legacy families emits the string "cannot be lowered as Flatten on ANE".
A legacy-family broadcast asserts fp16 and selects its engine by axis.
A channel-group axis is broadcast as a matrix multiply by ones, and any other axis is broadcast as an elementwise add of zero.
A legacy-family divide matches only a constant fp16 divisor, whereas a non-constant or non-fp16 divisor produces a match failure.
The matched divide is lowered as a multiply by a reciprocal that is pre-rounded to fp16.
The floor-divide form is $\lfloor a \cdot \mathrm{f16}(1/b) \rfloor$.
The double rounding can give the wrong integer at a boundary, for example $\lfloor 6 \cdot \mathrm{f16}(1/3) \rfloor = \lfloor 1.999 \rfloor = 1$.
For A13 and above, divide is a native `anec::ElementwiseDiv` over arbitrary dynamic divisors.

## Same operation, a different kernel

The shared lowering emits different machine code or different numbers per chip in the five categories of [table](#tbl:c35-kernels), each of which is driven by a different per-chip parameter.

| Category | Divergence | Driven by |
| --- | --- | --- |
| width slice | M1 saturates at the Q.4 crop route, M5 stays in fp16 | patch-width clamps, width granule |
| resize | three strategies round differently by chip | texture-engine-present flag |
| matmul | lowers to a resident convolution, splits along height | per-family copy-cast and max-tensor-size thresholds |
| transpose | native within a height-width bound, else multi-pass | per-chip maximum height and width |
| strided convolution | factorizes stride into a sub-convolution sequence | per-chip allowed-factor list |

Table: The five categories where the shared lowering emits different machine code or different numbers per chip, with the per-chip parameter that drives each. {#tbl:c35-kernels}

In each category, the lowering pattern is byte-identical across families and the divergence is in the hardware-abstraction parameters or in the task-descriptor emitter.

The saturation of the width slice on the M1 is triggered by the family-independent `ZinSliceLayer::SliceNeedsCropMode`.
A slice with a nonzero offset on the height axis (axis 3) or the width axis (axis 4) is routed through crop mode to the transpose-engine crop direct-memory-access path `ZinTECropModeLayer`.
A slice with a begin of zero, or on an axis other than height and width, skips crop mode.
The height axis decompiles to the same route but was measured to be unaffected on silicon.
A channel or batch offset is also unaffected, so only the width offset triggers the saturation.
The conversion rewrites `ConvertSlice<Family>` and `ConvertStridedSlice<Family>` are byte-identical across all eight families.
The crop scale is still a float at the layer-configuration stage, where `Create` builds `1.0/(extent - 1)`.
The multiply by sixteen appears only when that geometry is written into the task descriptor.
The patch width is a four-bit field that `SetPatchWidth` writes with the instruction `bfxil w9, w8, #0, #4`.
The choice between fixed point and fp16 is made by `IsFormatDMAConvertibleToFP16` and `L2Allocate::ConvertFmt` and is keyed to the format, not to the chip.
For the M1, the compiler sends that copy through a fixed-point storage format with four fractional bits, which implies a multiply by sixteen.
The stored value is sixteen times the source and the storage clamps at the fp16 maximum.
Any source magnitude thus overflows to $\pm\infty$ above the exact threshold

$$V_{\max} = \frac{65504}{16} = 4094$$

The width granule and the clamps are read by `ZinMirL2Config::CalculateDMASrcBufferSizeAndStrides`, which takes a `ZinIrHalParameters const&`.
This function uses `HAL+0x1c0` both as a divisor that recovers an element count and as a multiplier on the final byte stride.
The patch-width clamps at `HAL+0x3f8`, `HAL+0x400`, and `HAL+0x410` are read through `ComputeMaxPatchWidth`, which returns a `CeilLog2(width)` bounded by those clamps.
A sixteen-wide granule has a base-two logarithm of four, which gives the left shift by four that is the multiply by sixteen.
For the M5, the route avoids the fixed-point format and the slice stays in plain fp16, so the slice that saturates on the M1 is unaffected on the M5.
Both chips use the same lowering template and differ in the route and format selection at the descriptor and hardware-abstraction layer.
This selection is driven by the patch-width clamps and the width granule of the per-chip blob.
The saturating path is present on every patch-capable descriptor generation, including the A17 generation, so the M1-versus-M5 difference is the route and format selection upstream.
As a result, any height-width-axis slice with a nonzero offset whose fp16-convertible source can exceed 4094 is hazardous on the whole patch-capable generation set, unless the route is known to avoid crop mode.

The remaining four categories are decompositions gated by the hardware-abstraction blob and not by the family enum.
Resize is family-uniform at the conversion level and diverges in `ZinResizeLayerUtils`, where `DecomposeResize` branches on the texture-engine-present flag at `HAL[0x81d]`.
If the texture engine is absent and the no-texture decomposition fails, the compiler asserts "failed to map resize layer on this arch".
The no-texture decomposition chooses between a deconvolution upsample and a transpose-plus-convolution sequence.
The choice is made through `QualifiesforUpsampleDecomposition`, which is gated on the one-by-one fast-path flag at `HAL[0x812]`, and through `GetMaxSmallKernelWidth`.
The three strategies round differently, so resize results differ by chip.
Matmul is lowered to a resident convolution through `LowerNEMatMulToNEConv` when the right-hand weight bytes meet the per-family copy-cast threshold at `HAL[0x1b8]`.
`SliceMatMulAlongHeight` splits the operation by the per-family maximum tensor size.
Transpose runs natively only when `IsValidNETransposeConfiguration` passes the maximum height and width at `HAL+0x468` and `HAL+0x470` and the divisibility checks.
Otherwise, transpose is decomposed into multiple passes on the more constrained families.
For a convolution with a large stride, `DecomposeConvWithLargeStride` factorizes the stride using the per-family allowed-factor list at `HAL[0x730]` through `HAL[0x750]`, with at most two factors per axis.
One convolution thus becomes a different sub-convolution sequence per chip.

## What the M1 blocks and which chip enables it

[Table](#tbl:c35-blocks) lists the operations and behaviors that the M1 blocks and the later family that enables each.

| Operation or behavior | M1 / H13 | Enabling family | Cause |
| --- | --- | --- | --- |
| `sin`, `cos` native | decomposed | A15 (M3+) | F4 trig floor; M1 uses a polynomial decomposition |
| crop-resize, resample, affine, height-width gather | decomposed | A14 (M2+) | texture engine absent (HAL flag `0x81d`) |
| top-k, sort, dynamic-slice | rejected at code generation | A14 (M2+) | rank and sort bridge; passes the validator, fails lowering |
| dropout, random | unavailable | A15 (M3+) | random-number block off (HAL `0x4a9`) |
| global arg-min, arg-max | decomposed | A15 (M3+) | HAL `0x4f2` |
| reduce-then-square fusion | unfused form emitted | A14 (M2+) | a fusion, not a capability; result within one unit in the last place |
| width slice with offset over 4094 | saturates to `±inf` | A15 (M3+) | M1 routes through the Q.4 crop direct-memory-access; A14 saturates too, the clean route arrives on A15+ |
| int8-affine weight streaming | folds to fp16 | A14 (M2+) | streaming gate off on `A13`; the M1 streams int4-LUT and sparse only, the M2 adds int8 |
| blockwise weight streaming | folds to fp16 | A15 (M3+) | folds on `A13` and `A14`; broad streaming arrives on A15 |

Table: The operations and behaviors that the M1 blocks, the first Apple family that enables each, and the cause, with the mapping of family to silicon as given in chapter 34. {#tbl:c35-blocks}

Some operations have no native form on any family, including `tan`, `asin`, `acos`, `atan2`, `sinh`, `cosh`, `atanh`, `asinh`, `acosh`, the logical and-or-xor, the recurrent cells, scatter, one-hot, non-zero, `mod`, band-part, and reverse-sequence.
They are decomposed on the host or in the graph on every chip and are thus not a per-family difference.
Across chips, the slice saturation is the only difference that turns a finite value into an infinity.
The wide accumulator and the reduction route are uniform across families and are not a block.

## Kernel-data path: per-core replication against shared kernel memory

The weight layout is produced by one of two code-generation functions, which the kernel-memory register-select byte at `HAL[0x48f]` selects.
`ZinMirBuildNEKernelData` is the per-core replicated function.
For the M1, this function builds the kernel coefficients per Neural-Engine core and walks them with the per-core byte stride that `CalculateNEOffsetJump` computes.
These coefficients must fit the 64 KB kernel-memory cap.
`ZinMirBuildNEKernelDataSharedKmem` is the shared function for A14 and above and loops over core groups.
The shared function is selected by the register-select byte and the `ExceedKmemSizeLimit` logic of [listing](#lst:c35-kmem).

```c
off = (useShared && HAL[0x48f]) ? 0x210 : 0x200
```

Listing: The kernel-memory offset selection between the shared 16 MB path and the 64 KB per-core path. {#lst:c35-kmem}

For the M1, the register-select byte at `HAL[0x48f]` is set, but the extended-kernel-memory-mode scalar at `0x288` reads zero on every target in this compiler.
The shared 16 MB path at offset `0x210` is thus taken only when an operation explicitly requests shared kernel memory and the chip enables it.
Otherwise, the M1 uses the 64 KB cap at offset `0x200` and tiles.
The A14 and later chips route the large kernels through the shared builder instead of replicating them per core.
This routing is the kernel-memory architecture difference between the M1 and the later families.

## Task-descriptor layer: per-generation field offsets

Below the family enum is the descriptor emitter `ZinAneTd<Nu>`, which is instantiated for the generations $\{1, 4, 5, 6, 7, 8, 10, 11, 17, 19, 20\}$.
The generation number in `ZinAneTd<Nu>` is an internal architecture value of the compiler and is neither the chip generation nor the H-number.
The same value numbers the descriptor struct `ZinAneTdHw_vN`, the serializer `FillTextSection<N>`, and the accessors `ZinGetRegisterProgramming<Nu>`.
The compiler reads the cpusubtype of the target from `ZinTdCodegenParams[0x38]`, and `ZinCpuSubtypeToArchValue` maps it to the architecture value through the 21-entry archTable of [table](#tbl:c35-archtable).
The architecture value, which is 1 for a cpusubtype above 20, selects the serializer `FillTextSection<arch>`.

| cpusubtype | Architecture value | Target |
| --- | --- | --- |
| 0 | 5 | |
| 1 | 5 | H11 |
| 2 | 4 | |
| 3 | 6 | H12 |
| 4 | 7 | H13 (M1 Pro) |
| 5 | 11 | H14 |
| 6 | 8 | H15 |
| 7 | 17 | H16 |
| 8 | 10 | |
| 9 | 19 | H17s (M5 Pro) |
| 10 | 20 | H18 |
| 11 | 24 | |
| 12 | 31 | |
| 13 | 1 | |
| 14 | 36 | |
| 15 | 1 | |
| 16 | 28 | |
| 17 | 26 | |
| 18 | 1 | |
| 19 | 1 | |
| 20 | 1 | |

Table: The archTable from cpusubtype to architecture value, with the H13 and H17s targets measured and the others decompile-derived from the target-string parser. {#tbl:c35-archtable}

The archTable is decompile-derived, read from the compiler binary, and is byte-identical in compilers v10.205.4 and v10.305.1.
The cpusubtype of the H13 and H17s rows is also measured, since the container headers of programs compiled on an M1 Pro and an M5 Pro have cpusubtype 4 and 9, respectively.
For H13, the architecture value is measured as well, since a live capture of the M1 Pro compile shows `FillTextSection<7u>` as the serializer that runs.
The H17s serializer has not been captured live, so the architecture value 19 of the M5 Pro follows from its measured cpusubtype and the decompile-derived table.

Only the generations $\{7, 8, 10, 11, 17, 19, 20\}$ have the patch-width path, whereas the legacy generations $\{1, 4, 5, 6\}$ use `HandleCcdmaLayer` with no patch settings.
The same logical field is at a different byte offset in each generation, so a field written at the wrong offset for the target corrupts an unrelated descriptor word.
[Table](#tbl:c35-descoffset) gives the patch-width offset per generation.

| Descriptor generation | Family | Patch-width offset |
| --- | --- | --- |
| 7 | H13 (A13, M1 Pro) | `desc+0x200` |
| 8 | H15 (A15) | `desc+0x224` |
| 10 | cpusubtype 8, non-h-series | `desc+0x12c` |
| 11 | H14 (A14) | `desc+0x21c` |
| 17 | H16 (A16) | `desc+0x23c` |
| 19 | H17s (A17, M5 Pro, cpusubtype 9) | `desc+0x248` |
| 20 | H18 | `desc+0x26c` |

Table: The patch-width descriptor offset per task-descriptor generation. {#tbl:c35-descoffset}

The M5 Pro is generation 19, so its patch width is at `desc+0x248`.
Generation 20, which has the patch width at `desc+0x26c`, is the H18 (cpusubtype-10) target and not the M5 Pro.
Chapter 37 gives the H13 `__text` layout and chapter 38 gives the H17s program.
The primary and secondary source direct-memory-access fields and the result direct-memory-access field also have per-generation offsets.

This layer has a single compiler defect.
`SetPatchSettings<7u>` targets `ZinAneTd<7u>` on every setter except the last.
The last setter calls `ZinAneTd<8u>::SetTileOverlapPadReflect` on a generation-7 pointer and thus writes the reflect flag at the generation-8 offset.
As a result, a shipping target that uses generation 7 has its tile-overlap-pad-reflect bit in the wrong word.

## Hardware-abstraction parameter field map

`ZinIrHalParameters` is a 0x348-byte per-chip blob that is copied by a 0x348-byte copy constructor.
[Table](#tbl:c35-halmap) gives the fields that the shared lowering reads for the per-chip route, format, and limit selection.

| Offset | Meaning |
| --- | --- |
| `0x1b8` | matmul right-hand copy-cast byte threshold |
| `0x1c0` | large-stride-conv enable and direct-memory-access width granule |
| `0x328` | conv stride and unicast input-channel limit |
| `0x30`, `0x38`, `0x48`, `0x50` | maximum small and large kernel width by tensor format |
| `0x88`, `0x90`, `0x98`, `0x138` through `0x1a8` | maximum spatial and per-dimension tensor sizes |
| `0x468`, `0x470` | maximum transpose height and width |
| `0x730` through `0x750` | allowed kernel-width and stride factor list |
| `0x812` | one-by-one input upsample fast-path flag |
| `0x81d` | resize and texture-engine-present flag |
| `0x3f8`, `0x400`, `0x410` | patch-width clamps for max-pool, floor, and non-pool |
| `0x228`, `0x238`, `0x240`, `0x248` | cost-model frequency, cycles, and core count |

Table: The fields of the 0x348-byte hardware-abstraction parameter blob and the route each drives. {#tbl:c35-halmap}

The numeric values at these offsets are in a constant data section and are selected by a packed selector that the target constructors pass.
`H13` and `H17s` pass the identical selector, so both share a base hardware-abstraction descriptor and differ only in the literals.
This chapter establishes the offsets, the consumers, and the mechanism and defers the per-target literals.

## Per-family cost model

`getDeviceInfo` fills a device-information struct from the family enum and the operation size.
The function writes a constant `0.0008` at offset `0x30`, a size-scaled pair at offsets `0x14` and `0x18`, and a bandwidth clamp at offset `0x20`.
A setup-latency and throughput pair is written at offsets `0x8` and `0xc` from a data block.
The dispatch reads family 5 and 6 as the A16 and A17 tier, family 4 as the M1, and family 3 as A12.
The size is bucketed at thresholds of 6, 10, 20, and 40.
The bandwidth-clamp sequence and the setup ramp are both keyed to the family ([table](#tbl:c35-costmodel)).

| Family | Bandwidth clamp sequence by size bucket | Setup ramp |
| --- | --- | --- |
| A12 | 50, 100, 200, 400, 800 | 1.84 to 14.72 |
| A13, M1 | 50, 100, 200, 400, 800 | 1.84 to 7.36 |
| A16, A17, M5 | 62.5, 125, 250, 500 | 1.84 to 7.36 |
| default (A11, A14, A15) | 34.1, 68.2, and on | 1.84 to 13.57 |

Table: The bandwidth-clamp sequence and setup ramp per family in the analytic cost model. {#tbl:c35-costmodel}

The M5 is modeled with a higher per-bucket throughput, but its clamp ceiling is 500 whereas the M1 and A12 ceiling is 800.

## A15 codegen branch

The A15 family is a separate code-generation tier and not a relabel of A14, as three independent locations in the compiler show.
The statements of this section are decode-derived from the static compiler image and are not measured on A15 silicon.

`getDeviceInfo` has a dedicated `anec::A15` branch.
The dispatch range-tests the family value and special-cases `A14` and `A15` separately.
The `A15` arm thus fills the device-information struct from a separate cost-table block and uses neither the A14 arm nor the shared default.
These distinct cost-model constants are the data-side proof that A15 is a distinct capability tier.

The operation legality is consistent with a distinct tier.
Forty-five `MinimumFamily<N>` template instantiations have the A15-and-above floor F4 and twenty-nine have the A14 floor, so A15 adds an operation set over A14.
The distinct compute operations at the F4 floor are `sin`, `cos`, and the global arg-reductions.

Beyond the H15 constructors in the chapter 34 census, the compiler recognizes target strings for a wider H15 die family, namely `h15g`, `h15m`, `h15p`, `h15s`, `h15c`, and `h15d`.
The `h15m` suffix is an extra M-class target that the h13 and h14 families do not list.
A15 is also the only tier whose per-chip interchange-format table accepts YUV420 image input, since the surrounding families drop this 4CC route.
The A15 cost-table constants and the YUV420 acceptance are decoded from the compiler.
The numeric behavior of the A15 operation set, such as any accumulator or rounding change relative to A13 and A14, requires an A15-silicon measurement that this guide does not have.

## Named validity gate

Only the M1 family has a named per-family validity gate.
The gather gate `IsValidForH13` applies an axis-pattern check and asserts that the gather-axes size is 3, that the data batch and depth are 1, and that the index channel is 3 with width and depth 1.
`IsValidForH13GatherNCH` enforces the channel-height-width-layout gather restriction.
The other families have no equivalent named gate and are gated numerically through the hardware-abstraction clamps.
The compression gate `IsValidForCompression` is also hardware-abstraction-driven and applies the universal rule that only kernels of at least eight bits are compressible.

## Cross-compiled across the family

The per-generation versioning that chapter 23 reads from the descriptor accessors can be observed directly in the emitted program.
The compiler is one binary that lowers for any target from any machine, so the target is a command-line flag.
A single `ANECompile` build, here `9.509.0`, lowers the same network for `h13` through `h17` while only the `-t` target varies.
A diff across those programs isolates the per-generation divergence from the compiler version and the operating-system version, both of which confound a diff across physical machines.
We lower one convolution and one matmul for the five base M-series targets, `h13` through `h17`, and [table](#tbl:c35-crossgen) gives the comparison.

| Target | Silicon | cpusubtype `+0x08` | Convolution op-config word | Aperture base-record stride |
| --- | --- | --- | --- | --- |
| `h13` | A13, M1 base | `0x04` | `0x5042a063` | 8 bytes |
| `h14` | A14, M2 base | `0x05` | `0x5042a0c3` | 16 bytes |
| `h15` | A15, M3 base | `0x06` | `0x5042a0c3` | 16 bytes |
| `h16` | A16, M4 base | `0x07` | `0x5042a0c3` | 16 bytes |
| `h17` | A17, M5 base | `0x09` | `0x5042a0c3` | 16 bytes |

Table: One convolution and one matmul cross-compiled for the five base M-series targets from a single machine and compiler, with the per-generation fields read from the emitted container. {#tbl:c35-crossgen}

The cpusubtype is at header offset `0x08`, and chapter 23 reads it as the codegen revision `0x4` on the M1.
Its value increases once per generation across the family and is `0x04`, `0x05`, `0x06`, `0x07`, and `0x09`.
The M5 base skips `0x08` and the A19 target `h18` continues to `0x0a`.
This cpusubtype is the index into the archTable of [table](#tbl:c35-archtable).
The convolution op-config word that chapter 23 decodes as the version-7 value `0x5042a063` is unchanged on the M1 and is `0x5042a0c3` on the M2 and every later base target.
The high half-word `0x5042` is stable, as chapter 23 states, whereas the low byte has a generation component and is `0x63` on the version-7 image and `0xc3` from the A14 image on.
The version-7 op-config words in the `0x5000a0..` range, `0x5000a021` and `0x5000a421`, appear only in the M1 image and are absent from the M2 image onward.
This absence is the version bump that chapter 23 describes.

The addressing aperture and the descriptor prologue are the same for all five targets.
The aperture virtual addresses, which are the input `0x30004000` followed by `0x30008000`, `0x3000c000`, and `0x30010000`, are byte-identical across the targets, as is the descriptor header through its first `0x300` bytes.
The register program below them differs in its relocation records, which contain the aperture base addresses.
These records are packed at an 8-byte stride on the M1 and at a 16-byte stride from the M2 on.
This stride change is an instance of the rule that the byte offsets and field widths change between versions (chapter 23) and of the per-generation descriptor offsets of [table](#tbl:c35-descoffset).
Both operations have the same stride change at the same boundary.

The largest single change is from the M1 to the M2, that is, from the version-7 descriptor to the A14 descriptor.
The op-config word, the relocation stride, and the version-7 config words all change at this step.
The M2 through the M5 share the op-config word and the stride and differ mainly in the cpusubtype stamp and the kernel-section size.
The convolution image is 64 KB on the M1 through the M3 and 96 KB on the M4 and M5.
Chapter 34 observes that the operation surface stops expanding at A15 while the upper tiers add cores.
The program format behaves similarly, since it is largely settled after A14 and the later changes are incremental.
This comparison uses the program that the compiler emits for each target, as read from the cross-compiled container, and not an on-silicon run on the M2, M3, and M4, which this guide does not have.
The actual byte stream thus confirms the decompile-derived per-generation versioning of chapter 23.
The M1 and M5 endpoints are also confirmed on silicon.

## Apple documents

Per-family code generation has no public counterpart and is reported in this chapter as reverse-engineered across the target set.
The public conversion tools document the frontend operation set, the palettization, quantization, and pruning passes that produce a model, and the compute-unit selector that requests the engine [AppleCoreMLTools].
They do not document the family enum, the minimum-family operation trait, or the per-chip hardware-abstraction parameters.
The route and format selection that makes one slice saturate on the M1 and run clean on the M5 is also undocumented.
