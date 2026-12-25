# 36. Predicted upper tier

> The compiler contains two datapaths above the M5 that no part measured here can run.
> The first is an fp8 weight and activation format, and the second is a multi-die collective communication layer.
> Both are present as decoded structure and are gated off on every family this guide reached.
> They are thus stated as predicted, not measured.
> The fp8 gate is the capability byte at offset `0x52d`, which is set on H18 alone.
> For all 28 targets, the collective-enable byte at offset `0x48b` reads zero.

## 64-core ceiling

The largest die measured in this guide is the 16-core H17s, whereas the line ends at the 64-core H17d.
No 64-core part was available to measure, so the statements in this section are a compiler decode.
For the 64-core case, the decode shows that nothing is family-gated beyond the core count.
The core count is the runtime parameter `ne_core_count`, which is read from the hardware-abstraction blob and is not a hard-coded per-family constant.
`getDeviceInfo` takes this count as its second argument and buckets it by the thresholds 7, 10, 20, and 40.
These thresholds separate the four die sizes 8, 16, 32, and 64 of the `g`, `s`, `c`, and `d` target suffixes.
Several device-information fields are then scaled linearly with the count.
The top bucket of the A14-and-above branch stores the 800-unit peak.
Thus, the compiler emits a 64-core-scaled cost model for H17d from the count of 64 alone.
This geometry is decoded, whereas the realized 64-core throughput requires an on-silicon measurement.

The two datapaths above the M5 are the fp8 weight format and the multi-die collective layer ([table](#tbl:c36-overview)).

| field | E4M3 | E5M2 | collective layer |
| --- | --- | --- | --- |
| sign bits | 1 | 1 | not applicable |
| exponent bits | 4 | 5 | not applicable |
| mantissa bits | 3 | 2 | not applicable |
| exponent bias | 7 | 15 | not applicable |
| max finite magnitude | 448 | 57344 | not applicable |
| role | gated weight and activation | fp16 conversion | mesh reduce, gather, slice |
| family gate | `0x52d` set on H18 only | folds to fp16 broadly | `0x48b` zero on all 28 |
| register encoding | present from A17 encoder | output slot on modern encoders | every setter a stub |
| state on M5 | off | conversion available | inert |

Table: Decoded fields, gates, and M5 state of the two fp8 formats and the collective layer. {#tbl:c36-overview}

## fp8 datapath

The compiler has two eight-bit floating-point formats with different roles.
Both are members of the internal `ZinTensorFormat` enumeration, which is used for code generation and direct memory access.
This enumeration is separate from the serialization data-type enumeration that the operation attributes use.
The serialization enumeration has codes 0 through 10, with fp16 at 3, fp32 at 4, and int8 at 2, and has no fp8 codepoint.
The fp8 formats are instead recovered from the byte-size map `_ZinTensorFormatGetSizeInBytes` ([table](#tbl:c36-tensorfmt)).

| `ZinTensorFormat` code | Format | Bytes |
| --- | --- | --- |
| 1 | int8 | 1 |
| 2 | uint8 | 1 |
| 3 | fp16 | 2 |
| `0xb` (11) | fp32 | 4 |
| `0xc` (12) | E4M3 | 1 |
| `0xd` (13) | E5M2 | 1 |
| `0xe` (14) | two-byte live-input format | 2 |
| `0x10` (16) | int4 | under 1 |

Table: The fp8 codepoints in the internal tensor-format enumeration and the integer and half-precision codepoints that bound them. {#tbl:c36-tensorfmt}

The compiler has the full set of fp8 variant types as C++ symbols, alongside the finite-and-NaN and unsigned-zero variant type classes.
The symbols `e4m3_t` and `e5m2_t` have 1273 and 176 references, respectively.
The $\pm 448$ saturation bound and the NaN-only special case in `ZinE4M3Expand` prove that the shipping format is the E4M3FN variant.
`ZinPadLayer::ValidateBackgroundPaddingValue` enforces this bound with the string "in [%u, %u] for e4m3 format".

E4M3 is the gated weight and activation format.
A normal value is decoded from a sign bit, a four-bit exponent, and a three-bit mantissa as

$$x = (-1)^s \, 2^{e - 7} \left(1 + \frac{m}{2^3}\right)$$

where the exponent bias is $7$ and the maximum finite magnitude is $448$.
The shipping E4M3FN variant is the finite-and-NaN form, in which there is no infinity and the all-ones exponent with a full mantissa encodes NaN.
A value past $\pm 448$ is either mapped to NaN or clamped to the maximum normal.
A one-bit mode per direct-memory-access source selects this overflow behavior, where $0$ selects NaN and $1$ selects saturate.
A narrowing cast thus writes the bit pattern $\mathtt{0x7e}$ for the saturated maximum or $\mathtt{0x7f}$ for NaN.
Due to the narrower exponent and the $\pm 448$ ceiling, the representable range is smaller than that of half precision.

E5M2 is the conversion format.
A value is decoded as

$$x = (-1)^s \, 2^{e - 15} \left(1 + \frac{m}{2^2}\right)$$

with five exponent bits, a two-bit mantissa, and the same exponent bias of $15$ as half precision.
Due to this shared exponent, an E5M2 value is the high byte of an fp16 value.
E5M2 folds to fp16 by a direct-memory-access conversion and is thus broadly available wherever that conversion exists.
The upscaler layer also accepts E5M2 as input.

The two formats differ in their conversion functions.
`ZinE5M2ToF16` converts to fp16 by a left shift of eight bits, which makes the E5M2 value the literal high byte.
The inverse, `ZinF16ToE5M2`, takes the top byte with round-to-nearest and an infinity clamp at `0x7c00`.
For E4M3, in contrast, `ZinE4M3Expand` decodes the sign at bit 7, the four-bit exponent at bits 6 through 3, and the three-bit mantissa at bits 2 through 0, and it handles the subnormal and NaN encodings.
`ZinF32ToE4M3` narrows the value and selects the overflow byte, which is `0x7e` for the saturated maximum and `0x7f` for NaN.
The fold predicate `IsFormatDMAConvertibleToFP16` returns `(fmt < 0xe) & (0x2ff0 >> fmt)`.
The mask `0x2ff0` includes code 13 and excludes code 12, so E5M2 folds by direct-memory-access conversion and E4M3 cannot.
At the binary level, this predicate is the reason that E4M3 requires the gated native datapath.

The family gate is a single hardware-abstraction-layer capability byte at offset `0x52d`.
This byte is the E4M3 direct-memory-access and kernel-format capability and is clear for the M1 generation, the M5 generation, and the intermediate families.
Of the twenty-eight compiler targets, it reads set for the H18 family alone.
The master per-format direct-memory-access validity function `CheckValidDMAFormat` takes the four capability bytes `HAL[0x52c]`, `HAL[0x52d]`, `HAL[0x52e]`, and `HAL[0x685]`.
The function validates fp32 with `0x52c`, E4M3 with `0x52d`, E5M2 with `0x52e`, and the two-byte live formats with `0x685`.
Every code below `0xb` is always valid.
Three operation-semantics sites check the byte again and abort with "E4M3 is not supported on this architecture".
These sites are the dequantize validator at line 129078, the quantize validator at line 227466, and a third semantics validator at line 3407368.

The M1 generation also has a compile-time limit that is stricter than this runtime gate.
The M1 task-descriptor encoder packs the source element format into a two-bit field, which stores only the integer and half-precision codes and has no bit space for the E4M3 codepoint.
Thus, an fp8 input to the M1 encoder aborts the compile instead of refusing the operation at runtime.
The encoder that has the E4M3 codepoint widens this field to three bits and adds a distinct output slot.
This wider encoder is present from the A17 generation onward, even though the runtime capability at `0x52d` is set only for H18.

The operation-side gate, which is decoded from the compiler and not measured on an H18 part, matches the encoder.
The `MinimumFamily<N>` trait, which chapter 35 reads as the operation-legality floor, has a high-N set of a few operations at N=5, N=6, and N=7.
The fp8-bearing operations are in this high-N set, whose values are the A16, A17, and A18 floors.
The fp8 converters and the quant-unit storage are compiled into the one byte-identical image, so an fp8 operation parses and type-checks on any target.
Native execution requires both the high-N family floor and the `0x52d` capability byte, so the datapath is present yet inert below H18.

[Table](#tbl:c36-fmtreg) lists the task-descriptor format-register differences between the M1 and H18 encoders.
For the generation-5 descriptor, `SetCommonInFmt` writes a two-bit field at `this+0x48` that admits only int8, uint8, and fp16; the generation-7 descriptor that the M1 builds writes the same field at `this+0x1dc`.
For the code `0xc`, this setter aborts with "Error: Invalid Common InFmt E4M3".
The A17 generation builds the generation-20 descriptor, which packs all three format fields into a 32-bit word at `this+0x228` and widens each lane to three bits.
For E4M3, `SetCommonInFmt` writes the source-one code 4 at bits 2 through 0 and `SetCommonSrc2InFmt` writes the source-two code `0x20` at bits 5 through 3.
`SetCommonOutFmt` writes a distinct output slot `0x100` at bits 8 through 6.

| Field | M1 generation-5 at `this+0x48` | H18 generation-20 at `this+0x228` |
| --- | --- | --- |
| source-one format | two-bit lane, int8, uint8, fp16 only | three-bit lane, plus E4M3 as 4 |
| source-two format | folded into the two-bit space, no distinct E4M3 code | three-bit lane, E4M3 as `0x20` |
| output format | two-bit lane, E5M2 reuses the fp16 slot `0x20` | three-bit lane, E4M3 as `0x100` |
| E4M3 codepoint | absent, a compile-time assert | present as 4, `0x20`, `0x100` |
| E4M3 overflow register | stub assert on the generation-8 setter | `this+0x2fc` and `this+0x300`, bit 24 |

Table: The task-descriptor format-register differences across the upper-tier generations. {#tbl:c36-fmtreg}

For the generation-20 encoder, the overflow mode is a per-source register field.
`SetTileDmaSrc1E4M3Overflow` writes bit 24 of `this+0x2fc` and `SetTileDmaSrc2E4M3Overflow` writes bit 24 of `this+0x300`, where 1 selects saturate and 0 selects NaN.
For the older encoders, the same setter is a stub that asserts "E4M3Overflow is not supported" only when the overflow option is engaged.

In the multiply array, fp8 is an input width and not an accumulator width.
An E4M3 weight is expanded to fp16 at the input of the multiply.
The products are accumulated in the same wide register that every family uses, and the output port rounds the result to fp16.
No fp8 accumulator type, register field, or symbol exists in the compiler.
The generation-20 format word encodes only the source-one, source-two, and output element formats and has no accumulator-format field.
E4M3 is a native kernel format with code 6 in the kernel-format set that `ZinSetFormat` admits through the mask `0x3b`.
This set also contains int8, uint8, fp16, and fp32 and does not contain E5M2.
E5M2 is thus a conversion and upscaler-input format and not a kernel format.

The E4M3 throughput is set by the same double-rate mode that int8 uses, which is gated by `ZinDoubleMacMode::CanUseDoubleMacModeBasedOnFormats`.
A one-byte activation and a one-byte kernel of the same numeric class are eligible for the double-multiply mode.
The eligibility condition is that the exclusive-or of the activation-float and kernel-float bits is zero, which holds only when the two bits agree.
An E4M3 activation and an E4M3 kernel are both one-byte and both float.
This pair thus runs at twice the per-element rate into the fp16 accumulator, whereas a mixed int8-against-E4M3 pair is not eligible.

E4M3 is symmetric-only with the zero point forced to zero, which is the same constraint that the M1 has for int8.
The quantize and dequantize validators reject a zero point with "Zero point is not supported for quant with E4M3 output format", and the same rule applies to the palette layer.
E4M3 weights are streamed as a palette through `ZinIrWeight::DePalettizeWeightData<e4m3_t>`.
This palette is a codebook of E4M3 values indexed by a packed stream at bit-widths 1, 2, 3, 4, 6, and 8.
The int4, int8, and fp16 palettes use the identical code under template specialization.
The E4M3 palette is dequantized as scale times E4M3 with no zero point.

## Multi-die collective layer

Each collective operation in the multi-die dialect has a backend operation class and a unit-type code ([table](#tbl:c36-collops)).

| silc mnemonic | C++ operation class | role | unit-type code |
| --- | --- | --- | --- |
| `silc.all_reduce` | `SilcAllReduceOp` | reduce a tensor in place across a mesh axis | 78 |
| `silc.all_gather` | `SilcAllGatherOp` | concatenate shards into a replicated tensor | 76 |
| `silc.all_slice` | `SilcAllSliceOp` | scatter a replicated tensor into shards | 75 |
| `silc.mesh` | `SilcMeshOp` | declare the device mesh | none |
| `silc.call` | `SilcCallOp` | per-die single-program call | 79 |

Table: The collective operations of the multi-die dialect, their backend operation classes, and the unit-type code of each. {#tbl:c36-collops}

The collective layer is a cross-die data path and differs from the independent per-job steering that a multi-die part otherwise performs.
The kernel load-balancer steers whole independent submissions to the least-busy engine die and never exchanges tensor data between dies.
The driver supports up to four dies.
The M1 and the M1 Max each register a single engine die, so this steering is active only for a multi-die part such as the Ultra.
The compiler's collective instead splits one tensor across dies and exchanges partials.
The mesh is passed through the compiler as an `optional<ZinIrDeviceMesh>`, which `GetAndValidateSpmdDeviceMesh` and `ZinParseDeviceMeshAttributes` build.
Thus, a program compiled with a device-mesh attribute is given a real all-reduce, all-gather, or all-slice across the mesh.
The cross-die move is the `HandleCcdmaLayer` direct-memory-access primitive described below.
`ValidateMeshAxesInTensorFamily` is the family gate that determines whether a given die admits the mesh.
This contrast is decode-derived.
Whether a two-die Ultra in any reached family accepts the mesh path requires a multi-die measurement, which this guide does not have.

The collective layer is a distinct intermediate-language dialect, `mlir::silc`, whose closed operation set is the three collectives above over a device mesh, the mesh declaration, and the per-die call.
The operation-class list contains exactly these operations and has no reduce-scatter and no broadcast.
The all-slice operation takes the place of the scatter.
The collective operations have the attributes `mesh`, `mesh_axes`, `sharding`, the `members` membership list, and `reduce_op`.

The reduction kind is an enumerated attribute that is decoded token by token from the packed-string compare in `symbolizeReductionKind` ([table](#tbl:c36-redkind)).

| Token | Integer |
| --- | --- |
| `sum` | 1 |
| `max` | 2 |
| `min` | 3 |
| `product` | 4 |
| `mean` | 5 |
| miss | 0, invalid |

Table: The reduction-kind enumeration of the all-reduce reduce-operation attribute. {#tbl:c36-redkind}

The mesh is an N-dimensional grid of dies by engines-per-die.
`ZinIrDeviceMesh` stores the mesh as a vector of per-axis extents and exposes the die count, total engine count, and engines-per-die count.
A device identifier is mapped to a mesh coordinate and an engine index by a mixed-radix split at the die axis.
`ZinSPMDUtils::AneIndexFromDeviceId` computes this split as

$$\mathrm{ane} = \sum_{i \ge d} \mathrm{id}[i] \prod_{j > i,\, j \ge d} \mathrm{ext}[j] \; + \; \left( \sum_{i < d} \mathrm{id}[i] \prod_{j < i} \mathrm{ext}[j] \right) \cdot \mathrm{anesPerDie}$$

where $d$ is the die-axis split index.
The axes above the die axis fold into the within-die engine offset, whereas the axes below fold into the die index, which is multiplied by engines-per-die.
The inverse decode is `DeviceIdFromAneIndex`.
`ZinEngineLayer::RunsOnDeviceId` determines whether a layer runs on a die.
A layer that is not assigned to the single-program path runs on all dies.
Otherwise, the layer is emitted on a die only when the engine index for that die is a key in the layer's engine-set map.
The `members` attribute thus becomes a per-die emit decision.

A sharding attribute maps each tensor axis to a mesh axis and splits that axis into one shard per device along the axis.
The split requires even divisibility, which is enforced with the strings "Input tensor dimension must be divisible by the number of shards along the tensor dimension" and "Kernel dimension must be divisible by number of shards".
The compiler rejects sharding the same mesh dimension twice and allows a replicated section only on a multi-die network.

The reduce-across-the-mesh operation is lowered to a collective direct-memory-access that contains a hardware atomic read-modify-write.
The reduction is performed in memory as the direct-memory-access writes into a shared buffer.
Thus, the operation requires in-memory-reduction support, which the single-die families lack.
The reduction-to-atomic map is decoded from the `ZinIrReductionTypeToZinAtomicOpType` switch ([table](#tbl:c36-atomic)).

| Reduction type | Atomic-op register value |
| --- | --- |
| 1 | 4 |
| 2 | 3 |
| 4 | 1 |
| 5 | 2 |
| 8 | 5 |
| 9 | 6 |
| 10 | 7 |
| 3, 6, 7, 11 | assert, no hardware atomic |
| other | 0 |

Table: The reduction-type-to-atomic-operation register map for the all-reduce collective, including the rejected reductions that have no hardware atomic. {#tbl:c36-atomic}

The atomic configuration is packed as `(atomicOp & 0xff) | (atomicDataType << 8)`.
The input to the collective must be supplied through a bypass pass-through, which is asserted by "Input to inter-die AllReduce should be NEBypass".
The all-reduce lowering also asserts "AllReduce is currently not supported for architectures that do not support in-memory reductions".

`HandleCcdmaLayer<Nu>` programs the collective direct-memory-access into the task descriptor and is instantiated for the generations $\{1, 4, 5, 6, 7, 8, 10, 11, 17, 19, 20\}$.
Each instantiation checks the collective-enable gate and the per-die predicate before it calls the setters in a fixed order.
The order is the source mode, the counter mode, the data size, five shape words, four destination strides, the destination base address, the optional constant, four source strides, the source base address, the wait-event address from the mesh symbol, the counter address, the atomic data type, the atomic operation, the counter amount, and the wait-event value.
All base addresses are emitted through `ZinSPMDUtils::GetSymbolOffsetToBaseAddr`.
This extended-addressing path requires the cross-die address-reach byte.

The collective layer is decoded but inert in the compiler that this guide reads.
Every collective direct-memory-access register setter is a stub that asserts "CCDMA is not supported for this arch".
The setters are stubs in every task-descriptor generation present, including generation 20 for the would-be Ultra path.
The body calls the full setter sequence, but the setters abort.
For all twenty-eight targets, including the M-class and Ultra-reference targets, the collective-enable capability byte at offset `0x48b` reads zero.
The cross-die capability bytes are listed with it ([table](#tbl:c36-capbytes)).

| Byte | Capability | Floor | M1 (H13) | A14 | A15 | M5 (H17s) | H18 | M-class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0x48b` | collective-enable | none in this build | 0 | 0 | 0 | 0 | 0 | 0 |
| `0x55c` | cross-die extended addressing | A14 | 0 | 1 | 1 | 1 | 1 | mixed, M11 and U2, U3 set, U1 clear |
| `0x564` | multi-die hazard tracking | A14 | 0 | 1 | 1 | 1 | 0 | 0 |
| `0x687` | multi-die remote dependency | A15 | 0 | 0 | 1 | 1 | 0 | 0 |
| `0x4a4` | M-class secondary cap | M-class only | 0 | 0 | 0 | 0 | 0 | 1 |

Table: The collective and cross-die capability bytes decoded across the twenty-eight targets, none of which sets the collective-enable byte. {#tbl:c36-capbytes}

No family in this compiler enables the register encoding that would drive the engine.
The front end is complete, however, and comprises the operation set, the mesh and sharding math, the reduction-to-atomic map, and the per-die dispatch.

A second-layer gate is in the source-direct-memory-access emitters, where the single-program flag triggers the assert "This target does not allow sharding or SPMD functions".
A third gate in the tasklet emitter asserts "No tasklet for given architecture" when the per-section tasklet bit and the single-program predicate are not both set.
For the M1, all three gates fail, so the M1 is single-die.

The single-die M1 silicon uses only the on-die ordering bits that this machinery shares.
These bits are the layer-two barrier, the event masks, and the remote-dependency bookkeeping, and none of them is the cross-die reduction.
For the M1 generation-10 descriptor, the layer-two barrier sets bit 23 of `TD+0x134` and the forward barrier sets bit 30.
Chapter 35 identifies the M1 descriptor as generation 7 and assigns generation 10 to cpusubtype 8, so the assignment of these bits to the M1 has not been rechecked against that result.
The event setter writes a 26-bit signal mask into `TD+0x10` and a 26-bit wait mask into `TD+0x18`.
A direct-memory-backed event is rejected with "DRAM Events not supported for architecture".
The distributed unit is the tasklet, which is the multi-die variant of the descriptor instruction.
Each participating die has one tasklet.

## What requires newer parts

The fp8 datapath requires an H18-class part, which sets the capability byte and exercises the native E4M3 multiply.
The collective layer requires a multi-die part and a newer compiler that sets the collective-enable byte and replaces the register stubs with a real encoding.
Until this hardware and this compiler are available, the encodings in this chapter are the predicted upper tier of the line.
