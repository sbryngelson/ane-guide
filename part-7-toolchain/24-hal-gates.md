# 24. HAL and capability gates

> One compiler binary builds for every chip in the line.
> The per-chip differences are read at compile time from a data table, the hardware abstraction layer (HAL).
> The numeric limits are scalar fields of the table, indexed by byte offset.
> Each byte of the dense capability region at offsets `0x48f` through `0x8cc` is read as `hal[offset] & 1` and gates one operation or format.
> The legality of an operation is declared by its `MinimumFamily<N>` trait.
> The operation is native when the target family index is `N` or greater and is decomposed below that floor.
> No compute operation has a floor above A15.
> A capability in the table attests support at the layer that reads the table and does not prove that the operation runs.
> For three-dimensional convolution, the kernel depth is attested at `0x70`, though backend lowering fails on every device mask.

Targets differ by a per-chip data table that is read at compile time and records every size limit and every per-operation switch for that silicon.

## HAL property table

The hardware-abstraction-layer (HAL) table is one packed structure that contains the numeric limits and the feature gates of a chip.
[Table](#tbl:c24-hal-scalars) lists representative scalar fields and their M1 values.

| Offset | Field | Meaning | M1 (H13) | Changes at |
| --- | --- | --- | --- | --- |
| `0x1b8` | `max_operand_bytes` | on-chip SRAM working set | 2 MB | constant across the line (1 MB on M9) |
| `0x1c0` | `dram_alignment` | DMA width granule in bytes | 16 | constant (1 only on the small profiles) |
| `0x1c8` | `l2_bank_align` | DMA bank-conflict modulo | 64 | constant |
| `0x1f0` | L2-resident buffer threshold | dedicated-buffer trip | 0 | 32768 at A15, 262144 at A16 |
| `0x200` | dense kernel-memory cap | non-streamed weight ceiling | 64 KB | the fold-path budget |
| `0x210` | streamed kernel-memory cap | streamed weight ceiling | 16 MB | the stream-path budget |
| `0x218` | instruction or segment alignment | record packing granule | 256 | 16 at A14 |
| `0x228` | `ne_perf_cycle_divisor` | cost-model per-cycle divisor | 64 | 32 on H11, 16 on M9 |
| `0x238` | `num_nes` | NE-core count | 4 (base) | die-keyed: 4, 8, 16, 32, 64 |
| `0x288` | extended dual-kernel-memory mode | 16 MB versus 64 KB select | 0 | 0 on all 28 targets |
| `0x70` | `max_large_conv_kernel_dim_z` | 3D-conv kernel depth | 16 | capability attested at A13 (1 below) |
| `0x138` | `max_tensor_width` | maximum tensor width | 16384 | 65536 at A16 |
| `0x158` | `max_tensor_depth` | maximum tensor depth | 16384 | 1 below A13, 65536 at A16 |
| `0x3f0` | reduction-via-transpose extent | reduction route threshold | 192 | 384 at A15 |
| `0x400` | `pe_min_patch_width_log2` | the $2^4 = 16$-pixel tiling floor | 4 | constant M1 and M5 |
| `0x580` | cost-model policy name | roofline anchor string | `Simple` | `None` on older and small profiles |
| `0x668` | interchange-format map size | count of accepted image formats | 3 | 13 at A14, 16 at A15, 14 at A16 |

Table: Representative scalar fields of the HAL table. The full decoded register map is in Appendix C. {#tbl:c24-hal-scalars}

The structure that the compiler constructs for its target has two kinds of entry.
The first kind is a block of scalar fields that are indexed by byte offset and record numeric limits.
These limits are the maximum kernel sizes, the maximum tensor dimensions per axis, the on-chip working-set size, the data-movement alignment granule, and the cost-model curve.
The second kind is a dense region of single-byte boolean flags, the *capability bytes*, each of which gates one operation or one format for the target.
The structure is built inside the compiler by a family of per-architecture constructors.
The scalar region is plain data from offset `0x18` to roughly `0x348`.
Non-scalar members such as the format map and the cost-model curve extend past this region.
The capability-byte region occupies offsets `0x48f` through `0x8cc` and has on the order of 165 single-byte flags.
Of these flags, 24 have recovered field names, whereas the rest are enumerated by offset and classified by the family that enables them.
The compiler reads a scalar as a value at its offset and a capability byte as `hal[offset] & 1`.
Thus, every limit and every gate is one indexed read into this table ([Listing](#lst:c24-hal-struct)).
The cost model is stored in the same structure as a policy-name string at `0x580`, a frequency-to-efficiency curve at `0x7a8`, and a per-cycle divisor at `0x228`.
The roofline of chapter 18 reads the cost model from this table.

```c
/* ZinIrHalParameters, selected fields at their byte offsets (M1/H13 values) */
struct ZinIrHalParameters {
    /* ... */
    uint64_t max_large_conv_kernel_dim_z;  /* 0x70:  3D-conv kernel depth   = 16  */
    /* ... */
    uint64_t max_tensor_width;             /* 0x138: max tensor width       = 16384 */
    /* ... */
    uint64_t max_operand_bytes;            /* 0x1b8: SRAM working set       = 2 MB  */
    uint64_t dram_alignment;               /* 0x1c0: DMA width granule      = 16    */
    uint64_t l2_bank_align;                /* 0x1c8: DMA/L2 bank count      = 64    */
    /* ... */
    uint64_t num_nes;                      /* 0x238: NE-core count          = 4     */
    /* ... */
    uint8_t  cap_bytes[0x8cd - 0x48f];     /* 0x48f..0x8cc: per-op capability flags */
};
```

Listing: A partial C view of the per-target HAL structure, with selected scalar fields and the capability-byte region at their recovered offsets. {#lst:c24-hal-struct}

The capability bytes are read one at a time as `hal[offset] & 1`, for example the texture-engine byte at `0x81d` and the kernel-streaming master byte at `0x48f`.

We also read the structure from the live compiler object with lldb on an M1 Pro (H13, compiler `zin_ane_compiler` v10.205.4) and an M5 Pro (H17s, v10.305.1).
[Table](#tbl:c24-hal-live) gives these measured values.
For the fields at offsets `0x08` to `0x20`, which were read on both machines, only the value at `0x08` differs.
Four further fields are not in the table.
The fields `0x278` = 64 (kernel alignment in bytes), `0x408` = 16, and `0x410` = 8 are decompile-derived, read from the static initialization of `ZinIrHalParameters` in v10.205.4, and they match the values read live on the M1 Pro.
The field `0x1d8` = `0x200000` (the 2 MiB memory budget, also the flags word of the HWX header) is written on a runtime path outside the constructor and rests on an M1 Pro (H13) live read alone.
The offsets of this table are those of the live object and differ from the offsets of [Table](#tbl:c24-hal-scalars) and [Listing](#lst:c24-hal-struct).
A static read of the H13 initializer of `ZinIrHalParameters` in v10.205.4, which is decompile-derived, gives `0x18` = 86 and `0x208` = `0x218` = `0x1ffff0`.
The same read finds no immediate store at `0x200`, `0x1b8`, `0x1c0`, `0x1c8`, or `0x238`.
Thus, the 256 at `0x218` and the dead global element cap at `0x18` are not confirmed for this object in v10.205.4.
The build banner of the decoded container (chapter 23) names compiler v9.509.0.
In v10.205.4 no single structure holds these limits at the offsets this chapter uses; the constructor of `ZinIrHalParameters` sets the same quantities, scattered across other offsets.
The scalar offsets here are thus read as recorded under v9.509.0 and are not confirmed against the v10.205.4 layout.
The region below `0x18` is a container member in the initializer, so the values read at `0x0c` to `0x14` may not be plain scalars.

| Offset | M1 Pro (H13) | M5 Pro (H17s) | Role |
| --- | --- | --- | --- |
| `0x08` | 4 | 9 | HAL arch id, equal to the `cpusubtype` of the HWX header |
| `0x0c` | 16 | 16 | divisor of the output-channel groups, `ceil(Cout/16)` |
| `0x10` | 256 | 256 | |
| `0x14` | 8 | 8 | |
| `0x18` | 86 | 86 | version or capability word |
| `0x1c` | 0 | 0 | |
| `0x20` | 65536 | 65536 | kernel capacity per NE in bytes |

Table: Measured HAL parameter values, read with lldb from the live compiler object on the M1 Pro (H13) and the M5 Pro (H17s). {#tbl:c24-hal-live}

## Operation gate

The legality of an operation is declared by a trait that the compiler attaches to every backend operation and not by the HAL table.
An operation with the minimum-family trait `MinimumFamily<N>` is natively legal only inside a compilation whose family index is `N` or greater.
Below that floor, the compiler decomposes the operation into legal operations.
The family index orders the generations, with `A11Legacy` at 0, `A12` at 1, `A13` at 2, `A14` at 3, `A15` at 4, and so on.
The M1 is at `A13` and the M5 is at `A17`.

For each backend operation, the compiler compares the trait floor with the target family index ([listing](#lst:c24-family-gate)).

```python
# mlir::OpTrait::anec::MinimumFamily<N>: native iff target family >= N
def op_is_native(op, target_family):
    return target_family >= op.minimum_family   # e.g. softmax N=2 (A13), sin N=4 (A15)

def lower_op(op, target_family):
    if op_is_native(op, target_family):
        emit_native(op)                          # one anec op
    else:
        decompose(op)                            # rewrite into ops legal below the floor
```

Listing: The minimum-family gate. An operation is emitted natively when the target family index is at or above its floor and is decomposed otherwise. {#lst:c24-family-gate}

The M1 has family index two and the M5 has family index six.
Thus, an operation with floor four, such as sin, is native on the M5 and decomposed on the M1.

The floors form a small number of tiers.
The base tier, family 0, contains the operations that every engine runs, namely convolution, matrix multiply, pooling, the elementwise and activation set, reshape, transpose, and concat.
The A13 tier adds softmax, the normalizations, the reductions, fused attention, and the square-root and error functions.
The A14 tier adds the texture-engine samplers, crop-resize, and resample.
The A15 tier adds native sin and cos.
No compute operation has a floor above A15, so the newest generations add core count and clock.

The two gate mechanisms work together.
A capability byte, read as `hal[offset] & 1`, selects a route inside a single operation, for example whether the texture engine at byte `0x81d` is present.
For the M1, this byte reads 0, which forces resize to a decomposition.
The minimum-family trait determines whether the operation is native.
When either gate is closed and a legal decomposition exists, the compiler emits the decomposition into legal operations.
Otherwise, the compiler rejects the operation with a message that names the architecture.

[Table](#tbl:c24-floors) lists the floors that a developer encounters and the families on which each is native.

| Floor | Native on | Representative operations |
| --- | --- | --- |
| F0 | all families | convolution, matmul, pooling, elementwise, reshape, transpose, concat |
| F2 (A13+) | A13 onward | softmax, layer and instance and batch norm, reductions, attention, erf, sqrt |
| F3 (A14+) | A14 onward | crop-resize, resample |
| F4 (A15+) | A15 onward | sin, cos, global argmin and argmax |

Table: The minimum-family floors that a developer encounters, the families on which each is native, and representative operations. {#tbl:c24-floors}

The compiler text that rewrites an operation is identical across the family.
For each chip, a different limit, gate, or decomposition strategy is selected from the HAL table.

## Capability-byte gates across the line

Each capability byte of the HAL table switches one operation or feature on or off for a target.
[Table](#tbl:c24-capbytes) lists the named capability bytes, with the gate of each and its value for the M1 and the later generations.

| Byte | Gate | M1 (H13) | A14 | A15 | A16 | A18 |
| --- | --- | --- | --- | --- | --- | --- |
| `0x48f` | kernel-streaming master, the 64 KB to 16 MB select | 1 | 1 | 1 | 1 | 1 |
| `0x494` | square-after-reduction fusion | 0 | 1 | 1 | 1 | 1 |
| `0x4a9` | dropout and random | 0 | 0 | 1 | 1 | 1 |
| `0x4f2` | global argmin and argmax | 1 | 1 | 1 | 1 | 1 |
| `0x529` | per-format kernel-stride enable, the palette stream | 1 | 1 | 1 | 1 | 1 |
| `0x52d` | fp8 E4M3 kernel format | 0 | 0 | 0 | 0 | 1 |
| `0x563` | FIFO-mode direct memory access | 0 | 0 | 0 | 0 | 1 |
| `0x815` | softmax, native | 1 | 1 | 1 | 1 | 1 |
| `0x816` | instance normalization, native | 1 | 1 | 1 | 1 | 1 |
| `0x81a` | local-response normalization, native | 1 | 1 | 1 | 1 | 1 |
| `0x81d` | texture engine | 0 | 1 | 1 | 1 | 1 |

Table: The named capability bytes. {#tbl:c24-capbytes}

The largest functional gap of the M1 is the texture engine, whose byte at `0x81d` reads 0 on the M1 and 1 from A14 onward.
This byte gates resize, crop-resize, resample, affine transform, hardware gather, and symmetric padding.
Each of these operations is lowered to a software decomposition on the M1.
Of the 28 targets, only the A18 generation sets the fp8 byte `0x52d`, so the M5, an A17 part, does not have it.
The streaming master byte `0x48f` and the palette-stream byte `0x529` both read 1 on the M1.
As a result, the int4 palette and the sparse form are streamed on the M1, whereas the int8 and blockwise forms are folded.
Chapter 25 describes the mechanism of streaming and folding.
The compiler builds the table for a target by calling the constructor of that target.
The table of every chip in the line can thus be recovered on a single host, whether or not the host has that chip.

## Per-family scalar matrix

The scalar parameters follow the same pattern across the generation anchors ([Table](#tbl:c24-scalar-matrix)).
A value is constant for a span of generations and then changes once.

| Field (offset) | M1 (H13) | A14 | A15 | A16 (M4) | A17 (M5) |
| --- | --- | --- | --- | --- | --- |
| `num_nes` (`0x238`) | 4 | 4 | 4 | 4 | 16 |
| `max_operand_bytes` (`0x1b8`) | 2 MB | 2 MB | 2 MB | 2 MB | 2 MB |
| `max_tensor_width` (`0x138`) | 16384 | 16384 | 16384 | 65536 | 65536 |
| `max_tensor_depth` (`0x158`) | 16384 | 16384 | 16384 | 65536 | 65536 |
| `max_large_conv_kernel_dim_z` (`0x70`) | 16 | 16 | 16 | 16 | 16 |
| L2-resident threshold (`0x1f0`) | 0 | 0 | 32768 | 262144 | 262144 |
| instruction alignment (`0x218`) | 256 | 16 | 16 | 16 | 16 |
| reduction-transpose extent (`0x3f0`) | 192 | 192 | 384 | 384 | 384 |
| interchange-format count (`0x668`) | 3 | 13 | 16 | 14 | 14 |

Table: The scalar parameters at the generation anchors. {#tbl:c24-scalar-matrix}

The base-name M5 reads a `num_nes` of 16 because the column is the 16-core Pro-class profile, whereas the base A17 profile has 4.
The per-die sequence is 4 for the base name, 8 for the `g` suffix, 16 for `s` and the legacy 16-core profile, 32 for `c`, and 64 for the `d` Ultra-class die.

## Kernel-memory split

The streaming master byte gates the compressed-weight stream and also selects which of two kernel-memory caps applies to the weights of a layer.
The legalization check is two lines of logic that select the offset of the cap from a streamable flag and the master byte and compare the demand with that cap ([listing](#lst:c24-kmem-split)).

```python
# ExceedKmemSizeLimit: split-legalize a layer's weights when they exceed the cap
def exceeds_kmem(hal, demand, is_streamable):
    cap = hal[0x210] if (is_streamable and hal[0x48f]) else hal[0x200]
    return cap < demand   # 0x200 = 64 KB dense, 0x210 = 16 MB streamed
```

Listing: The kernel-memory split. A streamable weight under the streaming master is limited by the 16 MB cap and a dense weight by the 64 KB cap. {#lst:c24-kmem-split}

For the M1, an ordinary non-streamed weight over 64 KB or any weight over 16 MB is thus split into multiple sub-layers, which increases the dispatch count and the compile time.
A streamed compressed weight is limited by the 16 MB cap and thus allows far more weight per layer.
These caps limit the weights and do not bound the activations.
The activations are limited by the maximum-tensor-dimension caps, so a layer with a tiny weight and a large activation incurs the tiling cost in the partition passes before it meets this discrete limit.

## Dead and family-gated fields

Some per-target values in the table are not live gates.
A byte-granular re-diff of all 28 target blobs leaves zero undecoded scalar fields.
However, several offsets that vary by family are populated by the per-chip builder and never read back through the table pointer, so the value at each is a write-only mirror.
The five scalar offsets that are dead as table fields in this way are the global element cap at `0x18`, the kernel-depth constant at `0x80`, the legacy tiling granule at `0x260`, the offset at `0x320`, and the die-class flag at `0x29c`.
Each varies meaningfully by family, though the code that uses the value reads it from a different object that has the same byte displacement.
This object is a tensor-dimensions, compiler-parameters, or memory-pools structure and not the table.
The test is whether the base register at the access stores the table pointer, since the same displacement aliases dozens of other by-reference structures.
Thus, a raw displacement match inside a table-typed function does not prove a table read.

The FIFO-mode byte at `0x563` is the one offset that appears dead on the M1 and is live.
This byte reads 0 on the M1 and is read through the table pointer under a branch that is taken only when the byte is set, as it is on the A18 generation.
A live gate is established only by a traced reader off the table base and not by a per-family value pattern alone.

## Naming the remaining capability flags

The capability bytes and the scalar limits are fields of `ZinIrHalParameters`, the one per-family struct that the compiler builds for its target.
The struct has no per-field getter method, so the compiler reads a field through an inlined `ldrb` or `ldr` off the table pointer at a fixed offset.
A first pass thus recovers offsets and values and no names.
The names are recoverable only from the full mangled C++ symbols that the compiler retains.
Each field is read by a *reader function* whose signature has `ZinIrHalParameters const&`, so the name of the reader function labels the field that it reads.
A read is attributed to the table only when the base register of the load is the `ZinIrHalParameters const&` argument of the function, since the same byte displacement aliases dozens of other by-reference structures.

Cross-referencing the unnamed offsets with these reader functions names 95 more of them.
Roughly 30 of the 95 resolve to a precise individual meaning, with the base register verified to be the table argument ([Table](#tbl:c24-named-flags)).

| Offset | Field | Reader function |
| --- | --- | --- |
| `0x4a8` | PE work-unit-shape supported | `PERasterization::ComputeWUShape` |
| `0x4ac` | small-source-mode compression supported | `ZinANELayer::AllowCompressionBasedOnSmallSourceMode` |
| `0x4b0` | non-power-of-2 work-unit width supported | `NERasterization::CanUseNonPowerOf2WUs` |
| `0x4f0` | preferred kernel layout format | `ZinIrKernel::GetPreferredKernelLayoutFormat` |
| `0x500` | transpose and multicast configuration | `ZinNELayer::FindValidMirInfoForTransposeCore` |
| `0x520` | secure-mode cache-hint DSID gate | `GetDSIDFromPriorityHalAndSecureMode` |
| `0x52c` | tensor-format support flag, pairs with the named `0x52d` fp8 byte | `ZinLayerValidationUtils::ValidateFormat` |
| `0x54c` | cache-prefetch kernel-task-interval limit | `ZinValidateTd<17>::ValidateCachePrefetchKernelTaskInterval` |
| `0x5a8` | cache-hint DSID value | `GetDSIDFromPriorityHalAndSecureMode` |
| `0x708` | reflective-padding maximum extent | `ZinValidateTd<20>::ValidateReflectivePaddingMode` |
| `0x748` | gather and texture-engine descriptor pointer | `ZinGatherLayer::CreateTELayer` |
| `0x8b4` | tile-height-errata threshold | `ZinTileHeightErrata::Workaround` |
| `0x8bc` | chaining enabled | `ZinIrRegAllocUtil::IsChainable` |
| `0x8e0` | kernel-caching enabled | `ZinIrTdValidationUtil::ValidateKernelCaching<N>` |

Table: Precise capability-flag names recovered in this round and the reader function to which each is attributed. {#tbl:c24-named-flags}

The remaining 95-minus-30 additions are class-named, meaning that the reader function identifies the subsystem that the field gates and not the exact semantics.
Examples are the per-axis DMA range bounds read by `ZinValidateTd<N>::CheckInRangeDmaAccess` and the texture-engine plane-equation coefficients in the `0x820` to `0x8f8` block.
This block is gated by the named `0x81d` texture-engine byte on A14 and later.
Two candidates were rejected as table fields despite matching a displacement inside a table-typed function.
The candidate `0xcf8` loads off an `adrp`-formed read-only constant, and the candidate `0x678` loads off a nested object two pointers deep.
Both are ruled out by the base-register test that found the five dead fields above.

After this round, every field of the silicon-capability subset of the packed bitfield is named.
The compiler reads this subset to gate a feature per family.
Inside the `0x938`-byte struct, the few entries that are not capability flags are the cost-model coefficient block at offsets `0x580` through `0x7f0`.
This block contains the frequency-to-efficiency curve, the rate indices, the performance multiplier that the roofline of chapter 18 reads, and about two soft fp64 coefficients.
All of these entries are performance coefficients and not legality caps.
A small number of capability fields are read only off aliased bases and remain true holdouts.
The offsets past `0x938` are outside the table.
An earlier reading that located an A12 operation-emulation catalog at `0xa30` through `0xe84` was a read of the adjacent zeroed memory beyond the struct and not of a real field.

## Attested is not reachable

A capability recorded in the HAL table attests support at the layer that reads the table.
The record does not by itself prove that the operation lowers to a task descriptor and runs on the silicon.
The two layers are distinct, so a capability that is present at the first can fail at the second.

Three-dimensional convolution is the case that establishes this rule.
For the M1, the HAL scalar at offset `0x70` records a 3D-conv kernel depth of 16, which attests that the kernel geometry is permitted.
The compiler frontend also recognizes the operation, though backend lowering fails on every device mask with the message that the operation is not supported on any backend.
The capability is in the table and the operation does not run.

The gap also appears in the other direction, where a checker accepts an operation that the code generator rejects.
For the M1, the top-k, sort, and dynamic-slice validators are all callable, though all three operations are refused at code generation.
A bit in the table, a frontend that recognizes an operation, and a validator that passes are each a claim about one layer.
Only a compile-and-run on the target confirms the operation at the layer that executes it.
As a result, the reachable surface of chapter 4 is smaller than the surface that the table attests.
Each native entry of that chapter was compiled and run on the M1 and not inferred from a capability byte.
