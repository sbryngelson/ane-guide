# 25. Compression internals

> Every weight blob has a format enum, an integer from 1 through 31, that keys the five parallel helper tables controlling all packing.
> The palette formats are the enum values 7 through 27 and the unity formats are the values 28 through 30.
> The four compression forms that the engine reconstructs are per-tensor and per-channel int8 affine, int4 lookup-table, structured sparsity, and blockwise affine.
> Each form is a distinct dequantization chain that the converter decodes into a kernel format.
> Two gates decide whether a compressed weight is streamed or folded to a dense half-precision constant.
> These gates are the kernel-streaming master at offset `0x48f` and the per-format palette and affine cluster at `0x520` through `0x539`.
> For the M1, only the int4 lookup-table and structured-sparsity forms are streamed, whereas the int8 and blockwise forms are folded to dense through the dequantize-to-dense path.

Chapter 7 stated which compressed weight forms the engine receives and which of them save bandwidth.
This chapter describes how a weight tensor becomes the compiled weight blob.
It also describes how the compiler decides whether the compressed bytes are streamed to the engine or are first folded to a dense half-precision constant.
The description starts at the high-level dequantization operation chain and ends at the per-output-channel-group records that the firmware re-bases into on every dispatch.
The bit layouts and addresses are those of the M1/H13 with table-descriptor codegen version seven (family two, A13), unless another version or family is named.
Chapters 23 and 35 identify the M1 task-descriptor serializer as version 7, and a decompile of v10.205.4 confirms the H13 path builds the version-7 descriptor and never the version-5 one.
Version 5 is a separate generation's builder with no H13 role.
The sparse-binary and asymmetric-quantization rows of the capability matrix below are confirmed against the version-7 setters.
The multi-codebook and palette-width rows were read under the version-5 label and have not been rechecked against version 7.

## Kernel-format enum and its tables

Every weight blob has a format enum, an integer in the range 1 through 31, that names its storage encoding.
All packing is controlled by five parallel tables keyed on this enum ([Table](#tbl:c25-helpers)).
The guards of these tables define two structural ranges that recur throughout the pipeline.

| helper | returns |
| --- | --- |
| `_ZinKernelFormatGetBitDepth(f)` | the index bit-width per element |
| `_ZinKernelFormatGetPaletteFormat(f)` | the palette sub-format, valid for `f` in 7 through 27 |
| `_ZinKernelFormatGetUnderlyingType(f)` | the underlying scalar type, int8, uint8, e4m3, or half |
| `_ZinKernelGetPaletteLUTSize(f, n)` | the per-codebook byte stride times the codebook count |
| `ZinKernelFormatGetTypeno(f)` | the type number written into the descriptor |

Table: Return value of each kernel-format helper function keyed on the format enum. {#tbl:c25-helpers}

The palette formats are the enum range 7 through 27 and are selected by the guard `f - 7 < 0x15`.
The unity formats are the enum range 28 through 30 and are selected by the guard `f - 0x1c < 3`.
A unity format is an identity or scale-only weight that skips the multiply array.

A compiled weight unit is a fixed set of sections.
The descriptor that names these sections is the authoritative field list ([listing](#lst:c25-kernel-unit)).
This descriptor lists an activation lookup table, a palette lookup table, an output-channel-group table, a per-output-channel scale vector, a per-output-channel bias vector, and the packed weight or index blob.

```text
t%u = s%lu
  lut:     ; activation LUT     (typeno, bitdepth, lut_bytes)
  pal:     ; palette LUT        (palette_format, bitdepth, num_luts, lut_bytes)
  ocgs:    ; output-channel-group table  (the per-OCG records)
  scale:   ; per-output-channel scale    (half or single precision)
  bias:    ; per-output-channel bias
  weights: ; the packed weight or index blob
```

Listing: Authoritative six-section field list of the per-output-channel-group kernel-unit descriptor, as emitted into the compiled weight section. {#lst:c25-kernel-unit}

The palette table tuple contains the palette format, index bit-depth, codebook count, and codebook byte size.
A codebook count above one indicates the vector-palettized case.
The activation table and the palette table are peers in one descriptor.

The element types that the descriptor writes for a weight section are a subset of the 24-entry catalog.
This subset is int8 as type 2, uint8 as type 3, half-precision as type 5, the lookup-table tag as type 8, 4-bit unsigned as type 9, the 8-bit floating form as type 16, and 4-bit signed as type 23.
The codebook entries, scale, and bias are stored in the half-precision type, so a palette codebook supplies the multiply array with no further conversion.

## Four codecs

[Table](#tbl:c25-codecs) lists the dequantization relation, on-device representation, native-stream family, and selecting compiler gate of each of the four codecs.

| form | dequant relation | representation | streams natively on | gate |
| --- | --- | --- | --- | --- |
| int8 per-tensor / per-channel affine | $w = s(q - z)$, $z = 0$ on M1 | int8 byte stream plus per-channel half-precision scale | A14 and later | folds on M1 via the dequantize-to-dense path |
| int4 lookup-table | $w = \mathrm{LUT}[g/v][k][c \bmod v]$ | four-bit index stream plus sixteen-entry half-precision codebook | M1/H13 and later | streaming master plus the kernel-stride enable |
| structured sparsity | scatter of packed values into the mask | one-bit mask plus packed half-precision nonzeros | M1/H13 and later | streaming master, as a separate mask-and-values operand |
| blockwise affine | $w = s_b\,q$ per block | int8 byte stream plus per-block half-precision scale | A15 and later | folds on M1 and M2 via the dequantize-to-dense path |

Table: Dequantization relation, representation, native-stream family, and selecting compiler gate of the four weight-compression codecs. {#tbl:c25-codecs}

Per-tensor and per-channel int8 use the affine form.
The stored byte is dequantized as

$$w = s\,(q - z)$$

where $q$ is the quantized byte, $s$ is the half-precision scale, and $z$ is the zero point.
The encode is $q = \mathrm{round}(x / s) + z$.
The scale is a scalar or one value per output channel.
For the M1, the zero point is forced to zero, so the form is symmetric and reduces to $w = s\,q$.
This is because the asymmetric setter hard-asserts on the version-seven table descriptor and the firmware invariant requires the asymmetric-quantization configuration bit to be clear.

The per-output-channel scale and bias require no runtime operation because the compiler folds them into the weight coefficients at compile time.
They are kept in the scale and bias arrays of the descriptor as per-output-channel vectors.
The engine applies them at the gain-offset-control stage as $y = s_{\mathrm{out}}\,(\sum_k w'_k x_k) + b_{\mathrm{out}}$, where the coefficient already includes the dequantization scale.
The affine thus adds no cost to a symmetric quantized convolution on the M1, because the scale and the zero point are folded into the stored weights and the per-output-channel arrays before the dispatch.

The int4 lookup-table form stores, for each element, a 4-bit index into a 16-entry half-precision codebook.
Reconstruction is a table lookup with no arithmetic, since the codebook entries are already half-precision and supply the multiply array directly.
The reconstructed weight is

$$w = \mathrm{LUT}\big[g / v\big]\big[\,k\,\big]\big[\,c \bmod v\,\big]$$

where $g$ is the output-channel-group index, $v$ is the palette vector size, $k$ is the four-bit index of the element, and $c$ is the channel position.
For the common per-tensor case, the vector size is one and a single codebook has all 16 entries, so the relation reduces to one table lookup.
A 4-bit weight has no affine form because the type table has no 4-bit underlying scalar type, so such a weight can only be a palette index.
For this reason, the lookup-table form is structurally a palette and is the one form that streams on the M1.

The palette index width is 2, 4, 6, or 8 bits.
However, the widths that are practical on the M1 are 4 bits with a 16-entry codebook and 8 bits with a 256-entry codebook.
The 1-bit and 2-bit widths are rejected on the general path and the 3-bit and 6-bit widths are version-gated to a later table descriptor.
The quantized-palette combination is capped below 256 entries.
A legality mask constrains the vector size, which is the count of consecutive output channels that share one codebook, to the set $\{1, 2, 4, 5\}$.
The format selector tests $2^{v}$ against the value `0x36` (`0b110110`), so vector sizes 0, 3, and any value of 6 or more are illegal.
For each lookup table, a 4-bit codebook is 32 bytes and an 8-bit codebook is 512 bytes.
The palette lookup table and the activation lookup table share one on-chip-memory budget that is bounded by the per-target palette-lookup-table size field.

Structured sparsity stores a one-bit nonzero mask and the packed half-precision values of the surviving nonzeros.
The mask takes one bit per element and the values take two bytes per survivor.
Thus, a weight that is at least half zeros is stored in well below its dense size.
Reconstruction scans the mask and consumes one packed value for each set bit or emits a zero for each clear bit ([Listing](#lst:c25-recon)).
The result is exact apart from the half-precision rounding of the kept values.
Blockwise affine assigns a separate scale to each contiguous block of elements.
This per-block scale is finer than a per-channel scale and thus has a lower quantization error.

```python
# int8 / uint8 affine dequant (constexpr_affine_dequantize)
def dequant_affine(q, scale, zero_point):     # zero_point forced to 0 on the M1
    return scale * (q - zero_point)           # symmetric M1 form: scale * q

# int4 lookup-table reconstruction (constexpr_lut_to_dense)
def dequant_lut(index, codebook, g, vector_size):
    return codebook[g // vector_size][index][g % vector_size]   # already fp16, no arithmetic
    # per-tensor case: vector_size == 1, one 16-entry codebook -> codebook[0][index][0]

# structured-sparsity scatter (constexpr_sparse_to_dense): 1-bit mask + packed fp16 nonzeros
def densify_sparse(mask_bits, nonzeros, n):
    out = [0.0] * n                           # mask bit 1 = keep (nonzero)
    j = 0
    for i in range(n):
        if mask_bits[i]:                      # LSB-first packed, one bit per element
            out[i] = nonzeros[j]              # consume the next packed fp16 value
            j += 1
    return out
```

Listing: Pseudocode of the three reconstruction codecs for affine dequantization, lookup-table reconstruction, and structured-sparsity scatter. {#lst:c25-recon}

The sparse form on the wire is the bitmask blob followed by the packed values blob ([listing](#lst:c25-sparse-layout)).

```python
constexpr_sparse_to_dense operand layout
  mask     : ceil(n / 8) bytes   # 1 bit per element, LSB-first, dtype code UINT1 (9)
  nonzeros : 2 * popcount(mask) bytes   # fp16 survivors in scan order, dtype code FP16 (1)
  # streamed size ~ (1/16 + density) x the dense fp16 size
```

Listing: On-the-wire operand layout of the structured-sparsity form, with the bitmask blob followed by the packed half-precision nonzeros. {#lst:c25-sparse-layout}

## Stream-versus-fold decision

Two cooperating gates decide whether a compressed weight is streamed to the engine in its compressed bytes or is materialized to a dense half-precision constant before the dispatch.
The master gate is the kernel-streaming check, which returns false unless the hardware-abstraction-layer streaming master bit at offset `0x48f` is set.
This bit is set from the A13 generation onward.
The check then requires that the format is primary or convertible to half-precision by the direct-memory-access engine.
The remaining requirements are unit stride on all axes, no dilation, no tile overlap, and an immutable weight.
A mutable weight, that is, a trained-in-place parameter, cannot be streamed.

The second gate controls the palette formats.
The native lookup-table form is streamed only when the weight is vector-palettized and the per-format kernel-stride-enable bit at offset `0x529` is set.
When both conditions hold, the compiler sets the palette-enable and stream flags and zeroes the fold sub-fields.
The bit at offset `0x529` is set on the M1, so the palette form is streamed while the other formats are folded.

Structured sparsity is streamed to the engine through the master gate as a separate operand.
The sparse weight is lowered to a mask producer and a nonzero-values producer, each held as a separate blob.
For the M1, the master bit at offset `0x48f` is set and the per-format palette and affine cluster at offsets `0x520` through `0x539` is clear.
The two blobs are streamed under the master bit and not under the cluster.
A live byte comparison confirms this form.
The sparse weight blob stores the one-bit mask and the half-precision nonzeros at about 0.43 times the dense size with no dense half-precision constant present.
A fold would instead show a single full-width half-precision blob.

The int8 and blockwise forms have no streamed encoding on the M1.
The converter builds the native quantized kernel, but the lowering routes it through the dequantize-to-dense path.
This path reconstructs the weight to a dense half-precision constant before the direct-memory-access transfer.
The stored bytes are then plain half-precision and are transferred at full width, so a weight-streaming-bound layer has no bandwidth gain from these forms on the M1.

The memory budget is also relaxed for a streamed weight.
The size of a streamed weight is limited by the relaxed on-chip-memory cap at offset `0x210`, whereas the size of a folded or dense weight is limited by the dense cap at offset `0x200`.
The dense cap is sixty-four kilobytes on the M1.
The compressed form thus allows far more weight per layer.

## Per-output-channel-group packing

The weight section is a sequence of per-output-channel-group records ([Table](#tbl:c25-ocg-record)).
Each record is a fixed 14-word block that contains a computed offset, a computed size, and ten unrelocated address slots.

| Word | Field | Initial value |
| --- | --- | --- |
| `[0]` | output-channel-group byte offset into the section | computed |
| `[1]` | output-channel-group size, the channel count for this engine | computed |
| `[2]` through `[0xb]` | ten address relocation slots | `-1` |
| `[0xc]`, `[0xd]` | reserved flags | 0 |

Table: The 14-word per-output-channel-group record with its computed offset and size and its ten unrelocated address slots. {#tbl:c25-ocg-record}

The ten slots left at `-1` are the per-record device addresses that the loader patches in.
These addresses are the input and output tile bases, the per-buffer coefficient sub-buffer bases, and four coefficient-stream bases for bias, post-scale, palette lookup, and activation lookup.
The four coefficient streams map one-to-one to four kernel direct-memory-access sub-channels in the kernel-and-common register group.
[Table](#tbl:c25-dma-streams) lists the enable, base-offset, and relocation register of each sub-channel.

| Descriptor slot | Enable register | Base-offset register | Relocation register |
| --- | --- | --- | --- |
| bias | `0x5548` | `0x554c` | `0x1554` |
| post-scale | `0x5558` | `0x555c` | `0x1558` |
| palette lookup | `0x5568` | `0x556c` | `0x155c` |
| activation lookup | `0x5578` | `0x557c` | `0x1560` |

Table: Enable, base-offset, and relocation registers of the four kernel direct-memory-access coefficient streams. {#tbl:c25-dma-streams}

No zero-point stream exists, since the M1 symmetric form folds the zero point to zero.
The per-output-channel scale and bias streams supply the dequantization scale instead.
The M1 replicates the kernel coefficients with one copy per engine core because it lowers to the per-core layout, whereas the A14 generation and later use a shared kernel-memory layout.
A four-core M1 thus has four per-core records, each with its own output-channel-group vector.

The activation lookup table is a 43-entry half-precision record that shares the descriptor with the palette lookup table.
Its entries are two input-clamp values, a mode flag, a scale, the 33 knot values uniform in the input domain, four tail extrapolation coefficients, and a packed mode word.
At runtime, the input is mapped affinely onto the 32 segments between the 33 knots, where the integer part selects a segment and the fraction controls a half-precision linear interpolation.
Beyond the input-clamp domain, the output is clamped to the end-knot.
The activation lookup table and the palette lookup table are co-located in the weight section and are located by one offset cursor, so the two tables use one shared budget.

## Sparsity datapath

The engine has two independent sparsity mechanisms.
The first mechanism is compute-time zero-skip.
The table descriptor has a detect-zeros bit that is implemented on the M1.
When this bit is set, the multiply array skips a multiply-accumulate whose weight is zero.
The cost model scans the weight values once for their zero density and caches the ratio.
The model reduces the convolution cycle estimate by this ratio and adds the implicit zeros of strided and padded convolutions.
Zero-skip is format-independent and applies to any kernel with zeros regardless of storage encoding, including weights that are folded to dense for storage.
For a bandwidth-bound stack, zero-skip alone changes the limit by about one percent because skipping multiply-accumulates in the array does not help a layer whose limit is the weight stream.

The second mechanism, the sparse-binary store with on-chip decompress, is the source of the bandwidth gain.
The mask and the packed nonzeros are transferred over the direct-memory-access stream and the engine decompresses them on chip into the dense tile.
The on-device kernel-configuration register has a single packed sparse-format field in the same word as the palette-enable and palette-bits fields.
For a six-by convolution stack at sixty-three percent zeros, the sparse form is streamed at about 0.43 times the dense weight bytes.
This stack runs 1.55 to 1.64 times faster than the same weights stored dense.
The effective bandwidth increases from about 29 gigabytes per second to the M1 weight-stream ceiling of about 48 gigabytes per second.
The compiled program is byte-identical between the dense and sparse bundles at 2416 bytes, so the difference is entirely in the streamed weight payload and its descriptor.
Such a difference indicates a native stream instead of a fold or a changed program.

The sparse-binary assert that earlier notes placed on the M1 belongs to the version-five builder, a separate generation, and not to the version-seven descriptor the M1 builds.
The version-seven setter has a real body that enables sparse-binary packing through a configuration bit at descriptor offset `0x2fc`.
That packing applies to the palette-index plane inside the compiled weight blob and is reachable only through the vector-palette flag, so a non-palettized weight never uses it.
The streamed sparse weight is the separate mask-and-values operand described above and does not pass through that table-descriptor bit.

## fp8 datapath

The compiler has a complete fp8 datapath that no M1 generation can use.
The 8-bit floating form is two distinct formats in the binary.
The E4M3 form is a gated hardware weight and activation format with element code `0xc`, whereas the E5M2 form is a conversion format with element code `0xd`.
The kernel-format validity of E4M3 admits it as a native weight element type, but the encoder that writes its element code exists only from the A17 generation.
The runtime capability byte at `0x52d` that enables the format is set on the A18 generation alone.
For the M1, the format register is two bits wide and has no E4M3 codepoint, so the format triggers a compile-time assert instead of a runtime refusal.
The accumulator has the wide half-precision-class width on every family.
Thus, the 8-bit form is an input and storage width that supplies the same multiply array and is not an accumulate width.
For throughput, this form uses the same double-multiply path as the int8 form.
The full fp8 datapath, format-register delta, E5M2-to-half fold asymmetry, and conversion functions are decoded in chapter 36.

## Codegen version matrix

The same kernel format produces different weight bytes for each table-descriptor version, so the M1 and the M5 differ at the bit level.
[Table](#tbl:c25-version-matrix) lists the difference for each capability.

| Capability | M1 version-seven descriptor | Later descriptor |
| --- | --- | --- |
| sparse-binary index packing | a sparse bit at descriptor offset `0x2fc` | a packed flag at descriptor offset `0x424` |
| multi-codebook palette | asserts unsupported | implemented |
| asymmetric quantization | asserts unsupported | implemented |
| zero-skip detect | implemented | implemented |
| palette enable and bit width | implemented, 4 and 8 bit | implemented, plus 3 and 6 bit |

Table: Codegen capability per table-descriptor version, where the M1 version-seven descriptor lacks the multi-codebook and asymmetric encoders. {#tbl:c25-version-matrix}

The M1 legal kernel-format space is thus the intersection of the format enumeration and the version-seven descriptor.
This space contains dense half-precision, palettized 4-bit and 8-bit including the single-codebook vector form, sparse-binary index packing, symmetric int8 that is folded to half-precision, and the unity forms.
The multi-codebook palette, asymmetric quantization, fp8 form, and 3-bit and 6-bit palette widths are absent from the version-seven codegen.
Each absence is a missing encoder and not a runtime refusal.

## Winograd and the compressed-weight interaction

The full Winograd eligibility gate is derived in chapter 20.
This gate consists of the enable bit, the kernel-axis and tile-size conditions, and the $\mathrm{OCG} \times K_y \times K_x \times K_d \times 2$ work threshold against its non-float, float, and packed floors.
For compression, the relevant condition is on the weight format, since eligibility requires a non-unity, non-sparse weight.
Thus, a sparse or unity-format weight is excluded from the Winograd path and keeps its own datapath.
The transform matrices $G$, $B^\top$, and $A^\top$ are resident in the array and appear in no shippable weight blob, so no codec contains them.
