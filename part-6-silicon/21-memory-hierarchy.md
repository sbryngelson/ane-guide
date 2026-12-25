# 21. Memory hierarchy

> The working data of the engine is kept in one on-chip pool.
> The size of this pool is the dominant size limit and, for the M1, is the 2 MB of hardware-abstraction-table field `0x1b8`.
> A layer stays on-chip when its largest single operand fits in the pool.
> A larger operand is tiled and streamed from DRAM.
> The pool is interleaved across 64 banks at a 16-byte granule, which gives the bank index `floor(addr / 16) mod 64`.
> A compile-time stride optimizer spreads accesses to avoid conflicts.
> The pool is a compiler-managed scratchpad instead of a demand-filled cache.
> Residency and stride are decided at compile time, so the re-reference order does not change which operands are resident.

The numbers in this chapter are read from the hardware-abstraction table of the engine by field offset (for example, `0x1b8`).
Quoted values are the M1/H13 entries.

## 2 MB working-set threshold

The bound first appears in the matmul lowering ([listing](#lst:c21-matmul-lower)).
The lowering rejects a resident right-hand operand whose size is at or above the bound and streams a tiled copy in its place.

```c
/* ZinMirMatMul::LowerNEMatMulToNEConv */
if (GetTensorSizeInBytes(rhs) >= HAL[0x1b8]) {  /* HAL[0x1b8] = 2 MB on M1 */
    /* reject resident copy-cast; tile and stream the RHS from DRAM */
}
```

Listing: The matmul lowering rejects the resident RHS and streams a tiled copy once the operand size is at or above the working-set bound. {#lst:c21-matmul-lower}

Field `0x1b8` stores the maximum operand bytes for the SRAM working set.
For the M1, the largest single operand that stays in on-chip SRAM is the 2 MB of this field.
The value is per-chip, as the same field is 1 MB for the efficiency-class engine of the M9 part.
The compiler names this field `MemCacheSize` or `L2Size`.
Overrides for the field are exposed through `fl2-size` and the related cache-mode and allocator options.

A layer runs entirely from the on-chip pool when its largest single operand, the largest of the input activation, weight, and output, fits within this bound.
For a half-precision tensor, the operand byte count is twice the element count.
A `[1, 512, 32, 32]` activation is exactly 1 MB and stays resident.
A `[1, 512, 64, 64]` activation of 4 MB and a `[4096, 4096]` linear weight of 32 MB both exceed the bound.

When the largest operand exceeds the value of field `0x1b8`, the compiler tiles it and streams the tiles from DRAM.
The comparison uses the size of one tensor and not the sum of the operand sizes.
Above the bound, the streamed tiles add DMA bytes that are absent below it.
As a result, the arithmetic intensity of the layer, which is the ratio of multiply-accumulate work to bytes moved, decreases.
The resulting design rule is to keep the largest per-layer operand at or under 2 MB so that the layer stays on-chip.
The operand is kept within this size by tiling the batch or the spatial extent or by shrinking the channel count.

For the M5, this threshold is softer because its compiler tiles over the batch and the output dimensions together.
Neither operand need be fully resident, so throughput changes as a smooth ramp across the bound, whereas the M1 shows a sharp step.
The working-set cost instead appears in the DRAM energy per operation.
This energy is lowest near a 2 MB operand and increases beyond about 4 to 5 MB, around the M5 bound of 4.72 MB.

The measured throughput threshold is near 2.28 to 2.34 MB and thus slightly above the table value.
This is because the tiler uses roughly 0.3 MB of double-buffer and alignment margin before it splits the weight.
A sweep of a batched matrix multiply whose weight grows from 1.25 to 3.1 MB resolves the threshold directly ([table](#tbl:c21-threshold-sweep)).
The throughput has a smooth plateau below the bound and a sharp step just above it.

| weight size | throughput, GFLOP/s |
| --- | --- |
| 1.25 to 2.25 MB | smooth plateau, 700 to 850, gently rising |
| 2.28 MB | 992, the first step up |
| 2.34 MB | 1038, a sharp threshold, 185 higher in one 0.03 MB step |
| 2.50 MB | 1120 |
| 2.75 MB | 1180 |
| 3.00 MB | 1226 |
| 3.06 MB | 1368 |

Table: Measured throughput of a batched matrix multiply as the weight crosses the 2 MB operand bound. {#tbl:c21-threshold-sweep}

Throughput is higher above the threshold than below it.
Below the bound, the whole weight is one resident operand that is filled by a serialized stream into the array before compute starts.
Above the bound, the weight is tiled and double-buffered.
The fill of tile $n + 1$ then overlaps compute on tile $n$, which increases throughput.
The threshold is at the same 2.31 MB when the grid is swept up or down, so the boundary has no memory state.

## 64-bank pool and bank function

The on-chip pool is interleaved across 64 banks at a 16-byte granule.
The bank count of 64 and the interleave granule of 16 bytes are fields `0x1c8` and `0x1c0`, respectively.
An address maps to a bank by

$$\mathrm{bank} = \left\lfloor \frac{\mathrm{addr}}{16} \right\rfloor \bmod 64.$$

In the compiler, the two operands are read directly from the two table fields ([listing](#lst:c21-bank-index)).

```c
/* SRAM/L2 bank index from a byte address */
unsigned bank(unsigned long addr) {
    return (addr / HAL[0x1c0]) % HAL[0x1c8];   /* (addr / 16) mod 64 */
}
```

Listing: The on-chip bank index of a byte address, computed from the interleave granule and the bank count that are read from the table. {#lst:c21-bank-index}

The map is direct and modular, with no second-level grouping above the 64 banks.
The bank-conflict optimizer reads the same two table fields and chooses a row stride that spreads accesses across banks.
Among candidate strides bounded by the maximum stride field `0x1f8`, the optimizer selects the stride with the least per-bank cost ([listing](#lst:c21-bank-optimizer)).

```c
/* ZinMirBankConflictOptimizer::OptimizeL2StrideMinCost */
uVar1 = HAL[0x1c0];                       /* granule    = 16   */
uVar2 = HAL[0x1c8];                       /* bank count = 64   */
uVar4 = param_1 / uVar1;                  /* stride in 16-byte granules */
/* loop over candidate strides, bounded by HAL[0x1f8] (= 2 MB) */
    uVar5 = (uVar4 + uVar9) / uVar2;            /* granules / 64 */
    index = (uVar4 + uVar9) - uVar5 * uVar2;    /* granules mod 64 = bank index */
    fVar10 = cost_vector[index];                /* per-bank conflict cost */
    if (fVar10 < best) { best = fVar10; chosen = uVar8; }
```

Listing: The bank-conflict optimizer searches candidate row strides and selects the one with the least per-bank cost. {#lst:c21-bank-optimizer}

The cost vector has exactly 64 float entries, one per bank, which fixes the modulus at 64.
The modeled conflict depth for a row stride $s$ over the 64 banks is

$$\mathrm{requests} = \left\lceil \frac{\mathrm{rows}}{64 / g} \right\rceil, \qquad g = \gcd\!\left(\frac{s}{16},\ 64\right).$$

The conflict is worst when the granule stride is a high power of two, since such a stride increases $g$.
For $g = 1$, the stride is conflict-free and there is one request per bank.
Every accepted stride is a multiple of the 16-byte granule.
The search never proposes a stride above the 2 MB ceiling in field `0x1f8`.
This structure produces an on-device throughput period of 64 bytes, or 32 half-precision elements and four 16-byte granules.
The period results from the 64-bank interleave, quantized to the granule, after the optimizer has set the stride.

There is no runtime replacement policy on the operand path.
The compiler decides residency and stride at compile time and writes them into the program.
Thus, the order in which weights are re-referenced does not change which weights are resident.

## Resident vs shared output buffers

The residency-buffer threshold field determines whether a convolution is allocated a dedicated resident buffer or the shared default buffer ([listing](#lst:c21-resident-buffer)).

```c
/* ZinIrLocalRegAlloc::AllocateOutputDMADefaultBuffer */
if (HAL[0x491] == 1 &&
    (footprint = HAL[0x1c0] * dst_buf_count,        /* 16 * count, in bytes */
     HAL[0x1f0] <= footprint && footprint != HAL[0x1f0])) {
    use_default_buffer;                  /* no dedicated conv_res_l2_buf */
} else {
    allocate "<layer>/conv_res_l2_buf";  /* dedicated resident buffer */
}
```

Listing: The output-buffer allocator chooses between a dedicated resident buffer and the shared default according to the residency-buffer threshold. {#lst:c21-resident-buffer}

A convolution can be given a dedicated on-chip buffer that keeps its output resident across the convolution, so that the result is not re-streamed.
The allocator compares field `0x1f0`, the residency-buffer threshold, with the output DMA footprint of the convolution to decide whether this buffer is allocated.
The allocator skips the dedicated buffer when the footprint is strictly greater than the threshold.
For the M1, the field is 0.

For `0x1f0` equal to 0, any buffer of at least one destination slot has a footprint greater than 0, so the condition is always true.
As a result, the M1 always takes the default-buffer branch and never allocates the dedicated resident buffer.
For the A16-class and M5 parts, the same field is 262144 (256 KB).
For these parts, only a convolution whose output DMA footprint exceeds 256 KB receives the dedicated buffer.
For the A15 part, the field is 32768 (32 KB).
The field increases with the larger on-chip pools of the newer parts.

The dedicated convolution buffer is allocated in the one on-chip pool.
The buffer uses the same memory as the 2 MB operand working set and the other DMA buffers and is aligned to the same 16-byte granule.
Its stride is set by the same 64-bank optimizer.
Field `0x1f0` decides only whether the output residency of a convolution has a named sub-allocation in that pool.
The kernel-coefficient store is a distinct on-chip budget, which is 64 KB for the M1 and separate from the 2 MB operand working set.

The on-chip granules are finer than the page granule at which buffers are mapped into the address space of the engine.
The three alignment scales of the M1 are the 16-byte DMA-width granule of field `0x1c0`, a 256-byte segment alignment, and the 16 KB page at which buffers are mapped to the engine.

## Two-stage address translation

A host buffer reaches the array through two stacked translations: the kernel driver pins the pages to physical memory, then maps them through a device input-output memory-management unit to a device virtual address the engine's DMA engines read.
The translation unit that serves the engine is the t6000-generation controller bound to the device node `dart-ane0`.
[Table](#tbl:c21-translation) gives the page size, aperture base, and aperture size.

| property | value | meaning |
| --- | --- | --- |
| page size | `0x4000` = 16 KB | the device virtual page; sub-page buffers still consume a full 16 KB page |
| aperture base | `0x0` | the device-virtual window starts at zero |
| aperture size | `0xE0000000` = 3.5 GiB | the managed device-virtual window |

Table: The device-translation parameters for the engine, read from the live device node. {#tbl:c21-translation}

The aperture is 3.5 GiB, but the firmware clamps every address it programs into a DMA engine to the bottom 4 GiB by asserting that the high 32 bits of every buffer address are zero, so the engine is confined to the bottom of its device-virtual space.
Each page maps to physical memory through a single 64-bit leaf descriptor: for every live engine data page the descriptor is the physical frame address with bit 63 set, the valid bit, and no other field.
The descriptor reads $\mathrm{phys} \mathbin{|} \mathtt{0x8000000000000000}$ for an input, weight, intermediate, or output page alike, since the physical frames are 16 KB-aligned and leave the high bits free; unmap clears the descriptor to zero, dropping the valid bit.
Read-only protection of the inputs is outside the leaf descriptor on the M1: a configuration bit collapses the would-be read-only class into read-write at the translation unit, so input protection is enforced upstream.

Each mapped buffer has a usage code that records its role ([table](#tbl:c21-usage-codes)).

| usage code | role |
| --- | --- |
| 1 | client input tensor |
| 2 | client output tensor |
| 7 | intermediate buffer |
| 8 | kernel and weights |
| 9 | program text, task descriptor, and working set |
| 11 | program constant and scratch |
| `0x1019`, `0x101a` | firmware shared surface and resident heap |

Table: The buffer-role usage code each mapped buffer holds, recovered from the mapping call sites. {#tbl:c21-usage-codes}

The address-translation registers and the full fault path are the subject of chapter 28.

## Hierarchy on the M1

[Table](#tbl:c21-hierarchy) lists the on-chip levels and their M1/H13 values.

| Level | M1/H13 value | Table field | Role |
| --- | --- | --- | --- |
| SRAM operand working set | 2 MB | `0x1b8` | largest single operand that stays on-chip; over this, tile and stream |
| Operand threshold (measured) | 2.28 to 2.34 MB | derived from `0x1b8` | observed throughput threshold, 2 MB plus tiler double-buffer margin |
| Bank count | 64 | `0x1c8` | banks the pool is interleaved across |
| Interleave granule | 16 B | `0x1c0` | DMA-width granule and bank-stride unit |
| Maximum L2 destination stride | 2 MB | `0x1f8` | upper bound of the bank-conflict stride search |
| Residency-buffer threshold | 0 | `0x1f0` | over this footprint, skip the dedicated buffer; 0 means M1 never allocates one |
| Kernel-coefficient store | 64 KB | `0x200` | on-chip weight-coefficient budget at `0x200`/`0x210`, with the 64 KB-or-16 MB mode select at `0x288`, distinct from the operand working set |

Table: The on-chip memory levels of the M1 with the value, hardware-abstraction-table field, and role of each. {#tbl:c21-hierarchy}

The residency-buffer threshold is the field that varies most across parts ([table](#tbl:c21-residency-gens)).

| Part | `0x1f0` value | Effect |
| --- | --- | --- |
| M1/H13 | 0 | dedicated residency buffer never allocated |
| A15-class | 32 KB | dedicated buffer when convolution output footprint exceeds 32 KB |
| A16-class and M5 | 256 KB | dedicated buffer when convolution output footprint exceeds 256 KB |

Table: The residency-buffer threshold for each generation and its effect on the allocation of a dedicated convolution output buffer. {#tbl:c21-residency-gens}

[Figure](#fig:c21-hierarchy) shows the levels in order, from unified DRAM at the bottom through the on-chip working set and its 64 banks to the multiply-accumulate array.

```mermaid
%% caption: The memory hierarchy, with unified DRAM at the bottom, the on-chip SRAM working set and its 2 MB threshold, and the 64-bank interleave feeding the multiply-accumulate array. {#fig:c21-hierarchy}
flowchart BT
  DRAM["Unified DRAM, operands over 2 MB tiled and streamed"] --> SRAM
  subgraph SRAM["On-chip SRAM working set, field 0x1b8 = 2 MB threshold"]
    direction LR
    B0["Bank 0"] ~~~ B1["Bank 1"] ~~~ Bdots["..."] ~~~ B63["Bank 63"]
  end
  SRAM -->|"bank = floor(addr / 16) mod 64"| MAC["Multiply-accumulate array"]
```
