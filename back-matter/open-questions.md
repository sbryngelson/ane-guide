# Open questions

> The open questions are of four kinds, sorted by what would answer them.
> Another chip or an on-silicon probe would answer the first kind, whereas the sanctioned entitlement would answer the second.
> Further decoding of the compiler, or a capture of a running compile, would answer the third.
> The fourth kind cannot be answered, because the data does not exist or the silicon leaves no observable trace.
> For each item, the ledger states why it is open and what would close it.

The engine is decoded from the host call down to the register writes.
The compiled program file is decoded except for the compiler items listed below.
The M1/H13 and M5/H17s parts are the two silicon points that are measured directly.
All ten cross-silicon predictions were confirmed on the M5/H17s device.
The M3/H15 generation and the upper tier above H17s are known from decompilation alone.
The M5/H17s part is a 16-core part and is not the H17d 64-core ceiling, the H18-gated fp8 runtime, or the Ultra multi-die collective.
Thus, it closes none of the upper-tier items.

## Why an item is open

For a chip-measurement item, the structure is decoded and the realized values can be read only on another generation, on the upper tier, or through an on-silicon probe.
An entitlement item is attested in the hardware-abstraction layer or the intermediate language and is reachable only through the sanctioned model path.
A compiler item is a part of the compiled program file, or of the compiler that writes it, that is not decoded or is checked for a subset of layers and targets only.
An impossible item cannot be resolved, because either the data does not exist or the behavior is irreducible silicon that leaves no trace in any result and no artifact to decode.

## Ledger

The open items are sorted into four tables by how each could be resolved.
[Table](#tbl:openq-chip) lists the items that another chip or an on-silicon probe would resolve.

| Open item | Why it is open | What would close it |
| --- | --- | --- |
| Live values of the single-shot fault and translation-fault capture registers | The registers are located (four fault descriptors and a status word at engine+0xe028) and the ANE-side handler has a benign branch, but the IODART substrate panics on a real fault, so the live values are uncaptured | A fault path that recovers instead of panicking the IODART substrate |
| Realized A15 / M3 / H15 silicon behavior | The dedicated A15 compiler branch is decoded (its cost table, its 45-operation family set, the full H15 targets, the YUV420 input it alone accepts), only the realized numbers need the part | On-chip measurement of an H15 part |
| Realized upper-tier behavior: 64-core H17d, H18-gated fp8 datapath, Ultra multi-die collective | The encodings are decoded (the core-count parameter, the fp8 e4m3 and e5m2 convert-and-quantize path, the Ultra device-mesh collective) and the upper tier adds only cores over A16, no new operations, but none of it materializes without the part | An H17d, H18, or Ultra part |
| Set behavior of the family-gated abstraction-layer fields | The fields are named and the silicon-capability subset is complete, but their set behavior needs later silicon | A part where the gate is on, for example the A18 or H17-plus FIFO-mode field |
| Per-state frequency and voltage of the operating-point sequence | The engine has no local DVFS and is driven by the SoC power controller, the firmware seven-step credit sequence is recovered, the per-state frequency and voltage stay behind the opaque power-management base | A power-management-side probe |

Table: Open items that a further on-silicon measurement would resolve, for which the structure is decoded and the realized values need the part or the probe. {#tbl:openq-chip}

The sanctioned entitlement alone would resolve the items of [table](#tbl:openq-entitlement).

| Open item | Why it is open | What would close it |
| --- | --- | --- |
| Live per-run firmware performance-counter values | The read path and its gate are decoded (the `aned` daemon clears the stats mask for a third-party client, and a host-side null check skips the buffer on the unentitled path), only the live values need the entitled output buffer | The entitled path that supplies the output buffer |
| Entitled-only features: 3-D convolution, native state and ring buffer, bf16 program input and output, flexible shapes | Attested in the hardware-abstraction layer but unreachable on the direct path | The sanctioned model path that can reach them |

Table: Attested open items that are gated off the direct path and that the sanctioned entitlement would resolve. {#tbl:openq-entitlement}

The items of [table](#tbl:openq-compiler) are in the compiled program file for H13 and H17s and in the compiler that writes it.
Further decoding of the compiler, a capture of a running compile, or compiled programs for further cases would resolve them.
The template arguments `<7u>` and `<19u>` in the function names of this table are internal architecture values of the compiler for H13 and H17s, respectively, and are not H-numbers.

| Open item | Why it is open | What would close it |
| --- | --- | --- |
| Layout of the H17s `__text` | The 480-byte H17s `__text` is not parsed into windows | One warm-attach capture on the M5 Pro that logs the output offset at breakpoints on `ProcessRegisters` (count in x1, base address in x2, output pointer in x3), on the four direct writes and on the two `GetRegisterValueFromAddress` calls of `DumpTask<19u>` |
| Setters of the H13 header words | The nine constant words of the H13 header are not mapped to setters | The emit base of the header inside `DumpTask<7u>` |
| Writer of the bank offsets | The bank-offset registers 0x1f84c to 0x1f884 do not appear in the differential capture, so the code that writes them is not located | The location of the compiler code that writes these registers |
| Inputs of the perf byte | The work-unit count and the DMA amounts are not reproduced, and the `CommonInfo` construction and the node traversal used by `GetPostCycles` are not decoded | A decode of the `CommonInfo` construction and of the node traversal used by `GetPostCycles` that reproduces the work-unit count and the DMA amounts |
| Search outputs in `__text` | The registers for wide inputs and for stride other than 1 have no closed form, and the term in the padding at 0x144 is checked at padding 0 and 1 only | A closed form that matches compiled programs for wide inputs and for stride other than 1, and a check of the 0x144 term at padding above 1 |
| Kernel hash outside the validated family | The kernel hash is not validated for stride other than 1, for rectangular kernels, or for formats other than fp16 | A comparison of the computed hash to compiled programs for these three cases |
| Bundle anehash | The input of the bundle anehash and the check applied on a cache hit are not decoded | A decode of the hash input and of the cache-hit check |
| Parameter names | The `SocParamsData` fields and most HAL fields are unnamed | A name for each of these fields |
| Partitioned and tiled layers | For a layer above the memory budget, which is split into several tasks, the kernel names of the partitions are reproduced and the `__text` of a multi-task convolution is not generated | A `__text` generator for a multi-task convolution that matches the compiled program |
| Other targets | The container rules, the weight packing and the kernel hash are measured on H13 and H17s only, and the `__text` generator exists for H13 and for three shapes on H17s | Compiled programs for further targets, and an H17s `__text` generator for more than three shapes |

Table: Open items in the compiled program file and in the compiler that writes it, for which the rule that produces the bytes is not decoded or is checked for a subset of cases only. {#tbl:openq-compiler}

No further access would close the items of [table](#tbl:openq-impossible).

| Open item | Why it cannot be resolved |
| --- | --- |
| Gate-level MAC and adder-tree wavefront skew | The output is order-independent, so no result reveals the per-cycle wiring, which sits below the timing floor; only Apple's register-transfer netlist would show it |
| Exact fp16 partial-sum rounding order within one MAC reduction | The wide accumulator makes the output bit-identical for any summation order, so the internal sequence leaves no trace; only the register-transfer netlist would show it |
| No flat numeric error or status enumeration | Status is held by notification names and positional indices, not a stored enum; the flat enumeration does not exist |
| The execution-loop state labels | The five states are reconstructed from handler behavior; no name table exists in firmware |

Table: Open items that cannot be resolved externally because each is irreducible silicon behavior or data that does not exist. {#tbl:openq-impossible}

## Form of the residual

The impossible items are few.
Of these, the gate-level reduction wavefront and the internal fp16 rounding order are irreducible silicon, whereas the flat status enumeration and the execution-loop state labels do not exist as stored data.
The chip-measurement and entitlement items are decoded in structure and need only a part, a probe, or the entitled path.
The compiler items need further decoding, a capture of a running compile, or compiled programs for further cases.
Static analysis closed the firmware address rebase that was once open at the boundary between host and firmware.
The M5 measurement confirmed the cross-silicon model and included none of the parts that the hardware items need.
