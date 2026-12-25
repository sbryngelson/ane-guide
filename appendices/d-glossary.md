# Appendix D. Glossary

> This appendix defines the acronyms, proper nouns, and symbols that the guide uses in its nine parts.

The other chapters use each term as the term [table](#tbl:apd-terms) defines it.

## Core facts

Several entries of the table below depend on the four corrections that follow.
The M5 base part is H17 with the `h17s` compiler target and is not H16s.
The H16s and H17s targets are separate and are distinguished only by the generation-tag byte.
The multiply-accumulate datapath has a single wide accumulator of the fp32 class that is supplied by radix-4 fp16-rounded input tiles.
The accumulator width is fixed hardware on every device and is never a per-chip parameter.
Thus, the datapath is not a recursive fp16 reduction tree.
For M1/H13, the int4 palette (int4-LUT) and the sparse form whose mask and values have at least 50 percent zeros are the two weight-compression forms that stream natively.
The int8 and blockwise-affine weights fold into the descriptor on that generation and stream natively only from later families.
The firmware task-queue notification identifier (NID) is 8-bit and has values 1 through 255.

## Terms

| Term | Definition |
| --- | --- |
| A11 through A18, M1 through M5 | Apple system-on-chip marketing names. Each chip has an ANE of a specific H-generation, where $M(n) = H(n+12)$. |
| AFPP | The on-device firmware program container. The container is a three-level big-endian FourCC package of `ANEH`, then `ANEP`, then sections. |
| `aned` | The system ANE broker daemon at `/usr/libexec/aned`. The daemon holds the IOKit access gate, so every unentitled client uses the engine by sending the daemon a request. |
| `aneuserd` | The per-user sibling of `aned` and the other holder of the IOKit access gate. |
| ANEC, `anec.*` | The 97-operation intermediate-language dialect of the compiler backend. This dialect is the target of front-end lowering and the input to task-descriptor codegen. |
| ANECCompile | The backend compile entry point. Direct netplist authoring supplies this entry point and does not bypass it. |
| ANECompiler | The single compiler binary that lowers the front IR to the backend IR and then to task descriptors for every target. Thus, one host can construct the hardware-abstraction blobs of any of the 28 targets. |
| ANECompilerService | The out-of-process compile service. Repeated failed compiles in quick succession can stall it, so compiles after a failure are paced by about 15 seconds (Part V). |
| ANEServices | The user-space framework layer beneath the runtime that marshals requests into IOKit calls. |
| AppleH11ANEInterface | The kernel driver for the engine, decompiled at version 9.511.3. The driver contains the IOKit class hierarchy and the user client. |
| architecture value | The internal number `N` of `FillTextSection<N>`, `ZinAneTd<Nu>`, `ZinGetRegisterProgramming<Nu>` and `ZinAneTdHw_vN` that selects the serializer, distinct from the H-number and from the `cpusubtype` (decompile-derived). The compiler computes it as `archTable[subtype]`, so H13 with `cpusubtype` 4 has the architecture value 7 and H17s with `cpusubtype` 9 has the architecture value 19. |
| `archTable` | The 21-entry table in the compiler that maps the subtype (0 to 20, equal to the `cpusubtype` of the container header) to the architecture value, where a subtype above `0x14` has the architecture value 1 (decompile-derived). Its entries are `5 5 4 6 7 11 8 17 10 19 20 24 31 1 36 1 28 26 1 1 1` and are byte-identical in compiler v10.205.4 and v10.305.1. |
| ASC_CHINOOK | The firmware's internal chip codename string for the H13 ANE coprocessor. |
| bridge ops | Hidden backend layer kinds, such as fused attention, fused rank, and fused rearrange, that are available through direct netplist authoring. Each is paired with one frontend bridge module, as described in Part II and cataloged in Appendix B. |
| CCDMA | The cross-chip and cross-engine DMA and event-sync engine. The engine is folded on M1/H13 and is present natively on A15 and later and on M5, where it enables resident state. |
| CSNE, `CSNE_CMD_*` | The host-to-firmware command protocol. The `CSNE_CMD_*` values are the numeric command opcodes that the host mailbox issues to the firmware. |
| DART | The IOMMU of the ANE, with a 16 KB page and a 3.5 GiB window. The unit maps host physical RAM into the device address space of the engine. |
| DPE | Dynamic Power Estimation, a firmware power estimate from activity counters. The estimate is calibrated by 10 device-tree coefficients and bounded by the peak-power ceiling. |
| DVA | Device Virtual Address, the address that the engine issues and DART resolves to physical RAM. The term is used interchangeably with IOVA. |
| dispatch floor | The fixed latency of one dispatch, below which a kernel of any size cannot run (Part III). The floor is about 0.23 ms on the M1 anchor and a fitted 0.11 ms on the M5. |
| `.e5` | The dispatch-layer container of a compiled program. Its size follows the segment and dispatch count and not the operation count. |
| e5rt | The E5 runtime, the C API that the frontend uses to load and stream programs. This API is the unentitled reachable surface and still relays to `aned` underneath. |
| EIR, NitroIR | The lowered IR of the runtime, a Lisp-style S-expression node tree serialized on disk. Its pivot type is the fp16 `ndarray<half>`. |
| Espresso | Apple's cross-backend neural-network runtime and scheduler. Espresso hosts the E5 execution engine and the cost-model placement segmenter. |
| ExeLoop | The main control execution loop and finite-state machine of the firmware. The loop fetches and dispatches task descriptors through the RUN, IDLE, and EXEC states. |
| fp16 | Half-precision IEEE float, the native compute and storage type of the engine. Its maximum finite magnitude is 65504. |
| fp16 accumulator | A shorthand tag for the MAC numeric behavior, in which radix-4 fp16-rounded input tiles supply a single wide accumulator of the fp32 class. The only quantization is the fp16 input and partial rounding and the fp16 output grid. |
| fp8 (E4M3, E5M2) | The 8-bit float weight and activation datapath. The datapath is present only on H18 and decodes to fp16 before the MAC. |
| generation-tag | The generation byte at offset `0x0` of the hardware-abstraction blob, which holds the hex H-number. This byte distinguishes near-identical targets such as H16s and H17s. |
| GOC, DynamicGOC | Generate-Output-Channels, the dynamic unit that generates the kernel tiles of an output-channel group from a runtime weight. The unit is present from M1 onward. |
| HAL | The Hardware Abstraction Layer, a per-target blob of scalars and bytes whose data determine nearly all per-family behavior. The blob is the source of truth for capability, limit, and cost (Part IX). |
| `.hwx` | The fully lowered hardware-executable container and the counterpart of the `.e5`. |
| int4-LUT, palette weights | Palettized 4-bit weight compression, one of the two formats that stream natively on M1/H13 (the other is the sparse form), at about 2.37 times. The int8 and blockwise-affine formats fold into the descriptor instead. |
| IOVA | IO Virtual Address, the device virtual address that DART produces from host physical RAM. The page is 16 KB and the window is 3.5 GiB. |
| kernel hash | The 64 uppercase hex digits `<hash>` in the symbol names `K<hash>_ne_<i>` of the 16 weight banks of a kernel, a `CC_SHA256` digest of a descriptor of the kernel. The hash depends on the kernel shape and not on the weight values and does not affect execution. |
| KMEM | The on-chip working and scratch buffer that the task descriptor sizes for weights and tiles. The buffer is gated at 64 KB at legalization and is the basis of the working-set threshold. |
| KV-cache (resident) | An on-device key and value cache that stays resident across dispatches for decode (Part VIII). For M1, the cache is built with `share_buffer` instead of native state. |
| LUT | Lookup table, used for piecewise-linear activation approximation and for the palette of int4 weight compression. |
| MAC | Multiply-accumulate, the compute primitive. Its datapath is an fp16 multiply, radix-4 fp16-rounded input tiles, and one wide accumulator of the fp32 class. |
| MIL | The Model Intermediate Language, the front IR in single-assignment form. The compiler segments it and lowers it to the backend IR. |
| MLComputePlan | The model-framework introspection surface that reports the device assignment and a cost weight of each operation. This surface is the readable view of the placement segmenter. |
| `.mlmodelc` | The compiled model bundle that pairs the runtime net, shapes, weights, and the `.hwx`. |
| multi-die, AllReduce, AllGather | The multi-die collective-communication layer. The layer is present on the multi-die H14 through H18 Max and Ultra-class dies and is not a base-class feature. |
| NE core | A neural-engine compute core. The per-family count decodes from the HAL as base 4, then 8, 16, 32, or 64 by suffix (Part IX). |
| NID | The firmware task-queue notification identifier that the state machine owns. The identifier is 8-bit and has values 1 through 255. |
| OCG | The Output-Channel Group, the output-channel tiling unit of the compiler, sized to the accumulator file. A larger group requires fewer DMA re-bases. |
| OC/cycle | The output-channel throughput of the MAC array per cycle. This throughput is the roofline unit of the cost model. |
| op-mode program | The register program in the `__TEXT,__text` section of the `.hwx`, which configures the engine for one layer (shape, strides, tile sizes, DMA formats). This section is the only one whose bytes depend on the ANE generation. |
| Path-A | Direct netplist authoring, in which the backend netplist is written by hand to use hidden layer kinds (Part II). Path-A supplies `ANECCompile`, so it cannot obtain a lowering that the backend rejects. |
| palettization | Weight compression that maps each weight to a lookup-table index. Its int4 form streams natively on M1/H13. |
| perf byte | The byte of the op-mode program, at `__text` offset `0x04` on H13 and `0x14` on H17s, that stores the compiler's estimate of the execution time of the task. The byte is not a register and has no closed form. |
| power domains | The five independently gated power domains of the H13 ANE. The engine modulates power through the number of domains that it energizes. |
| PPL | Page Protection Layer, the kernel page-table protection layer through which the DART leaf writes of the ANE go. |
| PPT | The peak-power ceiling and throttle that bounds the Dynamic Power Estimation values. |
| `pushTDList` | The firmware function that hands a task descriptor to the hardware. For resident chains, the function is re-entered with a descriptor that is already built. |
| register window | One run of hardware register values in the op-mode program, in which register `i` has the address `baseAddr + 4*i`. For a single convolution on H13, the 628-byte `__text` is a 40-byte header followed by seven register windows (measured). |
| roofline | The performance bound equal to the smaller of the compute-limited and bandwidth-limited rates, as a function of arithmetic intensity. The bound is the basis of the cost model in Part III. |
| RTBuddy | Apple's coprocessor real-time-OS runtime framework, the substrate on which the ANE firmware app runs. |
| RTKit | The real-time-OS substrate beneath the ANE firmware. RTKit provides the task and thread model and the synchronization primitives. |
| `share_buffer` | The runtime primitive that aliases an output buffer to an input buffer after compile. The alias provides a zero-copy resident cache without native state. |
| slice ×16 saturation | An H13 codegen defect in which a slice with a nonzero last-axis begin lowers to a scaled kernel that silently sends values above 4094, equal to $65504 / 16$, to infinity. The defect is H13-only and H17 is clean. |
| SoC T-number | The SoC part number, such as T8103 for the M1 base and T8142 for the M5 base. The number maps to an ANE H-generation through the board-type sequence. |
| sparse-binary, SparseFmt | The sparse-weight compute format, in which the weight has a binary sparsity mask. The mask-and-values form streams natively on M1/H13, whereas the packed sparse-binary palette-index form is absent from the M1 descriptor and present from A15 and M5. |
| SPTM | Secure Page Table Monitor, the kernel monitor that governs page-table edits and physical-frame ownership with the Page Protection Layer. |
| stack layers | The software layers between the frontend and silicon (Part VIII). From top to bottom, the layers are the frontend, the runtime, the framework, `aned`, ANEServices, IOKit, and firmware. |
| styx | The firmware and chip codename for the M1/H13 ANE. |
| TD, task descriptor | The hardware work unit that the firmware loads and the engine executes (Part VII). The descriptor is a register image of DMA sub-blocks and framing, emitted per generation from the descriptor struct of the compiler. |
| TileDMA, KernelDMA | The DMA engines of the conv datapath. The kernel source streams weight coefficients, the tile source streams input activation tiles, and the tile destination writes outputs. |
| TM, Tensor-Mover | The firmware tile-manager driver that moves tiles and drives the texture layers. |
| TQ, task queue | The firmware queue into which the state machine enqueues the task-descriptor partitions of a program. |
| weight bank | One of the 16 blocks of `__KERN_0,__kern_0`, one per NE unit, into which the compiler permutes the fp16 convolution weights `[Cout, Cin, Kh, Kw]`. Each bank is padded with bytes of 0 and is named by a symbol `K<hash>_ne_<i>`. |
| wide accumulator | The fp32-class running sum of the MAC (Part III). The accumulator retains small addends instead of dropping them, so a sum of representable terms stays near-exact. |
| Winograd | The Winograd fast-convolution transform. The compiler can emit it for small kernels, where it exchanges multiplies for transforms. |
| Zin, ZinIr, ZinMir | The internal class namespaces of the compiler. The namespaces are the IR-object layer, the mid-IR build layer, and the task-descriptor codegen layer. |

Table: Definitions of the acronyms, proper nouns, and symbols used in the guide. {#tbl:apd-terms}

## Family and silicon map

The relation $M(n) = H(n+12)$ is anchored at both ends.
For the M1, the live machine reports `h13g`.
For the M5, the cost-model trees decompiled on the M5 host report `H17C` and `H17S`.
Operation legality is set by the compiler-family index.
Codegen, limits, and cost are set by the per-target HAL.
[Table](#tbl:apd-family-map) lists the ANE generation, architecture string, compiler family, generation-tag, and core counts for each marketing name.
The full table is in Part IX.

| Marketing name | ANE H-gen | OS arch string | Compiler family | generation-tag | NE cores by suffix |
| --- | --- | --- | --- | --- | --- |
| A13, M1 | H13 | `h13`, `h13g` | A13 | `0x0d` | 4, 8 (g) |
| A14, M2 | H14 | `h14`, `h14g`, `h14c` | A14 | `0x0e` | 4, 8, 32 |
| A15, M3 | H15 | `h15`, `h15g`, `h15c` | A15 | `0x0f` | 4, 8, 32 |
| A16, M4 | H16 | `h16`, `h16s` | A16 | `0x10` | 4, 8, 16, 32 |
| A17, M5 | H17 | `h17`, `h17s` | A17 | `0x11` | 4, 8, 16 (M5), 32, 64 |
| A18 | H18 | `h18` | A18 | `0x12` | 4 |

Table: ANE generation, architecture string, compiler family, generation-tag, and core counts for each Apple chip marketing name. {#tbl:apd-family-map}

The M5 base is the `h17` runtime arch and the 16-core `H17s` compiler target and is not H16s.
For the suffixes `g`, `s`, `c`, and `d`, a single HAL field decodes to NE-core counts of 8, 16, 32, and 64, respectively.
The A17 and A18 families add no operation capabilities to those of A16 and scale only the core count.
The last capability expansion was the jump from A13 to A16.
The fp8 datapath is present only on H18.
