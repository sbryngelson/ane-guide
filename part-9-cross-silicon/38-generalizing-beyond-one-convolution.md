# 38. Generalizing beyond one convolution

> Chapter 37 builds one convolution for the M1 family (H13) without the compiler.
> This chapter gives what changes for the M5 Pro (H17s, architecture value 19) and for other operations.
> For one convolution, an H13 file and an H17s file differ in the register program in `__text`, in one symbol-table constant, and in the target string.
> The H17s program is 472 to 480 bytes, whereas the H13 program is 628 bytes.
> A generator reproduces the H17s program byte for byte at three channel counts, though the window layout of this program is not decoded.
> The decoded H13 operations use a few program layouts, and a selector, a scale word, or a lookup table rebuilds 32 of them byte-exact, most at the captured shape only.

The statements of this chapter have one of three statuses.
A measured statement comes from a byte-by-byte comparison of programs that the compiler produced on an M1 Pro (H13) or an M5 Pro (H17s).
A decompile-derived statement is read from the disassembly of the compiler binary, `zin_ane_compiler` v10.205.4 or v10.305.1.
A quantity is not reproduced when no rule given here generates it.
The H13 rules for the container, the weight packing, the register windows, the perf byte, and the kernel hash are in chapter 37 and are not repeated.

## One model on two chips

We compile one fixed model on the M1 Pro and on the M5 Pro and compare the two HWX files section by section.
The model is a 3 x 3 convolution with 16 input channels and 16 output channels, a 16 x 16 input, and padding 1.
Its weights are an integer pattern, so the comparison has no random initialization.
Both machines ran macOS 27.2.1 (26B131) and `zin_ane_compiler` v10.205.4 for this comparison.
Since the MIL text and the weights are also byte-identical, the ANE generation is the only variable.
The sections are compared by their sha256 digests.

Both files are 65,536 bytes, of which 5,069 bytes (7.7%) differ in 536 ranges.
The differences are concentrated in a few regions ([table](#tbl:c38-diff)).

| Region | H13 | H17s | Comparison |
| --- | --- | --- | --- |
| `__KERN_0,__kern_0` | 5,120 B | 5,120 B | identical |
| `__TEXT,__const` | 16,384 B | 16,384 B | identical |
| string table | 1,823 B | 1,823 B | identical |
| ANEC metadata | `-t h13g` | `-t h17g` | same flag set, target string differs |
| symbol table | 688 B | 688 B | `n_desc` is 2 on H13 and 0 on H17s for 15 of the 43 symbols |
| `__TEXT,__text` | 628 B | 472 B | length and layout differ |
| Mach header and load-command offsets | | | shift with the size of `__text` |

Table: Measured comparison of one 16-channel 3 x 3 convolution compiled for H13 and for H17s by the same compiler. {#tbl:c38-diff}

In the symbol table, no `n_value`, `n_strx`, `n_type` or `n_sect` differs.
The symbol table thus does not follow the `__text` offsets and differs between the generations in one constant only.

The comparison was repeated for 64 input and output channels, which gives 73,728 bytes of weights and a 131,072-byte file ([table](#tbl:c38-diff64)).

| Section | H13 | H17s | Comparison |
| --- | --- | --- | --- |
| `__kern_0` | 73,728 B, `081f573a...` | 73,728 B, `081f573a...` | match |
| `__const` | 16,384 B, `4fe7b59a...` | 16,384 B, `4fe7b59a...` | match |
| string table | 1,823 B, `2128ada8...` | 1,823 B, `2128ada8...` | match |
| `__text` | 628 B, `f39f13be...` | 480 B, `bdb4f562...` | differ |

Table: Measured section sizes and sha256 prefixes of the 64-channel convolution on the two generations. {#tbl:c38-diff64}

Thus, the weight packing of chapter 37 is the same on the two generations for this family at both sizes.
An H13 program and an H17s program differ in three items: the register program in `__text`, the `n_desc` constant, and the `-t h1Ng` target string.

The two `__text` sections share a byte-identical 123-byte block at offset `0x79` on H13 and offset `0x85` on H17s.
This block is the per-bank offset table of the convolution, a ramp of multiples of `0x140` followed by repeated copies of `0x140`.
The table depends on the tensor shape and not on the chip.
A longest-common-run measure reports 60% to 80% overlap between the two sections, though most of this overlap is zero fill.
The 123-byte table is the only large shared run with content.
The layout around the table differs between the two chips.
The H17s program is about 25% shorter than the H13 program.
The run of constants before the table has the value `0x81` on H13 and `0x21` on H17s.

## The compiler-version axis

A later update of the M5 Pro to macOS 27.3 (26C62) installed `zin_ane_compiler` v10.305.1.
We compile the same convolutions, with the same deterministic weights, before and after the update on that machine.
For the square convolutions with C = 16, 32, 48, 64, 80, 96, 112 and 128 channels, the `__text` is byte-identical under the two compilers.
For the two off-diagonal convolutions, 16 to 32 channels and 32 to 16 channels, the `__kern_0` digests match under the two compilers.
The kernel symbol of the 16-to-32 convolution equals the value that a reimplementation of the kernel hash (chapter 37) predicts.
For 32 input and 16 output channels, the `__kern_0` digest equals the digest of the raw weights, because that shape packs in plain C order.
The weights for 16 input and 32 output channels are reordered (chapter 37).

This compiler update changes neither the container, the weights, the hash nor the `__text` of the programs that were compared.

## H17s serializer

By the subtype-to-architecture table of chapter 35, H17s has subtype 9 and architecture value 19, whereas H13 has subtype 4 and architecture value 7.
Thus, the H17s serializer is `FillTextSection<19u>` and the H17s task descriptor is `ZinAneTdHw_v19`.
Architecture value 17 is not H17.

The statements of this section are decompile-derived from both compiler builds.
The H17s serializer has not been captured live, whereas `FillTextSection<7u>` was observed as the filler that runs on H13 (chapter 37).

The same three stages are present for architecture values 7, 8, 19 and 20, whose descriptors and serializers were read.
The tiling stage reads the HAL SRAM parameters and tiles the layer along each dimension.
The store stage writes the shape and the tiling result into the fields of `ZinAneTdHw_vN` through the `ZinAneTd<Nu>::Set*` setters.
The serialize stage, `FillTextSection<N>`, writes the struct to `__text` as hardware register values.
The difference between two generations is thus the descriptor version, the serializer template, and the per-target `SocParamsData` constants that `ZinIrSocVariantParams::H13g()` and `H17g()` load.
The fields of `SocParamsData` are not named.

[Listing](#lst:c38-chain) gives the call chain of the H17s serializer in v10.305.1.

```text
FillTextSection<19u>                                   0x18962b670
  DumpSegment<19u>                                     0x18962b754
    DumpSegmentHeader<19u, ZinAneSegmentHeader_V2>     0x18962bf48
    DumpTask<19u>                                      0x189d159f0 to 0x189d160c4
    DumpTasklet
```

Listing: The H17s serializer call chain with its addresses in v10.305.1 (decompile-derived). {#lst:c38-chain}

`DumpTask<19u>` contains 16 `ProcessRegisters` call sites, 2 calls to `ZinAneTdHw_v19::GetRegisterValueFromAddress` and 2 calls to `ZinAneTdHw_v19::GetRelocInfos`.
It has 4 direct word writes (`str w, [x], 4`) and one tag constant (`movk w8, 0x6469, lsl 16`).
It calls `AddRelocation`, `AddBARRelocation` and `AddSymbol` twice each, as well as `GetDontCareRegisters<19u>` and `ValidateNoRelocCommandDuplicates<19u>`.
No descriptor version other than `ZinAneTdHw_v19` is referenced.
In v10.205.4, `DumpTask<19u>` is at `0x189d05cb8` and has the same parts.
In that build, the direct writes are at `0x189d05f18`, `0x189d06254`, `0x189d062d4` and `0x189d06300` and the tag constant is at `0x189d05d04`.

The `(baseAddr, count)` arguments of the `ProcessRegisters` calls are extracted from the disassembly.
For `DumpTask<7u>`, this extraction reproduces the seven windows that were captured live on H13 (chapter 37).
For architecture value 19 and its neighbor 20 (subtype 10), the extraction gives eight windows each ([table](#tbl:c38-win19)).

| Base address | `DumpTask<19u>` count | `DumpTask<20u>` count |
| --- | --- | --- |
| `0x5500` | 74 | 83 |
| `0x0` | 23 | 23 |
| `0x4d00` | 83 | 81 |
| `0x4100` | 42 | 43 |
| `0x4500` | 16 | 16 |
| `0x4900` | 13 | 13 |
| `0x5100` | 23 | 27 |
| `0x5900` | 14 | 14 |

Table: Register windows of architecture values 19 and 20 in emit order, from the `ProcessRegisters` arguments in v10.205.4 (decompile-derived). {#tbl:c38-win19}

In v10.305.1, the count immediates of `DumpTask<19u>` are the same.
Only the shape window at `0x0` has a base address that architecture value 7 also uses.
The counts are taken before the dont-care filter.
For architecture value 19, the eight windows and their header words would take 1,184 bytes, whereas the measured H17s `__text` is 480 bytes.
Most registers are thus not emitted.

## The v19 and v20 descriptors

The windows of architecture value 20 have the base addresses of architecture value 19, so the v20 descriptor is the one most easily mistaken for v19.
The v20 descriptor is the v19 descriptor with fields moved to higher offsets ([table](#tbl:c38-v19v20)).

| Region | Setters | v19 offset | v20 offset | Shift |
| --- | --- | --- | --- | --- |
| shape, format, convolution, tile | `SetCommonInFmt`, `OutFmt`, `Src2InFmt` | `0x204` | `0x228` | `+0x24` |
| shape, format, convolution, tile | `SetCommonConvCfgKh`, `Sx`, `PadLeft`, `Ox` | `0x22c` | `0x250` | `+0x24` |
| shape, format, convolution, tile | `SetCommonTaskType` (second word) | `0x240` | `0x264` | `+0x24` |
| shape, format, convolution, tile | `SetDPE` | `0x254` | `0x278` | `+0x24` |
| shape, format, convolution, tile | `SetPatchWidth`, `SetPatchHeight` | `0x238`, `0x23c`, `0x248` | `0x25c`, `0x260`, `0x26c` | `+0x24` |
| shape, format, convolution, tile | `SetTileHeight` | `0x238`, `0x23c` | `0x25c`, `0x260` | `+0x24` |
| TileDmaSrc | | `0x268`, `0x2d0` | `0x28c`, `0x2fc` | about `+0x24` |
| TileDmaDst | | `0x4f0`, `0x528` | `0x510`, `0x550` | about `+0x28` |
| kernel | | `0x4b4`, `0x4a4` | `0x4d4`, `0x4c4` | `+0x20` |
| CacheDmaPre | | `0x554` | `0x584` | `+0x30` |

Table: Field offsets of the v19 and v20 task descriptors by region (decompile-derived). {#tbl:c38-v19v20}

The per-channel kernel-coefficient block (`SetAlignedKernelBias`, `PostScale`, `Lut`) is laid out differently in v20 and is not a shift.
The patch-width field is at struct offset `0x248` in v19 and `0x26c` in v20.
Chapter 35 gives the same two offsets.
An H17s descriptor is v19, so the patch width of the M5 Pro is at `0x248`.

## The compiled H17s program

We read one HWX that v10.305.1 compiled on the M5 Pro for a 3 x 3 convolution with 64 input and output channels on a 16 x 16 input.
The file has cpusubtype 9 in its header and a 480-byte `__text`.
The words follow the order of the H13 program ([listing](#lst:c38-h17text)).

```text
0x000..0x038  segment header (ZinAneSegmentHeader_V2); perf estimate at 0x014
0x03c..0x080  per-channel table led by a run of 0x21 (0x81 on H13)
0x084..0x0bc  bank offsets, k * 0x1200 for k = 1..15
0x0c0..0x0fc  bank strides, 0x1200, 16 copies
0x100..0x12c  shape: Cin = Cout = 0x40, spatial 0x10, mode word 0x5042a0c3 at 0x120
0x130..0x1dc  DMA and engine registers
```

Listing: Measured layout of the 480-byte H17s `__text` for the 64-channel 3 x 3 convolution. {#lst:c38-h17text}

For this convolution, the mode word is `0x5042a863` on H13 and `0x5042a0c3` on H17s.
The window walk of architecture value 7 (chapter 37) does not parse the H17s bytes.
The header-word rule of that walk fails.
For example, the word `0x23809544` has a top byte that is not a multiple of 4.
No word has one of the eight base addresses of [table](#tbl:c38-win19) in its low 24 bits.
`DumpTask<19u>` interleaves `ProcessRegisters` windows with direct writes and `GetRegisterValueFromAddress` values, so the stream is not a uniform sequence of windows.

For the square family (3 x 3 kernel, Cin = Cout = C, 16 x 16 input), the H17s program is 472 bytes for C = 16, 480 bytes for C = 32, 48 and 64, and 476 bytes for C = 80 to 128.
The H13 program is 628 bytes for all of them.
Several fields follow the H13 formulas at H17s offsets ([table](#tbl:c38-fields)).
In these formulas, `bs` is the bank stride of [listing](#lst:c38-bs).

| Quantity | H13 offset | H17s offset | Value |
| --- | --- | --- | --- |
| bank offsets | from `0x078` | from `0x084` | `k*bs` |
| bank strides | `0x0b4` to `0x0f0` | `0x0c0` to `0x0fc` | `bs`, 16 copies |
| channel counts | `0x134`, `0x138` | `0x10c`, `0x11c` | C |
| DMA strides | `0x180`, `0x184` | `0x164`, `0x168` | `32*C` on H17s, `64*Hin*Cin` on H13 |
| perf byte | `0x004` | `0x014` | chapter 37 |

Table: Measured `__text` offsets of the fields that H13 and H17s programs share for the square 3 x 3 convolution. {#tbl:c38-fields}

```text
bs = round_up(Cin*Cout*KA*2/16, 64)
```

Listing: The bank stride, where `KA` is the kernel area (9 for a 3 x 3 kernel, 1 for a 1 x 1 kernel and for a matmul). {#lst:c38-bs}

The bank stride was checked on H17s at every C of the sweep ([table](#tbl:c38-bs17)).

| C | 16 | 32 | 48 | 64 | 80 | 112 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `bs` | 320 | 1152 | 2624 | 4608 | 7232 | 14144 | 18432 |

Table: Measured bank stride in H17s programs of the square 3 x 3 convolution. {#tbl:c38-bs17}

H17s has no field equal to `1024*C`, `512*C` or `256*C`.
Its tensor strides are in packed words.
The word at `0x128` reads `0x08230000` for C up to 32 and `0x08233300` above.
For a 16 x 16 input, measurements at C = 16, 40, 80 and 96 give `0x33` for byte `0x129` when C > 32.
For C = 64 on a 32 x 32 input, the same byte is `0x22`.
The word at `0x170` is close to `512*C + 0x300`.

For C = 32, 48 and 64, a generator that writes the H13 quantities at the H17s offsets produces a 480-byte program that is byte-identical to the compiled program.
The 472-byte program for C = 16 and the 476-byte programs for C = 80 to 128 are separate skeletons that the generator does not write.

## Architecture value 8

Architecture value 8 is subtype-6 silicon and belongs to neither machine.
A segment header and `GetRegisterValueFromAddress` are the two parts that architecture value 19 adds to architecture value 7.
The serializer of architecture value 8 was disassembled in full and has both parts.
No HWX of this architecture value was examined, so every statement of this section is decompile-derived.
[Listing](#lst:c38-arch8) gives the call tree.

```text
FillTextSection<8u>
  DumpSegment<8u>(instruction_list, ...)
    DumpSegmentHeader<8u, ZinAneSegmentHeader_V2>(..., ZinIrCodegenTDPartitionStats, ...)
        typed setters (SetEon, SetLiveIns, ...) and DumpSegmentHeaderBranchField<V2>
        (SetBranchEn, BranchTid, TrueBar, FalseBar, TrueSize)
    for each ZinAneTdInstruction:      DumpTask<8u>(..., td_instruction, PackMode, ...)
    for each ZinAneTaskletInstruction: DumpTasklet(...)
```

Listing: The serializer call tree of architecture value 8 (decompile-derived). {#lst:c38-arch8}

The segment header takes its counts from the partition statistics `ZinIrCodegenTDPartitionStats`, which the graph splitter fills.
In v10.305.1, `DumpSegmentHeader` exists for architecture values 8, 10, 11, 17, 19, 20, 24, 26, 28, 31 and 36.
The header version is V1 for 11, V3 for 28, 31 and 36, and V2 for the others.

`DumpTask<8u>` calls `ProcessRegisters` 9 times.
It adds relocations and symbols for the address operands and validates with `GetDontCareRegisters<8u>` and `ValidateNoRelocCommandDuplicates<8u>`.
Its emit loop iterates the register-command list of the descriptor.
The records of this list have a stride of `0x28` and store the packed `word0` at record offset `0x20`.
For each record, the loop builds a `ZinAneRelocationCommand_v11(word0)` and takes its `GetAddress()` as the register address.
The loop calls `ZinAneTdHw_v8::GetRegisterValueFromAddress` for that address and appends the returned word to `__text`.
If bit 15 of `word0` is set, the value at the register address plus 4 is appended as well.

`ZinAneTdHw_v8::GetRegisterValueFromAddress` is piecewise linear over the windows of [table](#tbl:c38-win8).
It returns `*(u32*)(this + base + ((regAddr - window_start) & ~3))`, where `base` is the struct base of the window that contains `regAddr`, and 0 outside all windows.

| Register window | Struct base | Getters covered |
| --- | --- | --- |
| `[0x0000, 0x004c)` | `0x1ec` | Win, Hin, Din, Cin, Cout, Wout, Hout, Dout, NumGroups, transpose and broadcast flags, CommonTaskType |
| `[0x4100, 0x4178)` | `0x35c` | Src1, Src2 and Result ephemeral, circular buffers, PEIndexing |
| `[0x4500, 0x4538)` | `0x3dc` | NE region |
| `[0x4900, 0x492c)` | `0x41c` | NEAccBiasShift, NEPostRightShift |
| `[0x4d00, 0x4e14)` | `0x240` | DmaSrc1 and DmaSrc2 format and interleave, tile compression, texture, gather |
| `[0x5100, 0x5154)` | `0x450` | DmaDst format and interleave, tile compression |
| `[0x5500, 0x5620)` | `0x024` | low struct fields |
| `[0x5900, 0x5930)` | `0x4ac` | NE region |

Table: Register windows of `ZinAneTdHw_v8::GetRegisterValueFromAddress` and the descriptor base of each (decompile-derived). {#tbl:c38-win8}

These eight window starts are the base addresses of the windows of architecture value 19 in [table](#tbl:c38-win19).

`ZinRegisterPacking::Command` is a 12-byte record that `UnpackCommands` reads as `[type:u32][f1:u32][f2:u32]`.
Type 1 is a run of consecutive registers `[base, base + count)`, whereas type 0 terminates the list.
`GetOptimalCommands` merges writes to consecutive registers into runs.
The command list of a compile does not depend on the register values.
Such a fixed command list is consistent with the H13 generator of chapter 37, which overwrites fields in a fixed template.

Every `ZinGetRegisterProgramming<8u>` getter is a one-line field read, so the 48 getters give a dictionary from struct offset to field name ([listing](#lst:c38-td8)).

```text
0x002 ldrh GetTaskSize
0x1ec ldr  GetWin
0x1ee ldrh GetHin
0x1f0 ldr  GetDin
0x1f8 ldr  GetCin
0x1fc ldr  GetCout
0x200 ldr  GetWout
0x202 ldrh GetHout
0x204 ldr  GetDout
0x214 ldr  GetNumGroups          ldr w8,[x0,0x214]; and w0,w8,0x1fff
0x220 ..   HasOutputTranspose / HasSrc1{C,D,H,W}Broadcast / HasSrc2{C,D,H,W}Broadcast
0x221 ldrb HasSrc1Transpose / HasSrc2Transpose
0x224 ldr  GetCommonTaskType     op-type selector
0x2a8 ldr  GetDmaSrc1FormatMode
0x2ab ldrb GetSrc1Interleave
0x2ac ldr  GetDmaSrc2FormatMode
0x2af ldrb GetSrc2Interleave
0x2b8 ldr  IsTileDmaSrc1Compressed
0x2c8 ldr  IsTileDmaSrc2Compressed
0x308 ldr  GetTextureMode / IsTexModeEnabled
0x30c ldr  GetGatherModeIndex{Depth,Group,Height,Plane,Width}Dimension
0x31c ldr  GetTextureSourceDimensions
0x360 ldr  IsSource1Ephemeral
0x364 ldr  IsSource2Ephemeral
0x390 ldr  IsResultEphemeral
0x3ac ldr  GetCircularBuffer{Result,Src1,Src2}
0x3c6 ldrb IsPEIndexingEnabled
0x428 ldr  GetNEAccBiasShift
0x42e ldrh GetNEPostRightShift
0x488 ldr  GetDmaDstFormatMode
0x48b ldrb GetOutputInterleave
0x490 ldr  IsTileDmaDstCompressed
```

Listing: Struct offsets of `ZinAneTdHw_v8` fields from the `ZinGetRegisterProgramming<8u>` getters (decompile-derived). {#lst:c38-td8}

The hardware `NumGroups` at `0x214` is a 13-bit register field.

The `__text` section is a `ZinAneSection` that contains a header, one `DumpTask` block per hardware task descriptor, and any tasklets.
The parts decoded once per architecture value are shared by every operation.
These shared parts are `DumpSegmentHeader<N>` where it exists, `DumpTask<N>`, the `ZinRegisterPacking::PackMode` packing, the header layout, and the field names of `ZinAneTdHw_vN`.
The parts decoded per operation are the fields that each `ZinXxxLayer` sets in the descriptor and its tiling.
The field read by `GetCommonTaskType` selects the operation within the one descriptor.

## Operation catalog

The decode procedure of chapter 37 is applied here to 32 operations.
ANECompiler defines 51 `ANEC*LayerDesc` operations.
The ANEForge runtime [ANEForge2026] exposes 111 native operations on H13, in 68 families keyed by kernel and status.
[Table](#tbl:c38-catalog) names 50 descriptors by group.

| Group | `ANEC*LayerDesc` names |
| --- | --- |
| compute with weights | `Conv`, `Linear`, `MatrixMult`, `GOC`, `DynamicGOC`, `CrossCorrelation`, `CrossProduct` |
| elementwise and activation | `ElementWise`, `ScaledElementWise`, `Neuron`, `Dropout` |
| normalization | `InstanceNorm`, `LayerNorm`, `RMSNorm`, `L2Norm`, `LRN`, `MinMaxNorm` |
| reduction and selection | `Reduction`, `ArgMinMax`, `GlobalArgMinMax`, `Softmax`, `TopK`, `Sort`, `NMS` |
| shape and layout | `Reshape`, `Flatten`, `Unflatten`, `Transpose`, `Concat`, `Pad`, `Tile`, `Broadcast`, `Gather`, `DynamicSlice`, `InputView`, `Shape`, `SpaceToBatch`, `BatchToSpace`, `SpaceToChannel`, `ChannelToSpace`, `PixelShuffle`, `PixelUnshuffle` |
| resample and geometric | `Resize`, `ResizeAs`, `Resample`, `CropResize`, `AffineTransform` |
| composite and other | `Random`, `RingBufferWriter`, `SDPA` |

Table: The operation descriptors of ANECompiler by group. {#tbl:c38-catalog}

Some operations are gated on H13.
`LRN` is rejected for C >= 16, whereas `Resize`, `AffineTransform`, `Resample`, `CropResize`, `TopK`, `Sort` and `Random` are A14 and later.
The operations `identity` and `cast` compile only inside a graph and not alone.
For H13, the compiler also accepts `pad` with zero fill only and `l2_pool` with a kernel of 2 only.
It rejects the windowed form of `slice_update` and every shape of `gather_along_axis`.
The compiler sets these limits, and the decode does not.

## Layouts and windows

The `__text` of an operation is one or more `DumpTask` blocks.
A single-task operation has one block.
The length of this block, the presence of weights, and an op-class selector byte put the operation in one of a few classes ([table](#tbl:c38-layouts)).
The task-type byte at block offset `0x10` is `0x6a` for the convolution family and `0x68` for structural operations.
The op-class selector at block offset `0x20` is `0x24` for compute, lookup-table activation, convolution and structural operations.
This selector is `0x25` for binary elementwise and comparison operations and `0x00` for an auxiliary pass.
The lengths in this section are those of H13 programs.

| Length (bytes) | Weights | Selector | Operations |
| --- | --- | --- | --- |
| 504 | none | `0x24` | abs, relu, square, batch_norm, avg_pool, max_pool, reduce_max, reduce_min, transpose |
| 504 | none | `0x25` | add, sub, mul, maximum, minimum |
| 628 | lookup table | `0x24` | sigmoid, tanh, exp, exp2, erf, elu, leaky_relu, relu6, gelu, clip, inverse, sqrt, rsqrt |
| 628 | packed weights | `0x24` | conv, conv_transpose, matmul, pixel_shuffle, space_to_depth |
| 1016 | none | `0x24` | pixel_unshuffle, reduce_mean, reduce_sum, flatten2d, reverse |
| 1016 | none | `0x25` | concat |

Table: Measured single-task `__text` layouts on H13 and the operations that use each. {#tbl:c38-layouts}

The low byte of the header word at `0x20` is the op class ([table](#tbl:c38-opclass)).
The word at `0x24` is `0x26` for the 628-byte programs and 0 for the 504-byte programs.

| Operation | Header word at `0x20` |
| --- | --- |
| convolution, sigmoid | `0x05025024` |
| elementwise maximum | `0x00026925` |
| channel argmax | `0x01025024` |
| average pooling | `0x00025024` |

Table: Measured header word at `__text` offset `0x20` for four operations. {#tbl:c38-opclass}

The 504-byte programs parse under the window rule of architecture value 7 (chapter 37), with eight windows instead of seven.
[Table](#tbl:c38-win504) gives the windows of an elementwise maximum.
The last window ends at offset `0x1f8`, since `0x28` + 4 x 116 = 504 bytes.

| Window base | Registers | `__text` offset |
| --- | --- | --- |
| `0x1f800` | 18 | `0x28` |
| `0x1f8c8` | 12 | `0x74` |
| `0x0` | 16 | `0xa8` |
| `0x13800` | 28 | `0xec` |
| `0x4800` | 18 | `0x160` |
| `0x8800` | 4 | `0x1ac` |
| `0xc800` | 5 | `0x1c0` |
| `0x17800` | 7 | `0x1d8` |

Table: Measured register windows of the 504-byte program of an elementwise maximum on H13. {#tbl:c38-win504}

The window structure of the 504-byte and 628-byte programs differs only in the per-channel table.
The 504-byte program emits 18 and 12 registers there and skips the run from `0x1f848` to `0x1f8c4`, where the 628-byte program emits 62 registers.
The skipped run is the bank offsets and strides of the weights (chapter 37).
A weightless operation has no `__kern_0` and none of these registers, which confirms that they belong to the weights.

## Selectors within a layout

The decode procedure of chapter 37 applies to any operation.
Each register of a program captured at a few channel counts is classified by a formula across the captures and named from the `ZinGetRegisterProgramming` dictionary.
For the elementwise maximum, 109 of the 126 four-byte words of the program are constant.
The other 17 classify with the vocabulary of the convolution.
These are the channel count at two registers, the N-stride `1024*C` at the registers of the two inputs and the output, and the tile strides `32*C`.
The kernel area `KA` in `bs` is the only operation-specific quantity, and it is absent for a weightless operation.

A register map is turned into a generator, whose output is compared with the capture.
The field vocabulary is Cin, Cout, `4*Cin`, `4*Cout`, `Cin/8`, `32*Cin`, `1024*Cin`, `1024*Cout`, `bs`, `k*bs`, the packed `Win | Hin`, `Q`, `16*Q` and `0xA0 + 4*ceil(log2(Cout/16))`.
For the 3 x 3 convolution, the generator is byte-exact with no residual.
For the 5 x 5 convolution and the matmul, only the perf byte is not reproduced.
For the elementwise maximum, the perf byte and four DMA tile-size fields are not reproduced.

A field inferred from captures is only as wide as the captures made it vary.
A leave-one-out test on the convolution ramp derived the field at `0xb0` as two bytes, because `15*bs` stayed below 65536 in seven of eight shapes.
The held-out 64 x 64 shape, for which `15*bs` is 69120, overflowed this width.
Since the ramp fields are 32-bit registers, the generator widens a ramp field to four bytes whenever the four-byte formula still matches every capture.
After this change, the leave-one-out test is byte-exact for all eight shapes.

Operations that share a layout differ in a selector field or a table, so a family is one emitter ([table](#tbl:c38-families)).

| Family | Operations | Shared | Per-operation difference | Byte-exact |
| --- | --- | --- | --- | --- |
| binary elementwise | add, sub, mul, maximum, minimum | 504-byte layout and shape fields | dword at `__text` `0x1b0` | 5 operations at C = 16, 32 and 64 |
| lookup-table activation | sigmoid, tanh, exp, exp2, gelu, erf, elu, leaky_relu, clip, relu6 and others | 628-byte layout | fp16 scale at `__text` `0x250`, 2048-byte table in `__kern_0` | 10 activations from one skeleton and a scale |
| comparison | equal, not_equal, greater, greater_equal, less, less_equal | `__text` and `__const` | 3072-byte table in `__kern_0` | six of six share the program |
| pooling | avg_pool, max_pool | 504-byte template | two-byte selector | |
| minmax reduction | reduce_max, reduce_min | 504-byte template | two-byte selector | |
| accumulating reduction | reduce_sum, reduce_mean | 1016-byte template | two-byte selector, scale at `0x3be` | |

Table: Measured operation families on H13 and the field that selects the operation within each. {#tbl:c38-families}

For the accumulating reduction, the scale at `0x3be` is present because a mean is a sum divided by N.

For the binary elementwise family, the selector is the dword at `__text` `0x1b0`, with the operation code at `0x1b0` and the mode at `0x1b2` ([table](#tbl:c38-eltwise)).
By the offsets of [table](#tbl:c38-win504), this dword is the first register after the header of the `0x8800` window at `0x1ac`.
The shape fields are the same for all five operations.

| Operation | Dword at `0x1b0` |
| --- | --- |
| add | `0x00080000` |
| sub | `0x000c0000` |
| mul | `0x00080004` |
| maximum | `0x00080008` |
| minimum | `0x0008000c` |

Table: Measured elementwise selector values on H13. {#tbl:c38-eltwise}

Thus, an operation is selected within a layout in one of three ways, all of which are reproduced byte-exact.
These are a selector field in `__text` for the binary elementwise family, a scale immediate and a swappable table for the activations, and a table alone for the comparisons.

## Activation lookup table

The `__text` of the lookup-table activations differs in two bytes at `0x250` of the shared 628-byte layout.
These two bytes are an fp16 input scale.
For most activations the scale is `0x3c00` (1.0), and for exp it is `0x3dc5` (log2 e), since the hardware computes a base-2 exponential.
The activation function is the 2048-byte lookup table in `__kern_0`.
The same table is used for exp and exp2.

The activation unit is a 33-knot piecewise-linear table, `ane_nonlinear_lut_v1`, over the fixed domain [-4, 4] in steps of 0.25.
All of its values are fp16 ([table](#tbl:c38-lut)).

| Offset | Content |
| --- | --- |
| `0x0c` | 33 knot values `f(i/4 - 4)` |
| `0x4e` | 32 deltas |
| `0x92` | half-width 4.0 |

Table: The `ane_nonlinear_lut_v1` table format. {#tbl:c38-lut}

A named activation is a filled table, whereas the custom activation `kZinIrNonLinearCustomLUT` takes a raw table.
The custom parser `ZinParseCustomNeuronUnit` reads the keys Version, Mode, CopySign, AntiSymmetric, InAbs, InterceptLeft and InterceptRight, a 32-entry left table, and a 32-entry split table.
A reimplementation of the format reproduces the sigmoid knots of the engine with zero fp16 error.
In order, the silicon computes a linear stage, a pointwise table, and a second linear stage.
The coefficients and the tables are programmable, but the arithmetic and the control flow are not.
Custom activation injection is gated on H17s.

## Compound operations and the front end

A compound operation is several `DumpTask` blocks concatenated after the segment header.
The block boundaries are found from the task-header word `0x00fff8xx` at block offset `0x10`.
The blocks reuse the single-task layouts ([table](#tbl:c38-compound)).

| Operation | Block offsets | Block types | Block sizes (bytes) | Reused layout |
| --- | --- | --- | --- | --- |
| instance norm | `0x0`, `0x200`, `0x400` | `0x68`, `0x00`, `0x6a` | 512, 512, 504 | third block is the elementwise layout |
| depth-to-space | `0x0`, `0x300` | `0x68`, `0x6a` | 768, 628 | second block is the convolution layout |

Table: Measured block structure of two compound operations on H13. {#tbl:c38-compound}

A compound operation is emitted by splitting the program into blocks, which are mapped one by one and concatenated.
The other distinct-length layouts split in the same way.
Examples are 1140 bytes for l2_pool, 1272 bytes for log, div and crop, 1908 bytes for pow, and 3064 bytes for softmax.

One front end takes an operation name and a shape and returns the HWX section bytes without the compiler.
This front end is byte-exact for 32 operations.
For 5 binary elementwise and 5 convolution-family operations, the `__text` is synthesized for channel counts that were never captured.
The 10 activations, 6 comparisons, 2 pooling operations, 2 minmax reductions and 2 accumulating reductions are reproduced from a reference capture at the captured shape.
The convolution family uses the derived field formulas, so the program for a new channel count is byte-exact.
The selector families take the data table from the reference capture, because the diffs within a family show that the table is data and not program.
The section bytes are wrapped in a complete container for five input and output topologies by the container rules of chapter 37.

## Open items

The 480-byte H17s `__text` is not parsed into windows.
One warm-attach capture of the compiler on the M5 Pro would give this layout.
The capture needs a breakpoint on `ProcessRegisters` (count in `x1`, base address in `x2`, output pointer in `x3`), on the four direct writes, and on the two `GetRegisterValueFromAddress` calls of `DumpTask<19u>`, and it logs the output offset of each.
The `__text` generator exists for H13 and for three shapes on H17s.
The 472-byte and 476-byte H17s skeletons are not written, and every operation layout of this chapter is an H13 layout.
No HWX of architecture value 8 was examined.

Other items are open on both chips.
The work-unit count and the DMA amounts of the perf byte are not reproduced.
The `__text` registers for wide inputs and for a stride other than 1 have no closed form.
The kernel hash is not validated for a stride other than 1, for rectangular kernels, or for formats other than fp16.
A layer above the memory budget is split into several tasks.
The kernel names of the partitions are reproduced, but the `__text` of a multi-task convolution is not generated.
The `SocParamsData` fields and most HAL fields are unnamed.
The container rules, the weight packing and the kernel hash are measured on H13 and H17s only.

## Apple documents

No public Apple document describes the HWX register program, the per-architecture serializers, or the `ane_nonlinear_lut_v1` table format.
Everything in this chapter is measured from compiled programs or decompile-derived from the compiler binary.
