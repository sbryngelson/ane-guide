# 23. Program and container format

> A compiled network is delivered to the engine as two layered files.
> The upper file is the dispatch descriptor, a FlatBuffer that names the operations and binds the buffers.
> The lower file is the hardware container, a Mach-O-shaped file with the magic `0xbeefface` that stores the register-write program and the weight banks.
> The descriptor size follows the dispatch count and not the operation count.
> A fused graph of any depth reduces to one inference operation between an input cast and an output cast.
> A bridge cut adds one inference operation per segment.
> Between the two files is the hardware task descriptor, a register image in seven groups that is `ZinAneTdHw_v7` on the M1.
> The image is serialized sparsely as 44-byte records whose buffer bases are relocation slots that are resolved at load.

## Two layers

A model passes through six on-disk and in-memory forms ([Table](#tbl:c23-forms)).

| Stage | Format | Tag | Role |
| --- | --- | --- | --- |
| Intermediate-language text | text | versioned `3520.4.1` | the compiler's input |
| Network description | property list | version `1.0.10` | the layer and wiring graph |
| Hardware container | Mach-O shape | `0xbeefface` | register-write program plus weights |
| Dispatch descriptor | FlatBuffer | vtable `0c00 1400 0400 0800` | the operation chain the runtime submits |
| Loaded program image | Mach-O shape, signed | `0xbeefface` | the same container, virtualized per load |
| Firmware container | sectioned blob | `ANEH` / `ANEP` / `ANES` | the on-package load form |

Table: The six on-disk and in-memory forms of a model, with the format, identifying tag, and role of each. {#tbl:c23-forms}

For one network, the compiler produces a dispatch descriptor and a hardware container that are cached together.
The dispatch descriptor is above the operation level of the intermediate language and gives the operation chain as a parametric program structure, in which each operation is reduced to an argument frame and a kernel attribute blob.
The hardware container is below that level.
This container is a Mach-O-shaped file with the magic `0xbeefface` that stores the register-write stream, the weight coefficients laid out for the streaming datapath, and the typed input and output layout.
The loaded program image has the byte format of the hardware container and is the on-disk container after the address relocations are resolved.

The [figure](#fig:c23-stack) shows the dispatch descriptor above the hardware container, which contains the task-descriptor register groups that control the DMA engines and the multiply array.

```mermaid
%% caption: The program format, with the dispatch descriptor over the hardware container over the task-descriptor register groups that control the DMA engines and the multiply array. {#fig:c23-stack}
flowchart TB
  E5["Dispatch descriptor, FlatBuffer, format_version 4"] --> HWX
  subgraph HWX["Hardware container, Mach-O shape, magic 0xbeefface"]
    TD["Hardware task descriptor, ZinAneTdHw_v7, seven register groups"]
  end
  TD --> DMA["Tile-DMA and kernel-DMA engines, relocation-slot bases"]
  TD --> MUL["Multiply-accumulate array, op-mode and dimension registers"]
```

## Dispatch descriptor

The dispatch descriptor is a FlatBuffer whose root table has four fields.
The root layout was obtained from the serializer method set and validated byte for byte against a real descriptor ([Table](#tbl:c23-root)).

| Field | Voffset | Contents | Type |
| --- | --- | --- | --- |
| 0 | 4 | the symbol and section name vector | `symbol_names: [string]` |
| 1 | 8 | build-info key and value pairs | `build_info: BuildInfo` |
| 2 | 12 | the section descriptor vector | `sections: [Section]` |
| 3 | 16 | inline scalar, value `4` | `format_version: int` |

Table: The four fields of the dispatch-descriptor root table, with their vtable offsets, contents, and types. {#tbl:c23-root}

The set of operations that the descriptor can contain is fixed.
The serializer instantiates one attribute-serialization template per operation kind, which gives twelve instantiations that enumerate the complete set.
[Listing](#lst:c23-schema) gives the recovered root table and operation-type enumeration.

```fbs
// E5Program root table, recovered from the E5Serializer symbol family
// and validated against a real H13C dispatch descriptor (3816 B).
table E5Program {
  symbol_names: [string];     // operation, tensor, and section names
  build_info: BuildInfo;      // compiler version and source path k/v
  sections: [Section];        // per-operation arg_frame + op_attrs refs
  format_version: int;        // observed == 4
}

enum OpType : ubyte {
  Cast, AneInference, EirInference, CpuInference, BnnsCpuInference,
  MlcCpuInference, MpsGraphInference, E5MinimalCpu, Quant, Dequant,
  Barrier, JitCall            // ordinals inferred; membership measured
}
```

Listing: The recovered FlatBuffer schema for the dispatch-descriptor root table and the twelve-member operation-type enumeration. {#lst:c23-schema}

The schema was recovered from the serializer symbol family and not from embedded reflection, since the runtime strips the binary schema and the schema source.
The `E5Serializer` method set has one serializer method per schema table and one instantiation of the attribute-serialization template per operation kind.
Thus, the symbols give the table list and the operation-type enumeration directly.
[Table](#tbl:c23-serializers) pairs each demangled serializer method with the schema table or operation-type union that it proves.

| Demangled serializer method | Schema element it proves |
| --- | --- |
| `SerializeFunction` | `table Function` |
| `SerializeBlock` | `table Block` |
| `SerializeOperation` | `table Operation` |
| `SerializeOpArgFrame` | the `__arg_frame` section of an operation |
| `SerializeOperand` | `table Operand` |
| `SerializeIOPort` | `table IOPort` |
| `SerializeAliasSymbol(string, uint, uint)` | `table AliasSymbol{name, symbol_index, addr_offset}` |
| `SerializeBuildInfo` | `table BuildInfo` |
| `SerializeOpAttrs<CastOpT>` and 11 more | `union OpAttrs` and `enum OpType` |

Table: The dispatch-descriptor serializer methods and the schema table or operation-type union that each proves. {#tbl:c23-serializers}

The tensor descriptor and the surface descriptor each have a fixed field list.
[Listing](#lst:c23-tensordesc) reproduces this list, which was taken verbatim from one runtime type-encoding string.

```c
/* TensorDescriptor, the per-operand layout record, from the runtime type encoding.
   Q = u64, i = i32; the two leading pointers are runtime-only and not serialized. */
struct TensorDescriptor {
  void    *data, *reserved;     /* runtime pointers, not on the wire */
  uint64_t dim[4], stride[4];
  uint64_t width, height, channels, batch_number, sequence_length;
  uint64_t stride_width, stride_height, stride_channels;
  uint64_t stride_batch_number, stride_sequence_length;
  int32_t  storage_type;        /* the element-type code */
};
```

Listing: The tensor and surface descriptor field list, recovered verbatim from a runtime type-encoding string. {#lst:c23-tensordesc}

The canonical program shape is a fused compute operation between an input format cast and an output format cast.
A network that fuses to one engine dispatch decodes as `Op0_Cast` followed by `Op1_AneInference` and `Op2_Cast`.
The input cast converts the host half-precision layout to the engine-internal interleaved layout, and the output cast converts it back.
The single inference operation is the entire fused graph.

Each operation has an argument frame, which names the operand binding and the per-axis tensor layout, and an attribute blob, which sets the kernel parameters.
The attribute blob is a nested FlatBuffer sub-descriptor and not expanded microcode.
The byte diversity of the blob is low at 0.19, as for a structured and sparse record.
The descriptor size also does not change with the compute shape, since a contraction over an inner dimension of 64 and one over an inner dimension of 256 produce the same descriptor size.
Thus, the compute shape is a parameter that the descriptor records.

A one-operation graph and a six-operation fused graph both reduce to a single inference operation of the same size, so the descriptor is depth-invariant.
The descriptor size instead follows the dispatch count, since a bridge operation that cuts the graph into three segments produces three inference operations and a larger descriptor.

## Hardware task descriptor

The hardware task descriptor is the register-level program that the engine runs.
Each group in the table below is a block of register writes that configures one engine unit.

| Group | Struct base | Registers | Register base | Contents |
| --- | --- | --- | --- | --- |
| Kernel and common | `+0x2c` | 34 | `0x5500` | kernel-DMA enable, format, stride, task type, network id |
| Dimensions | `+0xfc` | 19 | none | input and output width, height, depth, channels, groups, transpose |
| Tile DMA | `+0x150` | 69 | `0x4d00` | the three tile-DMA engines: enable, cache hints, base address, strides |
| Element-wise and planar | `+0x26c` | 30 | `0x4100` | element-wise and planar-engine config, padding mode |
| L2 and texture | `+0x2ec` | 14 | `0x4500` | L2 source and result config, texture mode |
| Kernel format and op mode | `+0x32c` | 11 | `0x4900` | op mode, kernel alignment, sparse and palette format, bias enables |
| L2 result | `+0x360` | 21 | `0x5100` | L2-result base, strides, wrap, result format |

Table: The seven register groups of the hardware task descriptor, each with its struct base offset, register count, addressable aperture base, and contents. {#tbl:c23-td-groups}

The hardware task descriptor is between the parametric attribute blob and the register-write records that the engine executes.
For the M1 generation, it is the versioned descriptor `ZinAneTdHw_v7`, a flat register image that the compiler fills field by field and then serializes into address and value pairs.
This image is partitioned into the seven groups of [Table](#tbl:c23-td-groups).
The descriptor is instantiated under a different version number for each silicon family.
The byte offsets, register addresses, and field widths change between versions.

The version number is the internal architecture value of the compiler and not the H-number of the chip (decompile-derived).
The compiler reads the subtype from `ZinTdCodegenParams[0x38]`, maps it through `archTable` to the architecture value, and serializes with `FillTextSection<arch>`.
The container header stores the subtype as its `cpusubtype`.
For the H13, subtype 4 maps to architecture 7, consistent with a live capture of an M1 compile in which `FillTextSection<7u>` runs (measured).
Chapter 35 gives the table for the other chips.

The dimension fields in the listing above are the H13 version-7 values, confirmed against the version-7 setters.
The register-group table and the relocation map of this section instead carry the architecture-10 descriptor addresses, recorded under the label v10 and reproduced unchanged.
Architecture 10 belongs to subtype 8 and not to the H13, so those addresses are not the H13 version-7 layout; the manual's version-10 figures are a uniform eight-byte skew of the v10.205.4 architecture-10 descriptor.

The dimension fields give the hardware encoding behind the per-axis size limits.
Spatial dimensions are 15-bit and channel dimensions are 17-bit, as read from the register getters and confirmed against the vendor's field symbols.
[Listing](#lst:c23-td-fields) gives each field with its descriptor offset and bit mask.

```c
/* ZinAneTdHw_v7 dimension fields, struct offsets on the descriptor base.
   Offsets, names and widths confirmed against the v7 setter disassembly. */
Win        @0x1d4 bits[0:14]   mask 0x07fff   /* input width,  15-bit, reg 0x0  */
Hin        @0x1d4 bits[16:30]  mask 0x07fff   /* input height, 15-bit, reg 0x0  */
Cin        @0x1e0             mask 0x1ffff   /* input channels,  17-bit, reg 0xc  */
Cout       @0x1e4             mask 0x1ffff   /* output channels, 17-bit, reg 0x10 */
OCGSize    @0x1f0 bits[10:12]  mask 0x07      /* output-channel-group, 3-bit, reg 0x1c */
numGroups  @0x1f8             mask 0x1fff    /* conv groups, 13-bit, reg 0x24 */

/* The four DMA engines. Base addresses are relocation slots, resolved
   at load; strides and formats are written in-image. */
TileDMASrc1 base   reloc reg 0x1344   /* input tile read  */
TileDMASrc2 base   reloc reg 0x134a   /* second operand   */
TileDMADst  base   reloc reg 0x1442   /* output tile write */
KernelDMASrc       group G0 @0x2c     /* weight banks, up to 16 sub-buffers */
```

Listing: The dimension and direct-memory-access fields of the hardware task descriptor, with their descriptor offsets and bit masks. {#lst:c23-td-fields}

The compiler does not write buffer base addresses into the image at compile time.
Each base address is left as a named relocation slot, keyed by a register address, into which the loader patches the device address.
The full v10 address-register relocation table covers the input tile, the second operand, the output tile, and four kernel coefficient streams ([Table](#tbl:c23-reloc)).

| Relocation register | Slot |
| --- | --- |
| `0x1344` | input tile read base |
| `0x134a` | second-operand read base |
| `0x1442` | output tile write base |
| `0x1554` | kernel bias stream |
| `0x1558` | kernel post-scale stream |
| `0x155c` | kernel palette-lookup stream |
| `0x1560` | kernel activation-lookup stream |

Table: The v10 relocation-register map of the address slots that are left symbolic at compile time and patched to device addresses at load. {#tbl:c23-reloc}

The four weight sub-streams (bias, post-scale, palette lookup, and activation lookup) each have a relocation slot.
Thus, a convolution with a folded batch normalization lowers to four independent weight streams.
Each direct-memory-access stride is a 26-bit signed field at bit 6 of its register word and is range-checked against a per-chip bound table.
The element strides of a tensor become these register words, with a row stride, a channel stride, a depth stride, and a group stride per engine.

The loader patches more than buffer bases.
Each relocation is a custom bar that writes a resolved value into an exact descriptor bit-field named by its register, bit offset, and bit width.
The resolved value is a device address, an on-chip-memory data-set identifier, or a buffer offset.
Runtime-variable shapes and strides are bound separately as live-in parameters.
Each live-in parameter is tied to a named procedure input and range-checked against a start, stop, and step, so one compiled program serves a range of input shapes without recompiling.

The descriptor layout is versioned per silicon generation, so the M1 builds the v7 image and other generations build a different version under the same family of accessors.
The dimension block, the relocation-register addresses, and the field widths all change between versions.
The M1 image omits the compute-cache direct-memory-access engine entirely, as every setter for the on-chip atomic, counter, and wait-event primitives asserts that it is unsupported on this architecture.
This omission is the silicon-level reason that a resident in-place state buffer cannot be expressed on the M1, where a shared buffer is used instead.
Any tool that reads task-descriptor bytes must dispatch on the version number.

The serializer emits the image sparsely, in that a register is written to the stream only when its value differs from the architectural default.
Thus, a small contraction yields only six to eight records.
Each record is a fixed 44 bytes and contains a count marker, the register address in one IOMMU aperture, and one or two device addresses in a second aperture that are written to the DMA base-address registers.
The register addresses are per-load device addresses that the IOMMU virtualizes, so the same logical register resolves to different addresses across loads.

## A decoded program

A 64-to-64 half-precision linear layer with an identity weight matrix is the smallest real program on the M1 host that includes a resolved layout sidecar.
Its container is a Mach-O-shaped file with the magic `0xbeefface`, a pseudo-architecture marker, and the executable file type.
The resolved frame has a `[1, 1, 1, 64]` half-precision input, a `[1, 1, 1, 64]` half-precision output, and strides of 128 bytes throughout.

The container maps each external tensor and the weight bank to a separate page-aligned aperture in the engine virtual address space, which has base `0x30000000` ([Table](#tbl:c23-segmap)).

| Segment | Section | Virtual address | Size | Protection | Role |
| --- | --- | --- | --- | --- | --- |
| guard | none | `0x00000000` | `0x4000` | none | guard page |
| input | const | `0x30008000` | `0x80` | read | input aperture |
| output | data | `0x3000c000` | `0x80` | write | output aperture |
| text | text | `0x30010000` | `0x474` | read and execute | register-write program |
| weights | kernel | `0x30018000` | `0x2000` | read | weight coefficients |

Table: The segment map of the decoded identity linear layer container, with the virtual address, size, protection, and role of each segment. {#tbl:c23-segmap}

The segment protection encodes the hardware read and write direction, with read for the input and the weights and write for the output.
Two named port descriptors, each with a 24-byte body of `{byteSize, apertureVA, nameRef}`, form the external binding table.
These descriptors bind `t0` to the input aperture and `t2` to the output aperture.

The register-write program in the text section is 0x474 bytes.
This program has a 12-byte header followed by a sparse packed register image of exactly two task-descriptor blocks, an input layout-convert and the fused matrix-multiply.
The two blocks match the two operations that the symbol table names.
[Table](#tbl:c23-regprog) decodes the program record by record.

| Offset | Bytes | Meaning |
| --- | --- | --- |
| header | `00 00 00 00 00 00 9c 00 08 04` | size and version words, register-count base `0x408` |
| TD-0 +0x010 | `28 00 00 00 ...` | record marker `0x28`, a tile-DMA base relocation slot |
| TD-0 +0x034 | 16 times `80 00 00 00` | per-group value `0x80` for the 16 output-channel-group partitions |
| TD-0 +0x0c8 | `21 a0 00 50 41 20 00 00` | register `0x5021` set to `0x2041`, the kernel-common record |
| TD-0 +0x128 | `31 20 00 01` | op-config descriptor `0x2031`, starts the operation |
| TD-1 +0x234 | 16 times `81 00 00 00` | the second descriptor's 16 partitions |
| TD-1 +0x274 | `00 02 04 ... 1e` | the 16 output-channel-group offset indices |
| TD-1 +0x470 | `31 20 30 01` | op-config descriptor variant, terminates the program |

Table: The register-write program decoded record by record, with the offset, bytes, and meaning of each record. {#tbl:c23-regprog}

The 16-wide register runs are the binary form of the 16 output-channel-group partitions, with one entry per weight sub-kernel.
The kernel-common record `0x5021` set to `0x2041` is identical in both descriptor blocks and matches the program-manager log of the firmware byte for byte.

A live M1 program image has the same shape in the task-descriptor stream.
Its text section contains three chained `ZinAneTd<7u>` records, which are linked by a next-record pointer at offset `+0x1c` and followed to a null terminator.
Each operation descriptor has a 32-bit opcode word, which [Table](#tbl:c23-opcodes) lists for the three operations of this program.

| Operation | Opcode word |
| --- | --- |
| Convolution | `0x5042a063` |
| Reduce-mean | `0x5000a021` |
| Matrix multiply | `0x5000b021` |

Table: The version-7 codegen opcode words of three operations decoded from a live M1 task-descriptor stream. {#tbl:c23-opcodes}

These opcode words are the version-7 H13 codegen opcodes.
The operations share the high half-word, `0x5042` or `0x5000`, and are distinguished by the low 16 bits.
The full operation identity is spread across the lookup-table and configuration words as well as the opcode word.
The container ends with an `LC_THREAD` trailer that contains the procedure and tensor names `main_ane`, `t0_ane`, and `t5_ane@output`.

The container header is a 32-byte Mach-O-shaped block ([Table](#tbl:c23-header)).
Its load-command census names the binding and configuration records that the loader walks.

| Offset | Field | Value | Meaning |
| --- | --- | --- | --- |
| `0x00` | magic | `0xbeefface` | engine compute executable |
| `0x04` | cputype | `0x80` | engine pseudo-architecture |
| `0x08` | cpusubtype | `0x4` | the H13 codegen revision |
| `0x0c` | filetype | `0x2` | executable |
| `0x10` | ncmds | 15 | load-command count |
| `0x14` | sizeofcmds | `0x32d8` | load-command bytes |
| `0x18` | flags | `0x200000` | |

Table: The hardware-container header fields of the decoded identity linear layer, with the value and meaning of each field. {#tbl:c23-header}

The 15 load commands of this container are seven segment commands, two input and output port descriptors, three operation descriptors, one build-info banner, one source-note, and one symbol table.
Two ports and three operation descriptors are the signature of a single-input, single-output graph, which has one header descriptor that lists the aperture bases and one descriptor per engine pass.
The header operation descriptor has an aperture-address table that pre-resolves the segment bases to the engine virtual map, which the input-output memory-management unit re-virtualizes per load.

The build-info banner records verbatim the compiler invocation that produced the container.
The banner names the toolchain (`zin_ane_compiler v9.509.0` and the intermediate-language component `3520.4.1`), the target, and the live flag set.
[Listing](#lst:c23-buildinfo) reproduces the target selector and the streaming and cache policy entries of the flag set.

```text
-t h13g                              target H13, the M1 engine
--fl2-cache-mode=resident            keep the L2 working set resident
--fkernel-rewind=enabled             kernel-stream rewind
--split-kernel-section=true          split the weight section
--max-kernel-section-size=134217728  128 MB weight-section ceiling
--e4m3-overflow-setting=Saturate     fp8 overflow policy: clamp, not NaN
--memcache-size=4194304  --bss-limit=3221225472
--foptimize-ne-utilization=true  --enable-global-cw-optimization=true
-i  .../model.mil   -o  .../model.hwx.tmp
```

Listing: The build-info banner entries for the target selector and for the streaming, cache, and fp8 policy flags. {#lst:c23-buildinfo}

The container is self-describing.
Its symbol table lists the 24-entry element-type catalog with range encodings, in which half-precision is type 5, the 8-bit floating form is type 16, and the 4-bit integer is type 23.
The symbol table also lists the per-axis stride frame of each tensor as a typed array.
[Listing](#lst:c23-typecat) reproduces the catalog and the stride frame.

```c
void:t1  int8:t2=r2;0;127  uint8:t3  int16:t4  float16:t5=r1;2;0  float:t6=r1;4;0
... e4m3:t16=r1;1;0 ... int4:t23=r1;-8;7
t0:t44=ar1;0;1; s128n: s128c: s128h: s2w:5   // batch, channel, height, width strides
```

Listing: The container's element-type catalog and per-axis stride frame. {#lst:c23-typecat}

The container stores each weight tensor at a decoded symbol region with a fixed tiling.
A convolution weight has a `0xC0`-stride layout and a matrix-multiply weight has a `0x40`-stride layout ([Table](#tbl:c23-wtstride)).
A weight-value edit leaves the program descriptor unchanged, so weights are patchable in place.

| Weight kind | Tiling stride |
| --- | ---: |
| Convolution weight | `0xC0` |
| Matrix-multiply weight | `0x40` |

Table: The decoded weight-region tiling stride per weight kind, a fixed layout under which a host patches weight values without recompiling. {#tbl:c23-wtstride}

The weight bank has 16 sub-kernels at a 512-byte stride.
The decoded bytes prove the model, since only 64 of the 8192 bytes are nonzero and each is the half-precision value `0x3c00` that equals 1.0.
These values are laid one per partition across the 16 sub-kernels and form the diagonal of a 64-by-64 identity matrix.
Thus, the container is the complete compiled form of an identity linear layer that copies its input through the multiply-accumulate array.

The dispatch descriptor and the container correspond to one network at a time.
A stateful recurrent model with one input and five held states decodes as six input casts, one fused inference operation, and six output casts, with its state buffers laid at 16-kilobyte strides.
The whole fused graph is still a single inference operation and a single dispatch.

## On-disk container, decoded segment by segment

A second M1 sample, a 64-kibibyte `h13g` container, confirms the same format.
Its segment map, `+0x1c` next-record chain, `0xC0` and `0x40` weight strides, build-info banner, and element-type catalog all match the identity-layer decode above.
The remainder of this section gives what the second sample adds.

The header magic shows that the format is a Mach-O variant and not a Mach-O proper.
The magic `0xbeefface` is the little-endian bytes `CE FA EF BE`, where a real 64-bit Mach-O has `0xfeedfacf`.
After these four bytes are patched, `otool` and `rabin2` parse the file, whereas the in-kernel loader accepts the engine magic directly.

The segment commands name the `__FVMLIB`, `__TEXT`, and `__KERN_0` regions.
The two `__FVMLIB` windows declare the input and output tensors with `fileoff` and `filesize` both zero.
Thus, these windows have no on-disk bytes and exist only as virtual-memory declarations, which the kernel maps into the address-translation aperture at submit time.
The window sections align to the `0x4000` page granule of the address-translation unit (16 kibibytes), whereas the task-descriptor and weight sections align to the `0x40` engine tile granule (64 bytes).
Two window-binding load commands, each a `{u32 size, u32 pad, u64 vmaddr, char name[8]}` record, bind the symbolic names `t0_ane` and `t5_ane` to the input and output virtual addresses.

### Task-descriptor linked list

This sample has three `ZinAneTd` records linked through the `+0x1c` next-offset field, from `0x000` to `0x300` to `0x500` to the terminator.
Each descriptor header decodes into the fields of [Table](#tbl:c23-td-header), which include the next-offset field that chains the list.

| Offset | Field | Meaning |
| --- | --- | --- |
| `+0x00` | index and flags | a 16-bit index plus a flags high byte, where `0x03` marks the last or barrier record |
| `+0x04` | size | a per-descriptor size or latency field |
| `+0x08` | op and engine config | an operation-kind word whose low byte distinguishes the engine pass |
| `+0x10` | config mask | an engine configuration mask sharing a `0x00fff8xx` prefix across records |
| `+0x18` | DMA word | the direct-memory-access or compute descriptor word |
| `+0x1c` | next offset | the byte offset of the next descriptor, zero at the tail |

Table: The decoded header fields of a `ZinAneTd` task descriptor, including the next-offset field at `+0x1c` that chains the list. {#tbl:c23-td-header}

The weight bases that each descriptor consumes are in an inline array of relocations against `__KERN_0` and not in the header.
The twelve relocations on `__text` are the tile base offsets, eight for the first weighted descriptor and four for the third.
The middle descriptor has no kernel relocation, so it is a non-weighted pass such as an activation, reshape, or pool.

### Weight tiling and the per-lane naming

The `__kern_0` section stores the half-precision weight coefficients in 64-byte-aligned tiles, with one tile per engine compute lane.
The symbol table names the tiles `K<sha256>_ne_<i>`, where the index `i` selects the lane.
For the first weight in this sample, `K596A4B73…`, there are eight tiles `_ne_0` through `_ne_7` at the `0xc0`-byte convolution stride of `3 × 64`.
For the second weight, `KE125552B…`, there are four tiles `_ne_0` through `_ne_3` at the `0x40`-byte matrix-multiply stride.
Each of these tiles is a small weight padded up to the 64-byte tile granule.
The symbol table also lists tiles `_ne_4` through `_ne_15` for the second weight, which all point at the section end as empty sentinel tiles for the unused lanes.
The `desc` field is zero for these sentinel tiles and `0x0002` for the live tiles.
In this sample, a weight is split into `min(8, lanes)` tiles that are each padded to a multiple of 64 bytes and laid out contiguously.
Each descriptor references tile `i` by its 64-byte-aligned offset through a relocation.

The `min(8, lanes)` rule describes this sample and is not general.
In general, the compiler divides the output channels of a convolution over 16 banks by a balanced split.
For `q, r = divmod(Cout, 16)`, bank `b` has `size[b]` channels, equal to `q + 1` when `b < r` and to `q` otherwise.
The bank size is `round_up(2*size[b]*Cin*Kh*Kw, 64)` bytes.
This rule reproduces the compiled `__kern_0` byte for byte for `Cout` from 16 to 64, including values that are not multiples of 16 (measured on the M1).

The 64 hex digits of the name are the uppercase SHA-256 of a fixed descriptor of the kernel shape (measured).
This descriptor is 237 bytes for a convolution that compiles to one kernel and 430 bytes for each partition of a split kernel.
The name does not depend on the weight values and is not the hash of `__kern_0`.
Chapter 37 gives the descriptor, the byte-level `__text` layout, and the perf byte.

### Stabs-style shape descriptors

The shapes of the input and output tensors are given by stabs-style type descriptors, which are the symbol-table entries with symbol type `0x20`.
Each descriptor is an `s<stride><axis>` byte-stride list over the four axes `n` for batch, `c` for channel, `h` for height, and `w` for width.
[Listing](#lst:c23-stabs) gives the descriptors of the bound input and output.

```c
t0_ane  (input,  vm 0x30000000):  s8192n / s1024c / s64h / s2w
t5_ane  (output, vm 0x30004000):  s64n   / s64c   / s64h / s2w
```

Listing: The stabs-style shape descriptors of the bound input and output tensors, which encode the per-axis byte stride. {#lst:c23-stabs}

The input strides describe an eight-channel tensor packed channel-major into the 64-byte tile and 16-kibibyte page tiling.
The width stride of 2 bytes is one half-precision element, the height stride of 64 bytes is one tile row, and the channel stride of 1024 bytes is sixteen height rows.
The same symbol table enumerates the full hardware element-type catalog, which is the wider set decoded in the element-type enumeration section below.

### Build manifest

The build manifest matches the banner decoded above and also names the bundle `com.apple.ANECompilerFramework`.
Three `LC_THREAD` commands store the per-engine register and thread state.
These context-restore blobs are pushed by the kernel before it launches the descriptor chain.

## Element-type and operation enumerations

The serialization element-type enumeration that the descriptor uses for an operand is a closed set of eleven codes ([Table](#tbl:c23-eltcodes)).

| Code | Type | Code | Type |
| --- | --- | --- | --- |
| 0 | int4 | 6 | uint16 |
| 1 | uint8 | 7 | int32 |
| 2 | int8 | 8 | uint32 |
| 3 | float16 | 9 | int64 |
| 4 | float32 | 10 | uint64 |
| 5 | int16 | | |

Table: The eleven serialization element-type codes the dispatch descriptor uses for an operand. {#tbl:c23-eltcodes}

The 8-bit floating forms and the palettized index types are not part of this serialization enumeration.
These types belong to a separate hardware element-type space, are gated by the hardware-abstraction table, and are held as typed fields.
The symbol-table catalog of the container has 24 entries because it lists that wider hardware set.

The single inference operation that the descriptor names is a fused graph of backend operations.
Each backend operation is one of a fixed micro-operation opcode space and one operation-class selector.
The operation-class enumeration, which the descriptor calls the operation mode, has 79 members.
[Table](#tbl:c23-opclass) gives the compute-unit entries that are accessible to a developer.

| Class | Code | Class | Code |
| --- | --- | --- | --- |
| Conv | 1 | MatrixMultiplication | 18 |
| Pooling | 2 | Reduction | 20 |
| Concat | 3 | Linear | 60 |
| ElementWise | 4 | NEConv | 68 |
| ScaledElementWise | 5 | NEMatMul | 69 |
| Neuron | 6 | NEPool | 70 |
| GOC | 8 | SDPA | 77 |
| Softmax | 24 | AllReduce | 78 |

Table: Selected entries of the 79-member operation-class enumeration, the selector the descriptor calls the operation mode. {#tbl:c23-opclass}

The enumeration has no transposed-convolution class.
A transposed convolution instead lowers to a convolution, cross-correlation, or kernel rasterizer.
Appendix C decodes the full 79-member set and the 126-member micro-operation opcode space.

## Submission ABI

The runtime hands the dispatch descriptor and the bound buffers to the driver through one external-method interface keyed by a selector and a structure size, and the kernel disambiguates an overloaded selector by the structure size, method by method in [Table](#tbl:c23-abi).

| Selector | Method | In bytes | Out bytes |
| --- | --- | --- | --- |
| 0 | device open | 104 | 104 |
| 2 | program send request | 2376 | 40 async |
| 3 | program create | 32 | 0 |
| 3 | program output set enqueue | 40 | 0 |
| 4 | program prepare | 56 | pointer |
| 4 | program inputs ready | 3104 | 0 |
| 5 | program memory map request | 1 scalar | 2080 |
| 6 | program destroy | 16 | 0 |
| 8 | program create instance | 32 | 0 |
| 8 | program chaining set active procedure | 32 | 0 |
| 9 | program chaining prepare | 16 | pointer |

Table: The external-method selectors of the submission interface, with the structure size that disambiguates each overloaded selector. {#tbl:c23-abi}

The submit call is the asynchronous selector 2, whose 2376-byte argument structure contains the program token, a sequence number, the quality-of-service pair, and the array of input, output, and intermediate surface identifiers.
The 40-byte asynchronous reply gives the sequence result and the echoed token, and completion arrives on a wake port.
The chaining-prepare and chaining-set-active selectors build the firmware chaining cache, the structure a multi-segment descriptor and the resident-state path use to wire one inference segment to the next.
