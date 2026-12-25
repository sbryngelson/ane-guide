# 34. Cross-silicon targets

> The compiler builds one architecture target for each of 28 silicon profiles under the fixed relation $M(n) \rightarrow H(n+12)$.
> A suffix letter on the target name selects the NE-core count.
> The operation surface stops expanding at A15.
> Thus, the surface measured on the M5 is the surface of every target above it.
> The runtime architecture string of a device and the compiler target name are separate identifiers.
> A board-type sequence derived from the resolver maps every shipping chip to its generation.

The Apple Neural Engine compiler has 28 architecture targets, one for each silicon profile that it can construct.
Each target is a named hardware-abstraction-layer table that is built by the per-architecture constructor `ZinIrHal<T>::GetParams()`.
Thus, the full set is recovered on a single host of any chip by calling every constructor.

## Full set

[Table](#tbl:c34-targets) lists the 28 targets.

| Target | Silicon and class | NE cores |
| --- | --- | --- |
| `H11`, `H12`, `M9`, `T0` | pre-A13 legacy | 1 to 4 |
| `H13` | A13, M1 base | 4 |
| `H13g` | M1 Pro, Max, Ultra | 8 |
| `T1` | A13 reference | 4 |
| `H14` | A14, M2 base | 4 |
| `H14g` | M2 Pro, Max | 8 |
| `H14c` | A14 Max-class | 32 |
| `H15` | A15, M3 base | 4 |
| `H15g` | M3 Pro, Max | 8 |
| `H15c` | A15 Max-class | 32 |
| `H16` | A16, M4 base | 4 |
| `H16g` | M4 Pro, Max | 8 |
| `H16s` | A16 Pro-class | 16 |
| `H16c` | A16 Max-class | 32 |
| `H17` | A17, M5 base | 4 |
| `H17a` | A17 variant | 4 |
| `H17g` | M5 Pro, Max | 8 |
| `H17s` | A17 Pro-class, the M5 | 16 |
| `H17c` | A17 Max-class | 32 |
| `H17d` | A17 Ultra-class | 64 |
| `H18` | A18 base | 4 |
| `M11` | small embedded ANE | 1 |
| `U1`, `U2`, `U3` | reference, not silicon | 4 |

Table: The 28 compiler targets with the silicon class and the decoded NE-core count of each. {#tbl:c34-targets}

The target names form four groups, of which the H-architecture targets correspond to shipping A-series and M-series silicon.
The other three groups are the pre-A13 legacy targets, a single small embedded profile, and three reference targets that are not silicon.
Within a generation, a suffix letter selects the NE-core count, which the compiler decodes from the core-count field at hardware-abstraction-layer offset `0x238`.
A base name has 4 cores, whereas the suffixes `g`, `s`, `c`, and `d` have 8, 16, 32, and 64 cores, respectively.
The `M9` and `M11` targets are single-core.
Thus, `H17s` is the 16-core Pro-class part that is the M5.
The 64-core Ultra-class die `H17d` is the largest in the table.
The decoded `num_nes` values are the per-die core field of the compiler and not the Neural Engine count that Apple markets.
For the base M1, the decoded count is four and the published count is sixteen [AppleANE].

The reference targets have placeholder limits that no part has, namely a maximum tensor depth of 1, a kernel-width limit of 1023, and no interchange-format support.
These targets are unconstrained validation profiles that the compiler builds for its checking and are not addressable silicon.
The small embedded profile `M11`, in contrast, is addressable silicon.
This efficiency-class engine has the A16-class feature flags but the A13-class 16384-dimension limit and a single NE core.
Its kernel-width ceiling of 15 is between the A13 value of 13 and the A14 value of 16.

## Capability tiers

Four gated capabilities separate the generations and, with the dimension limit, sort the targets into capability tiers ([table](#tbl:c34-tiers)).

| Tier | Targets | Max dimension | 3D conv | Texture engine | `sin`, `cos` | Dropout |
| --- | --- | --- | --- | --- | --- | --- |
| pre-A13 | `H11`, `H12`, `M9`, `T0` | 16384, depth 1 | no | no | no | no |
| A13 | `H13`, `H13g`, `T1` | 16384 | yes | no | no | no |
| A14 | `H14`, `H14g`, `H14c` | 16384 | yes | yes | no | no |
| A15 | `H15`, `H15g`, `H15c` | 16384 | yes | yes | yes | yes |
| A16 | `H16`, `H16g`, `H16s`, `H16c` | 65536 | yes | yes | yes | yes |
| A17 | `H17`, `H17a`, `H17g`, `H17s`, `H17c`, `H17d` | 65536 | yes | yes | yes | yes |
| A18 | `H18` | 65536 | yes | yes | yes | yes |
| small | `M11` | 16384 | yes | yes | yes | yes |
| reference | `U1`, `U2`, `U3` | 65535 placeholder | no | no | no | no |

Table: The capability tier of each target with its dimension limit and the four gated capabilities that separate the generations. {#tbl:c34-tiers}

A17 and A18 add no operation over A16.
The three tiers have identical dimension limits and identical kernel-width and kernel-depth ceilings.
They also have the same texture engine, the same dropout and global-argmax flags, and the same legal operation set.
A17 and A18 differ from A16 only in the NE-core count, which scales the throughput.
Since the decoded capability tables are identical, the operation behavior measured on the M5, an H17 part, is the operation behavior of every target at or above A16.
The cross-silicon performance measurements of chapter 12 are predicted to apply to the unshipped generations on the same basis, though the per-chip rates are confirmed only on the two measured silicon points.

## Silicon to target

The map from a shipping chip to its architecture is a resolver that Apple distributes and that decompiles cleanly.
The method `aneArchitectureType` of the private device-info class reads a board-type value from the platform configuration store.
The architecture string is built from this value by a switch on a strictly increasing board-type sequence.
For the live anchor, an M1 Max, the board type is 96 and resolves to `h13g` with a 16-core count, which matches the registry exactly.
The resolver gives the map from system-on-chip to runtime architecture and compiler target for the M1 through M5 generations ([table](#tbl:c34-silicon)).

| Chip | Product | Runtime arch | Compiler target |
| --- | --- | --- | --- |
| T8103 | M1 base | `h13` | `H13` |
| T600x | M1 Pro, Max, Ultra | `h13g` | `H13G` |
| T8112 | M2 base | `h14` | `H14` |
| T602x | M2 Pro, Max | `h14g` | `H14G` |
| T8122 | M3 base | `h15` | `H15` |
| T603x | M3 Pro, Max | `h15g` | `H15G` |
| T8132 | M4 base | `h16` | `H16` |
| T604x | M4 Pro, Max | `h16g` | `H16G` |
| T8142 | M5 base | `h17` | `H17` |
| T605x | M5 Pro, Max | `h17s` | `H17s` |

Table: The map from system-on-chip to runtime architecture and compiler target for M1 through M5, derived from the resolver. {#tbl:c34-silicon}

The map follows the fixed $M(n) \rightarrow H(n+12)$ relation of chapter 12.
The sequence is anchored at both ends by the live M1 Max at `h13g` and the measured M5 Pro at `h17s`, whereas the intervening steps are corroborated independently.
A single shipping vision filter has exactly the five tables `H13`, `H14`, `H15`, `H16`, and `H17` of the five Mac engine generations.
The board-type kext of an absent chip cannot be read on a different host, since only the table of the running chip is resident.
Each middle step thus relies on the anchored monotone sequence.

## Runtime string and compiler target

The architecture name that a device reports at runtime differs from the compiler target name.
The runtime string is the coarse form, of which the runtime emits only two variants on the desktop platform, `h1N` for a base part and `h1Ng` for a Pro, Max, or Ultra part.
The compiler target names are the finer set.
The runtime maps several members of the full `H17`, `H17s`, `H17c`, `H17d`, `H17g` family to one string.

Three distinct numbers identify a target.
The H-number in the target name is the marketing generation.
The `cpusubtype` in the container header is measured as 4 for H13 and 9 for H17s.
The compiler maps this subtype to an internal architecture value that selects the serializer.
This value is decompile-derived and equals 7 for H13 and 19 for H17s.
A live capture of the serializer that runs confirms the H13 value.
Chapter 35 gives the full subtype-to-architecture table.

The direct compile entry point accepts any of the 28 target names and rejects an unknown name.
The dispatch library, in contrast, falls back silently when it is given an unknown architecture.
A developer thus confirms that the target of a cross-target compile is in the known-name set before dispatching it.

## Interchange formats across the set

Each target has a per-chip table of the image-input formats that it accepts.
This interchange-format map is at hardware-abstraction-layer offset `0x658` and is keyed by a four-byte ASCII format tag.
The format count and the format set both differ by generation tier ([table](#tbl:c34-formats)).

| Tier | Chips | Format count | Set |
| --- | --- | --- | --- |
| older, reference | `H11`, `H12`, `M9`, `T0`, `U1`, `U2`, `U3` | 0 | none |
| A13, M1 | `H13`, `H13g`, `T1` | 3 | `&BGA`, `&L0h`, `&L16` |
| A14 | `H14`, `H14g`, `H14c` | 13 | A13 set, RGBA-half, three compression variants |
| A15 and small | `H15`, `H15g`, `H15c`, `M11` | 16 | A14 set, YUV 4:2:0, luma-half |
| A16, A17, A18 | `H16`, `H17`, `H18` families | 14 | A15 set minus YUV 4:2:0 |

Table: The count of accepted image-input formats for each generation tier and the format set that each tier adds. {#tbl:c34-formats}

The tag is a one-byte compression-variant prefix on a three-byte base pixel format.
The compiler validates the whole four-byte tag against a 34-entry allow-list and does not parse the prefix character by character.
The meaning of the prefix is the third byte of the format's packed-integer value.
This byte is a packing-mode index on a uniform stride ([table](#tbl:c34-prefix)).

| Prefix | Mode index | Meaning |
| --- | --- | --- |
| `&` | 0 | uncompressed, default raster surface |
| `-` | 1 | lossless compression, 32 by 32 macroblock |
| `/` | 2 | lossless compression, 16 by 16 macroblock |
| `\|` | 3 | lossless compression, mode 3 |
| `*` | 0 | compound prefix that sets the dynamic-channel flag |

Table: The compression-variant prefix of an interchange tag and the packing-mode index that it selects. {#tbl:c34-prefix}

The three bytes of the packed integer that names each format are a pixel class, a base-format code, and the packing-mode index.
The base-format codes are BGRA8 (`BGA`, code `0x11`), RGBA-half (`RhA`, code `0x13`), 8-bit luma (`L0h`, code `0x07`), 16-bit luma (`L16`, code `0x08`), and YUV 4:2:0 (`8f0` and `8v0`, code `0x09`).
Each base format maps to a vector of 20-byte plane descriptors, each of which is a tuple of width divisor, height divisor, element type, channel count, and depth.
Thus, BGRA8 is one four-channel uint8 plane, whereas YUV 4:2:0 is a luma plane with a half-resolution two-channel chroma plane.
The binary string that reads "Architecture only supports lossless compression" confirms that `&` is the uncompressed variant and that `-`, `/`, and `|` are the lossless-compressed packing families.

The full-range (`8f0`) and video-range (`8v0`) forms of YUV 4:2:0 input are accepted only by the A15 generation and the small embedded profile.
The M5 and every A16-and-later part retain luma-half and omit the two YUV 4:2:0 formats.
The appendix has the full per-target format records, the wider 10-bit and packed YUV family, and the plane-layout structures.
