# 33. Telemetry and hardware counters

> The engine has a hardware performance-counter block of twenty-four per-task-descriptor counters.
> The master enable of the block is at `ANEProgramCreateArgs+0x6c`.
> A free-running firmware timestamp is read at MMIO `0x2_6b17_8000`.
> The block geometry and the timestamp are readable, whereas the per-task-descriptor counter values are not.
> One kernel gate blocks them on the unentitled path.
> Forcing the stats mask non-zero turns a successful load into a rejected one, since the compiled program has no stats-descriptor section for the kernel to size.
> The whole-engine telemetry outside that gate remains readable as DRAM read and write bytes, engine energy in millijoules, and clock-state residency.

## Counter block geometry

The per-task-descriptor counters are grouped by engine block.
[Table](#tbl:c33-counter-groups) lists the number of counters in each group and a representative counter name.

| Group | Counters in group | Representative counter |
| --- | --- | --- |
| Neural engine cycles | 6 | `kANE_NE_COMPUTE_CYCLES`, `kANE_NE_INPUT_STALL_CYCLES` |
| L2 (on-chip 2 MB) cycles | 4 | `kANE_L2_NOMINAL_CYCLES`, `kANE_L2_READ_STALL_CYCLES` |
| L2 processing-element cycles | 3 | `kANE_L2PE_COMPUTE_CYCLES` |
| Precision compute cycles | 2 | `kANE_FP16_CYCLES`, `kANE_INT8_CYCLES` |
| Kernel-manager stall | 1 | `kANE_KM_STALL_CYCLES` |
| Data-movement bytes | 7 | `kANE_DMA_READ_BYTES`, `kANE_L2_TO_NE_DATA` |
| Per-descriptor energy | 1 | `kANE_DPE_ENERGY` |

Table: The per-task-descriptor counter groups, with the count in each and a representative counter name. {#tbl:c33-counter-groups}

The per-task-descriptor counter namespace has twenty-four named counters.
Each counter is kept per task descriptor.
[Table](#tbl:c33-counter-namespace) lists all twenty-four names in the same groups, as recovered from the counter-name accessor.

| Group | Counters |
| --- | --- |
| Neural engine cycles | `kANE_NE_NOMINAL_CYCLES`, `kANE_NE_COMPUTE_CYCLES`, `kANE_NE_THROTTLE_CYCLES`, `kANE_NE_INPUT_STALL_CYCLES`, `kANE_NE_OUTPUT_STALL_CYCLES`, `kANE_NE_KERNEL_STALL_CYCLES` |
| On-chip 2 MB memory cycles | `kANE_L2_NOMINAL_CYCLES`, `kANE_L2_THROTTLE_CYCLES`, `kANE_L2_READ_STALL_CYCLES`, `kANE_L2_WRITE_STALL_CYCLES` |
| L2 processing-element cycles | `kANE_L2PE_COMPUTE_CYCLES`, `kANE_L2PE_INPUT_STALL_CYCLES`, `kANE_L2PE_OUTPUT_STALL_CYCLES` |
| Precision compute cycles | `kANE_FP16_CYCLES`, `kANE_INT8_CYCLES` |
| Kernel-manager stall | `kANE_KM_STALL_CYCLES` |
| Data-movement bytes | `kANE_DMA_READ_BYTES`, `kANE_DMA_READWRITE_BYTES`, `kANE_AF_TO_KM_DATA`, `kANE_AF_TO_L2_DATA`, `kANE_L2_TO_AF_DATA`, `kANE_L2_TO_NE_DATA`, `kANE_NE_TO_L2_DATA` |
| Per-descriptor energy | `kANE_DPE_ENERGY` |

Table: The complete twenty-four-counter per-task-descriptor namespace by engine block, as recovered from the counter-name accessor. {#tbl:c33-counter-namespace}

The byte counters record the data moved along the activation-function to kernel-manager to L2 to neural-engine path.
One per-descriptor counter is an energy estimate from the digital-power estimator.
From these hardware counters, a host can determine for each scheduling unit whether a task descriptor is compute-bound, input-stalled, output-blocked, or throttled.

The master enable is the per-task-descriptor stats mask, a single `u32` field at `ANEProgramCreateArgs+0x6c` in the program-create argument struct ([Listing](#lst:c33-createargs)).
The stats mask is located after the quality-of-service field and the packed boolean flags and before the memory-pool identifier.

```c
ANEProgramCreateArgs (offsets):
  +0x18..+0x57 : two SHA256-class hashes (model hash + key)
  +0x5c (u32)  : count (number of procedures)
  +0x64 (u32)  : qos                  = 21 (0x15)
  +0x68 (u32)  : packed bool flags    = 0x10
  +0x6c (u32)  : statsMask            <- the per-TD counter master enable
  +0x70 (u32)  : memoryPoolID         = 0
  +0x80        : program name "main_main__Op0_AneInference"
```

Listing: The program-create argument fields, with the per-task-descriptor stats-mask master enable at offset `+0x6c`. {#lst:c33-createargs}

The driver remaps a client-facing mask to a driver mask before the mask is written to this field.
Only the low nibble is kept by the remap.
For a client-facing mask of `0xffffffff`, the driver mask is `0x0` and no counters are collected.
The only fully-enabled translation is `0xf`.

$$\mathrm{driverMask}(m) = \begin{cases} \mathrm{remap}(m \bmod 16) & m < 16 \\ 0 & m \ge 16 \end{cases}$$

For a non-zero mask, the firmware writes the counter block of each task descriptor into a shared stats buffer in DRAM.
The host decoder is built against version `0x0201` of the `sCAneStatsData` ABI.
The firmware writes a different value, the on-wire header magic `0x0101`, into the buffer (chapter 29).
The required size of the buffer is the sum of the stats header, the event descriptors, and the per-event records.
The host decodes the buffer with a parser that walks a Group to Layer to task-descriptor hierarchy.
The counter block is contained in the leaf task-descriptor node of this hierarchy.

## Free-running timestamp

A monotonic firmware timestamp is the time base for all of the telemetry.
The firmware reads the timestamp from a single free-running memory-mapped counter with a one-line helper ([Listing](#lst:c33-timebase)).
Each trace-event record is stamped from that read.

```c
/* free-running engine timebase counter, read by the firmware helper @0x30988 */
#define ANE_TIMEBASE_COUNTER  0x26b178000ULL   /* MMIO 0x2_6b17_8000 */

static inline uint64_t ane_read_timebase(void) {
    return *(volatile uint64_t *)ANE_TIMEBASE_COUNTER;  /* ldr x0, [x8] ; ret */
}
```

Listing: The firmware helper that reads the free-running engine timebase counter. {#lst:c33-timebase}

Each firmware trace-event record has a `timeStamp` field in addition to its task-descriptor identifier, network identifier, program identifier, process identifier, and task-queue ([Listing](#lst:c33-trace-events)).

```text
[ANE_TM_EVENT_START]:          tid, nid, progId, procId, currTQ, timeStamp
[ANE_TM_EVENT_FINISH]:         tid, nid, progId, procId, currTQ, timeStamp
[ANE_EVENT_CONTEXT_SWITCH_IN]: tid, nid, prevTQ, progId, procId, currTQ, timeStamp
```

Listing: The fields of each firmware trace-event record. {#lst:c33-trace-events}

The host-visible clock residency is counted in 24 MHz ticks of 41.67 ns each and is read from the system-on-chip state-residency channels.
The timestamp is monotonic and persists through a power-gate, since the firmware re-anchors it from the same free-running source across a clock-state transition.
The per-dispatch wall-clock intervals that the signpost stream exposes are based on this timestamp.
No entitlement beyond root is required to read the timestamp.

## What the host can read and what it cannot

The host can observe the block geometry and the timestamp but not the counter values.
The split follows the stats mask, since the per-task-descriptor counters are routed through it and the timestamp and the whole-engine channels are not ([Listing](#lst:c33-readable-blocked)).

```c
/* READABLE: no stats mask in the path */
uint64_t  t  = ane_read_timebase();                 /* free-running firmware timestamp */
int64_t   rd = ioreport_delta("AMC Stats|Perf Counters|ANE0 RD");  /* DRAM read bytes  */
int64_t   mj = ioreport_delta("Energy Model|-|ANE0");              /* engine energy, mJ */

/* BLOCKED: gated by the per-task-descriptor stats mask */
args.statsMask = 0xf;                  /* master enable, ANEProgramCreateArgs+0x6c     */
create = ANE_ProgramCreate(&args);     /* create -> 1                                  */
load   = ANE_ProgramLoad(create);      /* load   -> 0: initStatsBufferSection bails     */
perf   = read_perf_iosurface();        /* every byte 0: per-run output buffer is null  */
```

Listing: The readable timestamp and whole-engine channels contrasted with the blocked per-task-descriptor counter path. {#lst:c33-readable-blocked}

The values are blocked because the master enable never takes effect on the host path.
On the unentitled runtime path the runtime sets the stats mask to `0` below the model layer, so firmware collection is never armed and the per-run output buffer comes back null.
Forcing the mask non-zero through an in-process hook does not help: the program-create call then reaches the kernel routine of [Listing](#lst:c33-statsbuffer), which looks up the program's stats-descriptor section by name, reads its size field, and bails on a zero size.
The `aned` daemon is what zeroes the mask: it sets `statsMask=0` for a `coreAnalyticsClientType` of `ThirdPartyAppUsingANE`, so the mask is cleared by client type, and the host-side null check is the string `perfStatsIOSurface is NULL!`.

```armasm
initStatsBufferSection(ANEProgramCreateArgsOutput*, task*):
  ldr  w8, [x8, #0x28]     ; size of the stats-descriptor section
  str  w8, [x28]
  cbz  w8, bail            ; size 0 => return 0 (create fails)
  ...                      ; non-zero => kalloc + map the stats buffer
```

Listing: The kernel routine that bails when the stats-descriptor section size is zero, failing the create call. {#lst:c33-statsbuffer}

The compiled program has no stats-descriptor section, so the size is always zero and the kernel returns failure.
Forcing a non-zero mask thus turns a successful load into a rejected one (`create -> 1; load -> 0`), and no host-side primitive synthesizes the missing section.
One kernel gate thus blocks both the per-task-descriptor counters and the per-run output buffer: each depends on a stats-descriptor section that only an internal profiling-compile emits.

The whole-engine telemetry outside that gate remains readable.
[Table](#tbl:c33-telemetry-channels) lists the format, the unit, and the quantity read out for each channel.

| Channel | Format | Unit | Reads out |
| --- | --- | --- | --- |
| `AMC Stats \| Perf Counters \| ANE0 RD` | fmt=1 delta integer | B | DRAM read bytes |
| `AMC Stats \| Perf Counters \| ANE0 WR` | fmt=1 delta integer | B | DRAM write bytes |
| `AMC Stats \| Perf Counters \| ANE0 DCS RD` | fmt=1 delta integer | B | DRAM read bytes via the compression-subsystem path |
| `AMC Stats \| Perf Counters \| ANE0 DCS WR` | fmt=1 delta integer | B | DRAM write bytes via the compression-subsystem path |
| `Energy Model \| - \| ANE0` | fmt=1 delta integer | mJ | engine energy |
| `PMP \| AF BW \| ANE0 RD+WR` | fmt=2 residency | events | aggregate read-plus-write bandwidth events |
| `SoC Stats \| Cluster Power States \| ANE0` | fmt=2 residency | 24Mticks | clock-state residency |
| `SoC Stats \| Events \| SOC0_ANE_F1`, `SOC0_ANE_F2` | fmt=2 residency | 24Mticks | clock-domain frequency-point residency |
| `SoC Stats \| Events \| ANE0_ADCLK_TRIG`, `ANE0_DITHR_TRIG` | fmt=2 residency | 24Mticks | adaptive-clock and dither trigger ticks |
| `Interrupt Statistics \| ane0 0` | fmt=1 counters | counts, MATUs | first and second-level interrupt-handler count and time |

Table: The whole-engine telemetry channels readable on the unentitled path, with their format, unit, and what each reads out. {#tbl:c33-telemetry-channels}

The memory-controller per-agent byte counters report the DRAM read and write bytes of the engine on the raw path and, separately, on the compression-subsystem path.
Engine energy is reported in millijoules by the energy model.
The system-on-chip state channels report clock residency, frequency-point residency, and the adaptive-clock and dither trigger counts.
The bandwidth and clock-floor votes of the engine are reported by the per-map fabric arbiter.
The interrupt statistics report the cost to the host kernel of servicing engine completions in counts and Mach Absolute Time Units.
This cost is split into first-level and second-level handlers and is isolated separately for the engine and its address-translation unit.

A storage coprocessor with vector-lane read and write counters was mistaken for the engine in an earlier reading and is unrelated to engine telemetry.
The bandwidth counter is the memory-controller `ANE0` channel, and the power channel is the energy model.

The aggregate bandwidth channel resolves into per-channel histograms.
The fabric channels `PMP0 / DCS BW / ANE L0` and `L1` contain the read and write distributions for the two DRAM read channels and are read as State-residency histograms.
The `SoC Stats / Events` channel also exposes the throttle-trigger family `ANE_THROTTLE_{SW,HW,PPT,DITHER,EXT}_TRIG` and `VDD_DRAM_VOLTAGE_CHANGE`.
These channels are per-trigger software, hardware, peak-power, and dither throttle counts that are all readable without entitlement.

The per-dispatch op lifecycle is also readable as the timestamped signpost stream of [Listing](#lst:c33-signposts).
We capture this stream on the engine subsystem with no entitlement beyond root.
The stream confirms the three-request structure of a dispatch and does not expose any counter value.

```text
_ANEF_MODEL_EVALUATE                    one per host execute call
  _ANEF_MODEL_EVAL
  _ANEF_MODEL_EVAL_DRIVER_REQUEST       request 1 of the dispatch (Cast)
  _ANEF_MODEL_EVAL_DRIVER_REQUEST       request 2 of the dispatch (AneInference)
  _ANEF_MODEL_EVAL_DRIVER_REQUEST       request 3 of the dispatch (Cast)
  _ANEF_MODEL_EVAL_PERFCOUNTER_SAMPLE   the per-descriptor counter sample is reported here when armed
_ANEF_MODEL_COMPILE   _ANEF_MODEL_LOAD   _ANEF_MODEL_UNLOAD
_ANEF_IOSURFACES_MAP  _ANEF_INPUT_BUFFERS_READY  _ANEF_ENQUEUE_OUTPUT_SET
```

Listing: The client-side signpost intervals of one dispatch, with the three driver requests that correspond to the Cast, AneInference, and Cast program operations. {#lst:c33-signposts}

Each interval has a Mach-time begin stamp.
The three driver requests are the three program operations of a dispatch.
Each operation is one driver-to-firmware request.
The firmware reports the blocked per-descriptor counter sample on the evaluate interval only when the stats mask is armed.
Thus, the signpost stream confirms the dispatch structure on live silicon, whereas the counter values remain blocked by the same gate.

## Roofline and power figures from the readable channels

The roofline measured elsewhere in this guide is based on the readable whole-engine channels and does not use the blocked per-descriptor counters.
The bandwidth is computed from a delta on the memory-controller byte counters over a real workload.
A 96-layer matmul chain at batch 8192 moved 17.2 GB of reads and 16.9 GB of writes over 432 ms.
The resulting rate of between 79 and 90 GB/s is the engine's share of the unified memory.
For the same run, a delta on the energy-model millijoule channel corresponds to about 0.48 pJ/FLOP and about 2.3 W under sustained compute.

The compute roof and the dispatch floor are wall-clock measurements that are timed with the firmware timestamp and the host clock.
The 2 MB working-set threshold is confirmed directly from the byte counters.
For batch 8192, the activation is exactly 2 MB and the counters show 426 MB of DRAM moved per dispatch.
For this batch, the arithmetic intensity decreases to 60 FLOP/byte and the throughput decreases from 12 TFLOP/s to about 4.8 TFLOP/s.
The per-descriptor counters would attribute that decrease to specific stall classes, namely the input-stall and L2-read-stall cycles.
However, the roofline needs the location of the workload on the bandwidth slope, which the whole-engine byte and energy channels already provide.
