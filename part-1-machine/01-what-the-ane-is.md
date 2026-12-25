# 1. What the ANE is

> The Apple Neural Engine is a fixed-function fp16 matrix accelerator with a wide accumulator and is reachable directly below Core ML.
> The fp16 products and the wide accumulator explain most of its numerical behavior and much of its efficiency.
> The engine leads the GPU for compute-bound vision and convolution workloads.
> For a 256-channel 3x3 convolution, it is 3.8 times faster than the GPU at 9 times the efficiency.
> The GPU leads only for bandwidth-bound decode.
> The overhead-isolated compute slope is nearly 12 fp16 TFLOP/s and the DRAM bandwidth is 85 GB/s.
> A 2 MB on-chip working set is the primary design limit.

The Apple Neural Engine is a fixed-function matrix accelerator in every recent Apple system on chip, from the A11 and the M1 onward.
The engine runs the feed-forward neural networks of on-device perception (vision and speech) at low power, which leaves the CPU and the GPU free for the rest of the system.
Apple distributes the engine in volume and documents almost none of it.
[The figure](#fig:soc) shows the engine on the same chip as the CPU and the GPU, where the three share one pool of DRAM.

```mermaid
%% caption: The Apple Neural Engine beside the CPU and GPU on one chip, sharing unified DRAM. {#fig:soc}
flowchart TB
    subgraph SoC["Apple silicon, one chip"]
        direction LR
        CPU["CPU cores<br/>plus matrix unit"]
        GPU["GPU"]
        ANE["Apple Neural Engine<br/>fp16 MAC array<br/>4 cores on M1, 16 on M5"]
    end
    MEM[("Unified DRAM<br/>shared bandwidth")]
    CPU <--> MEM
    GPU <--> MEM
    ANE <--> MEM
    style ANE fill:#dce7f2,stroke:#1f4e79
    style MEM fill:#e7ebef,stroke:#5b6b7b
```

## Reachable surface

The public interface to the engine is Core ML [AppleCoreML], whose load and predict calls are sketched in [listing](#lst:c1-coreml-predict).

```swift
// The public path: ask for the engine, but Core ML still places the work.
let config = MLModelConfiguration()
config.computeUnits = .cpuAndNeuralEngine  // a hint, not a guarantee
let model = try MLModel(contentsOf: url, configuration: config)
let out = try model.prediction(from: input)  // planner splits ops across CPU, GPU, ANE
// The caller is not told which device ran each segment.
```

Listing: The Core ML load-and-predict calls, for which the compute-unit field is a placement hint and not a guarantee. {#lst:c1-coreml-predict}

A model passed to Core ML is segmented across the CPU, GPU, and ANE by a cost-driven placement planner.
An eligibility check determines which operations the engine can accept.
A roofline and transfer cost model determines where each segment runs.
The planner is opaque to the caller, who does not choose the device and is not told which device ran the work.

The engine is also reachable without Core ML by a direct route, since the private Espresso runtime that Apple's dispatchers use is callable from ordinary user space.
This runtime compiles a network to the engine's program format and loads the program before driving an execution stream.
The direct route has no placement planner and requires no special entitlement for the operations that the compiler accepts.
Thus, a developer can address the engine on purpose by this route.
The direct route, which Part II covers in full, is not supported or App-Store-safe (see the status note in the front matter).

The stack from a compute graph to the silicon is a fixed set of layers ([table](#tbl:c1-stack)).
The direct route enters this stack at the runtime layer one level below Core ML.

| Layer | Role |
| --- | --- |
| Core ML, the GPU graph framework, the direct runtime route | three independent front ends |
| Espresso and the runtime | the universal compile, load, and execution-stream layer |
| the engine framework and its daemon | program lifecycle, brokered over cross-process messaging |
| the kernel driver | the coprocessor endpoint, mailbox transport, signed program load |
| the firmware | the engine's own real-time operating system, the dispatch loop, the data-movement and power control |
| the silicon | the multiply array, the on-chip memory, and the address-translation unit |

Table: Layers of the software and firmware stack from a compute graph to the silicon and the role of each layer. {#tbl:c1-stack}

Compilation requires the modern intermediate language, which the compiler accepts only for the A13 and M1 generation and later.
The pre-A13 parts are thus not supported by this toolchain, which makes the M1 the practical floor for addressing the engine directly.

## One fact that explains the machine

The fp16 products and the wide accumulator (of fp32 class) account for most of what the engine does.
The datapath multiplies in fp16 end to end, with fp16 inputs, fp16 weights, and fp16 outputs.
The frontend accepts fp32, int32, and bf16 as type annotations, but the backend does not implement them.
Compressed weights are reconstructed to fp16 before the multiplier.

The running sum, however, is not fp16.
Input tiles are rounded to fp16 on entry and the output port rounds to fp16 on exit.
Between these two points, the accumulation is held in a wide accumulator.
Any sum that the fp16 grid can represent is thus returned near exact.
A sum of sixteen thousand ones is returned bit exact, whereas a naive fp16 running sum stalls near two thousand, once the partial total exceeds the spacing of its own increments.
A cancellation probe sums a large value, its negation, and one, taken near sixteen thousand.
An fp16 running sum would have lost the one, but the probe returns it intact.
Thus, the sum is physically wider than fp16.

The wide accumulator makes the engine suitable for vision, audio, and encoders.
The accumulator preserves the precision of these workloads because they are convolutions, matrix multiplies, and normalizations whose partial sums stay in range and whose results are representable.
The same arithmetic explains where a transformer decoder loses precision in fp16.
Under heavy cancellation, particularly in the down-projection, the per-product fp16 rounding of the inputs and weights causes this loss.
The accumulator is wide enough, but its inputs are already quantized.
A cancellation-heavy step has no fp16-safe form on the engine and requires a wider anchor on the CPU or the GPU.

The fp16 datapath also accounts for the power efficiency.
A narrow multiply and a fixed-function pipeline move and compute far fewer bits per result than a general-purpose vector unit does.

## Two core counts

The engine reports two core counts, of which only one is the unit of throughput.
The advertised 16-core figure is the count that Apple markets (16 for the M1) and is exposed at runtime as the device property for the number of engine cores.
The architectural figure is the core count that the compiler tiles work across and that the cost model scales by.
This count is read from the hardware-abstraction-layer offset `0x238` and equals 4 for the M1.
The core count is 4 for the M1 base part, 8 for the M1 Pro and Max, and 16 for the M5.
In the default fp16 datapath, each core emits up to 4 output channels per cycle.
The M1 engine thus performs about 16 output-channel multiply-accumulates per cycle in fp16 and about 32 in int8, for which the lanes are doubled.
These rates are consistent with the overhead-isolated compute slope near 12 fp16 TFLOP/s.

## Where it leads

For compute-bound work, the engine is faster than the GPU ([table](#tbl:c1-gpu)).
A 3x3 convolution at 256 channels runs about 3.8 times faster on the engine than on the GPU and is about 9 times more energy efficient.
Batched matrix multiply is more efficient on the engine at every batch size.

| workload | engine vs GPU speed | engine vs GPU efficiency |
| --- | --- | --- |
| 3x3 convolution (256 channels) | 3.8x faster | 9x more efficient |
| batched matrix multiply | faster below N of 2048 | more efficient at every batch size |

Table: Speed and efficiency of the engine relative to the GPU for the convolution and batched matrix multiply workloads. {#tbl:c1-gpu}

The GPU leads only for bandwidth-bound autoregressive decode, where the work is moving weights.
The measured envelope on the M1 sets the scale.
The overhead-isolated compute slope is nearly $P \approx 12$ fp16 TFLOP/s and the DRAM bandwidth is $B \approx 85$ GB/s.
The energy is about $0.5$ pJ per FLOP sustained and near $0.37$ at the compute optimum.
The roofline ridge point, the arithmetic intensity above which a kernel is compute-bound, is $I^{*} = P / B \approx 141$ FLOP per byte.
The primary design limit is a hard 2 MB on-chip working-set threshold, since a kernel whose live tiles exceed it stalls on off-chip streaming.
The core count and the clock are scaled in newer chips, whereas the form of the roofline and the fp16 datapath apply across the family.

## Reference: the M1 envelope

[Table](#tbl:c1-envelope) lists the M1 envelope figures.

| Quantity | Symbol | M1/H13 value |
| --- | --- | ---: |
| Compute roof | $P$ | 12 fp16 TFLOP/s |
| DRAM bandwidth roof | $B$ | 85 GB/s |
| Energy per FLOP | | 0.5 pJ sustained, 0.37 pJ optimum |
| Roofline ridge point | $I^{*}$ | 141 FLOP/byte |
| On-chip working-set threshold | | 2 MB |
| fp16 maximum finite magnitude | | 65504 |
| Advertised 16-core figure, M1 | | 16 |
| Core count, M1 (HAL `0x238`) | | 4 |
| Core count, M1 to M5 | | 4 to 16 |
| Output channels per cycle per core, fp16 | | 4 |

Table: The M1 envelope figures, the two core counts, and the span of core counts across the family. {#tbl:c1-envelope}
