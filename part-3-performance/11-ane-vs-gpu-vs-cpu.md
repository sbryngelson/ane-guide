# 11. ANE, GPU, and CPU

> The engine leads on convolution, vision, short-sequence attention, and mid-size matrix multiply.
> For a sixteen-deep convolution stack on the M5, the engine runs about 4.2 times faster than the GPU and at about 13 times the energy efficiency.
> The GPU is about 2.8 times faster on large square matrix multiply, long-sequence attention, and bandwidth-bound decode.
> The CPU is fastest on the trivial operations that are below the 0.23 ms dispatch floor.
> In serving, the GPU overtakes the engine on a batched encoder block near a batch of 23 and on self-attention near a batch of 6.

No single processor of an Apple system on chip is fastest for every workload.
The fastest of the engine, GPU, and CPU depends on the form of the work.
This chapter identifies which of the three leads on each class of work, in raw speed and in energy per result.
We measure sixteen workload classes with a single harness on the same silicon.
The comparison is two-dimensional, since a processor can lead on latency, on energy, on both, or on neither.

## Where the engine leads

The engine is faster and more efficient on convolution, convolution stacks, stencil-like fixed-iteration numerics, short-sequence attention, and mid-size matrix multiply.
The convolution stack leads the set.
For the M5 generation, a sixteen-deep stack of 3x3 convolutions at 256 channels runs about 4.2 times faster than the GPU and at about 13 times its energy efficiency.
The same stack on the M1 generation runs about 2 times faster and has the widest power gap in the set at 14.5 times the GPU's efficiency.
A five-point stencil iterated thirty-two times as one fused graph runs about 10 times faster and at about 49 times the GPU's efficiency on the M5.
This is because the fixed-iteration graph amortizes the per-dispatch floor across every step.
For short-sequence attention, tested as a transformer block at sequence length 197, the engine is fastest, most efficient, and most accurate in fp16.

The real models follow the primitives.
A ResNet-18 forward runs about 6.1 times faster than the GPU reference and at about 11 times the energy efficiency per inference.
The corresponding ratios for a twelve-layer encoder forward are about 1.5 times and about 18 times.
A single-sentence encoder runs about 4.4 times faster.
The energy advantage is wider than the speed advantage and persists where the speed advantage does not.
For a large compute-bound matrix multiply on the M1, the engine draws 4.4 W and the GPU draws 32.5 W.
The engine thus has a 4.0 times efficiency advantage on this workload even though the GPU is about 2 times faster.

## Where the GPU leads

The GPU is faster on large square matrix multiply, long-sequence attention, and bandwidth-bound autoregressive decode.
A 256 by 4096 by 4096 matrix multiply runs about 2.8 times faster on the GPU than on the engine.
The gap grows to 3.0 times at saturation, where the GPU runs at about 30.9 fp16 TFLOP/s and the engine at its 10.2 TFLOP/s peak.
The single fused matrix multiply of the engine stalls on weight streaming once a square operand exceeds the on-chip working set near N of 2048.
Attention favors the GPU as the sequence length increases.
For sequence length 512, the GPU is about 2.1 times faster, though the engine keeps a 1.8 times energy advantage.

The GPU also leads on fp16 accuracy for very large reductions.
For the large square matrix multiply, the fp16 relative error of the GPU is $3.6 \times 10^{-4}$ and is flat across size.
The engine's error grows with the contraction dimension, from $1.2 \times 10^{-2}$ at N of 2048 to $6.2 \times 10^{-2}$ at N of 8192.
Thus, that workload is disfavored on the engine on both axes.

## Where the CPU leads

The CPU is the better choice for the trivial cases, where call overhead determines the result.
For the floor matrix multiply of 64 by 256 by 256, the CPU time of about 0.026 ms is below the per-dispatch floor of either accelerator.
Since the engine has a fixed per-eval overhead of about 0.23 ms on the M1, any single small operation is overhead-bound and cheaper on the CPU.
The CPU is not competitive on any larger class and runs at about 1.9 fp32 TFLOP/s on a saturated matrix multiply.

## M1 per-class measurement

The verdicts above are taken from one harness across sixteen workload classes.
The M1 rows of this harness show the per-class split ([table](#tbl:c11-m1class)).
For these rows, the engine leads on energy on every class except the dispatch-bound floor and is fastest on the convolution-heavy and mid-bandwidth classes.

| Workload | Engine GFLOP/s | Engine GFLOP/s/W | GPU GFLOP/s | GPU GFLOP/s/W | Engine efficiency advantage |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEMM floor (K=256) | 51 | 17 | 46 | 27 | 0.6x |
| GEMM bandwidth (K=1024) | 662 | 470 | 1109 | 207 | 2.3x |
| GEMM compute (K=4096) | 3588 | 775 | 7286 | 192 | 4.0x |
| Conv single (C=64) | 99 | 23 | 89 | 18 | 1.3x |
| Conv resnet (d=16) | 9602 | 2063 | 4671 | 142 | 14.5x |
| Attention ViT (S=197) | 1711 | 370 | 1831 | 187 | 2.0x |
| Attention long sequence (S=512) | 1775 | 544 | 3768 | 217 | 2.5x |

Table: Speed and efficiency of the engine and the GPU per workload class on the M1, from idle-subtracted package power. {#tbl:c11-m1class}

The fp16 accuracy of the M1 follows the same boundary as that of the M5.
The engine matches or beats GPU fp16 where the arithmetic is well-conditioned.
The engine accuracy degrades on the large-K reduction, for which the relative error is $2.7 \times 10^{-2}$ at K of 4096.

## Dispatch floor and conv throughput

A single small operation is overhead-bound on the engine and takes about 0.23 milliseconds regardless of the operation or its size.
A relu, sigmoid, average pool, and small convolution each take between 0.24 and 0.26 milliseconds, while a 64-element linear takes 0.23 milliseconds.
Since this dispatch floor is host dispatch and operand transfer instead of engine compute, the latency of a small operation cannot be lower than the floor.

A convolution amortizes the floor as its spatial size increases.
The convolution throughput increases roughly twenty-fold from the floor to the saturated shape ([table](#tbl:c11-convramp)).

| Spatial size | Latency | GFLOP/s |
| --- | ---: | ---: |
| 16x16 | 0.231 ms | 63 |
| 32x32 | 0.248 ms | 267 |
| 64x64 | 0.395 ms | 718 |
| 128x128 | 1.062 ms | 1102 |
| 256x256 | 3.814 ms | 1247 |

Table: Latency and throughput of a 3x3 convolution at 64 channels on the M1 as spatial size amortizes the dispatch floor. {#tbl:c11-convramp}

Increasing the channel count instead of the spatial size gives the higher M1 end-to-end conv peak of about 2212 GFLOP/s at 256 channels.
A matrix multiply with a single output row stays overhead-bound regardless of inner size and runs at about 5.9 GFLOP/s for an inner dimension of 1024.
As a result, a decode-shaped projection does not supply the array.

## Batch threshold for serving

The single-stream results give the processor choice for one request.
However, serving batches requests, and the choice changes with batch size.
The GPU scales with batch, while the engine saturates near a batch of 1.
Thus, the GPU overtakes the engine on throughput near a batch of 23 for a true-batched encoder block and near a batch of 6 for a self-attention block.
The energy crossover is at a larger batch than the throughput crossover and never appears for three of four serving workloads.
Vision convolution serving never crosses on either axis.
For this workload, the engine leads throughput by 3.6 to 5.7 times and energy by 6 to 10 times at every batch from 1 to 256.
Only bare large-batch matrix multiply converges to an energy tie by a batch of 16.

[Table](#tbl:c11-serving) lists the serving crossovers per workload.

| Serving workload | Throughput crossover to GPU | Energy crossover to GPU |
| --- | --- | --- |
| Encoder block, true-batched | near batch 23 | none from batch 1 to 256 |
| Self-attention block | near batch 6 | none from batch 1 to 256 |
| Vision convolution | none; engine leads 3.6 to 5.7x | none; engine leads 6 to 10x |
| Large-batch matrix multiply | GPU regime throughout | energy tie near batch 16 |

Table: Batch at which the GPU overtakes the engine for each serving workload, in throughput and in energy. {#tbl:c11-serving}

## Verdict table

The verdicts above assign each workload to one of the three processors ([figure](#fig:c11-verdict)).

```mermaid
%% caption: Which processor suits which workload. {#fig:c11-verdict}
flowchart TD
    S{"Workload"}
    S -->|"convolution, vision,<br/>encoder, mid-size matmul"| ANE["Engine:<br/>fastest and most efficient"]
    S -->|"large square matmul,<br/>long-sequence attention,<br/>LLM decode"| GPU["GPU:<br/>throughput"]
    S -->|"very small operations"| CPU["CPU:<br/>below the dispatch floor"]
    style ANE fill:#dce7f2,stroke:#1f4e79
    style GPU fill:#f5ecd6,stroke:#9c7b34
    style CPU fill:#e7ebef,stroke:#5b6b7b
```

[Table](#tbl:c11-verdict) summarizes the per-class verdicts.
Each class is paired with its fastest processor, its most efficient processor in energy per result, and a standout number behind the verdict.

| Workload | Fastest | Most efficient | Standout number |
| --- | --- | --- | --- |
| Convolution and vision | Engine | Engine | Convolution stack about 4.2 times faster and about 13 times the GPU efficiency on M5; about 2 times faster and 14.5 times on M1 |
| Encoder and embedding serving, low to moderate batch | Engine | Engine | Single-sentence encoder about 4.4 times faster; throughput crossover to GPU near a batch of 23 |
| Mid-size matrix multiply | Engine | Engine | Engine is faster and more efficient below the square-operand working set near N of 2048 |
| Short-sequence attention | Engine | Engine | Transformer block at sequence length 197 is fastest, most efficient, and most accurate in fp16 on the engine |
| Large square matrix multiply, large K | GPU | GPU | About 2.8 times faster, growing to 3.0 times at saturation: 30.9 against 10.2 fp16 TFLOP/s |
| Long-sequence attention | GPU | Engine | At sequence length 512 the GPU is about 2.1 times faster; the engine keeps a 1.8 times energy edge |
| Autoregressive decode | GPU | GPU | Bandwidth-bound, the GPU's throughput regime |
| Tiny operations | CPU | CPU | Floor matrix multiply 64 by 256 by 256 in about 0.026 ms, below the per-eval floor of about 0.23 ms on M1 |

Table: Fastest and most efficient processor among the engine, GPU, and CPU for each workload class, with a standout number. {#tbl:c11-verdict}

## Picking the processor for a workload

The processor choice follows from the regime of the workload and the thresholds above.
After the layer is estimated, compute-bound and resident work is routed to the engine, large-square or long-sequence work to the GPU, and work below the floor to the CPU.

```python
# Pick the processor for a workload from its regime, before choosing a device.
# Example workload: a 256 by 4096 times 4096 by 4096 matrix multiply.

given workload W = matmul([256, 4096], [4096, 4096])
given target chip = H13            # M1; thresholds below are read from its roofline

# 1. Estimate the workload statically on the chip's roofline.
flops        = total multiply_adds in W
bytes        = weight_bytes(W) + input_bytes(W) + output_bytes(W)
working_set  = bytes that must stay resident at once   # in MB
compute_time = flops / compute_peak(chip)
memory_time  = bytes / memory_bandwidth(chip)
floor        = dispatch_floor(chip)        # about 0.23 ms on H13

if max(compute_time, memory_time) < floor:  bound = "dispatch"
else if compute_time >= memory_time:        bound = "compute"
else:                                        bound = "bandwidth"

# 2. Classify the workload by shape and bound.
is_engine_shape = (bound == "compute") and (working_set <= 2.0)
                  # convolution, encoder block, or mid-size GEMM that stays on chip
is_gpu_shape    = (working_set > 2.0)                  # large square GEMM, streams from DRAM
                  or (sequence_length(W) is long)      # long-sequence attention
is_cpu_shape    = (bound == "dispatch")                # below the floor, too small to dispatch

# 3. Apply the regime rules to pick the processor.
if is_cpu_shape:        choose CPU       # call overhead dominates, keep it local
else if is_gpu_shape:   choose GPU       # GPU saturates wide work and holds fp16 better here
else if is_engine_shape: choose ENGINE   # where the engine is fastest and most efficient
else:                    choose ENGINE   # default for compute-bound resident work

# The 256 by 4096 by 4096 multiply has a working set past the 2 MB on-chip limit,
# so the rule routes it to the GPU, which the verdict table records as about 2.8x faster.
return chosen_processor, bound, working_set
```
