# 13. Vision, convolution, and encoders

> A 256-channel 3x3 convolution runs about 3.8 times faster on the engine than on the GPU and has about 9 times the energy efficiency.
> The engine also draws less absolute power than the GPU for every workload class measured.
> Encoders and embeddings should be served on the engine below a batch of about 23, and a self-attention block below a batch of about 6.
> Vision convolution should be served on the engine at every batch.
> On-engine image preprocessing is available on the A14 generation and later, whereas the M1 has no texture engine.
> For the M1 and the A14, slice and crop source magnitudes must be kept below 4094 on the width axis or they saturate to infinity.

The engine is built for convolution and vision workloads.
This chapter gives the measured speed and energy efficiency of these workloads relative to the GPU and the batch threshold below which encoder serving stays on the engine.
The chapter also covers on-engine image preprocessing, the family that gates it, and the model-construction rules that keep a vision or encoder model on the engine end to end.

## Convolution datapath

A 3x3 convolution at 256 channels runs about 3.8 times faster on the engine than the same kernel on the GPU and has about 9 times the energy efficiency per result [AppleCoreML].
The efficiency advantage widens with depth.
For a stack of sixteen 3x3 convolutions at 256 channels, the M1 engine is about 2 times faster than the GPU and has about 14.5 times its energy efficiency.
This stack has the largest power difference in the M1 workload set.
For the same stack on the M5, the engine runs about 4.2 times faster at about 13 times the efficiency.
A ResNet-18 forward pass runs about 6.1 times faster than the GPU reference and has about 11 times the energy efficiency per inference.

Winograd lowering and the lower power draw of the engine are the two datapath properties that produce these ratios.
Any dense 3x3 stride-1 convolution with enough channels lowers to the F(2x2, 3x3) transform.
This transform replaces the 36 direct multiplies per 2x2 output tile with 16, which reduces the multiplies by a factor of about 2.25.
The compiler selects the transform automatically for dense non-unicast 3x3 stride-1 layers and uses direct convolution otherwise.
Thus, a model written with 3x3 stride-1 layers gets the reduction without any annotation.
Winograd is selected for a layer only when the layer has enough channels to amortize the transform, and a float kernel requires more than a non-float one.
No accumulator widening is tied to the transform, and its precision safety depends only on this higher float work threshold.
Chapter 20 gives the full eligibility test, the two tile sizes, and the derivation of the work threshold.

The second property is the lower power draw of the engine.
For a large compute-bound matrix multiply, the engine draws 4.4 W and the GPU draws 32.5 W.
The resulting efficiency advantage of 4.0 times holds even for the matrix-multiply class, where the GPU runs faster.
Across the M1 workload set, the engine runs at 2 to 14.5 times the energy efficiency of the GPU and draws less absolute power for every class measured.

For the M1, the end-to-end convolution ceiling is about 1.8 fp16 TFLOP/s at about 1.78 W, or about 643 GFLOP/s per watt under load.
A 3x3 convolution at 256 channels and a 28 by 28 feature map runs at that peak in about 0.51 ms at about 1823 GFLOP/s.
The throughput increases with spatial size because the fixed per-eval overhead is amortized.
For spatial sizes of 16 by 16 and 128 by 128, the same 3x3 64-channel kernel runs at about 63 GFLOP/s and about 1102 GFLOP/s, respectively.

## MAC array and its tiling

The engine is a fixed-geometry multiply array supplied by DMA engines that re-base per tile.
For the M1, the array is the four NE cores that are read from the per-chip parameter table as a core count of 4.
Each core is a two-dimensional multiply tile backed by an accumulator file of 8 work-units.
The compiler assigns output channels across the cores by a strided round-robin in which channel $c$ is on core $c \bmod 4$.
Thus, the four cores are independent parallel slices and the scheduling granule is one output channel.

The parallelism is measured directly by running a single heavy convolution at each output-channel count in a back-to-back dispatch loop.
The per-dispatch overhead of this loop holds the dispatch rate constant.
The sustained multiply rate increases in near-integer multiples with the number of active cores.
[Table](#tbl:c13-core-scaling) shows this rate for one through four active cores.

| Output channels | Cores active ($c \bmod 4$) | Engine power, net | GMAC/s | Ratio to one core |
| ---: | :---: | ---: | ---: | ---: |
| 1 | 1 | 811 mW | 3.8 | 1.00x |
| 2 | 2 | 822 mW | 7.6 | 2.00x |
| 3 | 3 | 831 mW | 11.4 | 3.00x |
| 4 | 4 | 843 mW | 15.4 | 4.05x |

Table: Measured per-core throughput and power scaling for the M1 at a fixed dispatch rate. {#tbl:c13-core-scaling}

The power rail increases by about 10 to 11 mW per added core above an always-on floor near 800 mW.
The floor is the base plus dispatch domain, whereas each step is one of the four independently power-gated compute domains turning on.
For more than four output channels, more lanes are filled inside the same four cores.
The rate continues to increase linearly while the dispatch rate stays floor-bound.

The compiler tiles output channels into output-channel groups sized to the accumulator file.
The group size is about the 8-accumulator budget divided by the kernel-element count $k_w k_h k_d$.
This quotient is rounded down to a power of two and capped by a per-element byte budget that is 32, 16, or 8 bytes depending on the weight format.
A 3x3 convolution thus has about 9 times the per-channel accumulator pressure of a 1x1 convolution.
As a result, its group is about 9 times smaller and it needs more passes.
The measured signature is a super-linear cost step.
The per-layer cost of a 1x1 fp16 convolution doubles once the output channel count crosses the accumulator file between about 192 and 256 channels.
For the same reason, the pass-doubling threshold of a 3x3 convolution is at fewer channels.
This mechanism is why Winograd is worth selecting for a 3x3 convolution.
A smaller effective kernel-element count enlarges the group and reduces the accumulator pressure that is visible as the threshold.

## Convolution variants and their lowering

The convolution variants all map onto the same multiply array and differ in how the compiler tiles the weights and sets up the channel grouping.
[Table](#tbl:c13-conv-variants) lists the lowering of each variant.

| Variant | Lowering onto the datapath |
| --- | --- |
| Standard 2D convolution | native; weights tiled into output-channel groups, channels assigned across the cores by a strided round-robin |
| Transpose or deconvolution | native; runs as a fractionally-strided forward convolution on the same array, and serves the convolution data gradient |
| Dilated | lowered by a space-to-batch decomposition with a factor list of 2, 3, 4, or 8, folding the dilation into a strided input gather so the kernel itself stays dense |
| Depthwise | native; each channel is its own group with no cross-channel reduction, one input channel per output channel |
| Grouped | native; the group count partitions the channel-to-core assignment, and runs best when the group count divides the channel count and the core count |
| 3D convolution | capability present in the hardware parameter table but not reachable on the direct path; the compiler reports the operation as not implemented on every backend |

Table: Lowering of each convolution variant onto the M1 multiply array. {#tbl:c13-conv-variants}

The speed and efficiency advantage holds for the workload classes the engine is built for ([table](#tbl:c13-engine-vs-gpu)).

| Workload | Engine vs GPU speed | Engine vs GPU efficiency |
| --- | --- | --- |
| 3x3 convolution (256 channels) | 3.8x faster | 9x more efficient |
| Convolution stack, 16 deep at 256 channels (M1) | 2x faster | 14.5x more efficient |
| Convolution stack, 16 deep at 256 channels (M5) | 4.2x faster | 13x more efficient |
| ResNet-18 forward | 6.1x faster | 11x more efficient |
| Batched matrix multiply | faster below N of 2048 | more efficient at every batch size |
| Single-sentence encoder | 4.4x faster | faster at low to moderate batch |

Table: Engine speed and efficiency relative to the GPU for convolution, ResNet, matrix multiply, and encoder workloads. {#tbl:c13-engine-vs-gpu}

## Encoders and embeddings

For low to moderate batch, an encoder forward pass has lower latency and energy on the engine than on the GPU.
A single-sentence encoder runs about 4.4 times faster on the engine than on the GPU.
A twelve-layer encoder forward pass runs about 1.5 times faster and at about 18 times the energy efficiency per inference.
Short-sequence attention, here a transformer block at sequence length 197, is the fastest, most efficient, and most accurate in fp16 on the engine.
This is because its partial sums stay in range and the wide accumulator retains their precision.

The choice of device depends on batch size because serving batches requests.
A throughput crossover results because the engine saturates near a batch of 1 while the GPU scales with batch.
The GPU throughput exceeds the engine throughput near a batch of 23 for a true-batched encoder block and near a batch of 6 for a self-attention block.
The energy crossover is at a larger batch than the throughput crossover.
For vision convolution serving, the energy crossover never appears.
The engine leads the GPU by 3.6 to 5.7 times in throughput and by 6 to 10 times in energy at every batch from 1 to 256.
Above the encoder and self-attention crossovers, the GPU is the throughput device.

## On-engine image preprocessing

For the A14 generation and later, resize, crop-and-resize, grid sample, affine warp, and reflective or symmetric padding run on a single hardware sampling datapath, the texture engine [AppleVision].
This datapath is a DMA-side sampler fused onto a layer.
The sampler reads a coordinate or box tensor through a fixed interleave and applies bilinear or nearest-neighbor interpolation in line with the convolution that consumes its output.
The texture engine eliminates a host preprocessing stage because image dequantization and resize execute on the engine in the same program as the model.
Thus, the resampled tensor is never sent to the host and back between the camera frame and the first convolution.

This one datapath serves a fixed set of front-end operations that are each gated by the same parameter-table bool ([table](#tbl:c13-texture-ops)).

| Operation | Bottoms | Lowering on the A14 and later |
| --- | ---: | --- |
| Resize, upsample | 1 | native texture-engine resize unit |
| Crop-and-resize, ROI-align | 2 | native; a denormalization scale-and-bias pair precedes the index input, box tensor in fp16 |
| Resample, grid-sample, warp | 2 | native; coordinate tensor of 1 or 2 channels read through the index interleave |
| Affine transform | 2 | decomposes to resample with a computed coordinate grid; matrix fp16, six coefficients |
| Resize-as | 2 | decomposes to resize |
| Reflective or symmetric padding | 1 | uses the texture-engine pad mode |
| Hardware gather | 2 | uses the texture-engine index interleave path |

Table: Texture-engine operations and the lowering of each on the A14 generation and later. {#tbl:c13-texture-ops}

The box-coordinate layout sets the interleave of 1, 2, 3, 4, or 8 through which the sampler reads its coordinate or box tensor.
A two-corner box such as `Y0X0Y1X1` selects interleave 4 and an origin-and-size box also selects 4.
A two-coordinate point selects 2, whereas a full four-coordinate batched box selects the default 8.
The sampling method is linear (that is, bilinear) or nearest-neighbor.
Two register arrays at the DMA-side sampler are programmed with the interpolation weights and the crop scale.

For the M1, every operation in the set is decomposed or rejected.
Resize becomes a channelwise deconvolution for integer upsample and a transpose followed by a convolution otherwise.
Affine warp is rejected outright with a not-supported-on-this-architecture diagnostic, and symmetric padding is rejected.
Gather is routed through a limited software envelope that requires a gather-axis size of 3 and a batch and depth of 1.

The single bool in the per-chip parameter table that gates the capability is zero for the M1.
The gate is one bit with no finer per-operation granularity.
Thus, crop-and-resize, resample, affine, native resize, the hardware gather index path, and reflective or symmetric padding are all enabled together at the A14.

The same gate has a precision caveat on the M1 and the A14.
The crop and slice path applies a width-axis gain of 16.
As a result, a source value above 4094 on the width axis saturates to plus or minus infinity, while height, channel, and batch offsets do not saturate.
The bound is derived in chapter 3 and the build-time guard is given in chapter 19.
Slice and crop source magnitudes should thus be kept below 4094 on the width axis for the M1 and the A14.
The sampler of the A15 generation and later avoids this saturation.

## Keeping the model on the engine

The datapath runs best for a small set of model-construction choices.

- Prefer 3x3 stride-1 dense convolutions over 5x5 or strided forms where the model allows.
  Winograd is then selected and each layer gets the reduction in multiplies by a factor of about 2.25.
- Keep the largest single per-layer operand at or below the 2 MB on-chip working set.
  A convolution whose live tiles exceed 2 MB is tiled and streamed from DRAM, which adds transfer traffic and moves the layer off the compute ceiling.
- Fuse the whole graph into one program so that the about 0.23 ms per-eval dispatch floor of the M1 is incurred once instead of once per layer.
  A fixed-iteration stencil fused as one graph amortizes that floor across every step.
- Fold normalization and activation into the convolution.
  Per-output-channel scale and bias and a fused nonlinearity run on the convolution output at no additional cost.
  A batch-normalization or a clamped activation after a convolution then adds no separate dispatch.
- Serve encoders below the batch threshold of the encoder section.
  Keep preprocessing on the engine only for the A14 and later, where the texture engine is present.

The geometry of the native convolution backend operation is stored in a fixed set of attributes ([listing](#lst:c13-conv-backend)).

```mlir
anec.convolution(%input, %weights, %bias) {
  strides         = [sh, sw],          // 1 keeps the Winograd path for a 3x3 kernel
  explicit_padding = [pt, pb, pl, pr], // or padding_style
  groups          = g,                 // 1 standard; g == Cin == Cout is depthwise
  dilation_rates  = [dh, dw],          // folded to a strided input gather, up to 8
  kernel_sizes    = [kh, kw],          // fp16 kernel width bounded at 13 on the M1
  weights_layout                        // weights are output-channel-major, [Cout, D, Cin, H, W]
}  // filter and input rank 4 or 5
```

Listing: The native convolution backend operation and the geometry attributes the compiler reads to tile a layer onto the multiply array. {#lst:c13-conv-backend}

Encoders and the convolution weight gradient both reduce to the matrix-multiply backend operation ([listing](#lst:c13-matmul-backend)).

```mlir
anec.matmul(%lhs, %rhs) { transpose_lhs, transpose_rhs }  // depth D must be 1 on both operands
```

Listing: The matrix-multiply backend operation, whose contraction direction is set by two transpose attributes instead of a fixed operand order. {#lst:c13-matmul-backend}

The forward pass and the data gradient of a trainable convolution are lowered onto the native convolution and deconvolution operations.
The weight gradient is lowered through an image-to-column expansion into this matrix multiply.
This is because the hardware cross-correlation operation is single-channel only and cannot serve the multi-channel weight gradient directly.

## Fitting a convolution or encoder block on the engine

A vision or encoder block stays on the engine when Winograd is selected for its layers, its working set fits on chip, and the whole graph compiles as one program.
[Listing](#lst:c13-fit-block) applies these conditions in sequence to a two-stage 3x3 block.

```python
# Fit a convolution or encoder block on the engine as one fused program.
# Each stage is convolution, then normalization, then activation.

build graph G:
    input x : [1, 256, 28, 28] fp16

    # Stage 1: keep the convolution 3x3 stride-1 so it takes the Winograd path.
    h = conv(x, weights = w1, kernel = [3, 3], stride = 1)
    h = normalize(h)                       # batch or layer norm, folded into the conv output
    h = activation(h)                      # e.g. relu or gelu, on the same output pass

    # Stage 2: another 3x3 stride-1 stage, same fused shape.
    h = conv(h, weights = w2, kernel = [3, 3], stride = 1)
    h = normalize(h)
    h = activation(h)

    output h

# 1. Check the working set stays on chip before committing to the engine.
working_set = max over stages of resident_bytes(stage)   # in MB
if working_set > 2.0:
    # Too large: it would tile and stream from DRAM. Shrink the operand
    # (fewer channels or smaller tile) and re-check before any other tuning.
    reshape operands until working_set <= 2.0

# 2. Fuse the whole block into ONE program so the per-call floor is paid once.
program = fuse_and_compile(G, target = H13)   # one dispatch, the 0.23 ms floor paid a single time

# 3. Run the fused program on an input image.
output = run(program, x = image)

# Note: input preprocessing can join the same graph only on A14 and later,
# where the texture engine is present.
return output
```

Listing: Fitting a convolution or encoder block on the engine as one fused program. {#lst:c13-fit-block}

## Reference: convolution and encoder economics on the M1

[Table](#tbl:c13-reference) lists the constants for the GPU speed ratios, the datapath geometry, and the batch thresholds.

| Constant | M1/H13 value |
| --- | ---: |
| 3x3 convolution (256 channels) speed versus GPU | 3.8x faster |
| 3x3 convolution (256 channels) efficiency versus GPU | 9x more efficient |
| Convolution-stack speed, 16 deep at 256 channels | 2x faster |
| Convolution-stack efficiency, 16 deep at 256 channels | 14.5x more efficient |
| Matrix-multiply power, engine versus GPU | 4.4 W versus 32.5 W |
| Energy-efficiency range across the workload set | 2x to 14.5x |
| End-to-end convolution ceiling | 1.8 fp16 TFLOP/s at 1.78 W |
| Convolution efficiency under load | 643 GFLOP/s per watt |
| 3x3 256-channel 28 by 28 peak | 0.51 ms at 1823 GFLOP/s |
| Spatial throughput, 3x3 64-channel | 63 GFLOP/s at 16 by 16, 1102 GFLOP/s at 128 by 128 |
| Per-eval dispatch floor | 0.23 ms |
| On-chip working-set threshold | 2 MB |
| NE-core count | 4 |
| Accumulator file per core | 8 work-units |
| Output-channels per cycle, fp16 default / int8 fast path | 4 / 8 |
| Channel-to-core assignment | strided round-robin, channel $c$ on core $c \bmod 4$ |
| Output-channel-group pass-doubling threshold, 1x1 fp16 | 192 to 256 channels |
| Per-core power step over the dispatch floor | about 10 mW |
| Winograd work threshold, non-float / float / packed | 8 / 16 / 32 |
| Texture-engine interleave factors | 1, 2, 3, 4, 8 |
| Encoder-serving batch threshold | 23 |
| Self-attention-serving batch threshold | 6 |
| Q.4 crop-scale saturation, width axis | 4094, where $4094 \times 16 = 65504$ |

Table: The M1 convolution and encoder constants for vision and encoder workloads. {#tbl:c13-reference}
