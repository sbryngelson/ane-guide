# Appendix E. Provenance

This appendix records, by Part and by chapter, the evidence for each substantive claim in the guide.
The method is that of the Methodology chapter, in which the engine is reached directly below Core ML.
The runtime, compiler, kernel driver, and firmware were read by static decompilation.
Values were taken by live read-only instrumentation and by compile-and-run probing.
Two silicon generations were measured directly, with M1/H13 (Apple M1) as the primary host and M5/H17s (Apple M5) as the second.
An A14-class part (Apple M2, H14) is the middle point for the claims that required one.
Each claim below is marked as measured on a named generation, decompile-derived from a named binary, or predicted from the per-chip tables and not yet confirmed on silicon.

## Part I. The Machine {.unnumbered}

Every figure in Part I was taken on M1/H13 (Apple M1) unless a chapter below notes otherwise.

### Chapter 1. What the ANE is {.unnumbered}

Apple documents the engine only as the `MLComputeUnits` compute-unit selector at developer.apple.com/documentation/coreml/mlcomputeunits.
The selector is a placement hint with no direct device API and no way to confirm which unit ran a segment.
This chapter extends that account by reaching the engine directly below the selector.
The roofline figures and the convolution advantage over the GPU (3.8x faster, 9x more energy efficient) were measured on M1/H13.
The fp16-product and wide-accumulator result is decompile-derived from the firmware and the compiler and is confirmed by the M1/H13 cancellation probe.
The Core ML placement planner and the direct Espresso route are decompile-derived.

### Chapter 2. Execution model {.unnumbered}

Apple documents only the load-and-predict surface (`MLModel`, `prediction(from:)`).
The autonomous-coprocessor model of this chapter has a command mailbox, a walked segment graph, and state that is resident across dispatches.
This model has no public counterpart and is reported as reverse-engineered.
The compile-once, dispatch-many split and the disk-cached program are decompile-derived and confirmed by M1/H13 dispatch tracing.
The mailbox-and-doorbell command channel, the autonomous controller, and operand mapping through the address-translation unit are decompile-derived from the firmware, kernel-driver, and program-format work.
The walked segment graph and its static-control-flow consequence are decompile-derived from the same work.
The resident-state mechanism through output-to-input buffer aliasing was measured on M1/H13.
In that measurement, an accumulator and a key-value cache were observed to persist and update across successive dispatches with no host resubmission.

### Chapter 3. Numerics {.unnumbered}

The fp16 datapath and the type limits are decompile-derived from the firmware and the compiler.
The activation-table coefficients were read from the constant section of the compiler binary.
The wide accumulator, its radix-4 first stage, the activation-table behavior, and the twenty-three-op accuracy sweep were measured on M1/H13.
NaN coercion, the gelu and swish origin biases, the round-half-to-even output grid, and MAC saturation at exactly $2^{15}$ were also measured on M1/H13.
The M1/H13 measurements further include denormal handling, softmax max-subtraction, and bit-deterministic output for a fixed graph and input.
The slice saturation threshold at 4094 was measured on M1/H13 and reproduced on A14/H14 (Apple M2), where 4094 stays finite and 4096 overflows.
The clean route is present on A15 and later.
The cross-generation accumulator behavior is the same for the whole family.
The M5/H17s difference is a one-unit-in-the-last-place scheduling and tiling reorder and does not change the accumulator width.
The M5/H17s accumulator preserves denormals, whereas the M1 flushes them to zero inside the multiply-accumulate.
This generational difference was measured on M5/H17s.
The int8 relation of this chapter agrees with the affine form $w = s\,(q - z)$ that Apple's conversion tooling documents for low-precision compression at apple.github.io/coremltools.
The wide-accumulator and per-product cancellation results have no public counterpart and are reported as reverse-engineered.

### Chapter 4. Capability surface {.unnumbered}

The native classes, type limits, compile-legal envelope, and M1 limits were measured on M1/H13 by operation-conformance runs.
In these runs, each native operation was compiled and run and each unsupported operation was rejected on device.
The attested-is-not-reachable rule was measured on M1/H13, where three-dimensional convolution fails backend lowering on every device mask despite its capability byte.
The top-k, sort, and dynamic-slice validators are callable but code-generation-rejected on the M1.
The cumsum result was measured on M1/H13 through the curated runtime path and corrects the earlier no-path status.
The unsupported-on-every-family set and the per-family unlock points are decompile-derived from the operation floors and validators and confirmed on the M1 only at its boundary.
These unlock points are for the texture-engine operations, sin and cos, and the rank and sort bridge.
The chip that first runs each operation is predicted from the floor table.
The public account is the convertible operation set at apple.github.io/coremltools and developer.apple.com.
This chapter extends and partly corrects that account by reporting what compiles and runs on the direct path.
Some operations that the converter accepts, such as three-dimensional convolution, do not lower to the engine.

## Part II. Reaching the ANE {.unnumbered}

The M1/H13 (Apple M1) default also applies to Part II.
Chapter 7 is the exception and also reports figures from M2/H14 (Apple M2 Pro) and M5/H17s (Apple M5).

### Chapter 5. Software stack {.unnumbered}

Apple documents the compute-unit selector, model loading, and the placement read-out (`MLComputePlan.load`, `deviceUsage(for:)`, `estimatedCost(of:)`) at developer.apple.com/documentation/coreml.
That read-out agrees with the segmenter decision reported here.
The layered runtime beneath it and its internal cost graph are not documented and are reported as reverse-engineered.
The layering and the runtime's ownership of compile, library, stream, and descriptors are decompile-derived from the framework, runtime, and daemon binaries.
The shortest-path placement segmenter is decompile-derived from the same binaries, including its per-operation-by-backend cost graph, learned decision trees, and launch and transfer penalties.
The broker model, with its single privileged device gate, content-hashed program cache, and time-shared request queue, is also decompile-derived from these binaries.
The same holds for the 292-export runtime surface, its options dictionary, and the per-inference submit through `IOConnectCallAsyncMethod` selector 2 with the daemon's lifecycle selectors 3 through 6.
The runtime is reachable below the framework with no placement planner and no entitlement for accepted operations.
This reachability is decompile-derived and confirmed by M1/H13 dispatch tracing.

### Chapter 6. Dispatching without Core ML {.unnumbered}

Apple documents only the indirect `MLModel` and `prediction(from:)` route.
The direct compile, load, bind, and dispatch route of this chapter is reported as reverse-engineered.
This route extends the public account with a planner-free path that targets the engine on purpose.
The five-step workflow and the absence of a placement planner are decompile-derived from the runtime and the format pipeline.
The absence of an entitlement requirement for accepted operations is decompile-derived and was confirmed by measurement on M1/H13 from ordinary user space.
The single-submission multi-step drive, its performance-neutral result, and the resident-state buffer aliasing that it uses were measured on M1/H13.

### Chapter 7. Weights and compression {.unnumbered}

The three measurement endpoints of this chapter are M1/H13 (Apple M1), A14 on M2/H14 (Apple M2 Pro), and M5/H17s (Apple M5).
The int4 and sparse streaming speedups and byte ratios, the int8 matmul latency and weight-byte halving, and the M1 folding of the int8 and blockwise forms were measured on M1/H13.
The A14 int8 and sparse stream and the A14 blockwise fold were measured on M2/H14.
The streaming of all four forms was measured on M5/H17s.
The weight-reconstruction codecs and the per-format hardware-abstraction-layer streaming gates are decompile-derived from the ANE compiler.
The A15 floor at which the blockwise form first streams is predicted from the gate pattern and not yet silicon-confirmed.
Apple's conversion tools at apple.github.io/coremltools present palettization, quantization, and pruning as a model-size feature.
The finding of this chapter is that the same forms stream on the unentitled engine for a bandwidth gain.

### Chapter 8. Entitlement boundary {.unnumbered}

The four gated features and the layer each gate is at are M1/H13 measured: three-dimensional convolution fails backend lowering on every device mask, a native-state program fails the compile with the counter-and-event engine stubbed in the M1 descriptor, a bf16 input or output fails with an unsupported-dtype rejection and is absent from the eleven-code program-I/O enumeration, and a symbolic dimension parses but fails to lower.
The framework cast of bf16 to fp16 and the bucketed fixed-shape handling of flexible shapes are decompile-derived from the framework and system bundles, and the load-time signature boundary is decompile-derived from the kernel driver's corecrypto signature and trustcache vnode-trust checks, with the load rejection code `0xe00002e2` observed on the M1.
The arrival of native resident state on a later generation is predicted from the per-family hardware descriptor and not measured on that silicon.
Apple documents these capabilities (flexible shapes, the `MLState` type) at the conversion and runtime layer; the finding shows they are not reachable on the unentitled direct path, correcting the impression that a documented capability runs on the engine directly.

## Part III. Performance and Fit {.unnumbered}

Part III uses two passes, the first on M1/H13 (Apple M1; M1 Max) and the second on M5/H17s (Apple M5).
An A14-class middle point on M2/H14 was added where a cross-device or cross-generation claim required one.
Apple publishes no roofline, no per-workload power or efficiency figures, and no cross-processor comparison for the engine.
Thus, the figures of this Part are supported only by the measurements reported here.

### Chapter 9. Roofline {.unnumbered}

The M1 compute and bandwidth ceilings, the 141 FLOP-per-byte ridge point, the 2 MB working-set threshold, the 0.23 ms dispatch floor, and the conv-throughput scaling were measured on M1/H13.
These values are from the memory-controller and energy counters and from end-to-end timing.
The saturating-method figures were measured live on M1/H13 in a read-only dtrace session.
These figures are the large-matmul compute ceiling, the effective peak, the wall-clock weight-stream bandwidth that matches the compiler's internal 50 GB/s constant, the int8 rate, and the full-call floor.
The saturating-method figures are presented with the counter-based and slope-based figures and a note on the difference in methodology.
The cross-device ridge points, the standalone and weight-stream bandwidths, and the fused-block rate were measured on M5/H17s.
The fusion-and-floor model is decompile-derived from the analytic cost model and fit to the measured M1 convs within plus or minus 17 percent.
Cross-chip scaling of the ceilings is predicted from that model and is not asserted as a measured M1 fact.

### Chapter 10. Power and efficiency {.unnumbered}

The convolution-stack efficiency figures, the absolute-power comparison on the 4096 matrix multiply, the 2-to-14-times efficiency range, and the sustained-load behavior were measured on M1/H13 with package power from hardware instrumentation.
The power-utilization model was measured on the M1 Max with the root power sampler.
This model consists of the zero idle rail, the dispatch floor, the fp16 and int8 compute-bound draw, the regime-dependent points, and the operations-per-watt optimum near 0.37 pJ per FLOP.
The sampler exposes only a power reading and a binary on-or-off state and has no frequency or voltage telemetry.
The A14-class middle generation was measured on that silicon.
The M5 efficiency figures were measured on M5/H17s.

### Chapter 11. ANE, GPU, and CPU {.unnumbered}

The per-class speed and energy verdicts were measured on M1/H13 and M5/H17s by a single sixteen-class harness.
The harness records minimum latency, idle-subtracted total-package power, and fp16 relative error per class.
The saturation peaks, the large-N matrix-multiply falloff, and the serving crossovers were measured on M5/H17s (Apple M5 Pro).
The per-eval overhead floor and the M1 power gap were measured on M1/H13.

### Chapter 12. Across the chip family {.unnumbered}

The naming rule $M(n) \rightarrow H(n+12)$ is decompile-derived from the per-family device tables and confirmed on the measured parts.
The confirmations are the live h13g architecture string for M1/H13, the live A14 host for M2/H14g, and the resolved target for M5/H17s.
The family-wide operation limits and the core-and-clock scaling are decompile-derived from the operation floors and the per-target scalar tables.
The M5 throughput and working-set threshold and the ten-of-ten cross-silicon prediction pass were measured on M5/H17s and M1/H13.
The M1-versus-M5 training and inference parity (0.9080 and 0.9070, respectively, deterministic across runs) and the one-unit-in-the-last-place fp16 divergence bound were measured on the same two generations.
The M2 campaign measured training accuracy, the four fp16 axes, peak throughput, compression, and the per-op max-dim caps on A14 silicon.
The A15 and A16 generations and their M3 and M4 counterparts are decompile-derived from the device tables and not individually measured.
The A15/M3 rail is the one generation that remains unmeasured.
The marketing core count that Apple's product specifications publish per chip, for example a 16-core engine, is a different quantity from the four physical compute sets measured on the M1.
The H-architecture naming, the mapping, and the per-family gates are reported as reverse-engineered.
The M5 single-program matmul peak of about 9.5 fp16 TFLOP/s and the weight-stream bandwidth of about 145 GB/s over two DRAM read channels were measured on M5/H17s.

## Part IV. Workloads {.unnumbered}

Part IV pairs M1/H13 (Apple M1 Max) with M5/H17s (Apple M5 Pro) and adds an A14-class point on M2/H14 where noted.
Each figure is marked with the generation on which it was taken.

### Chapter 13. Vision, convolution, and encoders {.unnumbered}

The convolution speed and efficiency, the convolution-stack and roofline figures, the power gap, and the per-eval floor were measured on M1/H13.
The M5 convolution-stack, ResNet-18, twelve-layer-encoder, and single-sentence-encoder ratios and the serving crossovers were measured on M5/H17s.
The convolution lowering, the Winograd gate, the 2 MB working-set constant, and the per-output-channel fold are decompile-derived from the ANE compiler and the per-chip parameter table.
The texture-engine operation set and its single A14 family gate are decompile-derived from the same two sources.
The Q.4 crop-scale saturation threshold, where $4094 \times 16 = 65504$ is at the fp16 ceiling, is decompile-derived and confirmed by the fp16 range probe on M1/H13 and on A14 (M2).
The clean route is present on A15 and later.
For vision and image models on the engine, the public surface is the compute-unit selector alone (developer.apple.com/documentation/coreml, developer.apple.com/documentation/vision).
This surface has no direct datapath API and no cross-processor figures.
The measured economics relative to the GPU are new here.
The texture-engine preprocessing path is also new, since the public surface does not expose it.

### Chapter 14. LLM case study {.unnumbered}

The per-eval dispatch floor, the int8-hybrid result, and the resident-cache step were measured on M1/H13.
The resident-cache step was measured by a two-proof resident-buffer probe.
The batched-decode comparison, the per-projection placement table and position rule, and the speculative-decoding and batched-prefill serving controls were measured on M5/H17s.
The dispatch and resident-state machinery of the direct path is decompile-derived from the runtime.
This machinery includes the output-to-input buffer aliasing that keeps the cache resident, the in-flight cap of 127, and the per-process loaded-program cap near 128 (the next load returns `GetANEFModel: must re-compile`).
Since Apple does not publish engine-versus-GPU decode measurements, the per-batch decode verdict is reported as measured.

### Chapter 15. Training on the engine {.unnumbered}

On-device model update, documented at developer.apple.com/documentation/coreml, is a limited fine-tuning surface whose backward pass runs off the engine.
The full forward, backward, and optimizer loop reported here runs as engine graph operations with the optimizer state resident across steps.
The gradient audit, the differentiable-vocabulary correctness to a cosine of $1.0000$, and the conv weight-gradient saturation threshold were measured on M1/H13 and M5/H17s.
The M1 training accuracy and loss-scale curves and the two-generation parity (0.9080 on M1 and 0.9070 on M5 for the identical seeded network) were measured on the same two generations.
The width-axis slice saturation is exact at loss scale 384 and first overflows at 512, which is above $65504 / 16 \approx 4094$.
This saturation was reproduced on A14 (M2), which locates the clean route on A15 and later.
The absence of an engine-native backward operation is decompile-derived from the shared compiler, which has gradient operations only in the graphics-processor dialect.

### Chapter 16. Numerical and scientific computing {.unnumbered}

The iterative-solver envelope, the size bounds on the unrolled factorizations, the full-spectral-decomposition relative errors, and the wide-accumulator behavior were measured on M1/H13.
The fused five-point stencil margin was measured on M5/H17s.
The DFT-as-matmul throughput was measured on the M2 generation at $N = 1024$.
The static-dataflow constraint and the absence of data-dependent control flow are decompile-derived from the operation set and the compiler.
The fp16-clean DFT bound near $N = 2048$ is predicted from the wide-accumulator reduction and the fp16 rounding of the matrix entries.
This bound is an edge of the representable range and is consistent with the accumulator measurements.
Apple documents dense linear algebra and signal processing through the accelerate framework at developer.apple.com/documentation/accelerate, all of which targets the CPU.
This chapter maps which of those kernels fit the engine and which are architecture-limited.
The public documentation does not provide this mapping.

## Part V. Practice {.unnumbered}

For Part V, the host was M1/H13 (Apple M1).
M5/H17s (Apple M5) is the cross-chip reference where a second generation is needed.

### Chapter 17. Model-design rules {.unnumbered}

The tensor-dimension boundaries, the convolution kernel and stride limits, the arg-min and arg-max 2048 cap, and the pooling-window behavior were measured on M1/H13.
Each was swept until the compile changed from accept to reject.
The per-operation validators, the kernel-format and maximum-dimension fields, the divisibility checks, and the working-set and kernel-memory budgets are decompile-derived and joined to those sweeps.
The per-family unlock points for the texture-engine padding modes, the square-after-reduction mode, and sin and cos are decompile-derived from the per-chip support flags.
These unlock points are confirmed on the M1 only at its boundary and predicted for the chip that first enables each.
The conversion-time constraints and supported converter configurations are documented at apple.github.io/coremltools.
This chapter adds the argument, shape, and mode limits that the on-device validators enforce and the public converter does not enumerate.

### Chapter 18. Optimization and the cost model {.unnumbered}

The convolution latency fit and the dispatch floor were measured on M1/H13 (Apple M1; M1 Max).
The cross-chip bandwidth, floor, and peak re-fit were measured on M5/H17s.
Direct streaming confirms the core-scaled bandwidth at 57.5 GB/s, compared with 10.4 GB/s for the M1.
The compiler's analytic cost functions (the cycles, roofline, and wall-time chain) are decompile-derived, with the per-chip parameters read live from the hardware-abstraction table.
The cross-chip scaling of unmeasured targets is predicted from core-count and clock ratios.
The cost-model fidelity was measured on M1/H13, where the median error is near 31 percent with 11 of 68 shapes within plus or minus 17 percent.
The model is sound as an ordinal placement tool and not as an absolute-latency oracle.
Attention is not modeled.
The 9.0 GB/s bandwidth anchor is held below the roughly 40 GB/s effective rate because it is jointly calibrated for the convolution fit.
Apple does not publish the engine compiler's cost model or its per-chip parameters.
The model is reported here as decompile-derived and validated with latency measured on M1/H13 and M5/H17s.

### Chapter 19. Pitfalls and limits {.unnumbered}

The slice-saturation threshold, the dynamic-weight convolution batch boundary, the compile-failure back-off, and the four-character-code lowering limit were measured on M1/H13.
The A14 generation (M2) was measured to saturate on the same slice, which locates the clean route on A15 and above.
This route was confirmed clean on the M5.
The per-target slice-lowering template and its DMA source-path and patch-width routines are decompile-derived.
The times-16 fixed-point DMA format and the target-keyed slice route follow from these routines.
The clean A15 route is decompile-derived from the per-family lowering and confirmed clean on the M5, but it was not measured directly on A15 silicon.
These failure modes of the private compiler have no public counterpart and are reported as measured on the M1 and reverse-engineered from the compiler binary.

## Part VI. The Silicon {.unnumbered}

Part VI was measured on M1/H13 (Apple M1; M1 Max, live architecture string `h13g`).
The datapath geometry and memory hierarchy are decompile-derived from the per-chip hardware-abstraction table and the engine compiler and calibrated with the M1 anchors.

### Chapter 20. Datapath and MAC geometry {.unnumbered}

The core count of four, the per-core throughput scaling of 1 to 4, and the power-rail step per core were measured on M1/H13.
The radix-4 fan-in, the wide accumulator, and the output-channel-group pass-doubling threshold at 192 to 256 were also measured on M1/H13.
The accumulator budget of eight and the lane widths of four and eight are decompile-derived and, according to the hardware-abstraction table, uniform across chips.
This table was carved from the H13 firmware blob and calibrated at the core-count, cycle-divisor, and working-set offsets.
The convolution-lowering and performance-model functions are decompile-derived from the ANE compiler (`GetNumOutputChannelsPerCycle`, `GetNumOutputChannelsPerAccumulator`, `ComputeMaxOcgSize`, `ZinMirNECoreAssignment`, `GetNumNeededNEsNextPow2`).
The marketing core count that Apple publishes per chip, for example a 16-core M1, is a different quantity from the decoded `num_nes` of four.
The multiply-accumulate geometry has no public counterpart and is reported as reverse-engineered and measured.
As measured on M5/H17s, the int8 compile flag is weight-only quantization that leaves the multiply-accumulate in fp16.
The same measurement shows that the flag is neutral for compute-bound work and about 1.5 times faster only for weight-bandwidth-bound matmuls near a 4096-by-4096 weight.

### Chapter 21. Memory hierarchy {.unnumbered}

The 2.28 to 2.34 MB threshold and the 64-byte throughput period were measured on M1/H13 on the dispatch path.
The absence of a runtime replacement policy is a negative result measured on M1/H13, where the sequential and random re-reference orders were identical at every footprint.
The decompile-derived field values are `0x1b8` (2 MB operand working set), `0x1c8` (64 banks), `0x1c0` (16-byte granule), `0x1f8` (2 MB stride ceiling), `0x1f0` (residency threshold, 0 on M1), and `0x288` (64 KB kernel store).
The operand-size comparator, the bank function and conflict model, and the inverted residency-buffer gate are decompile-derived from the named compiler routines.
The 2 MB boundary is the operand-size comparator.
The A15-class, A16-class, and M5 values of field `0x1f0` are read from the same table by offset but are predicted for those parts.
The gate behavior is confirmed on the M1 only.
The memory hierarchy, the bank function, and the residency threshold have no public counterpart and are reported as reverse-engineered and measured.
The compiler name for field `0x1b8`, `MemCacheSize` (also `L2Size`) with its `fl2-size` override, is decompile-derived.
As measured on M5/H17s, the working-set crossing on the M5 is smooth in throughput and appears instead in the DRAM energy per operation, which has its minimum near a 2 MB operand.

## Part VII. The Toolchain and Encoding {.unnumbered}

Part VII uses the same M1/H13 host (Apple M1; M1 Max, live string `h13g`).
Chapter 25 also uses M2/H14 (Apple M2 Pro) and M5/H17s (Apple M5).
This Part is mostly decompile-derived.
Its sources are the engine compiler decompile and its constraint-string corpus, the per-chip hardware-abstraction table read by byte offset across 28 target entries, and the runtime serializers and task-descriptor setters.
Scalar offsets, capability-byte offsets, struct fields, and symbol names are decompile-derived unless a chapter says otherwise.

### Chapter 22. Compiler {.unnumbered}

The four-phase pipeline, the task-descriptor partition budget, the allocation-type set, and the `anec.matmul` and `anec.convolution` lowerings are decompile-derived from the engine compiler framework (the 9.509 build, a 4.1-million-line decompile) and the constraint-string corpus.
The fusion rules are decompile-derived from the same two sources and consist of the GOC fused unit, the seven-slot epilogue, the fusable epilogues, and the two-live-input, concat, and attention-cut barriers.
The validator export set, the per-layer reject strings, and the code-generation rejections for top-k, sort, dynamic-slice, and three-dimensional convolution were measured on M1/H13.
The compiler internals, the backend `anec.*` dialect, and the `_ANECValidate*` surface have no public counterpart and are reported as reverse-engineered.
The public tools document only the frontend operation set and conversion passes.

### Chapter 23. Program and container format {.unnumbered}

The two-layer split, the four-field root table, the cast-inference-cast operation shape, and the seven register groups are decompile-derived from the serializer and task-descriptor symbols.
The 15-bit and 17-bit dimension widths, the relocation-slot model, and the 44-byte sparse record are decompile-derived from the same symbols.
The HWX on-disk layout is also decompile-derived from them, including the `0xbeefface` Mach-O variant, the segment set, the `ZinAneTd` linked list, the per-lane weight tiles, and the shape descriptors.
All of these items are cross-confirmed with the vendor's task-descriptor symbol table.
The dispatch-descriptor schema was validated by a round-trip through the schema compiler (version 25.12.19), which regenerated an object-API header and a binary reflection schema without error.
The decoded identity-linear program, with its segment map, port descriptors, register records, and weight bank, was measured on M1/H13.
This program was parsed byte for byte from real on-disk files in the runtime caches, with the resolved tensor frame read from the post-compile status sidecar.
The format has no public counterpart and is reported as reverse-engineered.
The full FlatBuffer schema is in Appendix C.
The custom-bar bit-field relocation and the range-checked live-in shape and stride parameters are decompile-derived from the program loader.
The relocation patches a resolved value into a named descriptor field by bit offset and width.
The live-in parameters allow one program to serve a range of input shapes.

### Chapter 24. HAL and capability gates {.unnumbered}

The scalar offsets, the capability-byte offsets, and the family floors are decompile-derived.
Every per-target constructor was invoked on this host (live string `h13g`) to read byte-exact values for all 28 targets.
These values were joined to the minimum-family operation trait and tier assignment read from the same binary.
The per-family unlock generations for the texture engine, sin and cos, and the dimension and format-count steps are decompile-derived from the per-target tables and confirmed on the M1 only at its boundary.
The generation that first enables each is predicted from the floor table.
The attested-is-not-reachable rule was measured on M1/H13, where three-dimensional convolution has its HAL kernel-depth attestation at offset `0x70` and fails backend lowering on every device mask.
The top-k, sort, and dynamic-slice validators are callable but code-generation-rejected.
The packed-bitfield struct has a size of `0x938` bytes.
Its non-flag residual is the cost-model coefficient block at `0x580` through `0x7f0` plus about two soft fp64 coefficients.
The offsets past `0x938` were read in an earlier round as an A12 operation-emulation catalog at `0xa30` through `0xe84`.
These offsets are a read into zeroed memory beyond the struct and have no table.
The capability-flag offsets are decompile-derived from the `ZinIrHalParameters` reader symbols.
The HAL table, the capability-byte region, and the minimum-family trait have no public counterpart.
Apple documents only the model framework and the convertible operation set.

### Chapter 25. Compression internals {.unnumbered}

The bit-layout and address detail are for M1/H13 (table-descriptor codegen version five, family two, A13) unless another version or family is named.
The public account of palettization, quantization, and pruning at apple.github.io/coremltools treats them as a model-size feature.
The on-device codec arithmetic and the per-family streaming datapath are not part of that account.
The sparse and int4 speedups and byte ratios, the byte-identical compiled program, and the M1 fold of the int8 and blockwise forms were measured on M1/H13.
The A14 int8 stream and blockwise fold were measured on M2/H14 (Apple M2 Pro).
The all-forms-stream endpoint was measured on M5/H17s (Apple M5).
The kernel-format helper tables, the affine and palette dequantization codecs, and the dequantize-to-dense fold path are decompile-derived.
The streaming and palette gates, the on-chip-memory budget caps, and the Winograd eligibility gate are also decompile-derived.
The on-device sparse-format field was read from the register map.
The A15 floor at which the blockwise form first streams is predicted from the gate pattern.
The resident Winograd transform matrices are also predicted, since their textbook forms match the engine's behavior but cannot be byte-confirmed from the binary.

### Chapter 26. Hidden layers and direct netplist authoring {.unnumbered}

The fused-attention, ranking, and spatial-rearrange layers were authored, compiled, and dispatched on the M5/H17s and were byte-exact with a host reference.
The M1 gates and the top-k forbidden band were confirmed on the M1 (measured).
The native layer-descriptor catalog, its per-layer `ZinParse<Name>Unit` parsers and `_ANECValidate<Name>Layer` checkers, and the constant-string constraint corpus are decompile-derived and joined to the netplist schema read from the runtime framework.
The model converter and its intermediate-language operation set, documented at apple.github.io/coremltools, emit none of these native layer kinds.
This chapter authors them directly because the compiler contains the attention, ranking, spatial-rearrange, geometry, and normalization descriptors.
These descriptors are reachable through the network description even though the converter never produces them.
The 33-knot activation-LUT format and the gated `NeuronCustom` netplist path (a parser that requires and then rejects the same field sets) are decompile-derived.
The rectifier-basis reproduction of an arbitrary pointwise function was measured on M5/H17s.

## Part VIII. System Internals {.unnumbered}

Part VIII uses M1/H13 (Apple M1; M1 Max, and the T6000-generation engine where a multi-die part is needed).
An M2-class kernel cache is the cross-generation reference where cited.
Much of the Part is decompile-derived static analysis with no firmware executed.
The unencrypted real-time-kernel preload executable was carved from the on-package firmware image and read for its strings, asserts, and disassembled handlers.
The kernel cache was read for its symbols, dispatch arrays, and call sites.

### Chapter 27. Kernel driver and IOKit ABI {.unnumbered}

The two `IOExternalMethodDispatch2022` arrays are M1/H13 measured, read byte for byte from the kernel cache's read-only data section and corroborated on an M2-class cache where all 26 size tuples are byte-identical, and the control-client open and submit struct sizes are cross-validated against captured user-space call blobs.
The selector handlers, four-layer call path, doorbell register write, entitlement-check call sites for `com.apple.ane.iokit-user-access` and `com.apple.ane.allow-dataChaining-access`, driver class hierarchy and device properties, and broker model are decompile-derived from the unstripped kernel-cache symbols, kext property lists, live device registry, and a system-wide entitlement sweep.
The driver's user-client ABI has no public counterpart and is reported as reverse-engineered; the IOKit user-client framework and the `IOExternalMethodDispatch2022` structure are public, but this driver's selector numbers, struct sizes, and handler set are not.
On the M5 the client-creation gate `ANEClientInfo::create`, its `copyClientEntitlement` stamp of `isPrivileged` and `allowDataChaining`, and six further driver-enforced `com.apple.ane` and `com.apple.private.ane` entitlements are decompile-derived from the M5 kernel driver.

### Chapter 28. Address translation and the DART {.unnumbered}

The leaf word `phys | 0x8000000000000000`, 16 KB granule, active stream set `{0, 1, 2}`, translation-table base `0x90022320`, and host-to-firmware rebase to the `0x1bc4` aperture are M1/H13 measured read-only on the live dispatch path (Apple M1 Pro, T6000-generation DART): the granule and stream set from the live device tree, the base register from function-boundary probes, and the leaf-word template, segment structure, and protection classes from probes across 26178 leaf-map events.
The leaf-word bit layout, the fault-register offset map, the panic-terminated fault path (panic confirmed M1/H13 from the disassembly of every fault-path function), the `IODARTErrorInfo` descriptor layout, the `[engine+0xe028]` status predicate, and firmware rebase arithmetic with its three aperture-config offsets are decompile-derived, the rebase arithmetic unicorn-verified.
The fault-capture register decode is predicted from the published controller field layout and not measured, because a fault panics the machine.
The address-translation unit, its leaf entry format, the rebase boundary, and the fault-capture block have no public counterpart and are reported as reverse-engineered.
The per-client isolation contexts, the eight `mapper-ane0` translation mappers in the live IORegistry and the `ANEIsoID1` through `ID7` exclave capabilities that bind them, are M5/H17s measured with System Integrity Protection enabled.

### Chapter 29. Firmware {.unnumbered}

The preload executable is the M1-generation real-time-kernel image, build identity `RTKit-3255.120.11.release`, chip tag `ASC_CHINOOK`.
The task roster, priority bands, heap and pool model, execution-loop command set, scheduler deadline, and fault post-mortem layout; the command-record classes and their `sCSneCmdProcedureCall*` invariants; the doorbell-emit sequence around bit 39 of `S3_3_C15_C8_0`, host-notify site `@0x4c890`, and engine-to-graphics-processor doorbell at `0x2_0646_8000`; the bring-up order, seven MMIO banks, RTBuddy endpoint, and three scratch handshakes; and the per-run statistics buffer with its header, per-engine descriptors, and host-side null gate are decompile-derived from the embedded strings, assertion expressions, and disassembled handlers.
The firmware has no public counterpart and is reported as reverse-engineered from the unencrypted image; Apple documents only the model framework and conversion tools above this layer.
The CHINOOK control-CPU register map, its eleven thread contexts, level-two cache, and pipeline error-capture and power-down-save registers, is decompile-derived from the kernel driver.

### Chapter 30. Host-to-firmware command protocol {.unnumbered}

This chapter is static analysis of the unencrypted M1 firmware image, an ARM64e real-time-kernel Mach-O, with no firmware executed.
The command vocabulary, numeric identifiers, header layout, and body bounds are read from the ordered command-name string table, struct-size asserts, and log format strings; header byte offsets are inferred from field order and alignment, while field presence, widths, and bounds are read directly from in-binary asserts.
The 94-entry `CSNE_CMD` enumeration (93 dispatched command identifiers plus the invalid sentinel), the roughly ten fast-path ids, and the seventy-six-slot dispatch vtable (arm64e auth-rebase chained pointers in `__DATA.__const`, low thirty-two bits giving the target, the procedure-call slot at `+0x200` reaching `0x7374c` and the inference slot at `+0x190` reaching `0x74510`) are decompile-derived.
The protocol, the command header, and `CSNE_CMD_*` vocabulary have no public counterpart and are reported as reverse-engineered; the public model framework reaches only application-level model loading. The full numeric command table and the decoded request structs are Appendix C.

### Chapter 31. Power and thermal {.unnumbered}

The clean 0 mW idle and the 176-second saturating loop, which held flat power and throughput under nominal thermal pressure, were measured on M1/H13 by read-only tracing.
The same tracing measured the first-op power-up tax near 0.5 ms past a 100 ms idle gap and the single power state held across 56,527 dispatches.
The power-block base `0x2_6b8f_0000`, the opaque voltage base `0x2_3b70_c008`, the five-store power-block arm, and the `0x11` peak-power control word are decompile-derived from the H13 firmware Mach-O and live device-tree enumeration.
The engine and power-manager device-tree nodes (`ane0@84000000`, `compatible "ane,t8020"`, the `0x2_8400_0000` aperture, the `0x2_8E08_0000` power-manager slice), the absence of local DVFS, and the firmware seven-step credit sequence are decompile-derived from the same two sources.
Apple does not document the power model, the fixed operating point, or the thermal behavior.
Since no public source exists for comparison, this account is reported as reverse-engineered and measured.

### Chapter 32. Security and isolation {.unnumbered}

The cross-process timing side-channel (a 2.3 times latency jump under contention and a 20 to 50 bit/s occupancy channel) and the intact data isolation across 9000 concurrent results were measured on M1/H13.
The kernel-side trust boundary, its three program checks (code signature, vnode trustcache, client code-signing identity), and the firmware's structural-only check are decompile-derived from the loaded kernel driver and the firmware image.
The secure and exclave method bodies are decompile-derived from the same two sources and consist of the secure-mode transition state machine, the `SwitchExclaveMode not supported` stub, and the inert `mov w0, #0; ret` exclave selectors.
Apple does not document the secure and exclave transition internals or the cross-process isolation behavior.
Thus, this chapter is reported as reverse-engineered and measured throughout.
For the M5, the exclave is live and not stubbed.
The secure component `com.apple.aneexclave`, its capability-scoped segment access, and the Tightbeam submit path are decompile-derived from the M5 exclave bundle and boot kernelcache with System Integrity Protection enabled.

### Chapter 33. Telemetry and hardware counters {.unnumbered}

The readable whole-engine channels (DRAM bytes, energy, clock residency), the signpost lifecycle, the all-zero per-run output buffer, and the forced-mask load rejection were measured on M1/H13 (Apple M1 and M1 Max).
The `ANEProgramCreateArgs` layout, the `+0x6c` stats-mask offset, the twenty-four per-descriptor counter namespace, and the stats-buffer ABI `0x0201` are decompile-derived from the runtime dylibs and the kernel driver.
The `initStatsBufferSection` bail branch and the free-running engine timebase counter at MMIO `0x2_6b17_8000` (read by the firmware helper `@0x30988`) are decompile-derived from the same two sources.
The hardware performance-counter block, the per-task-descriptor namespace, the stats-mask enable, and the firmware timestamp are not documented anywhere public.
Thus, the block geometry, the master enable, the readable-versus-walled split, and the kernel gate are reported as reverse-engineered and measured.
As measured on M5/H17s with System Integrity Protection enabled, the M5 gate actor is the `aned` daemon, which forces `statsMask=0` for a `ThirdPartyAppUsingANE` client.
The same measurement includes the per-channel `DCS BW / ANE L0` and `L1` State-residency bandwidth histograms, which are readable on the unentitled path, and the fuller `ANE_THROTTLE_*` and `VDD_DRAM_VOLTAGE_CHANGE` trigger family.

## Part IX. Cross-Silicon Reference {.unnumbered}

Part IX is decompilation and static analysis of the one engine compiler binary across its full target set.
Boundaries were reproduced on the silicon that was available, with M1/H13 (Apple M1; M1 Max) measured and M5/H17s (Apple M5) as the cross-chip reference.

### Chapter 34. Cross-silicon targets {.unnumbered}

The 28-target set is measured and was extracted by invoking each per-architecture builder on the M1 (host chip irrelevant).
The M5 was resolved to `H17s` and the M1 Max to `H13G` by fixed-build-directory compile.
The target names, the suffix-to-core decode at HAL offset `0x238`, the interchange-format tables at HAL offset `0x658`, and the four-byte format decode are decompile-derived.
The A14, A15, A16, and A18 targets and their M-series counterparts are decompile-derived from the per-target tables and not individually measured.
The $M(n) \rightarrow H(n+12)$ mapping is confirmed only at the M1 and M5 ends and is predicted for the middle generations.
The marketing core count that Apple's product specifications publish per chip, for example a 16-core engine, is a different quantity from the decoded `num_nes`, which counts per-die compute sets.
For the base M1, the decoded value is four and the published count is sixteen.
The 28-target compiler set, the H-architecture naming, the suffix-to-core decode, and the interchange tables are not publicly documented and are reported as reverse-engineered.

### Chapter 35. Per-family code generation {.unnumbered}

The slice-saturation threshold, the top-k, sort, and dynamic-slice code-generation rejections, and the operation decompositions were measured on M1/H13.
The clean slice route and the native crop-resize, resample, and trig operations were measured on M5/H17s.
The family enum, the `MinimumFamily<N>` trait and its four operation tiers, and the per-chip hardware-abstraction offsets are decompile-derived from the engine compiler framework (the 9.509 build, 87,874 functions).
The task-descriptor patch-width path and the `ConvertSlice<Family>` lowering are decompile-derived from the same framework.
The A14 and A15 unlock points and the M-series families above the M1 are decompile-derived and not measured on A15 silicon.
The same status applies to the dedicated A15 code-generation branch with its cost table, 45-operation floor, full H15 targets, and YUV420 input.
The family enum, the minimum-family trait, the per-chip parameters, and the per-family route selection have no public counterpart.
The public conversion tools document the frontend operation set, optimization passes, and compute-unit selector and do not cover the backend per-family lowering reported here.

### Chapter 36. Predicted upper tier {.unnumbered}

The fp8 format converters, the E4M3 overflow enumeration, the format-register encoders, and the double-multiply gate are decompile-derived.
The collective dialect operation set, the device-mesh and sharding lowering, the reduction-to-atomic map, and the collective direct-memory-access emitter are also decompile-derived.
The family gates were read from the 28-target capability bytes.
The 64-core ceiling, the fp8 `e4m3` and `e5m2` datapath, and the Ultra device-mesh collective are decompile-derived and not measured on the upper-tier parts.
The E4M3 native multiply, accumulation, and saturation are predicted and are inferred from the encoders and the H18-only capability byte at offset `0x52d`.
The fp16 accumulation of an fp8 multiply is predicted from the absence of any fp8 accumulator field.
The running collective is predicted, since the enable byte at offset `0x48b` is zero on all 28 targets and the register encoding is stubbed on every family.
No current family materializes the collective.
As measured on the M1 Max by the device registry, the load-balancer supports up to four engine dies, whereas the M1 and M1 Max each register a single engine.
Thus, cross-die steering engages only on a multi-die part such as the Ultra.
The fp8 datapath and the multi-die collective layer have no public counterpart in Apple's documentation and are reported as reverse-engineered and explicitly unmeasured.

### Program synthesis (chapters 23, 35, 37, and 38) {.unnumbered}

The program-synthesis results of chapters 23, 35, 37, and 38 are from two machines.
The M1 Pro (H13) has `zin_ane_compiler` v10.205.4.
The M5 Pro (H17s) had v10.205.4 and was later updated to v10.305.1.
A measurement is from the M1 Pro unless a chapter says otherwise.
In decreasing order of weight, the evidence is the disassembly of the compiler, a live capture of the compiler during a compile, a compiled program, and a fit to several compiled programs.
The architecture table, the serializer dispatch, the setter-to-register-address map, and the differences between the v19 and v20 descriptors are decompile-derived from the compiler binary.
The architecture table is byte-identical in v10.205.4 and v10.305.1.
The compiled H13 programs for convolutions and for weightless and activation layers, the H17s program words, and the hardware runs of self-built programs are measured.
The claims were checked as follows.
For a quantity whose compiler code can be read, the formula is taken from the code and the compiled programs are the check.
Byte equality of a generated file with a compiled file checks the decode.
A hardware run in which doubled weights double the output checks the meaning of the bytes.
A search that finds nothing is evidence only if a control that must match was run with the same instrument.
A block of code is attributed to a function only after the symbol and the return of that function bound it.

## Back matter {.unnumbered}

The back-matter chapters use M1/H13 as the primary host and M5/H17s for cross-generation scaling.

### Methodology {.unnumbered}

The only public account is the compute-unit selector at developer.apple.com/documentation/coreml/mlcomputeunits, which has no direct device API.
This chapter reaches the engine directly below the selector and characterizes it by static analysis and live instrumentation.
The direct dispatch route, the four static-analysis artifacts, and the program-binary capture are decompile-derived and confirmed by the kernel trace.
The roofline figures and the compile-service rate condition were measured on M1/H13.
The cross-generation scaling and the bounded numeric drift were measured on M5/H17s.

### Open questions {.unnumbered}

The M1/H13 decoded baseline and boundary limits are decompile-derived from the compiler, hardware-abstraction tables, kernel driver, and firmware and joined to live instrumentation.
The cross-family predictions were confirmed on M5/H17s.
The M3/H15 and upper-tier runtime behavior is predicted, since it is decompile-derived from the gates and not confirmed on silicon.

## Appendices {.unnumbered}

The reference tables are decompile-derived from static, read-only analysis of the M1/H13 binaries.
These binaries are the ANE compiler (`ANECompiler 9.509`), its per-family operation-floor tables, its per-layer validators and parsers, the host runtime, and the unencrypted firmware image (`h13_ane_fw_styx_j5x.im4p`).
No firmware was executed and no engine jobs were run.
A value or status that is marked measured instead of decompile-derived was confirmed on physical silicon, primarily M5/H17s and M1/H13, by compiling, dispatching, and comparing with a host reference.

### Appendix A. The operation-by-device matrix {.unnumbered}

The M1, M2, and M5 columns were measured by operation-conformance runs, in which each native operation was compiled and run and each no-path operation was rejected on device.
The M3 column and the M4 part of the merged M4-and-M5 column are decompile-derived predictions from the per-chip tables.
The per-family unlock points are decompile-derived from the operation floors, validators, and symbol-resolution map and confirmed on the M1 only at its boundary.
These unlock points are for the texture-engine operations, sin and cos, the rank and sort bridge, the argument reductions, and the weight-stream gates.
The family that first runs each is predicted from the floor table.
Apple documents the convertible operation set at apple.github.io/coremltools and developer.apple.com.
This table extends and partly corrects that account by reporting what compiles and runs on the direct engine path.
Some accepted operations, such as three-dimensional convolution, do not lower to the engine.

### Appendix B. The hidden-layer catalog {.unnumbered}

Each layer's `Type` tag, descriptor symbol, and `Params` key set are decompile-derived.
The sources are the compiler export table, the parser disassembly, the constant-string key atlas, the per-layer `ZinParse<Name>Unit` parsers and `_ANECValidate<Name>Layer` checkers, and the descriptor-initializer routines `_ANEC<Name>LayerDescInitialize`.
These sources were joined to the netplist schema read from the runtime framework.
The fused-attention operand contract, the spatial-rearrange channel ordering, the float16-bit-pattern convention for `Alpha`, `Epsilon`, and `Scale`, and the point-cloud output contracts were measured on M5/H17s by authoring and dispatching the layers.
The M1 arch gates, the `Sort` and `DynamicSlice` rejections, and the top-k $\{3, 4\}$ forbidden band were measured on M1/H13.
Apple documents the model converter and its intermediate-language operation set at apple.github.io/coremltools.
The converter does not emit these native layer kinds.
This catalog authors the native descriptors directly through the network description.

### Appendix C. Decoded reference tables {.unnumbered}

Every value was read from an M1/H13 binary by static analysis with no firmware executed.
The attribute and opcode integers and the IOKit struct layouts are from the compiler decompile (`ANECompiler 9.509`) and the host runtime.
The error constants, command table, and tunable table are from the unencrypted firmware image (`h13_ane_fw_styx_j5x.im4p`) and the standard IOKit return macros.
The register map is from the compiler's task-descriptor setters and getters.
The `.e5` schema is from the runtime serializer symbols and was validated byte-for-byte with a captured sample.
The runtime, firmware, compiler, and ABI surface consolidated here is private and undocumented and is reported as reverse-engineered.
The public model framework, conversion tools, and intermediate-language reference describe none of these numeric tables.
