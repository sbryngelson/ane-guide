```{=latex}
\clearpage\pagenumbering{arabic}
```

# Introduction {.unnumbered}

The Apple Neural Engine (ANE) is among the most widely deployed machine-learning accelerators and among the least documented.
Apple has built the ANE into every Apple system on chip since the A11 in 2017 and the M1 in 2020.
Thus, nearly every iPhone and iPad active today has one.
The count of active Apple devices exceeded 2.5 billion in early 2026 [AppleActiveDevices2026].
The ANE largely runs the vision, speech, and language models used by the operating system and its applications on these devices.
However, the ANE is the most opaque of the programmable engines on an Apple chip (CPU, GPU, and ANE).
It has no public instruction set, no driver interface, and no documented way for a program to confirm that a computation ran on it.
An application accesses the ANE indirectly through the lightly documented Apple Core ML framework, where the ANE is one option behind a placement hint.
No documentation exists below Core ML for the datapath and numerics, the performance and energy envelope, the compiler and program format, the kernel driver, the firmware, or the command protocol.

Here, we report what was not previously available about the ANE, as recovered by reverse engineering from the silicon datapath to the system interface.
Our evidence consists of measurements on Apple silicon and decompilation of the private runtime, compiler, kernel driver, and firmware, to which we attach at run time.
These two kinds of evidence are checked with each other.
We find that the ANE is directly accessible below Core ML from an ordinary user process.
The ANE compiler lowers a graph to the ANE program format, which the runtime loads and dispatches without the model framework.
The operations that the compiler accepts need no special entitlement.
This direct access allows the rest of the device to be measured.
Some of the reported quantities and some of the emitted bytecodes are likely to break across operating-system updates.
As a result, nothing here should be built into software that has to keep working.

The performance results are organized around a roofline.
For the M1 Max, the ANE runs at about 12 fp16 TFLOP/s of compute and is bounded above by a DRAM-bandwidth ceiling.
The roofline has a ridge point near 141 FLOP per byte, a 2 MB working-set threshold, a 0.23 ms floor under any single dispatch, and an efficiency near 0.37 picojoules per FLOP at peak compute.
For a 256-channel 3x3 convolution, the ANE runs about 3.8 times faster than the GPU of the same chip and is 9 times more energy-efficient.
The power in these figures is taken from shipped device measurement tooling.

Access to the ANE does not imply that it runs an arbitrary computational graph.
The operations that the ANE executes differ from those that a capability bit advertises.
We count a feature only once a compile-and-run confirms it, since attestation in the hardware tables or acceptance by the compiler frontend does not suffice.
Several advertised operations, including three-dimensional convolution, never lower to the ANE.
Weight compression under direct access reduces bandwidth in addition to stored size.
For the unentitled ANE, int4 lookup-table weights run about 2.37 times faster than fp16, and structured sparsity runs 1.55 to 1.64 times faster at 0.43 times the bytes.

The ANE runs on a private stack beneath the datapath.
This stack contains the compiler and its backend dialect, the on-disk program and container format, the kernel-driver IOKit ABI, the unencrypted firmware and its ninety-three-command host protocol, and the address translation that maps host buffers into the ANE.
We decode twenty-eight compiler targets that span the A11 through A18 and M1 through M5 families.
The decode yields the rule that maps each M-series part to its internal H-series identity, the per-family operation floors, and an operation-by-device matrix.
The cross-generation predictions held when checked on a second physical chip.
A seeded training run reproduced across generations to within 0.001 in final accuracy.

## Related work {.unnumbered}

The closest precedent is the concurrent work of [Orion2026], which characterizes and programs the ANE for large-language-model training and inference.
Community reverse engineering precedes that work.
The tinygrad project recovered the HWX program format and the AppleH11ANEInterface IOKit path [tinygrad].
Yoon's `ane` project built a reverse-engineered Linux driver and the `anecc` compiler [eilnANE].
Singh's recent series decodes the M4 ANE [Singh2026], and Handley reconstructs the ANE hardware architecture from Apple's patent filings [Handley].

The `libane` native runtime exposes the ANE to ordinary programs [libane], whereas whisper.cpp accesses it through Core ML [whispercpp].
What is publicly known is collected in the long-maintained catalog of Hollemans [Hollemans] and in Apple's engineering note on deploying Transformers [AppleANETransformers].
Several further repositories document direct access and runtime APIs [CommunityANE].
An earlier thesis treats the decoupling of on-device intelligence from the application on IoT hardware [Plyenkov2019].

The performance treatment is organized around the roofline model [Williams2009] and its later refinements.
These refinements are the energy roofline [Choi2013], the cache-aware roofline [Ilic2014], the instruction roofline [Ding2019], hierarchical roofline analysis [Yang2020], and the application of the roofline to machine-learning accelerators [Verhelst2025].
This treatment belongs to a wider body of work on neural accelerators and edge inference.
That work includes the in-datacenter analysis of the first tensor processing unit [Jouppi2017], smartphone deep-learning benchmarks [Ignatov2019], and edge-platform inference benchmarking [Jayanth2024].
Further examples are energy-and-time roofline studies on edge accelerators [Prashanthi2025], NPU energy efficiency on microcontrollers [Fanariotis2025], LLM inference trade-offs across mobile NPU and GPU under sustained load [Tummalapalli2026], and on-device LLM roofline benchmarking [Bi2026].
The work closest in workload is on heterogeneous on-device LLM inference.
These studies treat fast NPU inference [Xu2025], GPU-NPU hybrid serving for long context [Moon2025], and mobile-SoC characterization for heterogeneous execution [Chen2025].
For Apple silicon specifically, Benazir and Lin study mixture-of-experts inference on the NPU [Benazir2026].
Hübner and colleagues evaluate the M-series for HPC efficiency [Hubner2025].
The power figures here depend on programmatic energy measurement on Apple silicon, as treated by the ML.ENERGY project [Zeus2025].

We do not claim to be the first to access the ANE.
This guide accompanies the open-source ANEForge runtime [ANEForge2026], in which the direct access that we measure is released.
Our account differs from prior work in scope and in method, since it covers the full stack from the fp16 datapath to the firmware and command protocol.
Beyond the access result, we add a reachable-operation census, unentitled weight streaming, a prediction of an operation's reachability from a callable compiler validator, and an account of how the compiler fuses a whole graph into one program.
Earlier Apple-silicon rooflines are GPU-only.
Here, we pair an ANE roofline with measured power and give a batched-serving energy crossover.

## How to read this guide {.unnumbered}

The two halves of this guide can be read independently.
The front half, Parts I through V, covers what the ANE hardware is, how to access it, how it performs, and how to fit real workloads to it.
The back half, Parts VI through IX, covers the underlying architecture and system internals down to the firmware and command protocol.
The appendices contain the operation-by-device matrix, decoded reference tables, glossary, and provenance record.
The references are at the end of the guide.

Every substantive claim has an evidentiary mark.
A measured claim was observed directly on Apple silicon (primarily the M1 and M5).
A decompile-derived claim was read from the disassembled runtime, compiler, kernel driver, or firmware.
A predicted claim was inferred from a model or a per-chip table and has not yet been confirmed on silicon.
Appendix E records the mark of every claim.
The methodology describes how we accessed the ANE, whereas the open questions list what we were unable to measure.
