# Methodology

> Each finding was obtained by one of four techniques, namely a direct private-runtime path, static decompilation of the stack, live read-only instrumentation, or compile-and-run probing.
> The results are from two measured silicon points, M1/H13 as the primary host and M5/H17s as the second.
> Each claim is marked either as measured on a named generation or as predicted.

The direct private-runtime path, static decompilation, live instrumentation, and cross-silicon measurement are separate lines of evidence about the engine ([figure](#fig:meth-evidence)).
Every quantitative claim in this guide is measured on running silicon, read out of a binary or table, or marked as predicted from those artifacts.

```mermaid
%% caption: The four lines of evidence behind the guide findings. {#fig:meth-evidence}
flowchart LR
    D["Direct path:<br/>private runtime from user space"] --> ENG["Apple Neural Engine"]
    R["Decompilation:<br/>runtime, compiler, driver, firmware"] --> ENG
    I["Live instrumentation:<br/>power, counters, dispatch tracing on M1"] --> ENG
    M5["Cross-silicon measurement on M5"] --> ENG
    style ENG fill:#e3f2fd,stroke:#1565c0
```

## Reaching the engine

The engine was accessed without the public model framework.
The same private Espresso and dispatch runtime that the system's dispatchers use is callable from ordinary user space.
This direct path includes no high-level framework and needs no special entitlement for the operations that the compiler accepts.
The compiler lowers a graph to the engine's program format, which the runtime loads and drives directly through an execution stream.
The direct path bypasses the public compute-unit selector [AppleCoreML] and was used for every measured result in the guide.

The dispatch path was mapped by in-process instrumentation, in which a library inserted into the dispatching process interposed on the kernel-driver calls.
The mapping showed that a dispatch consists of input and output surfaces passed to an asynchronous driver selector.
It also located the boundary below which nothing is visible from user space.

## Static analysis of the stack

The structure of the stack was read out of its decompiled binaries ([table](#tbl:meth-artifacts)).

| Artifact | What was read out |
| --- | --- |
| the dispatch and compiler runtime | the operation vocabulary, the compiler passes, and the program bundle format |
| the kernel driver | the user-to-kernel boundary and the expanded program binary it lowers |
| the engine firmware | the on-engine execution model and the host-to-firmware command protocol |
| the intermediate-language operation set | the lowering from the public operation set to the engine's own |

Table: The four decompiled artifacts of the stack and what static analysis read out of each. {#tbl:meth-artifacts}

Apple distributes the M1 firmware unencrypted as an ARM64 real-time-kernel image behind an image wrapper.
The execution loop, driver, and ninety-three-command host protocol of the firmware were read directly out of that image.
The compiler lowers a graph to a ninety-seven-operation internal vocabulary that is a superset of the public set.
Static reading of the compiler passes separated the hidden internal operations from the user-reachable ones.

## Live instrumentation

Running values, which static reading cannot recover, were obtained from instruments of increasing privilege, each of which is read-only or recoverable on a dedicated host.
A user-space counter interface exposed the live hardware counters for DRAM bytes moved, energy in millijoules, and clock frequency.
We sampled these counters around a hot loop to obtain the roofline directly.
For the M1, this roofline is about 12 fp16 TFLOP/s of compute and about 85 GB/s of DRAM bandwidth.
The energy is near 0.5 pJ per FLOP sustained and 0.37 pJ per FLOP at the compute optimum.
The sampling also gave a 2 MB on-chip working-set threshold.
The counters decrease exactly where the working set crosses 2 MB, which confirms this threshold.
A signpost trace on the engine subsystem gave the op-level event sequence and independently confirmed the bundle finding that each dispatch wraps three driver requests.

The lowest-level instrument was kernel tracing with boot security lowered on a wipeable development machine.
Read-only function-boundary tracing instrumented over a hundred thousand kernel probes with no driver extension and no crash class.
About eighteen hundred of these probes are inside the engine driver.
This trace captured the expanded program binary that does not exist on disk.
The binary is a sectioned executable, lowered below user space, whose program section is a list of forty-four-byte records.
Each record is a register write that wires a buffer address into a direct-memory-access engine.

## Attestation versus reachability

A listing in a hardware table or acceptance by the frontend attests that a capability exists and does not attest that the engine will run it.
A capability is confirmed only by a compile-and-run on the target.
We adopted this rule because of three-dimensional convolution, which the hardware abstraction layer advertises and the intermediate language recognizes.
However, this operation fails backend lowering on every device mask and is never passed to the engine.
The two-dimensional convolution, fused attention path, normalization family, and activation and reduction set are reported here because they passed compile-and-run probing.
The same rule, evaluated from the counters and the device mask, separates operations that compile but are routed to the CPU or GPU from operations that run on the engine.

## What each technique cannot see

The observation boundaries of the techniques do not overlap ([table](#tbl:meth-boundaries)).

| Technique | What it observes | What it cannot observe |
| --- | --- | --- |
| decompilation and static analysis | code structure, formats, vocabularies, command and register tables | runtime values, and any data the firmware computes rather than stores |
| user-space hardware counters | aggregate power, energy, bandwidth, and frequency around a loop | per-operation register-level timing, which is gated below the dispatch layer |
| signpost and dispatch tracing | the op-level event order and the three-request dispatch shape | the expanded program, which is lowered below user space |
| kernel function-boundary tracing | the expanded program binary and the section layout it lowers | the semantic identity of an individual register, virtualized per load by the memory-management unit |
| compile-and-run on the target | what the engine accepts and runs, and its numeric output | another generation's behavior, which requires that chip to measure |

Table: What each characterization technique observes and what it cannot observe. {#tbl:meth-boundaries}

The name of each individual silicon register is the last unmapped item.
The address of a register is a per-load device address that the memory-management unit remaps on every load.
The firmware writes it through a generic writer with no address-to-name table.
The per-offset naming is also undocumented.
Thus, address virtualization and undocumented silicon leave a labeling gap, though no deeper layer went uncaptured.

## Two measured silicon points

Every cross-generation claim is based on silicon that was measured directly.
The M1, internally H13, is the primary measurement host.
The M1 measurements established the roofline, the unencrypted firmware decode, the kernel capture of the expanded program down to the register-write records, the operation-conformance set, and all four axes of the fp16 divergence model.
The system-wide compile service was also characterized on the M1.
For a rapid burst of compile crashes spaced faster than the ten-second relaunch of the daemon, the time of an unrelated control compile increases from 120 ms to a multi-minute hang.
This hang is a rate condition, not a per-crash leak, and is recoverable only by terminating the daemon.

The M5, internally H17s, is the second measured point and confirmed the cross-generation scaling.
The M5 measurements established that the numeric divergence accumulates to at most a fraction of a percent over a full training run.
They also established that the family-wide capability limits are not specific to one chip and that the operation set is portable across the generations.
A capability table can be cross-compiled statically for an unmeasured generation, but its numerics are confirmed only by the chip itself.

The M5 ran with System Integrity Protection enabled, which is the shipping configuration, whereas boot security was lowered for the lowest-level M1 instrumentation.
Thus, the M5 is the authoritative point for security and isolation claims, since its results show the entitlement gates, exclave boundary, and counter access that a normal client encounters under the enforced configuration.

## Reproducing the measurements

Every headline number was taken in a fixed environment and corresponds to one command and one committed result file.
The measurements were taken with ANECompiler 9.509.0, whose intermediate-language component is versioned 3520.4.1.
The environment is macOS 14 or later (verified on macOS 26.5) and Python 3.10 or later (developed and verified on Python 3.14), with numpy as the only core numeric dependency.
Python 3.10 is the minimum version because several core modules use PEP 604 union syntax in runtime-evaluated signatures.

A single top-level driver script runs the full sequence and is fail-soft.
A device or power step that cannot run is reported and skipped, so the deterministic claims still reproduce.
Each of the individual measurement harnesses beneath this script produces a committed result file.
As a result, a paper claim resolves to a command and to a stored result.
A capability smoke test and an operation smoke test confirm that the closed capability set and every released operation compile and run on the engine.
A corpus runner is the correctness gate that the optimizer must pass.
A device-comparison harness records latency and speed-per-watt across the engine, GPU, and CPU.
A roofline harness records the saturation and bandwidth ceilings.
Both harnesses write JSON result files, from which the committed roofline analysis and figure are built.

The numbers have the following limits.

- The per-rail power figures are from the system power estimator, `powermetrics`, which reports a modeled estimate and not an independent wall-meter measurement.
  No separate validation of that estimator was performed, so the reported total-package active power with idle subtracted is a calibrated estimate.
- The work runs on Apple silicon only.
  The code installs on any platform but cannot run without an Apple silicon Mac and the built dispatch library.
  The engine path has no CPU, GPU, or other fallback.
- The engine path calls private Apple framework symbols that are tied to ANECompiler 9.509.0.
  A macOS update can break the dispatch-library build or the dispatch path.
  No part of the engine path is an Apple API contract.
- Determinism depends on the claim type.
  The capability census, operation conformance check, operation smoke test, and correctness corpus are deterministic pass-or-fail gates.
  The device-comparison, serving, and roofline numbers are measurements and vary from run to run.
