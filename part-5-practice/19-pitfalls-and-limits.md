# 19. Pitfalls and limits

> Five failure modes of the direct path are silent or target-specific.
> A last-axis-offset slice on the M1 saturates above 4094.
> Dynamic-weight convolution fails to compile above batch one.
> The saturating slice kernel is keyed to the M1 target.
> Repeated failed compiles in quick succession can stall the shared compile service.
> A true four-character-code image input is not reachable on the direct path.
> Each failure mode is a property of the private compiler or its data tables.
> Thus, the defense is a build-time rule instead of a runtime check.
> Compiles after a failure should be paced roughly 15 seconds apart so that a run of failed compiles does not stall the service.

A few of the failure modes of the engine are silent, target-specific, or affect the shared compile service.
This chapter describes the ones that a developer building on the direct path encounters.

## Slice saturation hazard on the M1

A last-axis slice with a nonzero start offset is not a free descriptor edit on the M1.
For that generation, the offset copy is routed through a crop-DMA that stores values in a fixed-point format with four fractional bits and thus an implied scale of 16.
The stored value is the input times 16 and is clamped at the fp16 maximum by the storage port.
Thus, any element whose magnitude exceeds the fp16 maximum divided by 16 overflows to infinity.

The threshold is exact and is given by

$$V_{\max} = \frac{65504}{16} = 4094$$

A slice element at 4094 survives, whereas an element at 4100 becomes infinity.
A control value of 60000 that never enters the offset copy stays finite.
The hazard is limited and easy to miss because it occurs only on the M1 family, only on a last-axis slice, only with a nonzero start offset, and only when a value on that axis can exceed 4094.
For this one axis, a cross-chip route change turns a finite number into an infinity.
The A14 generation saturates on the same slice, whereas the A15 generation and every part above it use a plain fp16 route and do not saturate.

In training, a convolution weight gradient scaled up by a large loss-scale factor can exceed 4094 on the M1 and silently produce infinities.
The values on a width-offset slice should be kept under the bound, which for the training case requires a cap on the loss-scale on M1 targets.
A zero start offset is preferred where the layout allows, since a zero last-axis begin avoids the offset-DMA path entirely.
The 4094 bound on the M1 should be asserted before the compile ([listing](#lst:c19-slice-guard)).

```python
V_MAX = 65504 / 16   # = 4094.0; the fp16 maximum divided by the Q.4 gain of 16

def slice_offset_is_safe(x, begin_w, on_m1):
    # A nonzero width-offset slice on the M1 routes through the times-16 crop-DMA.
    # A zero begin avoids the offset-DMA path entirely; on A15 and above the
    # route is plain fp16 and never saturates.
    if not on_m1 or begin_w == 0:
        return True
    return float(abs(x).max()) <= V_MAX   # 4094 survives, 4100 -> inf
```

Listing: A build-time check that a nonzero width-offset slice on the M1 stays under the 4094 saturation bound of the times-16 crop datapath. {#lst:c19-slice-guard}

## Dynamic-weight convolution above batch one

The engine supports a convolution whose weight is a supplied runtime tensor instead of an embedded constant.
For a batch of one, the program compiles, runs, and matches a reference convolution to a cosine of 1.0000.
For a batch of two or more, the same program crashes the compiler service.
After the helper process dies mid-compile, the error reads as a lost helper application instead of a plain rejection of an unsupported operation.

The crash is specific to the dynamic-kernel path combined with a batch above one.
A constant-weight convolution at the same batch compiles without issue.
Batches of 64 are routine on the constant-weight path.
The reproduction is stable across fresh restarts of the compile daemon, where batch one passes and batch two fails every time.

Single-image dynamic-weight convolution is usable for hypernetwork and per-sample-kernel inference where the batch is one.
Batched trainable convolution requires a different route, since the dynamic-kernel path is closed above batch one.
A build that needs the batched form should reject a dynamic-weight convolution at batch two or more before the program is sent to the compiler service ([listing](#lst:c19-dynweight-guard)).

```python
def guard_dynamic_weight_conv(weight_is_runtime_tensor, batch_n):
    # A const-weight conv shares one kernel across the batch; a dynamic kernel
    # must be re-split per batch element, and that path is broken on the M1.
    # Reject at build time so the program never reaches the compiler service.
    if weight_is_runtime_tensor and batch_n >= 2:
        raise ValueError("dynamic-weight convolution is closed above batch one")
```

Listing: A build-time guard that rejects a dynamic-weight convolution at batch two or more before it can crash the compiler service. {#lst:c19-dynweight-guard}

## Saturating slice kernel is target-keyed

The saturating slice kernel is keyed to the target and not to the compiler build.
The same compiler binary emits a saturating slice kernel for the M1 target and a non-saturating one for the M5 target, because the slice lowering is specialized per hardware family.

Inside the single binary, the slice conversion is a C++ template that is instantiated once per family.
The same intermediate-language slice is thus lowered through a different compiled converter for the M1 than for the M5.
The DMA source path is then controlled by per-target hardware-abstraction fields.
These fields are a width granule, which is used as both a divisor and a stride multiplier, and a set of patch-width clamps that resolve to a power-of-two granule.
For a last-axis-offset copy on the M1, the family converter and the format selection choose the times-16 fixed-point DMA format, whereas the same copy on the M5 stays in plain fp16.
The trigger is exactly the M1 family plus a last-axis slice with a nonzero start offset.
This trigger is that of the slice saturation hazard, so the defense belongs in the per-target build path.

## Pacing compiles after a failure

A failed compile has a side effect on the shared compile service, which restarts and takes a few seconds to come back.
Failures that keep arriving faster than the service can restart between them keep it from making progress.
As a result, unrelated compiles slow down until the failures stop.
The effect depends on how fast failures arrive and not on how many occur, since failures spaced out past the restart interval cause no degradation.
After a failed compile is detected, the next compile should wait at least one restart interval of roughly 15 seconds so that a burst of failures cannot accumulate.
No hard failure-count cap is needed.

## A single slow compile is a separate failure mode

A slow compile is a separate failure mode that the back-off rule for repeated failures does not address.
The compile cost of a trainable convolution compiled over a large batch scales with the batch.
This is because the image-to-column tensors grow with the batch and the tiling and partition cost grows with them.
For batches of 4, 64, and 128 on the M1, the same backward convolution graph compiles in about 1.9, 35, and 79 seconds, respectively.
The compile for a batch of 1000 never finishes.
A smaller spatial size does not help, since the cost scales with the batch.
The large-batch trainable-convolution stall is the firmware-overload throttle of chapter 29, in which a submission that overruns the firmware command queue is throttled.
Thus, the fix is to cap the batch or split the program instead of waiting it out.
Real training is mini-batched at a modest batch per step.
The same graph compiles without issue on the M5.

A second source of slow compiles is the combinatorial subgraph search by which the compiler clusters a graph.
This memoized search over cut points collapses linear chains safely but is exponential in the width of parallel branches that reconverge into one consumer.
The search has no iteration cap, though it is abandoned under an internal time budget in favor of a cheaper partition.
Due to this fallback, the worst measured fan-in on the M1 plateaus at about 9.2 seconds.
A single cluster with roughly twelve or more independent branches that reconverge into one consumer should be flagged at build time.
Flagging is warranted because the 9-second per-cluster cost is worth avoiding and the budget bail is not guaranteed across compiler versions.

## Direct four-character-code image input

A direct image input can declare a true four-character-code interchange format so that the engine reads a camera or video surface with no host-side conversion.
This input does not work on the unentitled direct path, though the capability exists and its syntax is reachable.
The pixel-buffer input type, format enum, grammar, and type rules all parse and type-check.
The program then reaches the backend and fails at backend lowering, so it does not compile on the direct route.

The lowering needs a four-character-code format descriptor backed by a surface.
This setup is supplied only by the entitled model-input route and is absent on the unentitled path.
The supported and terminal form on the unentitled path is the uint8 image input, which is dequantized in the graph and saves the host-side conversion at the input.
The uint8 input produces output byte-identical to a host conversion and saves roughly two milliseconds per frame at 1080p while avoiding the unsupported operation.

## A build-time pitfall check

The pitfalls share one defense, in which the graph is gated on the target family and the offending shape before it reaches the compiler.
The estimate records the per-target hazard flags, so a saturating slice, a batched dynamic-weight convolution, or a four-character-code input is rejected at build time ([listing](#lst:c19-pitfall-scan)).

```python
# Scan the graph for the known pitfalls and reject or rewrite before compiling, target = H13.
# Each hazard is keyed on the target family plus an offending shape.

target = H13
on_m1  = (family(target) is M1 or family(target) is M2)   # the saturating-slice generations
V_MAX  = 65504 / 16                                        # = 4094: fp16 max / 16 (Q.4 gain)

for each op in graph G:

    # Pitfall 1: last-axis slice saturation on the M1 (finite turns to infinity above 4094)
    if op is slice and last_axis_begin_offset(op) != 0 and on_m1:
        if max_abs_value_on_axis(op) > V_MAX:
            reject(op, "width-offset slice can saturate above 4094 on M1")
        # rewrite where possible: use a zero start offset to avoid the offset-DMA path entirely

    # Pitfall 2: dynamic-weight convolution above batch one (fails to compile)
    if op is conv and weight_is_runtime_tensor(op) and batch(op) >= 2:
        reject(op, "dynamic-weight conv needs batch one; use batch one or another route")

    # Pitfall 3: an unsupported op (validator may accept it, code generator rejects on this target)
    if not runs_on_target(op, target):
        reject(op, "op does not lower on this target; decompose or choose a later family")

    # Pitfall 4: true four-char-code image input (does not lower on the direct path, unentitled)
    if op is image_input and format(op) is fourcc:
        reject(op, "true 4CC input faults at lowering; use the uint8 in-graph image input instead")

if any op was rejected:
    stop before compiling                                  # never let a flagged graph compile

program P = compile(G, target)                             # reached only when the graph is clean

# Pitfall 5 is a rate effect, not a graph shape: after any compile FAILURE, back off at least one
# restart interval (~15 s) before the next compile, so a burst does not stall the service.
on compile_failure:
    wait(restart_interval)                                 # about 15 seconds
```

Listing: A scan of a graph for the five direct-path pitfalls that stops the build before a flagged graph reaches the compiler. {#lst:c19-pitfall-scan}

## Symbolic shapes are not reachable on the direct path

The engine compiler has a full symbolic-shape system that accepts a dimension written as an unknown, type-checks two dynamic operands for matching symbolic expressions, and enforces affine constraints on symbolic dimensions.
In principle, the silicon can thus run a program that accepts a variable sequence length on one compile.
However, the direct compile path does not reach the symbolic-shape system.
A relu over a tensor with an unknown dimension parses, but the compile fails with an unsupported-operation error.
This is because the symbolic-shape system is behind the entitled model-input route, which lowers enumerated or range shapes onto symbolic engine programs.

The direct path thus compiles one program per concrete shape and has no one-compile-many-shapes form.
A variable-length workload can be padded to a fixed maximum length and compiled once.
Alternatively, a small set of lengths is bucketed and the nearest is dispatched, where the compile cache makes repeats free.
The remaining option is to recompile per length under the per-compile cost.
The same limit closes the native dynamic-slice and dynamic-offset key-value-cache primitive on the direct path, so the host manages cache state with fixed-shape windows.

## Reference: the five direct-path pitfalls

The five pitfalls are listed together in [table](#tbl:c19-pitfalls).

| Pitfall | Symptom | Cause | Workaround |
| --- | --- | --- | --- |
| Slice saturation (M1) | Last-axis-offset slice silently produces infinities above $4094$ | Offset copy routes through a Q.4 times-16 DMA that clamps at the fp16 maximum | Keep width-offset values under 4094; cap loss-scale on M1; prefer a zero start offset |
| Dynamic-weight conv at batch $\geq 2$ | Fails to compile | Dynamic-kernel path is closed above batch one | Use it only at batch one; reject batch $\geq 2$ at build time; take a different batched route |
| Target-keyed saturating slice kernel | Same source saturates on M1, non-saturating on M5 | Slice lowering is template-specialized per family; M1 picks the times-16 DMA format | Treat the slice route as M1-specific in the per-target build path |
| Failed compiles in quick succession | Unrelated compiles slow while failures keep arriving | Failures arriving faster than the shared service can restart between them | Pace compiles after a failure by at least one restart interval (~15 s) |
| Direct four-character-code image input | Does not lower on the direct path | The entitled surface descriptor the lowering needs is unavailable unentitled | Use the supported uint8 in-graph image input, the terminal unentitled form |

Table: Symptom, cause, and workaround for each of the five direct-path pitfalls that a developer encounters. {#tbl:c19-pitfalls}

## Reference: the compile-time and capability limits

In addition to the five silent or service-level pitfalls, three further limits reject or stall a build instead of corrupting a result ([table](#tbl:c19-compile-limits)).

| Limit | Symptom | Cause | Workaround |
| --- | --- | --- | --- |
| Large-batch trainable convolution | Single compile runs for minutes and hangs on the M1 | Image-to-column tiling and partition cost scales with the batch | Mini-batch at a modest batch per step; do not compile one full-batch graph |
| Wide reconvergent fan-in | A single cluster compile climbs super-linearly and plateaus near 9 seconds | Memoized subgraph cut-search is exponential in parallel-branch width; an internal time budget bails | Flag a cluster with roughly twelve or more branches reconverging into one consumer |
| Symbolic shape on the direct path | A tensor with an unknown dimension parses but fails to compile | The symbolic-shape system is reachable only through the entitled model-input route | Compile per concrete shape; pad, bucket, or recompile per length |

Table: The compile-time and capability limits that reject or stall a build and are distinct from the silent direct-path pitfalls above. {#tbl:c19-compile-limits}

## Reference: the firmware fault surface

When a fault does reach the silicon rather than the compiler, the firmware classifies it into one of a few responses, and the response decides whether a workload is rejected, silently dropped, or recovered through a reset ([table](#tbl:c19-fault-surface)).

| Fault class | Mechanism | Firmware response |
| --- | --- | --- |
| Command integrity | Magic-word, checksum, padding, and 32-bit-address asserts on each command | Reject the command and return an error status to the host |
| Program section | Section bounds and overlap audit at load | Refuse to load with a sanity-check failure |
| Runtime mis-target | A call to a torn-down process or a wrong cache state | Drop and count, no error returned |
| Assertion or exception | A runtime-assert or a processor exception | Register dump, coredump, and reset |
| Uncorrectable cache error | The L2 controller error block and its overflow state | Coredump and reset, not a soft retry |
| Task-queue watchdog | A queue that will not quiesce within two seconds | Abort the queue |
| Host-side timeout | No completion within the deadline | Cancel outstanding commands and re-initialize the firmware |

Table: The firmware fault surface, with each fault class, its detection mechanism, and whether the firmware rejects, drops, or recovers through a reset. {#tbl:c19-fault-surface}

The reject-versus-drop split is explicit.
Integrity and section and argument validation reject a command and return an error, so the failure is visible to the host.
The firmware instead silently drops runtime mis-targeting, a call to a process that has been torn down or a trigger on a cache handle in the wrong state, and counts it in a soft-failure telemetry counter.
A misbehaving client thus shows up in the drop counters well before it faults, and a host-visible restart counter increments each time the firmware re-initializes after a fault.
