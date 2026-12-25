# Interlude. Below the API: how the engine works

> A reader who only dispatches work to the engine can stop at the end of Part V.
> The back half of the guide describes the mechanism beneath the programming surface.
> This mechanism is needed to reason about a numeric result, to predict an unmeasured chip, or to debug a compile failure.

Parts I through V describe the engine as a developer uses it.
They cover what the engine computes, how it is accessed, how it performs, which work suits it, and how work is fitted to it.
This account ends at the programming surface.
The chip and the system around it are beneath that surface and are the subject of the rest of the guide.

The back half is written at a lower level than the front half and shows the structures, registers, and command protocol directly.

The material is divided among four back-half parts and the back matter ([table](#tbl:handoff-backhalf)).

```{=latex}
\renewcommand{\thetable}{I.\arabic{table}}\setcounter{table}{0}
```

| Part | Subject | For the reader who needs |
| --- | --- | --- |
| VI. The Silicon | The datapath and MAC geometry, and the memory hierarchy | The mechanism behind the numerics and the roofline |
| VII. The Toolchain and Encoding | The compiler, the program and container format, the HAL and its gates, the compression pipeline, and direct netplist authoring | The mechanism behind compilation, the program format, capability gating, and compression |
| VIII. System Internals | The kernel driver and its ABI, the address-translation unit, the firmware, the host-to-firmware command protocol, power and thermal, security and isolation, and telemetry | The path from a host call to the silicon, and what is and is not observable |
| IX. Cross-Silicon Reference | The full target set, per-family code generation, and the upper tier | To compile for and reason about chips other than the one in hand |
| Back matter | The methodology, the open questions, and the reference appendices | To trust the numbers and to find a specific value |

Table: Subject and intended reader of each back-half part and of the back matter. {#tbl:handoff-backhalf}

```{=latex}
\renewcommand{\thetable}{\thechapter.\arabic{table}}
```
