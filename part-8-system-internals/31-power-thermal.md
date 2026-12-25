# 31. Power and thermal

> The engine runs at one fixed clock and has no voltage or frequency scaling.
> Power is managed by a peak-power regulator that is armed once at power-up by five loop-free stores with the control word `0x11`.
> For an idle engine, the rails are off and the power reads 0 W.
> For a sustained convolution, the power is flat at about 1.66 W over 176 seconds.
> For the densest peak, the power is about 4.7 W at 6.96 TFLOP/s.
> The firmware has no thermal logic and reads no temperature.
> Thermal protection is off-engine in the system power manager.

The engine runs at one fixed operating point and manages power through a peak-power regulator instead of a frequency sequence.

## Boot and device tree

The engine is a single device-tree node, `ane0@84000000`, with class `AppleARMIODevice`, `compatible = "ane,t8020"` and `device_type = "ane"`.
The kext binds on the match key `ane,t8020` even on a later die, since the engine block has the t8020-generation identity string across the whole M1 family.

[Table](#tbl:c31-devicetree) lists the decoded properties of the node.

| Property | Decoded value | Meaning |
| --- | --- | --- |
| `compatible` | `"ane,t8020"` | the kext match key |
| `ane-type` | `0x60` | engine variant identifier |
| `reg` bank 0 | `0x2_8400_0000`, length `0x200_0000` | the 32 MB engine control aperture |
| `reg` bank 1 | `0x2_8E08_0000`, length `0xC02C` | the power-manager slice |
| `interrupts` | `0x302` | the engine interrupt number |
| `clock-ids` | `0x13e`, `0x13f`, `0x140`, `0x141` | four clock identifiers, one per compute cluster |
| `clock-gates`, `power-gates` | `0x1cf` | the single clock and power-gate index for the whole block |
| `asc-dram-mask` | `0x1F0_0000_0000` | the high-address window the coprocessor may reach in DRAM |
| `segment-names` | `__TEXT;__DATA` | the firmware segments the loader places |
| `pre-loaded` | `1` | the firmware is resident in DRAM before the kernel attaches |

Table: Decoded value and meaning of each property of the `ane0` device-tree node. {#tbl:c31-devicetree}

Bank 0 is the 32 MB engine control aperture at the absolute physical address `0x2_8400_0000`, which contains the coprocessor registers, mailbox doorbells, and engine register file.
Bank 1 is a small power-manager slice at `0x2_8E08_0000` with length `0xC02C`.
The base of this slice matches the base of the system power-manager node `pmgr@8E080000`, which ties the engine power gate `0x1cf` directly to the power-management register neighborhood.
Each of the four clock identifiers `0x13e` through `0x141` belongs to one compute cluster, which matches the four-cluster geometry of the power model.

The firmware is not read from disk at first boot.
Instead, the boot loader verifies the signed firmware image and pre-loads its segments into the carve-out named by the `segment-ranges` property of the node, as marked by the property `pre-loaded = 1`.
The kernel driver then attaches to `ane0` and passes the already-trusted image to the engine coprocessor over the mailbox, after which the coprocessor boots.
The image is a bare uncompressed and unencrypted preload Mach-O in an Image4 container with the payload tag `anef`, and has no embedded manifest, keybag, or code-signature load command.
Authenticity is enforced externally by the per-device personalized boot ticket.
This ticket lists the `anef` object digest alongside the kernel, boot-loader, and device-tree digests and is bound to the device by its unique chip identifier.
Thus, a firmware image cannot be transplanted to a different machine.

The power and peak-power tunables that the firmware consumes are on `pmgr@8E080000` instead of `ane0`.
These tunables are the master enable `ane-dpe = 1`, the calibration vector `dpe-ane-data` of ten 32-bit words, and the per-operating-point current ceiling table `ifane-max`.
The ten calibration words decode to `[9384, 661, 1323, 2641, 2395, 84489, 163813, 51491, 178500, 51491]`.
These words are the per-platform coefficients that convert dynamic-power-estimation activity counts to energy, with the repeated value `51491` as a shared scale factor.
Each row of the `ifane-max` table has an index key and three current ceilings.
The head rows are index `0x1f8` with `{0x18000, 0x17333, 0x17333}`, index `0x2e8` with `{0x1fd70, 0x1fd70, 0x1fd70}`, index `0x498` with `{0x2deb8, 0x2deb8, 0x2deb8}`, index `0x6a8` with `{0x428f5, 0x428f5, 0x428f5}`, and index `0x858` with `{0x628c5, 0x65666, 0x65666}`.
The first column is a monotone activity-keyed operating point.
The three trailing columns are the peak-current ceilings that the peak-power regulator clamps to, with one ceiling per energy-accumulator partition.
These tunables are delivered by a parameter-push call at init and are used by the firmware to arm the power blocks.

## Power model

[Table](#tbl:c31-power-facts) lists the decoded boot, power, and clocking facts with their values and sources.

| Fact | Value | Source |
| --- | --- | --- |
| Engine node | `ane0@84000000`, `compatible "ane,t8020"` | device tree |
| Engine aperture | `0x2_8400_0000`, 32 MB | device tree |
| Power-manager slice | `0x2_8E08_0000`, length `0xC02C` | device tree |
| Power-block base | `0x2_6b8f_0000` | firmware disassembly |
| Voltage base (opaque) | `0x2_3b70_c008` | firmware disassembly |
| Power-block arm | 5 fixed stores, no loop | firmware disassembly |
| Peak-power control word | `0x11` | firmware disassembly |
| Compute clusters | 4, gated independently | device tree and firmware |
| Idle power | 0 W, rails off | M1/H13 measured |
| Sustained convolution | $\approx 1.66$ W flat over 176 s | M1/H13 measured |
| Densest peak | $\approx 4.7$ W, $6.96$ TFLOP/s | M1/H13 measured |

Table: Decoded boot, power, and clocking facts. The register-init constants are decoded in Appendix C. {#tbl:c31-power-facts}

The engine runs at a single fixed clock with no local voltage or frequency scaling, and any frequency change is made externally by the system power manager.
The only clock string in the firmware is the boot-time timebase report.
The image has no frequency table, no enumerated operating points, and no voltage string.
Voltage is managed by the system power manager and is accessed only through an opaque power-management base address (`0x2_3b70_c008`) that the firmware never interprets.

Performance is modulated by two controls that do not involve frequency.
The first control is the number of the four compute clusters that are powered, and the second is a peak-power regulator that limits activity under a fixed budget.
This regulator takes the place of a frequency and voltage sequence in the engine and has three parts, which the firmware arms once at power-up.
Dynamic power estimation counts switching activity to estimate the instantaneous dynamic power.
Peak-power tracking compares this estimate with the budget and applies back-pressure on issue when the work would exceed it, which throttles activity within the fixed clock.
Leakage and energy estimation connects the result to the system power manager.
The running energy total that the energy-model telemetry channel reports is stored in three accumulator partitions.

The model is armed by five memory-mapped stores at the fixed base `0x2_6b8f_0000` that are gated on two per-instance enable flags at offsets `+0x95` and `+0x96` ([Listing](#lst:c31-arm-seq)).
This sequence is loop-free and idempotent, with no ramp and no per-frequency programming.

```text
this+0x95 (byte)  : dynamic-power-estimation mode enabled?   (tested at entry)
this+0x96 (byte)  : peak-power-tracking mode enabled?

store  0x11             -> [0x2_6b8f_0000]   ; peak-power-tracking control word
store  (this+0x96 ? 1 : 0) -> [0x2_6b8f_0004] ; dynamic-power-estimation control word
reg = [0x2_6b8f_4000]; reg |= 1; store -> [0x2_6b8f_4000]  ; leakage-and-energy enable bit
store  0x3fff           -> [0x2_6b8e_c42c]   ; trailing control word
store  0xf              -> [0x2_6b8e_c5dc]   ; trailing control word (= 0x2_6b8e_c42c + 0x1b0)
```

Listing: Five-store arm sequence for the power-estimation and peak-power blocks. The fixed control words are shown at their decoded memory-mapped offsets. {#lst:c31-arm-seq}

The leakage-and-energy block is enabled by setting bit 0 of the register at `0x2_6b8f_4000`, after which two fixed trailing control words end the sequence.
The estimation aperture at `0x2_6b8f_0000` is distinct from the power-gating base `0x2_3b70_c008`, so power gating and power estimation are separate hardware blocks.
The system-on-chip leakage-and-energy enable bit connects the result to the system power manager.
The rails turn off fully when the engine goes idle.
As a result, the estimation block loses its state and the firmware re-applies the retained calibration on every wake.

The four compute clusters are gated independently through a stride-eight status array ([Table](#tbl:c31-power-domains)).
The host driver polls this array until the low byte of each domain reads `0xff`, which means that all eight power straps have settled.

| Aperture-relative offset | Poll | Domain |
| --- | --- | --- |
| `0x2c8` | `expect 0xff, mask 0xff, retries 5000` | top-level ready and fabric gate, validated first |
| `0xc000` | `expect 0xff, mask 0xff, retries 5000` | base domain, the always-on control fabric |
| `0xc008` | `expect 0xff, mask 0xff, retries 5000` | compute cluster 1 |
| `0xc010` | `expect 0xff, mask 0xff, retries 5000` | compute cluster 2 |
| `0xc018` | `expect 0xff, mask 0xff, retries 5000` | compute cluster 3 |
| `0xc020` | `expect 0xff, mask 0xff, retries 5000` | compute cluster 4 |

Table: Power-domain status registers. The registers are a stride-eight array at `0xc000 + domain*8` that is polled until each low byte reads `0xff`. {#tbl:c31-power-domains}

The five domains are one always-on base domain and four independently gated compute clusters.
There is no fifth cluster.
The firmware brings up the base domain first and adds a compute cluster only when work needs it.
This gating is the mechanism behind the measured idle power of 0 W.
The engine is in the all-off state until a procedure call arrives, after which the base domain is brought up to a wait state and the clusters are gated in.
Thus, the idle floor is rail-off instead of clock-gated.
A free-running firmware timestamp pair is in the same aperture, with the low word at `0x1170000` and the high word at `0x1170004`, and is distinct from the engine-internal timebase.
The firmware also zeroes four scratch registers at `0x1840048` through `0x1840054` at init.

For a workload held at the operating point for time $t$, the energy is

$$E = P \, t$$

with constants measured from a sustained saturating loop on the M1.
For a dense convolution, the power is flat at $P \approx 1.66 \text{ W}$ over $t = 176 \text{ s}$.
For the densest-packed peak, the power is $P \approx 4.7 \text{ W}$.
The engine runs at $6.96$ TFLOP/s at this peak, for an efficiency of about $1.5$ TFLOP/s per watt in fp16.
For weight-reuse convolutions, the efficiency increases to about $2.6$ TFLOP/s per watt.
The power scales with cluster engagement and lane density without any clock change.
Relative to a single cluster, the throughput is $1.99\times$, $3.02\times$, and $4.00\times$ at the second, third, and fourth clusters, respectively.
The rail power then increases smoothly and without discrete steps from $779$ mW to $1429$ mW as channels pack the four clusters.

## Thermal behavior and the operating point

A scan of the firmware image for temperature, throttle, junction, and similar terms returns nothing.
The engine neither reads temperature nor throttles on it, and emits no thermal event.
Thermal protection is entirely off-engine.
The peak-power regulator bounds power, which indirectly bounds heat.
Package-level thermal control is in the system power manager, which can delay or refuse dispatch but does not access any engine counter.

During a 176-second saturating loop, thermal pressure was sampled every two seconds and read nominal on every one of the 89 samples.
Power and throughput were flat to within half a percent and had a slightly negative drift.
A frequency-scaling engine would show a ramp or multiple power modes as it settled, whereas a thermally limited engine would decay.
The measured power and throughput of the engine show neither behavior.
The single outbound power signal that the firmware emits is a normalized margin level for the host to react to and has no thermal field.

The first dispatch after idle has a fixed power-up cost because the engine is in a true rails-off state between jobs.
This cost increases from near zero for back-to-back dispatch to about $0.5$ ms once the idle gap is roughly 100 ms, after which it plateaus.
This idle gap sets the residency window for keeping the engine warm.

### Operating points and the absence of local DVFS

The engine has no local frequency or voltage sequence.
The kext delegates operating-point selection to the system power manager (the SoC CLPC within ApplePMGR) and has no clock register addresses.
A disassembly of `enableAneSysClock` shows that this function performs no memory-mapped writes.
Instead, the function loads an ApplePMGR service object, authenticates the vtable pointer, and calls a PMGR method with the enable argument set.
The only literal in this sequence is the string `"ApplePMGR"`.
The `ane0` device-tree node publishes the PMGR clock and power-gate identifiers but has no `dvfm-states`, `voltage-states`, or `perf-states` property.
Thus, the per-state frequency in Hz and voltage in mV are held privately by ApplePMGR behind the power-manager base and cannot be recovered from the engine binaries.

The engine side has the firmware `H13TunableManager` register-init table, where `H13` is the M1 family.
A `TunableManager` descriptor at base `0x2_6b8f_4000` (`aneDpePpt_soc_dpe_lee`, the SoC dynamic-power-estimation control block) contains a 7-step monotonic credit sequence that is written once at firmware bring-up and gated by chip revision ([Table](#tbl:c31-tunable)).

| Offset | Mask | Value | Decoded |
| --- | --- | --- | ---: |
| `+0x18` | `0x1ff` | `0x19` | 25 |
| `+0x1c` | `0x1ff` | `0x32` | 50 |
| `+0x20` | `0x1ff` | `0x46` | 70 |
| `+0x24` | `0x1ff` | `0x55` | 85 |
| `+0x28` | `0x1ff` | `0x5f` | 95 |
| `+0x2c` | `0x1ff` | `0x69` | 105 |
| `+0x30` | `0x1ff` | `0x73` | 115 |

Table: The 7-step monotonic DPE/PPT credit sequence in the `aneDpePpt_soc_dpe_lee` block and the decoded value of each 9-bit field. {#tbl:c31-tunable}

These nine-bit fields, indexed by the perf state that the CLPC selects, are the per-operating-point power-credit and peak-power-throttle thresholds to which the on-die estimator caps activity.
The strictly increasing values are the signature of a seven-state perf sequence.
The engine has seven operating points whose registers store throttle credits.
A parallel eight-step sequence for the ASC block has the values `4, 7, 13, 20, 27, 36, 46, 59`.

Live read-only dtrace confirms that the engine keeps one power state through sustained work.
A six-layer matmul-and-relu program was dispatched in a continuous loop for 16 seconds and traced entry-only with no destructive flag, for a total of 56,527 dispatches.
The functions `ChangePowerState`, `populateCLPCPerfInfo`, `power_on_hardware`, and `setPowerStateGated` each fired exactly once at warm-up and never again across the 56,527 dispatches.
Instead, every dispatch followed a fixed ordered sequence of `EnableANEClocksAndPower` to un-gate, one `submitWorkToPerfController` that passes an `ANEPerfRequest` and a modeled-performance hint to the CLPC, a `notifyPerfController` start-and-end pair, and `enableDynPowerGating_gated` to re-arm the idle gate.
Thus, the kext does not step through a frequency sequence per submit.
The engine stays in a single power-domain state for the whole run, while the CLPC makes any frequency change internally and invisibly to the kext.
This behavior is the runtime counterpart to the flat power and throughput measured under sustained load.
The firmware tracks a single PerfMode, and setting this mode twice is a no-op.
