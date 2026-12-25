# 26. Hidden layers and direct netplist authoring

> The compiler validates and lowers a native catalog of 45 hardware layer descriptors.
> The model converter emits only the subset that its public operation set covers.
> The remaining descriptors, which include fused attention, ranking, spatial rearrangement, and geometry layers, are reached by authoring the network description directly.
> Each such layer cuts its own dispatch segment.
> Direct authoring does not bypass a family gate.
> The M1 rejects both the texture-engine samplers, which are accepted from the A14, and the whole-tensor arg-min and arg-max, which are accepted from the A15.
> A layer is confirmed only by a compile-and-run on the target.

The engine implements more layer kinds than the high-level conversion route emits.
The remaining layer kinds are reached by authoring the network description directly, though several of them are accepted on a later chip and rejected on the M1.

This machinery is decoded in full in the back half of the book.
Chapter 23 covers the `.espresso.net` program format, chapter 22 the compiler's layer parsers and validators, and chapter 24 the per-family capability gates.
This chapter requires only that the format is hand-authorable and that each layer has a validator and a family gate.
Appendix B has the full per-layer schema.

## Framework and native catalogs

The compiler has two parallel layer catalogs.
The framework-level catalog is the engine-agnostic kernel abstraction and has about 190 layer types, some of which run only on the host or the GPU.
The native hardware catalog below it has 45 descriptor structs, each with a constructor named `_ANEC<Name>LayerDescInitialize` and a checker named `_ANECValidate<Name>Layer`.
The native catalog is the list of operations that the engine silicon runs.

The converter for a trained model walks the documented intermediate-language operation set [AppleCoreMLTools] and emits only the native layers that this set maps onto.
Several native descriptors have no operation in the set, so the converter never produces them.
A model passed through the converter is instead decomposed into the operations that the set does have.
The converter always splits scaled dot-product attention into a matrix multiply, a scale, a softmax, and a second matrix multiply because its operation set has no atom that lowers to the single fused descriptor.
However, the fused descriptor and its validator are present in the compiler, which uses them when it is given a network description that names the layer directly.

## Method

In addition to the intermediate language, the compiler accepts a network as a property list in the `.espresso.net` representation.
Each layer is a dictionary entry, which the compiler calls a Unit, with a `Type` tag, a `Bottom` wiring list, an output type, and a `Params` sub-dictionary of typed attributes.
The Units are stored under a `ProcedureList` of callable entry points that name the `InputList`, `OperationList`, and `OutputList`.
The hidden layers are reachable because this representation is hand-authorable.

The same four steps apply to every hidden layer.
One Unit is authored whose `Type` is the native layer name and whose `Params` contain the descriptor attributes that the parser of that layer expects.
The wiring and any constant weight blobs that the layer needs are supplied.
The description is compiled through the runtime, which lowers the Unit to its `ANEC<Name>LayerDesc`, runs the matching validator, and assigns the layer to an engine.
The compiled program is loaded, its buffers are bound to the named ports, and it is dispatched exactly as chapter 6 describes for any compiled program.
A raw native descriptor enters the network through the tunneled-unit path and is not re-expressed as a framework kernel.
This path passes the descriptor through the framework layer untouched and leaves its float16 and integer operands intact, so a `Type` of `SDPA` or `CostVolume` is passed to the silicon directly.

We read the descriptor attributes out of the compiler's per-layer parsers, which are the `ZinParse<Name>Unit` routines, and out of cross-referenced constant-string tables.
A required key that the parser does not find raises a parse error such as `InvalidParamSyntax`.
As a result, an authored layer either has the exact attribute set that the parser expects or fails at compile time instead of at dispatch.

## Classes reached this way

The reachable native layer kinds form several groups.
Fused attention is a single descriptor for scaled dot-product attention over four or five operands, the first four of which are the query, key, value, and constant scale.
The optional fifth operand is an additive mask that represents the causal and decode cases as data.
The ranking and selection group has the top-k, sort, and argument-minimum-and-maximum descriptors, including the whole-tensor argument form.
Their integer index outputs are returned float16-encoded and are exact for the index ranges that these layers produce.
The spatial rearrangers are paired as pixel-shuffle with pixel-unshuffle, the channel-and-space pair, and the space-and-batch pair.
Each pair is parameterized by per-axis integer factors.
Since the two members of a pair differ by channel-ordering convention, neither member is an alias of the other.
The three further normalizations are the range normalization that maps a tensor to its minimum-to-maximum span, local response normalization, and per-channel affine gain-offset control in static and runtime-tensor forms.
The geometry and point-cloud group has the template cross-correlation, the three-vector cross product, furthest-point sampling, radius neighborhood search, and the stereo cost volume.
The remaining group is data movement, which has the re-strided input view, runtime-offset dynamic slice, and tile and concatenate descriptors.
Appendix B has the full catalog of these layers with the `Type` tag, the descriptor, and the `Params` schema of each layer.

## A native layer descriptor

The fused-attention descriptor is an example of a layer that the conversion route never emits ([Listing](#lst:c26-sdpa-unit)).
Its validator fixes the shape exactly, including the four-or-five operand contract and the one attribute that its parser reads.

```python
Unit "attn" {
  Type    = "SDPA"
  Bottom  = [ "q", "k", "v", "scale" ]   # optional 5th: additive mask
  Params  = { SubtractMax = true }        # ANECSDPALayerDesc byte 0x00
  OutputType = "Float16"
}
```

Listing: A hand-authored fused-attention Unit that names the native scaled dot-product attention descriptor in the network description. {#lst:c26-sdpa-unit}

The validator enforces the operand count with the message `4 or 5 bottoms must be present for SDPA`.
The validator also requires the key and value to share a shape and checks that the query times the transposed key contracts against the value.
The single key that the attention parser reads is the `SubtractMax` attribute, which the descriptor constructor sets to false by default.
Since false is numerically wrong for softmax, an authored attention Unit must set this attribute to true.
The optional fifth operand is an additive float16 mask that is broadcast over heads.
For the causal case, the mask is zero on and under the diagonal and a large negative bias above it.

The same fused operation is one atom at the backend-dialect level, with a parametric contraction of the same form that the matrix multiply uses ([listing](#lst:c26-sdpa-atom)).

```mlir
anec.sdpa(%q, %k, %v, %scale)   // 4 or 5 bottoms; covers matmul + softmax + transpose
anec.matmul(%lhs, %rhs) { transpose_lhs, transpose_rhs }   // depth D must be 1 on both operands
```

Listing: The fused attention atom at the backend-dialect level is a single parametric contraction that covers the matrix-multiply, softmax, and transpose path. {#lst:c26-sdpa-atom}

The attention atom, which covers the matrix-multiply, softmax, and transpose path, is not gated behind the texture engine and thus runs on every family from the M1 onward.

## Authoring a hidden layer

A native layer is run on the silicon by naming its descriptor in the graph directly and compiling and dispatching the graph as any other program ([listing](#lst:c26-author)).
The target is the first family that runs the layer.
The compile step runs the validator of the layer and assigns the layer to an engine.
Where the family gate rejects the layer, the failure occurs at compile time.

```python
# Author a hidden layer via the bridge route: name the native layer kind and its parameters,
# cut it into the graph as a bridge node, then compile and confirm it lowers.

graph G:
    input q : [1, 8, 197, 64] fp16
    input k : [1, 8, 197, 64] fp16
    input v : [1, 8, 197, 64] fp16
    const scale

    # Describe the native layer directly as a bridge node, passed through untouched to the silicon.
    bridge_node attn:
        kind    = "SDPA"                      # the native descriptor name, not a decomposition
        inputs  = [ q, k, v, scale ]          # 4 operands; optional 5th mask is the causal case
        params  = { subtract_max = true }     # required: the default is false, wrong for softmax

    output attn

program P = compile(G, target = H13)   # runs the validator and assigns it to an engine
# Fused attention runs from the M1 onward (not texture-gated). A family-gated layer would fail here,
# at compile time, below its minimum family.
output = dispatch(P, q_data, k_data, v_data)  # confirm it lowers and runs on the target
```

Listing: A hidden layer is authored through the bridge route and is compiled and dispatched to confirm that it lowers and runs. {#lst:c26-author}

An authored layer is confirmed only by this compile-and-run on the target.
The presence of its descriptor does not confirm it, since a gated layer fails the code generator below its minimum family.

## Arch-gated negatives

Some authored layers are accepted on a later chip and rejected on the M1 by the same family gates as in chapter 12.
A native descriptor exists in the compiler binary on every target, but its validator has a minimum-family trait.
Below that family, the code generator rejects the descriptor.

The largest gated group is the texture-engine samplers, which are resize as a hardware sampler, crop-and-resize, grid resample, and the affine spatial transform.
These layers are accepted from the A14 generation and rejected on the M1, for which the compiler reports that the affine transform is not supported on this architecture.
The whole-tensor argument-minimum-and-maximum layer is gated to the A15 generation and rejected on the M1.
Range normalization is arch-gated and rejected on the M1.
The native circular state layers behind an on-device key-value cache are hard-gated on the M1, where they are reached only through a shared resident buffer.
Authoring the Unit does not bypass the gate, since the layer compiles where its family allows and fails at compile time where it does not.
The same network description thus targets the generation that first runs the layer and every generation above it.

In a second class of rejection, which does not depend on family, a layer passes an earlier check and fails the code generator.
This behavior is the attested-is-not-reachable rule from chapter 4.
For the M1, the top-k, sort, and dynamic-slice validators are all callable, yet the code generator rejects sort and dynamic-slice and accepts top-k only outside a small forbidden parameter band.

## Two compile routes and their gates

The availability of an operation on one chip can depend on the compile route.
The conversion route from a high-level model is gated by a minimum-family trait on each operation.
This trait is the floor that the public conversion route checks.
The direct-authoring route is instead gated by the per-chip hardware-abstraction feature bytes that the layer validators read.
The two gates differ for the whole-tensor argument-minimum-and-maximum layer.
The conversion route floors this layer above the M1, whereas the direct-authoring route gates it on a feature byte that is set from the A13 onward.
As a result, the layer is rejected through conversion on the M1 and runs through direct authoring on the same chip.
Trigonometric sine and cosine have no direct-authoring bridge, so they stay conversion-only and are rejected on the M1.
Sort and top-k have a bridge, but the code generator rejects it on the M1.

## Reference: the native layer classes reached by direct authoring

The native catalog is the set of layer kinds that the engine silicon runs.
Each layer kind has a constructor and a validator in the compiler.
The binding validator gate of each class and the first family that runs it are in [table](#tbl:c26-classes).

| Class | Native layers | Binding gate | First family |
| --- | --- | --- | --- |
| Fused attention | scaled dot-product attention | four or five operands; key and value share a shape; the subtract-maximum attribute must be set | M1, not texture-gated |
| Ranking and selection | top-k, sort, argument-minimum-and-maximum, whole-tensor argument form | index outputs returned float16-encoded; sort and top-k pass the validator and fail the M1 code generator | whole-tensor form A15; top-k and sort code-generated above the M1 |
| Spatial rearrangement | pixel-shuffle, pixel-unshuffle, space-and-channel, space-and-batch | per-axis integer factors that factor into {2, 3, 4, 8}; depth factor one | M1 |
| Normalization | range normalization, local response normalization, per-channel gain-offset control | range normalization arch-gated; gain-offset in static and runtime forms | range normalization above the M1; gain-offset M1 |
| Geometry and point cloud | template cross-correlation, three-vector cross product, furthest-point sampling, radius neighborhood, stereo cost volume | cross product requires interleave one and float16 operands; cross-correlation template depth one | M1 for the cross and correlation forms |
| Texture samplers | resize as a hardware sampler, crop-and-resize, grid resample, affine transform | the texture-engine feature byte | A14; rejected on the M1 |
| Data movement | re-strided input view, runtime-offset dynamic slice, tile, concatenate | input view must follow a reshape; dynamic slice passes the validator and fails the M1 code generator | M1 for the static movers |
| Streaming state | live state, ring-buffer reader and writer, tensor-to-buffer movers | the ring-buffer writer must connect to a live-state buffer; circular mode arch-gated | above the M1; reached on the M1 only through a shared resident buffer |

Table: The native layer classes reached by direct authoring, with the full per-layer descriptor and parameter schema in Appendix B. {#tbl:c26-classes}

## Reference: the descriptor lowering of a fused operation

The operand contract of each atom and the binding constraint that its validator enforces are in [Table](#tbl:c26-lowering).

| Atom | Operands | Binding constraint |
| --- | --- | --- |
| `sdpa` | four or five: query, key, value, scale, optional mask | key and value share a shape; query times the transposed key contracts against the value; softmax uses the family path |
| `matmul` | two | depth one on both operands; output channel equals the left channel; contraction parametric through the transpose flags |
| `gain_offset_control` | one, plus scale and bias | per-channel affine, height one; the fold target for a bias or activation |
| `layer_norm` | one, with gamma and beta folded | channel divisible by the group count; output type float; the grouped form is the same atom with a group count above one |

Table: The descriptor lowering of four representative atoms with the operand contract of each atom and the binding constraint that its validator enforces. {#tbl:c26-lowering}

## Programmable activation LUT

The named activations are not distinct hardware.
Each one, including sigmoid, tanh, gelu, and swish, is synthesized by the compiler into a 33-knot piecewise-linear table over a fixed domain that the engine evaluates.
We recover the table format byte for byte as 33 knot values at a fixed step and 32 inter-knot deltas behind a short header.
The operation set also includes a custom-table opcode, `kZinIrNonLinearCustomLUT`, that runs an arbitrary pointwise function in the same way.

The raw custom-table opcode is not reachable from a network description.
The unit parser requires a saturation set and a version-specific set together, whereas a consistency check in the same routine then rejects their coexistence.
As a result, no authored table satisfies both requirements and every attempt fails to compile.
The capability is real but is below the user artifact, because the firmware synthesizes the table from the program at load.

An arbitrary pointwise function still runs on the engine by composition.
A piecewise-linear curve over chosen knots is a `linear`, `relu`, `linear` chain, which is the form that the hardware table evaluates.
Thus, a small rectifier basis reproduces any knot table to fp16 exactly.
This reproduction is demonstrated on a Gaussian bump that no named activation provides.
The exposed model of the engine is thus a linear map, a pointwise nonlinearity, and a linear map.
This model allows custom weights and any scalar function but not a new arithmetic primitive, a custom reduction, or data-dependent control flow.
