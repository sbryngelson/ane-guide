# 15. Training on the engine

> The engine has no backward operation.
> A full loop of forward pass, backward pass, and optimizer update still runs as ordinary inference-style graph operations, with the optimizer state resident across steps.
> The registered gradient set matches the closed form to a cosine of $1.0000$.
> Transformers, normalization-based convolutional networks, and gated linear networks all train end to end.
> For a loss scale of 1024, a small convolutional network trains to a final test accuracy of $0.9080$ on the M1 and $0.9070$ on the M5.
> The two accuracies differ by one test sample in one thousand.
> For the M1 and M2, the conv weight-gradient saturates above 4094 on the width axis.
> A preflight check guards this one numeric edge.

The operation catalog of the compiler contains no backward operation, gradient layer, or adjoint primitive.
A network still trains end to end, including the optimizer step, because every stage of the training loop is expressed in operations that the engine already runs.
This chapter describes how the loop is expressed and which gradients are numerically trustworthy before isolating the one gradient that diverges in fp16.
The chapter establishes a capability and makes no claim of speed.

## A backward pass built from forward operations

A search of the compiler binary finds no engine-native gradient layer.
Every gradient operation in the shared compiler belongs to the graphics-processor dialect and is costed by the graphics-processor cost model for execution on the graphics processor.
These operations include the convolution data-gradient and weight-gradient, the max-pool and average-pool gradients, and the normalization, recurrent, top-k, pad, strided-slice, and resize gradients.
Thus, the engine is inference-only at the operation level.

The engine-native convolution family consists of the forward convolution and a single-channel cross-correlation.
The data-gradient is a transposed convolution and has a native operation, because the forward convolution has a transpose mode.
The weight-gradient has no native operation because the only cross-correlation is single-channel, whereas a weight-gradient requires a multi-channel correlation.
The weight-gradient is instead lowered through a patch-extraction expansion into a matrix multiply.
As a result, the weight of a trainable convolution is a graph input and its backward cost grows with the minibatch.

The public on-device update is subject to the same limit [AppleCoreML].
For on-device fine-tuning by the system framework, the forward pass may run on the engine, whereas the backward pass runs on the graphics processor or the host through those gradient operations.

Training the whole loop on the engine thus requires that no backward operation is called.
The forward pass is a graph of engine operations.
The backward pass is a second graph that the host builds from the same forward operations and their analytic gradients to compute cotangents through the network.
The optimizer update is a third graph that combines the gradients with the parameter and optimizer state.
Because all three are inference-style graphs of operations that the compiler already accepts, they compile and dispatch on the direct route from chapter 6.

A trainable weight is a graph input instead of an embedded constant.
The forward graph reads the weight from a bound buffer, into which the update graph can write a new value between steps without recompiling.
The optimizer step runs on the engine because the weight is an operand, which the forward pass can read and the update can write.

## Gradient vocabulary and its correctness

A gradient is built by composing each forward operation with its vector-Jacobian product.
To check the registered set, we form a linear loss $L = \sum_i (\mathrm{op}(x)_i \cdot w_i)$, whose exact gradient is $w \cdot \mathrm{op}'(x)$, and compare the engine-computed gradient with this closed-form derivative.

At the fp16 error level, the core set matches the closed form to a cosine of $1.0000$.
The core set contains the activations `relu`, `sigmoid`, `tanh`, and `gelu`, the elementwise `mul`, `add`, `sub`, and `square`, and the linear `matmul`, batched `matmul`, `softmax`, `conv`, `avg_pool`, and `max_pool`.
It also contains the reductions `reduce_sum` and `reduce_mean` and the shape operations `transpose`, `reshape`, `flatten`, `slice`, and `concat`.
The four normalization layers `layer_norm`, `rms_norm`, `group_norm`, and `l2_norm` were added later, as were the `silu` activation and a set of unary math operations that includes `exp`, `sqrt`, `rsqrt`, `log`, `erf`, and `cos`.
These later additions were verified with a finite-difference reference at the same cosine.
The normalization gradients receive the per-channel scale again as a supplied value-input, since the engine has no constant-tensor operation that stores it.
The registered operations are grouped by kind ([table](#tbl:c15-gradients)).

| Group | Operations with a registered gradient |
| --- | --- |
| Activations | `relu`, `sigmoid`, `tanh`, `gelu`, `silu` |
| Elementwise | `mul`, `add`, `sub`, `square` |
| Linear | `matmul`, batched `matmul`, `softmax`, `conv`, `avg_pool`, `max_pool` |
| Reductions | `reduce_sum`, `reduce_mean` |
| Shape | `transpose`, `reshape`, `flatten`, `slice`, `concat` |
| Normalization | `layer_norm`, `rms_norm`, `group_norm`, `l2_norm` |
| Unary math | `exp`, `sqrt`, `rsqrt`, `log`, `erf`, `cos` |

Table: The registered gradient vocabulary, each entry verified to a cosine of $1.0000$ with the closed form or a finite-difference reference at the fp16 error level. {#tbl:c15-gradients}

The normalization gradients allow a transformer block, a normalization-based convolutional network, and a gated linear network to train end to end on the engine.
Before these gradients were added, only a plain multilayer network trained end to end.
Operations such as `cumsum`, `amax`, `amin`, and several parametric activations have a forward operation but no registered gradient.
A model that uses one of these operations compiles and runs its forward pass, after which the backward construction raises an explicit error instead of producing a silently wrong gradient.
The missing gradients thus limit coverage and do not affect correctness.

## A resident-state training step

The buffer-aliasing mechanism of chapter 2 keeps the optimizer state resident on the engine across steps.
The weights and the first and second moments of an adaptive optimizer persist as buffers in the engine working set from one dispatch to the next.
The host sends only the per-step minibatch and the scalar learning rate and reads the weight buffers back at a checkpoint.
Thus, the large resident tensors do not cross the host boundary on every step.

As [listing](#lst:c15-step) shows, one dispatch advances the network by one optimizer step, with the forward pass, the backward pass, and the update in a single submitted graph.

```python
# Resident buffers, allocated once and kept in the engine working set:
#   W           trainable weights        (read by forward, written by update)
#   M, V        optimizer moments        (read and written by update)
# Per-step host inputs: minibatch (x, y), learning rate lr_t

for step in range(num_steps):
    # all three stages are one engine graph, one dispatch
    logits = forward(W, x)                 # inference-style ops
    g      = backward(W, x, y, logits)     # vjp graph, no native backward op
    M      = beta1 * M + (1 - beta1) * g           # update, on engine
    V      = beta2 * V + (1 - beta2) * (g * g)
    W      = W - lr_t * M / (sqrt(V) + eps)        # writes resident W in place
    # M, V, W remain resident; host sends only (x, y, lr_t) next step
```

Listing: A resident-state training step run as one engine graph, in which the weights and optimizer moments are resident across steps. {#lst:c15-step}

The adaptive update is

$$W_{t+1} = W_t - \eta_t \frac{M_t}{\sqrt{V_t} + \epsilon}, \quad M_t = \beta_1 M_{t-1} + (1 - \beta_1) g_t, \quad V_t = \beta_2 V_{t-1} + (1 - \beta_2) g_t^2$$

where $g_t$ is the gradient from the backward graph.
The host-supplied learning rate $\eta_t$ already absorbs any loss scaling because the scale factor cancels in the ratio $M_t / \sqrt{V_t}$.
The scale factor must thus not be divided out a second time.

A small convolutional network trained in this way has a final test accuracy of $0.9080$.
For the M1 generation, the seeded handwritten-digit network has this accuracy after 300 steps of training that is deterministic and reproducible to the digit across runs.

## Conv weight-gradient divergence

One gradient, the conv weight-gradient, diverges in fp16 on the M1 and the M2 generations.
The convolution is built from a patch-extraction step followed by a matmul, where the patch extraction is a set of width-offset slices.
For these generations, a width slice with a nonzero offset saturates above the bound of 4094 that is derived in chapter 3 and guarded in chapter 19.

The weight-gradient passes the backward activations through the same width-offset slices.
If the loss-scaled backward activations exceed about 4094, then a few weight-gradient elements saturate to infinity and corrupt the gradient.
Unlike a small rounding error, the failure is magnitude-gated and replaces a finite value with infinity.
For a fixed shape, the weight-gradient is exact at loss scale 384 and has its first infinity at loss scale 512.
For a larger input magnitude, the same threshold is crossed at a lower loss scale.

In a sweep of the input magnitude and the loss scale, each crosses the threshold independently ([table](#tbl:c15-saturation)).

| Input scale | Loss scale | Result | Infinities |
| ---: | ---: | --- | ---: |
| 1 | 256 | free | 0 |
| 1 | 384 | free | 0 |
| 1 | 512 | saturates | 1 |
| 1 | 768 | saturates | 3 |
| 1 | 1024 | saturates | 8 |
| 4 | 256 | saturates | 36 |

Table: Finite-to-infinity, magnitude-gated saturation of the conv weight-gradient at a fixed shape. {#tbl:c15-saturation}

The hazard is limited.
A 1x1 convolution has no width-offset patch slice and thus does not use the saturating slices.
A convolution-first network sends the normalization-bounded input through the width-offset slices on the forward side, where the values are well below 4094 regardless of the loss scale.
The conv input-gradient of such a network, which would send the loss-scaled gradient through the slice, is discarded because no layer precedes the first convolution.
For loss scales of 128, 1024, and 65536, the handwritten-digit network trains correctly with overlapping curves and final accuracies of $0.9070$, $0.9080$, and $0.9100$, respectively.
The remaining risk is a network whose width-offset-slice values in the weight-gradient exceed 4094.
A preflight check can flag such a network on the M1 and M2 generations.
The M5 generation uses a different slice route, which is present on the A15 generation and later, and has no such saturation.

## Cross-generation parity

For a fixed data order and initialization, the same seeded network trains deterministically on both generations.
The two accuracy curves track to three decimals through all 300 steps and differ by a single borderline prediction at the end ([table](#tbl:c15-parity)).

| Step | M1 test accuracy | M5 test accuracy |
| ---: | ---: | ---: |
| 0 | 0.0850 | 0.0850 |
| 50 | 0.8790 | 0.8810 |
| 100 | 0.9020 | 0.9020 |
| 150 | 0.9050 | 0.9030 |
| 200 | 0.9070 | 0.9070 |
| 250 | 0.9080 | 0.9070 |
| 300 | 0.9080 | 0.9070 |

Table: Test accuracy of the seeded handwritten-digit network for identical, deterministic, and reproducible training on both generations. {#tbl:c15-parity}

The per-operation fp16 difference between the generations is at most one unit in the last place.
The one-sample gap is the end-to-end effect of this difference, which accumulates across 300 steps until it flips one near-threshold logit.
Since the difference is too small to affect the trained model, though it does not vanish, training is portable across the two generations.

## A resident-state training loop

Outside the step loop, the weights are declared as trainable graph inputs and the optimizer moments are allocated once ([listing](#lst:c15-loop)).

```python
graph G:
    input   x : [B, 1, 28, 28] fp16          # one minibatch of images
    input   y : [B]                           # one minibatch of labels
    weights W                                 # trainable, an input not an embedded constant
    logits = forward(W, x)                    # inference-style ops only
    loss   = cross_entropy(logits, y)
    output  loss, grad(loss, W)               # autodiff appends the backward pass

program P = compile(G, target = H13)   # forward + backward in one program, one dispatch
M, V := 0                                     # adaptive optimizer moments, resident on the engine
for step in 1..300:
    grads = dispatch(P, x_batch, y_batch)     # forward and backward in one submitted graph
    M = beta1 * M + (1 - beta1) * grads               # update, on-device
    V = beta2 * V + (1 - beta2) * (grads * grads)
    W = W - lr_t * M / (sqrt(V) + eps)        # optimizer step writes resident W in place
    # M, V, W stay resident; host sends only (x_batch, y_batch, lr_t) next step
    # lr_t already absorbs loss scaling: it cancels in M / sqrt(V), do not divide out again
W_final = read(W)                             # read the weights back at a checkpoint
```

Listing: A resident-state training loop in which the weights and optimizer moments are resident across all 300 steps. {#lst:c15-loop}

## Reference: training correctness and the numeric edge

The correctness results of this chapter are a few values and one guarded numeric edge ([table](#tbl:c15-reference)).

| Quantity | Value |
| --- | ---: |
| Registered-gradient cosine versus closed form | $1.0000$ |
| Final test accuracy, M1 | $0.9080$ after 300 steps |
| Final test accuracy, M5 | $0.9070$ |
| Cross-generation accuracy gap | one test sample in one thousand |
| Per-operation cross-generation fp16 difference | at most one unit in the last place |
| Loss-scale accuracies, M1 (128, 1024, 65536) | $0.9070$, $0.9080$, $0.9100$ |
| Conv weight-gradient saturation, width axis | 4094, where $65504 / 16 = 4094$ |
| First infinity at fixed shape | loss scale 512 (exact at loss scale 384) |
| Generations with the saturation | M1 and M2; non-saturating on A15 and later |

Table: The training correctness values and the one guarded numeric edge. {#tbl:c15-reference}

## Capability and its scale

For the supported operation set, training runs on the engine with the optimizer state resident across steps and the conv weight-gradient as the one guarded numeric edge.
The training loop is dispatch-bound because the per-step work is small relative to the dispatch cost.
Thus, the engine is no faster than the host or the graphics processor at this scale.
