# 14. LLM case study

> Autoregressive decode is bandwidth-bound and dispatch-bound.
> The engine loses both regimes, so decode belongs on the GPU at every batch size.
> For a batch of 16, the GPU runs decode about 2.7 times faster than the engine and is about 4.6 times more energy efficient.
> Int8 weights halve the weight traffic, but the hybrid decoder still runs at about 0.99 times the fp16 rate.
> This is because the step is dispatch-bound and not weight-bandwidth-bound.
> The prefill, encoder, and vision front end should be sent to the engine and the autoregressive decode to the GPU.

Autoregressive decode is the one major workload class for which the engine is not the fastest.
This chapter compares the single-token decode step with the roofline of chapter 9 and shows that batching is the only serving control that changes throughput.
The engine's niche is on the other side of the model from the decoder.

## Why decode is not a compute problem

A decoder step generates one token.
The step reads every weight in the model once and multiplies each by a single activation row to produce one new row.
The arithmetic per byte of weight read is near one multiply-add per weight, which places the step far below the 141 FLOP-per-byte ridge point of chapter 9.
Decode is bandwidth-bound in that the step time is spent streaming weights from DRAM.

The dispatch count is a second cost in addition to the bandwidth cost.
A single decoder layer is a chain of projections, a normalization, an attention block, and a feed-forward pair.
Each of these is a separate dispatch on the direct path.
A token through a transformer layer stack issues on the order of forty to fifty small dispatches, each with the per-eval floor of about 0.23 ms that chapter 11 measures on the M1.
Decode is thus dispatch-bound as well as bandwidth-bound.
The verdict table of chapter 11 lists both as regimes that the engine loses.

The wide accumulator does not help the decoder.
In fp16, a transformer down-projection loses precision through the per-product rounding of its inputs under cancellation, the hazard named in chapter 3, and not through the accumulator.
The decoder has this accuracy penalty on the engine in addition to the speed penalty.

## Hybrid decoder placement

A decoder runs as a hybrid, in which the bandwidth-heavy, well-conditioned projections execute on the engine in fp16 and two precision-critical sites are kept in wider precision off the engine.
The first site is the residual stream.
Over twenty-two layers, the small per-layer update is lost in an fp16 residual add because adding a tiny delta to a large running sum loses the low bits.
The normalization that follows rescales the stream but cannot recover these bits.
As a result, the stream must be accumulated in wider precision off the engine.
The second site is the down-projection, the cancellation-heavy step of chapter 3.
For a contraction of 5632, its near-cancelled output has about 3 percent error in fp16 on the engine, which suffices to flip the greedy argmax.

The placement of each operation is listed in [table](#tbl:c14-placement).
The query, key, gate, up, and output-embedding projections are placed on the engine in fp16.
The value projection, output projection, and down-projection are computed in wider precision off the engine.

| Projection | End-to-end fp16 | Placement |
| --- | --- | --- |
| Query, key | Survives | Engine, fp16 |
| Gate, up | Survives | Engine, fp16 |
| Output embedding | Survives | Engine, fp16 |
| Value | Fails | Wider precision, off-engine |
| Output projection | Fails | Wider precision, off-engine |
| Down-projection | Fails | Wider precision, off-engine |

Table: Per-projection placement for a hybrid decoder. The fp16 projections are on the engine and three projections are kept off-engine in wider precision. {#tbl:c14-placement}

Placement is determined by position and not by per-operation error.
The gate and up projections survive on the engine even though their per-operation error is comparable to that of the value and output projections.
An operation survives on the engine when its result passes through a wider-precision step downstream.
The gate and up projections are insulated because their feed-forward delta is sent through the off-engine down-projection.
The value and output projections send their results directly to the attention output and the residual, where their error compounds through the key-value cache across the layer stack.

## Single stream against many streams

A single decode stream is serial by construction.
Token $t+1$ consumes token $t$ and cannot start until that token is produced, so no work can be overlapped within one stream.
The host issues a dispatch and waits for the result before issuing the next, which leaves the engine idle between the dispatch floor and the next submission.

Concurrent independent streams behave differently.
Executing one stream releases the host thread, so several streams interleave their host-side work with each other's engine-side work.
The aggregate token rate increases even though each individual stream remains serial.
Concurrency increases the aggregate throughput for many requests but does not decrease the latency of any one of them.
The three serving modes differ in what each improves ([table](#tbl:c14-serving-modes)).

| Serving mode | What it improves | Throughput against the GPU |
| --- | --- | --- |
| Single-stream decode | Latency for one request | Below the GPU; serial, no overlap |
| Multi-stream concurrent decode | Aggregate tokens per second | Higher aggregate than single stream, still below the GPU |
| GPU batched decode | Aggregate tokens per second | Fastest and most energy efficient at batch |

Table: Decode serving modes, what each improves, and its throughput compared with the GPU. {#tbl:c14-serving-modes}

The multi-stream gain is real but bounded.
For a fair batched comparison at a batch of 16, the GPU is about 2.7 times faster and about 4.6 times more energy efficient than the engine on decode.
This is because the engine remains host-dominated while the GPU scales with batch.

## What int8 weights do and do not buy

Native int8 weights are streamed at half the bytes of fp16, which decreases the weight-read traffic of the bandwidth-bound step.
This reduction applies to the primary cost of decode and is available on the direct path.

However, int8 weights do not make the engine faster on decode.
The int8 projections return numerically correct results, but the hybrid decoder runs at about 0.99 times the rate of the fp16 version.
This is because the step is dispatch-bound and host-bound once the model is small or the dispatch count is high.
The wall time of such a step is set by forty-plus dispatch floors and host marshalling, so halving the weight traffic does not change it.
An int8 gain requires a fused, engine-dominated decoder in which the weight stream is the bottleneck.
The per-layer dispatch structure of a general decoder does not provide one.
The control that changes serving throughput is batching and not quantization.

## Two serving controls and two hard caps

Two controls make the hybrid practical for serving.
In speculative decoding, several tokens are drafted with an inexpensive proposer and all of them are verified in one batched forward.
The weights are read once per forward regardless of the number of drafted tokens, so the verification adds almost no cost.
For a TinyLlama decoder, speculative decoding increases the rate from 35 tokens per second to as high as 128 on repetitive text and 42 to 56 on factual prose.
The output is identical to that of plain greedy decoding.
In batched prefill, the prompt is processed in chunks of several tokens instead of token by token.
The engine matrix multiplies are flat in batch width, so the prefill latency decreases by a factor of about 2.3 to 5.9 while the result remains bit-equal to serial prefill.

A multi-shape decoder is also subject to two hard caps that the device daemon enforces.
The in-flight cap is 127 outstanding requests per program and is set by a dispatch semaphore of 127 inside the in-memory model.
The loaded-program cap is near 128 programs per process, beyond which the next load fails with `GetANEFModel: must re-compile` and forces a recompile.
Each sequence length or batch width is a distinct compiled program in multi-shape serving, so the loaded-program cap bounds the number of resident shapes that a process can hold at once.

## Cache that stays resident

The key-value cache is the one part of the decoder that fits the engine's execution model.
The cache stores the keys and values of every prior token and grows by one row per step.
If the whole cache were streamed through the host again for each token, a copy proportional to the sequence length would be added to the weight stream.

Instead, the cache is kept resident on the engine across steps, as chapter 2 describes for resident state.
A program declares the cache as both an input and an output.
After compilation, the runtime aliases the output buffer onto the input buffer.
The updated cache that one step produces is then the cache that the next step consumes without leaving the device.
A masked update writes the new key and value into the cache at the current position, which the host supplies each step as a small one-hot vector ([listing](#lst:c14-cache-schematic)).

```python
# Schematic of one resident-cache decode step.
# The cache output buffer is aliased onto the cache input buffer,
# so the cache never round-trips through the host.

compile(graph with inputs [x, slot_onehot, cache_in]
                outputs [logits, cache_out])

alias_output_to_input("cache_out" -> "cache_in")   # output buffer IS input buffer

# per token, the host sends only the new row and the slot, not the cache:
cache_out = cache_in * (1 - slot_onehot) + new_kv * slot_onehot
```

Listing: One resident-cache decode step. The cache output buffer is aliased onto its input buffer, so the key-value cache remains on the engine across steps. {#lst:c14-cache-schematic}

For a resident cache, the host sends only the few bytes of the new token and the position one-hot each step.
This form removes the per-token cache copy and is the one in which a decoder is most efficiently expressed on the engine.
However, the wall time of the step is still set by weight bandwidth and dispatch count after this one copy is removed.
A resident cache thus makes engine decode more efficient but not as fast as the GPU.

## Two residency mechanisms

The obvious mechanism for a resident cache is the engine's native persistent-state type with its pair of read-state and write-state operations.
This type parses on the unentitled runtime path but does not reach the engine.
The front end recognizes the state operations, but the backend rejects them during the conversion to the engine program because the read-state has no state object to bind to.
The runtime registers the cache operand as a plain input instead of a persistent state, so the binding step fails before code generation.
The native route thus remains closed pending a compiler option that moves the state operations off the engine subgraph.

The buffer-aliasing route is open and verified.
The output buffer of a program whose cache is both an input and an output is aliased onto the input buffer after compilation.
The tensor then persists on the engine across dispatches with no host re-supply.
The same aliasing primitive keeps optimizer state resident for on-engine training in chapter 15.
Two measurements on the M1 confirm the route.
The first is a resident accumulator that adds one each step, with its output aliased onto its input and no re-supply.
The accumulator returns 1, 2, 3, 4 over four dispatches and so accumulates in place.
The second is a resident cache of six slots that is written by a masked positional update of $(t+1) \times 10$ at slot $t$.
The cache returns 10, 20, 30, 40, 50, 0 over five steps, with each token written to its slot and the cache never leaving the device.
Residency is coordinated by a hardware event signal-and-wait primitive, emitted by the compiler on its own, that sequences the producer and consumer of the cache buffer.

## A resident-cache decode step

The decoder is compiled once with the cache as a paired input and output, after which the two buffers are aliased.
Thereafter, only the new token and its slot are sent ([listing](#lst:c14-cache-step)).

```c
/* Allocate one cache buffer object and bind it to BOTH the cache_in and cache_out ports, */
/* so the engine writes the updated cache back into the same resident buffer in place.    */
e5rt_buffer_object_alloc(&cache_buf, cache_nbytes, /*type=*/0);
e5rt_execution_stream_operation_retain_input_port(op, "cache_in", &cache_in_port);
e5rt_execution_stream_operation_retain_output_port(op, "cache_out", &cache_out_port);
e5rt_io_port_bind_buffer_object(cache_in_port, cache_buf);
e5rt_io_port_bind_buffer_object(cache_out_port, cache_buf);  /* alias: cache stays resident */

for (int t = 0; t < max_tokens; t++) {      /* one encode + execute per token */
    /* host marshals only the new row and slot; the cache is NOT re-sent */
    e5rt_execution_stream_operation_prepare_op_for_encode(op);
    e5rt_execution_stream_encode_operation(stream, op);
    e5rt_execution_stream_execute_sync(stream);
    e5rt_execution_stream_reset(stream);
}
```

Listing: The runtime calls for a resident-cache decode step. One cache buffer is bound to both ports, so the cache is updated in place each token. {#lst:c14-cache-step}

## Reference: decode placement and the serving caps

The values quoted in this chapter are collected in [table](#tbl:c14-reference).

| Quantity | Value |
| --- | ---: |
| Per-eval dispatch floor (M1) | 0.23 ms |
| Dispatches per transformer layer stack | 40 to 50 |
| Down-projection fp16 error over contraction 5632 | about 3 percent |
| Int8-hybrid decode rate versus fp16 | 0.99x |
| GPU versus engine decode speed at batch 16 | 2.7x faster |
| GPU versus engine decode energy at batch 16 | 4.6x more efficient |
| Speculative-decoding rate, TinyLlama | 35 to 128 tokens per second |
| Speculative-decoding rate, factual prose | 42 to 56 tokens per second |
| Batched-prefill latency reduction | 2.3x to 5.9x |
| In-flight cap per program | 127 outstanding requests |
| Loaded-program cap per process | near 128 (`GetANEFModel: must re-compile`) |

Table: The decode placement values and the two serving caps of the device daemon. {#tbl:c14-reference}

## Verdict: encoders, not decoders

The engine's niche is the other side of the same model.
Encoders and embedding models process a whole sequence in one forward pass of compute-bound matrix multiplies and normalizations.
Compute-bound work of this kind is the engine's strong regime.
For a single-sentence encoder at low batch, chapter 11 measures the engine about 4.4 times faster than the GPU, with the crossover to the GPU only near a batch of 23.
The same verdict holds more strongly for vision and convolution.
