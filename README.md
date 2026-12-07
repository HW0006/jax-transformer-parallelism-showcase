# jax-transformer-parallelism: a from-scratch transformer, split three ways

**English** | [繁體中文](README.zh-TW.md)

A decoder-only transformer, written from scratch in raw JAX (no Flax/Haiku), paired with three ways to split its training across multiple devices — data parallelism (copy the model, split the batch), tensor parallelism (cut one matrix multiply into strips), and pipeline parallelism (put each layer on its own device, in an assembly line). A ring all-reduce — the trick real data centers use to combine answers across many machines without flooding the network — is also implemented by hand instead of using a library's built-in version. Every strategy is checked against a plain single-device answer before being trusted.

![Hand-drawn diagram: one big job shared three ways — copies averaged together, one worksheet cut into strips and added back up, and an assembly line where each robot does one step while work keeps flowing — all checked against the honest, no-split answer.](images/how-it-works.svg)

This page is a summary. The code is in a private repository. **I'm happy to walk through it live.**

## Results

- All three parallelism strategies matched a single-device reference computation exactly (to floating-point precision) in automated tests.
- The pipeline strategy's own idle-time ("bubble") came out to the textbook formula `(stages-1)/(microbatches+stages-1)`, matched to the 9th decimal place.
- The hand-built ring all-reduce matched JAX's built-in all-reduce exactly, across buffer sizes that do and don't divide evenly by the device count.
- A hand-derived FLOP count for the model's forward pass agreed with the framework's own cost estimate within 2.2%.
- Training-dynamics ablations gave real, sometimes counter-textbook findings: a constant learning rate beat warmup+cosine-decay over the short training run tested, and gradient clipping's clearest benefit was cutting run-to-run variance roughly 6x, not preventing divergence.

## Limits

- No real multi-GPU hardware was used. The "multiple devices" are one laptop CPU, told to simulate several independent devices — enough to prove the parallel code computes the right answer and to count how much data moves between devices, but not enough to prove anything is actually faster. There is no wall-clock speedup claim anywhere in this project.
- The model is small: 818,000 parameters, trained on a character-level, ~1MB text dataset.
- The training-dynamics findings are specific to this small scale and short training budget; they are not claims about how large models behave.

**Built with:** Python and JAX.
