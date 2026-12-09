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

## References / 參考資料

The model, the three parallelism strategies and the ring all-reduce were written from scratch in this project. They follow the published work below, and the training text comes from the dataset below. Thank you to everyone listed here.
模型、三種平行化方法與環狀全歸約都是在本專案中從零寫成，依循以下已發表的研究；訓練文字來自下列資料集。感謝以下每一位作者。

- **Transformer:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin (2017). *Attention Is All You Need.* NeurIPS. https://arxiv.org/abs/1706.03762
- **Tensor parallelism (column/row-parallel layers):** Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper and Bryan Catanzaro (2019). *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism.* https://arxiv.org/abs/1909.08053
- **Pipeline parallelism (micro-batched):** Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Mia Xu Chen, Dehao Chen, HyoukJoong Lee, Jiquan Ngiam, Quoc V. Le, Yonghui Wu and Zhifeng Chen (2019). *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism.* NeurIPS. https://arxiv.org/abs/1811.06965
- **Initialization (GPT-2 style, scaled residual projections):** Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei and Ilya Sutskever (2019). *Language Models are Unsupervised Multitask Learners.* OpenAI.
- **Ring all-reduce:** Pitch Patarasuk and Xin Yuan (2009). *Bandwidth optimal all-reduce algorithms for clusters of workstations.* Journal of Parallel and Distributed Computing, 69(2), 117–124.
- **Framework:** James Bradbury, Roy Frostig, Peter Hawkins, Matthew James Johnson, Chris Leary, Dougal Maclaurin, George Necula, Adam Paszke, Jake VanderPlas, Skye Wanderman-Milne and Qiao Zhang (2018). *JAX: composable transformations of Python+NumPy programs.* https://github.com/jax-ml/jax
- **Data:** Tiny Shakespeare (text from the works of William Shakespeare), prepared by Andrej Karpathy (2015) for *char-rnn.* https://github.com/karpathy/char-rnn
- **Character tokenizer and batching:** follow the common pattern from Andrej Karpathy's *nanoGPT* (2022, https://github.com/karpathy/nanoGPT) and his "Let's build GPT" lecture; this project re-implements them in JAX.

Related reading (not used in this code) / 延伸閱讀（本專案程式未使用）:
- Andrej Karpathy (2025). *nanochat: The best ChatGPT that $100 can buy.* GitHub. https://github.com/karpathy/nanochat

## Acknowledgements / 致謝

Built by Han Yu (Heidi) Wang in partnership with Claude (Anthropic).
由王涵宇與 Claude（Anthropic）共同打造。

## Cite / 引用

If you find this project helpful, please cite it as:
如果這個專案對你有幫助，請這樣引用：

```bibtex
@misc{wang2026jaxtransformer,
  author = {Han Yu (Heidi) Wang},
  title = {A from-scratch transformer, trained and parallelized three ways, in raw JAX},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/HW0006/jax-transformer-parallelism}
}
```

---

© 2026 Han Yu (Heidi) Wang · First published 2026-12-06 · License: CC BY 4.0 (see [LICENSE](LICENSE))
