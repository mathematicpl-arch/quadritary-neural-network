# Contributing to Quadritary Neural Network (QNN)

Non-commercial research contributions, bug fixes, and architectural experiments are welcome under the terms of the **PolyForm Noncommercial License 1.0.0**.

## Priority Roadmap

1. **Standalone QNN-LLM & Native Phase-Corpus Scaling:**
   * Expand the oscillator bank, sparse multi-scale coupling matrices, and phase-interference decoding toward a fully standalone Phase-Resonance LLM without external renderers.
2. **Lexicon & Stopword Filtering:**
   * Add a configurable German/English stopword filter and basic lemmatization before registering new long-term memory anchors in `qnn_end_to_end.py`, preventing function words or typos from polluting the oscillator lexicon.
3. **Sparse GPU Kernels:**
   * Explore custom Triton / CUDA / Vulkan kernels for sparse recursive phase-coupling updates to scale arbitrarily beyond 10,000 oscillators with minimal latency.
4. **Evaluation & Benchmarks:**
   * Automated test suites measuring coherence ($R$), sector stability, and memory retention across multi-turn paradoxical prompts.

## Architectural Invariants

Please preserve the following core principles in any pull request:
* **Strict Four-Sector Purity:** Do not reintroduce dialectical or intermediate hybrid sector labels; all states must map cleanly onto *Yes*, *No*, *Neither-Nor*, and *All-at-once*.
* **Cross-Platform Portability:** Avoid hardcoded OS paths; use `pathlib.Path` relative to `BASE_DIR` and relative `/api/...` paths in `static/index.html`.
* **Standalone Core Autonomy:** The QNN core must remain fully runnable in `QNN-Nativ` mode without requiring an external LLM server.