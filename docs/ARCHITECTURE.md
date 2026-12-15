# QNN Technical & Mathematical Architecture

## 1. System Overview

The Quadritary Neural Network (QNN) is a standalone neural architecture based on **fractal and recursive mathematics** and continuous phase-oscillator dynamics. The reference implementation is structured into three components:

1. **QNN Oscillator & Logic Core (`qnn_end_to_end.py`):** 10,000 coupled phase oscillators on the unit circle $S^1$ implementing recursive Kuramoto synchronization, fractal phase-space structuring, online Hebbian phase-anchor learning, and strict four-sector projection.
2. **Server & Optional Hybrid Renderer (`qnn_chat_server.py`):** FastAPI backend managing state persistence (`qnn_brain_state.pt`), REST endpoints, and an optional `LMStudioBridge` for OpenAI-compatible `/v1/chat/completions` language rendering.
3. **Interactive Telemetry UI (`static/index.html`):** Browser interface displaying live phase-space dynamics, a 3-stage thought-process indicator, client-side generation abort (`AbortController`), and LTM reset controls.

---

## 2. Fractal & Recursive Phase-Space Dynamics on $S^1$

Each oscillator $i \in \{1, \dots, N\}$ is represented by a complex phase state $z_i = e^{i\theta_i}$ on the unit circle $S^1$. Rather than computing static single-pass matrix multiplications, the network evolves recursively across iterative phase-coupling steps, generating self-similar attractor structures in phase space. The global synchronization state is measured by the Kuramoto order parameter:

$$R e^{i\psi} = \frac{1}{N} \sum_{j=1}^{N} e^{i\theta_j}$$

* **$R \in [0, 1]$** quantifies phase coherence (order vs. high-entropy exploration).
* **$\psi \in [0, 2\pi)$** represents the collective phase angle, which projects onto the four pure quadrity sectors:
  * **Yes (`Ja`):** $0$ ($0^\circ$)
  * **No (`Nein`):** $\pi/2$ ($90^\circ$)
  * **Neither-Nor (`Weder-Noch`):** $\pi$ ($180^\circ$)
  * **All-at-once (`Alles-auf-einmal`):** $3\pi/2$ ($270^\circ$)

### O(1) Memory Compression
Instead of re-feeding raw conversation transcripts into a quadratic attention window ($O(n^2)$), semantic impulses update oscillator coupling weights and phase anchors directly in-place. Long-term memory size remains bounded by the oscillator topology rather than dialogue length.

---

## 3. Arbitrary Scalability & Standalone QNN-LLM / AI Systems

The 10,000-oscillator configuration in this repository is a compact reference scale. Because the underlying recursive phase-coupling equations are scale-invariant, the QNN architecture can be **scaled arbitrarily** to construct a completely standalone **Phase-Resonance LLM (PR-LLM)** or autonomous AI system without any external transformer:

1. **Lexical-Semantic Oscillator Bank:** Scaling the input/output layer to $128,000+$ subword token oscillators, each with its own base frequency $\omega_i$ and phase angle $\theta_i$.
2. **Sparse Multi-Scale Coupling Matrices ($K_{ij}, \Delta\phi_{ij}$):** Scaling active phase synapses into the billions using sparse, resonance-gated updates (only oscillators exceeding a local coherence threshold $R_i$ compute per step).
3. **Hierarchical Quadrity Clusters:** Expanding the four global sectors into thousands of localized, fractally nested four-sector resonators controlling syntax, semantics, and multi-valued truth states simultaneously.
4. **Native Phase-Engram Language Database:** Storing world knowledge and syntax directly as superposed phase attractors rather than static text chunks, enabling constructive phase-interference token decoding and continuous online learning without catastrophic forgetting.

---

## 4. Optional Hybrid Rendering (`LMStudioBridge`)

When Hybrid mode is enabled on consumer hardware, `LMStudioBridge` passes the QNN's computed telemetry (dominant sector, coherence $R$, phase angle, active thought path) to any OpenAI-compatible local endpoint (`/v1/chat/completions`):

* **Inference Timeout:** `120.0s` for chat/dream completions; `1.5s` for `/v1/models` health checks.
* **Reasoning-Token Safeguard:** Default `max_tokens=2048` (chat) and `1024` (dream reflection), `"reasoning_effort": "low"` (with automatic retry if rejected by the backend), and regex stripping of `<thought>` / `<|channel>thought` blocks to prevent empty visible responses on reasoning-enabled models (e.g., Gemma-4).
* **Graceful Native Fallback:** Any network or inference exception logs `[LMStudioBridge Fallback]` to stdout and falls back seamlessly to `QNN-Nativ`.