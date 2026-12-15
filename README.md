# Quadritary Neural Network (QNN) — Fractal & Recursive Phase-Resonance Architecture

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/Code%20License-PolyForm%20Noncommercial%201.0.0-blue.svg)](LICENSE)
[![Docs License: CC BY-NC 4.0](https://img.shields.io/badge/Docs%20License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--8647--8508-A6CE39.svg)](https://orcid.org/0009-0006-8647-8508)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25229188.svg)](https://doi.org/10.5281/zenodo.25229188)
[![Whitepaper DOI](https://zenodo.org/badge/DOI/<WHITEPAPER-DOI>.svg)](https://doi.org/10.5281/zenodo.<WHITEPAPER-ID>)

**Quadritary Neural Network (QNN)** is an independent neural network architecture built on **fractal and recursive mathematics** and coupled phase-oscillator dynamics on the unit circle $S^1$. Instead of relying on static feedforward weight matrices and quadratic attention, the QNN implements its own stateful neural logic: real-time Kuramoto phase synchronization, $O(1)$ long-term memory compression, and strict four-valued logical classification.

The architecture is **arbitrarily scalable**—from the lightweight 10,000-oscillator reference engine included here up to **fully standalone Phase-Resonance LLMs and autonomous AI systems** with native phase-engram language databases. For immediate everyday dialogue on consumer hardware, the engine also supports an optional **Hybrid Mode** that pairs the QNN core with any local OpenAI-compatible LLM as a downstream language renderer.

---

## Core Concept: The Four Pure Quadrity Sectors

Every cognitive state in the QNN maps strictly onto four orthogonal phase sectors on $S^1$, forming a non-binary, non-dialectical logical coordinate system:

| Sector | German UI Label | Phase Angle ($\theta$) | Epistemic Role |
| :--- | :--- | :---: | :--- |
| **Yes** | `Ja` | $0^\circ$ ($0$) | Affirmation, convergence, structural validation |
| **No** | `Nein` | $90^\circ$ ($\pi/2$) | Negation, boundary setting, contradiction |
| **Neither-Nor** | `Weder-Noch` | $180^\circ$ ($\pi$) | Suspension of binary judgment, openness |
| **All-at-once** | `Alles-auf-einmal` | $270^\circ$ ($3\pi/2$) | Simultaneous multi-perspective synthesis |

---

## Key Architectural Properties

* **Independent Neural Logic:** Grounded in recursive state evolution and fractal phase-space geometry rather than standard backpropagation transformers.
* **Arbitrary Scalability:** Oscillator counts, coupling topologies, and hierarchical sector clusters scale freely according to available compute—enabling anything from edge-device cognitive cores to standalone large-scale AI and LLM architectures.
* **O(1) Stateful Memory:** Past interactions are compressed directly into phase relationships and Hebbian coupling anchors instead of growing raw token histories.
* **Native & Hybrid Operation:** Runs fully standalone in `QNN-Nativ` mode (< 50 MB RAM) or optionally renders its phase telemetry through a local OpenAI-compatible LLM.

---

## Repository Structure

```text
quadritary-neural-network/
├── qnn_end_to_end.py        # Core QNN engine (fractal/recursive phase-oscillator logic & LTM)
├── qnn_chat_server.py       # FastAPI server, API endpoints & optional LMStudioBridge
├── static/
│   └── index.html           # Interactive web UI (live radar, thought process, stop & LTM reset)
├── requirements.txt         # Minimal Python dependencies (PyTorch, FastAPI, Uvicorn, Pydantic)
├── CITATION.cff             # Machine-readable academic citation metadata
├── LICENSE                  # PolyForm Noncommercial License 1.0.0 (source code)
└── docs/
    ├── ARCHITECTURE.md      # Mathematical specification & standalone LLM scaling
    └── CONTRIBUTING.md      # Open roadmap & contribution guidelines
```

---

## Hardware & Optional Local LLM Recommendations

The QNN core itself requires **< 50 MB RAM** and runs on standard CPUs (with automatic CUDA/MPS complex-tensor detection and safe CPU fallback). If you enable the optional Hybrid Mode, total memory usage depends on your chosen local language renderer:

| Hardware Profile | Recommended Local Renderer (Optional) | Approx. Memory Footprint |
| :--- | :--- | :--- |
| **16 GB System RAM** (CPU / Shared Memory) | `google/gemma-4-e4b` | ~3.0–3.5 GB RAM |
| **16 GB Dedicated GPU VRAM** | `google/gemma-4-12b-qat` | ~8.0–10.0 GB VRAM |
| **16 GB Dedicated GPU VRAM (MoE)** | `google/gemma-4-26b-a4b-qat` (`n_ctx: 4096–8192`) | ~13.5–15.0 GB VRAM |

---

## Quickstart

### 1. Install Dependencies (Windows & Linux)
```bash
git clone [https://github.com/mathematicpl-arch/quadritary-neural-network.git](https://github.com/mathematicpl-arch/quadritary-neural-network.git)
cd quadritary-neural-network
pip install -r requirements.txt
```

### 2. Start the QNN Server (Port `8000`)
```bash
python qnn_chat_server.py
```
*(Optional environment variables: `QNN_PORT=8000`, `LLM_BASE_URL=http://127.0.0.1:1235/v1`.)*
Open `http://localhost:8000` in your browser to run the engine immediately in `QNN-Nativ` mode.

### 3. Optional: Connect a Local LLM Renderer (Port `1235`)

**Option A — Windows (LM Studio / Bionic `lms` CLI):**
```cmd
lms get google/gemma-4-e4b
lms server start --port 1235
lms load google/gemma-4-e4b
```

**Option B — Linux / CachyOS (`llama-cpp-python` or `ollama`):**
```bash
# Using llama-cpp-python:
python3 -m llama_cpp.server --model /path/to/google_gemma-4-e4b-Q4_K_M.gguf --host 127.0.0.1 --port 1235 --n_ctx 4096

# Or using Ollama:
OLLAMA_HOST=127.0.0.1:1235 ollama serve
```

In the web UI, verify the endpoint is set to `http://127.0.0.1:1235/v1`, click **Neu prüfen**, and switch to **Hybrid: QNN + LM Studio**.

---

## Key API Endpoints

* `POST /api/chat` — Injects a user impulse into the QNN oscillator core, computes recursive phase telemetry, and returns the output (supports client-side `AbortController` cancellation).
* `POST /api/memory/reset` — Resets long-term memory anchors and persisted state (`qnn_brain_state.pt`) cleanly to zero.
* `GET /api/lmstudio/status` — Lightweight health check (`timeout=1.5s`) against `/v1/models`.
* `GET /api/state` — Returns current oscillator coherence ($R$), phase angle ($\theta$), and sector distribution.

---

## Scientific Context & Citation

This software is part of an independent research program on **Quadrity** and the **Integrative Theory of Science (ITS)**:

* Luedtke, P. (2026). *Integrative Theory of Science (ITS)*. Zenodo. DOI: [10.5281/zenodo.23837020](https://doi.org/10.5281/zenodo.23837020)
* Luedtke, P. (2026). *Quadrity and Ontology*. Zenodo. DOI: [10.5281/zenodo.23862279](https://doi.org/10.5281/zenodo.23862279)

Use the **Cite this repository** button on GitHub (powered by `CITATION.cff`) to export BibTeX or APA citations.

---

## Licensing

* **Source Code (`*.py`, `static/index.html`):** Licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Free for personal, educational, and non-commercial research use, including non-commercial modifications and forks.
* **Documentation & Accompanying Whitepaper (`README.md`, `docs/`):** Licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).

For commercial licensing inquiries, please contact the author via ORCID / GitHub.
