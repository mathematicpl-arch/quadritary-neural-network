#!/usr/bin/env python3
"""
Quadritäres Neuronales Netzwerk (QNN) — End-to-End-Architektur im komplexen Phasenraum.

Dieses Modul implementiert ein vollständig vektorisiertes, rekursives Quadritäres
Neuronales Netzwerk mit exakt 10.000 komplexwertigen Neuronen (torch.complex64 /
torch.complex128) ohne reellwertige Skalar-Aktivierungen (ReLU, Sigmoid, Tanh)
und ohne Backpropagation-through-Time (BPTT).

Architekturkomponenten:
    A. PromptPhaseEncoder       : Deterministische Text -> Phasenraum-Projektion (|Z_0| = 1)
    B. QuadritaryNeuralNetwork  : Rekursive 4-Faktoren-Dynamik (dense & low_rank Kopplung)
    C. PhaseResonanceTrainer    : Oja-normiertes Hebb'sches Lernen & Equilibrium Phase-Nudging
    D. PhaseToSemanticsDecoder  : Sektor-Logik, Kuramoto-Kohärenz, Entropie & Vokabular-Rückprojektion
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch

# =============================================================================
# Konstanten der Quadritären Logik
# =============================================================================

QUADRITARY_LABELS: Tuple[str, str, str, str] = (
    "Affirmativ / Ja",
    "Negation / Nein",
    "Ambivalenz / Weder-Noch",
    "Holistische Überlagerung / Alles-auf-einmal",
)

QUADRITARY_SHORT_LABELS: Tuple[str, str, str, str] = (
    "Ja",
    "Nein",
    "Weder-Noch",
    "Alles-auf-einmal",
)

CARDINAL_ANGLES_RAD: Tuple[float, float, float, float] = (
    0.0,
    0.5 * math.pi,
    math.pi,
    1.5 * math.pi,
)

COEXISTENCE_DESCRIPTIONS: Dict[Tuple[int, int], str] = {
    (0, 1): "Dialektische Spannung (Ja <-> Nein)",
    (0, 2): "Parakonsistente Polarität (Ja <-> Weder-Noch)",
    (0, 3): "Synthetische Affirmation (Ja <-> Alles-auf-einmal)",
    (1, 2): "Kritische Skepsis (Nein <-> Weder-Noch)",
    (1, 3): "Antinomische Auflösung (Nein <-> Alles-auf-einmal)",
    (2, 3): "Meta-Transzendenz (Weder-Noch <-> Alles-auf-einmal)",
}

EPS: float = 1e-8


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Automatische Erkennung von CUDA oder CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def real_dtype_for(complex_dtype: torch.dtype) -> torch.dtype:
    """Ordnet torch.complex64 -> float32 und torch.complex128 -> float64 zu."""
    if complex_dtype == torch.complex64:
        return torch.float32
    if complex_dtype == torch.complex128:
        return torch.float64
    raise ValueError(
        f"Unterstützte komplexe Datentypen sind torch.complex64 und torch.complex128, erhalten: {complex_dtype}"
    )


def normalize_unit_circle(z: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """
    Phasenbewahrende Normierung auf den komplexen Einheitskreis:
        Z <- Z / (|Z| + eps)
    Erhält arg(Z) verlustfrei und verhindert Amplitudendivergenz.
    """
    return z / (torch.abs(z) + eps)


def classify_angle_quadritary(angle_rad: float) -> Tuple[int, str, str]:
    """
    Ordnet einen Phasenwinkel in [0, 2*pi) der nächsten quadritären Hauptachse zu.
    Verwendet ausschließlich kosinusbasierte Phasenähnlichkeit cos(theta - phi_q).
    """
    wrapped = angle_rad % (2.0 * math.pi)
    best_idx = max(
        range(4),
        key=lambda q: math.cos(wrapped - CARDINAL_ANGLES_RAD[q]),
    )
    return best_idx, QUADRITARY_SHORT_LABELS[best_idx], QUADRITARY_LABELS[best_idx]


# =============================================================================
# Datenstrukturen für Telemetrie & Dekodierung
# =============================================================================


@dataclass
class DynamicsResult:
    """Ergebnis eines vollständigen Iterationslaufs der QNN-Dynamik."""

    z_final: torch.Tensor
    z_prev: torch.Tensor
    convergence_delta_l2: float
    convergence_delta_rms: float
    trajectory_deltas: List[float]
    steps: int


@dataclass
class DecodedConcept:
    """Ein über P^H Z_T zurückprojiziertes semantisches Konzept."""

    token: str
    score: float
    normalized_resonance: float
    phase_rad: float
    phase_deg: float
    quadritary_index: int
    quadritary_short: str
    quadritary_label: str


@dataclass
class DecodedState:
    """Vollständige dreistufige Dekodierung eines konvergierten QNN-Attraktors Z_T."""

    sector_percentages: Dict[str, float]
    sector_cosine_means: Dict[str, float]
    dominant_sector_index: int
    dominant_sector_label: str
    coexistence_state: Optional[str]
    kuramoto_r: float
    mean_phase_rad: float
    mean_phase_deg: float
    phase_entropy_bits: float
    phase_entropy_normalized: float
    tension_index: float
    phase_histogram_16: List[int]
    top_concepts: List[DecodedConcept]
    summary_text: str


@dataclass
class EpochMetrics:
    """Aggregierte Trainingsmetriken einer Epoche."""

    epoch: int
    mean_abs_phase_error_rad: float
    mean_target_alignment: float
    mean_kuramoto_r: float
    mean_convergence_delta: float
    params_snapshot: Dict[str, complex] = field(default_factory=dict)


# =============================================================================
# Komponente A: PromptPhaseEncoder (Text -> Komplexer Phasenraum)
# =============================================================================


class PromptPhaseEncoder:
    """
    Deterministischer Encoder, der Text-Tokens auf den 10.000-dimensionalen
    komplexen Einheitskreis Z_0 = exp(i * theta_0) in C^N projiziert.

    Aufbau der Projektionsmatrix P in C^(N x D_vocab):
        P[:, w] = m_w * exp(i * (theta_w + delta_phi_w))

    wobei:
        - theta_w in [0, 2*pi) der kanonische semantische Phasenwinkel des Tokens w
          auf oder zwischen den vier quadritären Hauptachsen {0, pi/2, pi, 3*pi/2} ist,
        - m_w in R_+^N ein deterministisches, L2-normiertes rezeptives Feld mit
          strikt positiver Grundkopplung ist (garantiert |Z_0,k| = 1 für alle N Neuronen),
        - delta_phi_w eine deterministische, mittelwertfreie neuronenspezifische
          Phasensignatur ist, sodass auch Konzepte innerhalb desselben Quadranten
          hochgradig unterscheidbar bleiben und P^H Z_T die kosinusbasierte
          Phasenresonanz Re((P^H Z_T)_w) über alle vier Quadranten korrekt maximiert.
    """

    def __init__(
        self,
        vocab_angles: Dict[str, float],
        num_neurons: int = 10_000,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
        seed: int = 42,
        workspace_fraction: float = 0.28,
        background_weight: float = 0.14,
        coherent_phase_spread: float = 0.35,
    ) -> None:
        if not vocab_angles:
            raise ValueError("vocab_angles darf nicht leer sein.")
        if num_neurons <= 0:
            raise ValueError("num_neurons muss positiv sein.")

        self.num_neurons: int = num_neurons
        self.dtype: torch.dtype = dtype
        self.real_dtype: torch.dtype = real_dtype_for(dtype)
        self.device: torch.device = device or get_device()
        self.seed: int = seed

        # Deterministische Reihenfolge der Vokabular-Tokens
        self.tokens: List[str] = [tok.lower().strip() for tok in vocab_angles.keys()]
        self.token_to_idx: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.tokens)
        }
        self.vocab_size: int = len(self.tokens)

        angles_list = [
            float(vocab_angles[orig]) % (2.0 * math.pi) for orig in vocab_angles.keys()
        ]
        self.token_angles: torch.Tensor = torch.tensor(
            angles_list, dtype=self.real_dtype, device=self.device
        )

        # Deterministische Projektionsmatrix P in C^(N x D_vocab)
        self.P: torch.Tensor = self._build_projection_matrix(
            workspace_fraction=workspace_fraction,
            background_weight=background_weight,
            coherent_phase_spread=coherent_phase_spread,
        )
        # Vorberechnete L1-Normen der Spalten für normalisierte Resonanz-Telemetrie
        self.column_l1_norms: torch.Tensor = torch.sum(torch.abs(self.P), dim=0)

    def _build_projection_matrix(
        self,
        workspace_fraction: float,
        background_weight: float,
        coherent_phase_spread: float,
    ) -> torch.Tensor:
        """
        Erzeugt P in C^(N x D_vocab) vollständig vektorisiert und deterministisch.

        Architektur der 10.000 Neuronen zur Vermeidung komplexer U(1)-Kollinearität
        (da e^(i*phi) * Z dasselbe äußere Produkt Z Z^H erzeugt):
          - 4 quadritäre Sektor-Assemblies (jeweils 15% der Neuronen, gesamt 60%):
            Jedes Token projiziert mit hoher Amplitude und exakter semantischer Phase
            theta_w auf das Assembly seines primären Quadranten sowie mit kleiner
            Amplitude und orthogonaler holografischer Phase auf die übrigen 3 Assemblies.
          - Gemeinsamer semantischer Arbeitsraum (40% der Neuronen):
            Alle Tokens projizieren phasenbewahrend (theta_w + feine Nuance) in diesen
            Raum, sodass konstruktive/destruktive Phaseninterferenz bei Multi-Token-Prompts
            direkt stattfindet.
        """
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)

        n = self.num_neurons
        v = self.vocab_size
        token_angles_cpu = self.token_angles.to("cpu")

        # Primärer Quadrant je Token über kosinusbasierte Ähnlichkeit
        cardinals = torch.tensor(CARDINAL_ANGLES_RAD, dtype=self.real_dtype)
        cos_to_card = torch.cos(
            token_angles_cpu.unsqueeze(1) - cardinals.unsqueeze(0)
        )  # (V, 4)
        token_quadrants = torch.argmax(cos_to_card, dim=1)  # (V,)

        # Partitioniere die N Neuronen deterministisch in 4 Sektor-Assemblies + Workspace
        perm = torch.randperm(n, generator=gen)
        n_workspace = int(round(n * workspace_fraction))
        n_per_quad = (n - n_workspace) // 4

        # region_id in {0, 1, 2, 3} für die 4 Sektor-Assemblies, 4 für Workspace
        region_id = torch.full((n,), 4, dtype=torch.long)
        for q in range(4):
            start = q * n_per_quad
            end = (q + 1) * n_per_quad
            region_id[perm[start:end]] = q

        is_workspace = (region_id == 4).unsqueeze(1)  # (N, 1)
        is_own_quad = region_id.unsqueeze(1) == token_quadrants.unsqueeze(0)  # (N, V)

        # Token-spezifisches Kern-Mikroassembly innerhalb seines eigenen Quadranten + Workspace
        rand_mask = torch.rand((n, v), generator=gen, dtype=self.real_dtype)
        is_token_core = (is_own_quad | is_workspace) & (rand_mask < 0.25)

        # Strikt positive Amplitudenmatrix m in R_+^(N x V)
        amplitudes = torch.full((n, v), background_weight, dtype=self.real_dtype)
        amplitudes = torch.where(is_workspace, torch.full_like(amplitudes, 0.65), amplitudes)
        amplitudes = torch.where(is_own_quad, torch.full_like(amplitudes, 1.00), amplitudes)
        amplitudes = amplitudes + 0.55 * is_token_core.to(self.real_dtype)

        # L2-Normierung pro Spalte
        amplitudes = amplitudes / (
            torch.linalg.vector_norm(amplitudes, dim=0, keepdim=True) + EPS
        )

        # Phasenmatrix:
        #   - Eigenes Sektor-Assembly & Workspace: phasenbewahrend (theta_w + kleine Nuance)
        #   - Fremde Sektor-Assemblies: holografische orthogonale Vollkreis-Signatur in [0, 2*pi)
        nuance = (
            2.0 * torch.rand((n, v), generator=gen, dtype=self.real_dtype) - 1.0
        ) * coherent_phase_spread
        nuance = nuance - nuance.mean(dim=0, keepdim=True)

        coherent_phases = token_angles_cpu.unsqueeze(0) + nuance
        holographic_phases = (
            torch.rand((n, v), generator=gen, dtype=self.real_dtype) * (2.0 * math.pi)
        )

        phases = torch.where(
            is_own_quad | is_workspace,
            coherent_phases,
            holographic_phases,
        )

        p_cpu = torch.polar(amplitudes, phases).to(dtype=self.dtype)
        return p_cpu.to(device=self.device)

    @staticmethod
    def tokenize(prompt: str) -> List[str]:
        """Deterministische Tokenisierung inklusive deutscher Umlaute und Bindestriche."""
        raw_tokens = re.findall(r"[a-zA-ZäöüÄÖÜß]+(?:-[a-zA-ZäöüÄÖÜß]+)*", prompt.lower())
        return raw_tokens

    def _oov_phase_vector(self, token: str) -> torch.Tensor:
        """
        Deterministische Phasenabbildung für unbekannte Tokens (Out-of-Vocabulary)
        direkt auf den komplexen Einheitskreis C^N über SHA-256-Seed.
        """
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        token_seed = int.from_bytes(digest[:8], byteorder="big") % (2**31 - 1)
        base_angle = (
            int.from_bytes(digest[8:12], byteorder="big") / float(2**32)
        ) * (2.0 * math.pi)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(token_seed)
        offsets = (
            2.0 * torch.rand(self.num_neurons, generator=gen, dtype=self.real_dtype) - 1.0
        ) * 0.6
        phases = torch.full(
            (self.num_neurons,), base_angle, dtype=self.real_dtype
        ) + offsets
        return torch.polar(
            torch.ones(self.num_neurons, dtype=self.real_dtype), phases
        ).to(device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def encode_tokens(
        self,
        tokens: Sequence[str],
        weights: Optional[Sequence[float]] = None,
    ) -> torch.Tensor:
        """
        Projiziert eine Token-Sequenz über P in den 10.000-dimensionalen Phasenraum
        und normiert exakt auf den Einheitskreis |Z_0| = 1.
        """
        if not tokens:
            raise ValueError("Mindestens ein Token wird für die Kodierung benötigt.")

        if weights is not None and len(weights) != len(tokens):
            raise ValueError("Länge von weights muss der Länge von tokens entsprechen.")

        token_weights = (
            [1.0] * len(tokens) if weights is None else [float(w) for w in weights]
        )

        # Komplexer Token-Aktivierungsvektor v in C^(D_vocab)
        vocab_vec = torch.zeros(
            self.vocab_size, dtype=self.dtype, device=self.device
        )
        oov_accumulator = torch.zeros(
            self.num_neurons, dtype=self.dtype, device=self.device
        )
        known_count = 0
        oov_count = 0

        for pos, (tok, w) in enumerate(zip(tokens, token_weights)):
            norm_tok = tok.lower().strip()
            if norm_tok in self.token_to_idx:
                idx = self.token_to_idx[norm_tok]
                # Minimale deterministische Positionsnuance (< 1.5 deg), um Reihenfolge zu kodieren
                pos_nuance = 0.02 * math.sin(0.5 * pos)
                vocab_vec[idx] = vocab_vec[idx] + torch.polar(
                    torch.tensor(w, dtype=self.real_dtype, device=self.device),
                    torch.tensor(pos_nuance, dtype=self.real_dtype, device=self.device),
                ).to(self.dtype)
                known_count += 1
            else:
                # Unbekannte Funktionswörter (z.B. "und", "oder", "ist") schwach gewichten,
                # falls bekannte semantische Konzepte vorhanden sind.
                oov_accumulator = oov_accumulator + (w * 0.05) * self._oov_phase_vector(
                    norm_tok
                )
                oov_count += 1

        if known_count > 0:
            z_raw = self.P @ vocab_vec
            if oov_count > 0:
                z_raw = z_raw + oov_accumulator * (
                    torch.mean(torch.abs(z_raw)) * 0.15
                )
        else:
            z_raw = oov_accumulator

        return normalize_unit_circle(z_raw)

    @torch.no_grad()
    def encode(self, prompt: str) -> Tuple[torch.Tensor, List[str]]:
        """Tokenisiert einen Prompt und liefert (Z_0, erkannte_bekannte_Tokens)."""
        all_tokens = self.tokenize(prompt)
        if not all_tokens:
            raise ValueError(f"Prompt enthält keine gültigen Tokens: {prompt!r}")

        known_tokens = [tok for tok in all_tokens if tok in self.token_to_idx]
        # Falls bekannte semantische Konzepte im Prompt vorkommen, projizieren wir
        # gezielt die semantischen Konzepte; sonst vollständiger OOV-Fallback.
        active_tokens = known_tokens if known_tokens else all_tokens
        z_0 = self.encode_tokens(active_tokens)
        return z_0, known_tokens


# =============================================================================
# Komponente B: QuadritaryNeuralNetwork (Rekursive 4-Faktoren-Dynamik)
# =============================================================================


class QuadritaryNeuralNetwork:
    """
    Rekursives Quadritäres Neuronales Netzwerk mit exakt 10.000 Neuronen im
    komplexen Phasenraum C^N.

    Zustandsübergang (Z_{-1} = 0):
        Psi(Z_n, Z_{n-1}) = a * Z_n + b * (1 - Z_n) + c * exp(i * pi * Z_n) + d * Z_{n-1}
        Z_{n+1}           = normalize( Z_n^2 + (C @ Psi(Z_n, Z_{n-1})) )

    Unterstützt zwei Kopplungsmodi:
        - mode="dense"    : Volle komplexe Matrix C in C^(N x N)
        - mode="low_rank" : Faktorisierte komplexe Kopplung C = U V^H mit U, V in C^(N x r)
    """

    def __init__(
        self,
        num_neurons: int = 10_000,
        mode: Literal["dense", "low_rank"] = "low_rank",
        rank: int = 128,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
        per_neuron_params: bool = False,
        a: complex = 1.20 + 0.00j,
        b: complex = 0.015 - 0.005j,
        c: complex = 0.006 + 0.004j,
        d: complex = 0.55 + 0.00j,
        init_spectral_scale: float = 5.5,
        seed: int = 1337,
    ) -> None:
        if mode not in ("dense", "low_rank"):
            raise ValueError(f"Unbekannter Kopplungsmodus: {mode!r}. Erlaubt: 'dense', 'low_rank'.")
        if num_neurons <= 0:
            raise ValueError("num_neurons muss positiv sein.")
        if mode == "low_rank" and not (1 <= rank <= num_neurons):
            raise ValueError(f"rank muss in [1, {num_neurons}] liegen, erhalten: {rank}.")

        self.num_neurons: int = num_neurons
        self.mode: Literal["dense", "low_rank"] = mode
        self.rank: int = rank
        self.dtype: torch.dtype = dtype
        self.real_dtype: torch.dtype = real_dtype_for(dtype)
        self.device: torch.device = device or get_device()
        self.per_neuron_params: bool = per_neuron_params
        self.seed: int = seed

        # Komplexe Steuerparameter a, b, c, d in C (Skalare oder neuronenspezifisch)
        shape = (num_neurons,) if per_neuron_params else ()
        self.a: torch.Tensor = torch.full(shape, a, dtype=self.dtype, device=self.device)
        self.b: torch.Tensor = torch.full(shape, b, dtype=self.dtype, device=self.device)
        self.c: torch.Tensor = torch.full(shape, c, dtype=self.dtype, device=self.device)
        self.d: torch.Tensor = torch.full(shape, d, dtype=self.dtype, device=self.device)

        # Kopplungsoperator C (entweder voll C oder faktorisiert U, V mit C = U @ V^H)
        self.C: Optional[torch.Tensor] = None
        self.U: Optional[torch.Tensor] = None
        self.V: Optional[torch.Tensor] = None
        self._init_coupling(init_spectral_scale=init_spectral_scale)

    def _init_coupling(self, init_spectral_scale: float) -> None:
        """
        Initialisiert den komplexen Kopplungsoperator C bzw. (U, V) deterministisch
        mit kontrollierter Spektralnorm, sodass die Dynamik stabil bleibt und
        Attraktoren sauber ausprägen kann.
        """
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)
        n = self.num_neurons

        if self.mode == "dense":
            # Komplexe Ginibre-Zufallsmatrix + schwache phasenbewahrende Diagonale
            std = math.sqrt(0.5 / n)
            re_part = torch.randn((n, n), generator=gen, dtype=self.real_dtype) * std
            im_part = torch.randn((n, n), generator=gen, dtype=self.real_dtype) * std
            c_mat = torch.complex(re_part, im_part).to(dtype=self.dtype)
            # Sanfte hermitesch-positive Grundresonanz für stabile Anfangsdynamik
            c_mat = 0.35 * (c_mat + c_mat.conj().T)
            diag_idx = torch.arange(n)
            c_mat[diag_idx, diag_idx] += init_spectral_scale
            self.C = c_mat.to(device=self.device)
        else:
            # Faktorisierte komplexe Kopplung C = U V^H mit U, V in C^(N x r)
            # Spalten sind annähernd orthonormiert (U^H U ≈ scale * I), sodass C
            # als phasenbewahrender Niedrigrang-Resonator startet.
            r = self.rank
            re_u = torch.randn((n, r), generator=gen, dtype=self.real_dtype)
            im_u = torch.randn((n, r), generator=gen, dtype=self.real_dtype)
            u_raw = torch.complex(re_u, im_u).to(dtype=self.dtype)
            # QR-Orthonormalisierung der komplexen Basis (nur einmal bei Init, O(N r^2))
            q_mat, _ = torch.linalg.qr(u_raw, mode="reduced")

            # Leichte komplexe Symmetriebrechung zwischen U und V
            re_eps = torch.randn((n, r), generator=gen, dtype=self.real_dtype) * 0.05
            im_eps = torch.randn((n, r), generator=gen, dtype=self.real_dtype) * 0.05
            eps_mat = torch.complex(re_eps, im_eps).to(dtype=self.dtype) / math.sqrt(n)

            scale_factor = math.sqrt(init_spectral_scale)
            self.U = (q_mat * scale_factor).to(device=self.device)
            self.V = ((q_mat + eps_mat) * scale_factor).to(device=self.device)

    @torch.no_grad()
    def seed_subspace(self, basis_matrix: torch.Tensor, scale: float = 2.0) -> None:
        """
        Optionales Initialisieren eines Teils der Kopplungs-Eigenmoden entlang
        der Projektionsbasis P (phasenbewahrender Startzustand für Low-Rank-Kopplung).
        Erhält die volle mathematische Form C = U V^H bzw. C in C^(N x N).
        """
        n, k = basis_matrix.shape
        if n != self.num_neurons:
            raise ValueError(f"Erwartete {self.num_neurons} Zeilen, erhalten: {n}.")

        if self.mode == "low_rank":
            assert self.U is not None and self.V is not None
            m = min(k, self.rank)
            # Orthonormale komplexe Projektion auf den Vokabular-Unterraum
            q_vocab, _ = torch.linalg.qr(basis_matrix[:, :m].to(self.dtype), mode="reduced")
            factor = math.sqrt(scale)
            self.U[:, :m] = q_vocab * factor
            self.V[:, :m] = q_vocab * factor
        else:
            assert self.C is not None
            q_vocab, _ = torch.linalg.qr(basis_matrix.to(self.dtype), mode="reduced")
            self.C.add_(q_vocab @ q_vocab.conj().T, alpha=scale)

    @torch.no_grad()
    def psi(self, z_n: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        """
        Berechnet den internen 4-Faktoren-Operator:
            Psi(Z_n, Z_{n-1}) = a * Z_n + b * (1 - Z_n) + c * exp(i * pi * Z_n) + d * Z_{n-1}
        Vollständig im komplexen Phasenraum ohne reellwertige Skalar-Aktivierungen.
        """
        holomorphic_term = torch.exp((1j * math.pi) * z_n)
        return (
            self.a * z_n
            + self.b * (1.0 - z_n)
            + self.c * holomorphic_term
            + self.d * z_prev
        )

    @torch.no_grad()
    def apply_coupling(self, vec: torch.Tensor) -> torch.Tensor:
        """Berechnet C @ vec für dense (C @ vec) oder low_rank (U @ (V^H @ vec))."""
        if self.mode == "dense":
            assert self.C is not None
            return self.C @ vec
        assert self.U is not None and self.V is not None
        # Assoziative Klammerung U @ (V^H @ vec): O(N * r) statt O(N^2)
        # V^H @ vec = (vec.conj() @ V).conj() vermeidet nicht-kontiguierliche Transpositionen
        latent = (vec.conj() @ self.V).conj()
        return self.U @ latent

    @torch.no_grad()
    def step(self, z_n: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        """
        Ein einzelner diskreter Zeitschritt:
            Z_{n+1} = normalize( Z_n^2 + (C @ Psi(Z_n, Z_{n-1})) )
        """
        psi_val = self.psi(z_n, z_prev)
        coupled = self.apply_coupling(psi_val)
        z_next = (z_n * z_n) + coupled
        return normalize_unit_circle(z_next)

    @torch.no_grad()
    def forward(
        self,
        z_0: torch.Tensor,
        steps: int = 12,
        return_trajectory: bool = False,
    ) -> Tuple[DynamicsResult, Optional[List[torch.Tensor]]]:
        """
        Führt T diskrete Zeitschritte ausgehend von Z_0 mit Urzustand Z_{-1} = 0 durch.
        """
        if steps <= 0:
            raise ValueError("steps muss >= 1 sein.")

        z_prev = torch.zeros_like(z_0)
        z_curr = normalize_unit_circle(z_0)

        trajectory: Optional[List[torch.Tensor]] = [z_curr] if return_trajectory else None
        deltas: List[float] = []

        for _ in range(steps):
            z_next = self.step(z_curr, z_prev)
            delta_l2 = float(torch.linalg.vector_norm(z_next - z_curr).item())
            deltas.append(delta_l2)
            z_prev = z_curr
            z_curr = z_next
            if trajectory is not None:
                trajectory.append(z_curr)

        final_delta_l2 = deltas[-1]
        final_delta_rms = final_delta_l2 / math.sqrt(self.num_neurons)

        result = DynamicsResult(
            z_final=z_curr,
            z_prev=z_prev,
            convergence_delta_l2=final_delta_l2,
            convergence_delta_rms=final_delta_rms,
            trajectory_deltas=deltas,
            steps=steps,
        )
        return result, trajectory

    def parameter_summary(self) -> Dict[str, complex]:
        """Liefert skalare (bzw. gemittelte) Werte von a, b, c, d für Telemetrie."""
        return {
            "a": complex(self.a.mean().item()),
            "b": complex(self.b.mean().item()),
            "c": complex(self.c.mean().item()),
            "d": complex(self.d.mean().item()),
        }


# =============================================================================
# Komponente C: PhaseResonanceTrainer (Hebb'sches & Equilibrium-Training)
# =============================================================================


class PhaseResonanceTrainer:
    """
    Lokaler, BPTT-freier Trainer im komplexen Phasenraum mit zwei Lernmechanismen:

    1. Unsupervised Hebb'sche Phasen-Resonanz (Oja-normiert):
           Delta C_hebb = eta * ( Z_n (x) Z_{n-1}^* - lambda * |Z_n|^2 (o) C )
       (Im low_rank-Modus direkt vektorisiert auf den Faktoren U und V.)

    2. Supervised Equilibrium Phase-Nudging:
           Z_clamped = normalize( Z_free + beta * Z_target )
           Delta C_sup = (eta / beta) * ( Z_clamped (x) Z_clamped^* - Z_free (x) Z_free^* )
       sowie komplexe Phasen-Aktualisierung der Steuerparameter a, b, c, d entlang
       des mittleren Phasenfehlers mean(arg(Z_target * Z_free^*)).
    """

    def __init__(
        self,
        network: QuadritaryNeuralNetwork,
        eta_hebb: float = 0.04,
        oja_lambda: float = 0.08,
        eta_sup: float = 0.22,
        beta: float = 0.35,
        eta_params: float = 0.06,
        max_factor_norm: float = 6.0,
        replay_samples: int = 4,
        max_memory_size: int = 256,
        replay_seed: int = 42,
    ) -> None:
        self.net: QuadritaryNeuralNetwork = network
        self.eta_hebb: float = eta_hebb
        self.oja_lambda: float = oja_lambda
        self.eta_sup: float = eta_sup
        self.beta: float = beta
        self.eta_params: float = eta_params
        self.max_factor_norm: float = max_factor_norm
        self.replay_samples: int = replay_samples
        self.max_memory_size: int = max_memory_size
        self.memory_buffer: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._replay_gen: torch.Generator = torch.Generator(device="cpu").manual_seed(
            replay_seed
        )

    @torch.no_grad()
    def hebbian_resonance_step(
        self,
        z_n: torch.Tensor,
        z_prev: torch.Tensor,
    ) -> None:
        """
        Führt einen Oja-normierten komplexen Hebb-Schritt durch:
            Delta C_hebb = eta * ( Z_n (x) Z_{n-1}^* - lambda * |Z_n|^2 (o) C )
        Skaliert den äußeren Produktterm durch 1/N für N-invariante Spektraldynamik.
        """
        n = self.net.num_neurons
        eta_outer = self.eta_hebb / float(n)
        z_abs2 = (z_n.real * z_n.real + z_n.imag * z_n.imag).to(self.net.real_dtype)

        if self.net.mode == "dense":
            assert self.net.C is not None
            # Oja-Zerfall: C <- C - eta * lambda * |Z_n|^2 (o) C
            decay_factor = 1.0 - (self.eta_hebb * self.oja_lambda) * z_abs2
            self.net.C.mul_(decay_factor.unsqueeze(1))
            # Hebb'sches äußeres Produkt: + (eta / N) * (Z_n (x) Z_{n-1}^*)
            self.net.C.add_(torch.outer(z_n, z_prev.conj()), alpha=eta_outer)
        else:
            assert self.net.U is not None and self.net.V is not None
            U, V = self.net.U, self.net.V

            # Projektion der Rang-1-Hebb-Aktualisierung auf die Faktoren U und V:
            #   Delta U = eta_outer * Z_n (Z_{n-1}^H V) - eta_hebb * lambda * |Z_n|^2 (o) U
            #   Delta V = eta_outer * Z_{n-1} (Z_n^H U) - eta_hebb * lambda * mean(|Z_n|^2) * V
            proj_v = z_prev.conj() @ V  # Z_{n-1}^H V, Form (r,)
            proj_u = z_n.conj() @ U     # Z_n^H U, Form (r,)

            # Oja-Normierung direkt auf U und V
            decay_u = (self.eta_hebb * self.oja_lambda) * z_abs2.unsqueeze(1) * U
            decay_v = (self.eta_hebb * self.oja_lambda) * float(z_abs2.mean().item()) * V

            U.add_(torch.outer(z_n, proj_v), alpha=eta_outer)
            U.sub_(decay_u)
            V.add_(torch.outer(z_prev, proj_u), alpha=eta_outer)
            V.sub_(decay_v)
            self._stabilize_low_rank_factors()

    @torch.no_grad()
    def equilibrium_phase_nudging_step(
        self,
        z_free: torch.Tensor,
        z_target: torch.Tensor,
    ) -> Tuple[float, float]:
        """
        Führt einen überwachten Equilibrium-Phase-Nudging-Schritt durch:
            Z_clamped = normalize( Z_free + beta * Z_target )
            Delta C_sup = (eta / beta) * ( Z_clamped (x) Z_clamped^* - Z_free (x) Z_free^* )
        und aktualisiert a, b, c, d entlang mean(arg(Z_target * Z_free^*)).

        Returns:
            (mean_phase_error_rad, target_alignment_cosine)
        """
        n = self.net.num_neurons
        z_target_norm = normalize_unit_circle(z_target)
        z_clamped = normalize_unit_circle(z_free + self.beta * z_target_norm)

        # Kontrastive Gleichgewichts-Aktualisierung auf C (bzw. U, V)
        step_scale = (self.eta_sup / self.beta) / float(n)

        if self.net.mode == "dense":
            assert self.net.C is not None
            # Delta C_sup = (eta / (beta * N)) * (Z_c Z_c^H - Z_f Z_f^H)
            self.net.C.add_(torch.outer(z_clamped, z_clamped.conj()), alpha=step_scale)
            self.net.C.add_(torch.outer(z_free, z_free.conj()), alpha=-step_scale)
            # Sanfte Spektral-Regularisierung zur Erhaltung stabiler Attraktoren
            self.net.C.mul_(1.0 - 0.01 * self.eta_sup)
        else:
            assert self.net.U is not None and self.net.V is not None
            U, V = self.net.U, self.net.V

            # Projektionen für Z_clamped und Z_free auf den Rang-r-Unterraum
            proj_vc = z_clamped.conj() @ V  # Z_c^H V
            proj_vf = z_free.conj() @ V     # Z_f^H V
            proj_uc = z_clamped.conj() @ U  # Z_c^H U
            proj_uf = z_free.conj() @ U     # Z_f^H U

            U.add_(torch.outer(z_clamped, proj_vc) - torch.outer(z_free, proj_vf), alpha=step_scale)
            V.add_(torch.outer(z_clamped, proj_uc) - torch.outer(z_free, proj_uf), alpha=step_scale)
            self._stabilize_low_rank_factors()

        # Aktualisierung von a, b, c, d entlang des mittleren Phasenfehlers
        phase_diff = torch.angle(z_target_norm * z_free.conj())
        mean_phase_error = float(phase_diff.mean().item())

        # Phasenrotation der komplexen Steuerparameter (erhält |a|, |b|, |c|, |d|)
        # und richtet den internen 4-Faktoren-Operator entlang des Phasenfehlers aus.
        rot_a = torch.exp(
            torch.tensor(1j * self.eta_params * mean_phase_error, dtype=self.net.dtype, device=self.net.device)
        )
        rot_b = torch.exp(
            torch.tensor(1j * 0.50 * self.eta_params * mean_phase_error, dtype=self.net.dtype, device=self.net.device)
        )
        rot_c = torch.exp(
            torch.tensor(1j * 0.25 * self.eta_params * mean_phase_error, dtype=self.net.dtype, device=self.net.device)
        )
        rot_d = torch.exp(
            torch.tensor(1j * 0.75 * self.eta_params * mean_phase_error, dtype=self.net.dtype, device=self.net.device)
        )

        self.net.a.mul_(rot_a)
        self.net.b.mul_(rot_b)
        self.net.c.mul_(rot_c)
        self.net.d.mul_(rot_d)

        # Kosinus-Ausrichtung zwischen Z_free und Z_target in [-1, 1]
        alignment = float(torch.cos(phase_diff).mean().item())
        return mean_phase_error, alignment

    @torch.no_grad()
    def _stabilize_low_rank_factors(self) -> None:
        """
        Begrenzt spaltenweise L2-Normen von U und V vektorisiert, um unkontrolliertes
        Amplitudenwachstum über viele Epochen auszuschließen, ohne Phasen zu verändern.
        """
        assert self.net.U is not None and self.net.V is not None
        for factor in (self.net.U, self.net.V):
            col_norms = torch.sqrt(
                (factor.real.square() + factor.imag.square()).sum(dim=0, keepdim=True)
            )
            scale = torch.clamp(self.max_factor_norm / (col_norms + EPS), max=1.0)
            factor.mul_(scale)

    @torch.no_grad()
    def _store_memory_anchor(
        self,
        input_vec: torch.Tensor,
        target_vec: torch.Tensor,
    ) -> None:
        """Speichert einen (input_vec, target_vec)-Anker dedupliziert im memory_buffer."""
        z_in = normalize_unit_circle(input_vec.detach()).clone()
        z_tgt = normalize_unit_circle(target_vec.detach()).clone()
        n = float(self.net.num_neurons)

        for mem_in, mem_tgt in self.memory_buffer:
            sim_in = float((torch.vdot(mem_in, z_in).real / n).item())
            sim_tgt = float((torch.vdot(mem_tgt, z_tgt).real / n).item())
            if sim_in > 0.9995 and sim_tgt > 0.9995:
                return

        if len(self.memory_buffer) >= self.max_memory_size:
            self.memory_buffer.pop(0)
        self.memory_buffer.append((z_in, z_tgt))

    @torch.no_grad()
    def _apply_single_pair_update(
        self,
        input_vec: torch.Tensor,
        target_vec: torch.Tensor,
        steps: int,
    ) -> Tuple[float, float, float, float]:
        """Führt Hebb'sche Phasen-Resonanz + Equilibrium Phase-Nudging für ein Paar aus."""
        dyn, _ = self.net.forward(input_vec, steps=steps, return_trajectory=False)
        z_free = dyn.z_final

        # 1. Unsupervised Oja-Hebb'sche Phasen-Resonanz entlang des Attraktor-Übergangs
        self.hebbian_resonance_step(z_n=z_free, z_prev=dyn.z_prev)

        # 2. Supervised Equilibrium Phase-Nudging + Parameter-Phasenupdate (a, b, c, d)
        phase_err, alignment = self.equilibrium_phase_nudging_step(
            z_free=z_free,
            z_target=target_vec,
        )

        # 3. Hebb'sche Kopplung der Assoziation Z_in -> Z_target zur Stärkung des Attraktorbeckens
        self.hebbian_resonance_step(z_n=target_vec, z_prev=input_vec)

        kuramoto_r = float(torch.abs(z_free.mean()).item())
        return phase_err, alignment, kuramoto_r, dyn.convergence_delta_l2

    @torch.no_grad()
    def train_step(
        self,
        input_vec: torch.Tensor,
        target_vec: torch.Tensor,
        steps: int = 10,
        use_replay: bool = True,
    ) -> Tuple[float, float, float, float]:
        """
        Trainiert ein einzelnes Assoziationspaar (input_vec, target_vec) und mischt
        automatisch bis zu `replay_samples` (Standard: 4) zufällig gesampelte Anker
        aus dem internen `memory_buffer` als replay-gestützte Phasen-Updates mit ein.
        """
        phase_err, alignment, kuramoto_r, delta_l2 = self._apply_single_pair_update(
            input_vec=input_vec,
            target_vec=target_vec,
            steps=steps,
        )

        # Replay-gestützte Phasen-Updates gegen katastrophales Vergessen
        if use_replay and self.replay_samples > 0 and self.memory_buffer:
            num_replay = min(self.replay_samples, len(self.memory_buffer))
            indices = torch.randperm(
                len(self.memory_buffer), generator=self._replay_gen
            )[:num_replay].tolist()
            for idx in indices:
                mem_in, mem_tgt = self.memory_buffer[idx]
                self._apply_single_pair_update(
                    input_vec=mem_in,
                    target_vec=mem_tgt,
                    steps=steps,
                )

        # Neuen Anker im memory_buffer ablegen
        self._store_memory_anchor(input_vec=input_vec, target_vec=target_vec)
        return phase_err, alignment, kuramoto_r, delta_l2

    @torch.no_grad()
    def train_epoch(
        self,
        epoch: int,
        training_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        steps: int = 10,
    ) -> EpochMetrics:
        """
        Trainiert eine komplette Epoche über Paare (Z_input, Z_target) und registriert
        die gelernten Anker im internen memory_buffer.
        """
        abs_phase_errors: List[float] = []
        alignments: List[float] = []
        kuramotos: List[float] = []
        deltas: List[float] = []

        for z_in, z_target in training_pairs:
            phase_err, alignment, kuramoto_r, delta_l2 = self.train_step(
                input_vec=z_in,
                target_vec=z_target,
                steps=steps,
                use_replay=False,
            )
            abs_phase_errors.append(abs(phase_err))
            alignments.append(alignment)
            kuramotos.append(kuramoto_r)
            deltas.append(delta_l2)

        n_pairs = max(1, len(training_pairs))
        return EpochMetrics(
            epoch=epoch,
            mean_abs_phase_error_rad=sum(abs_phase_errors) / n_pairs,
            mean_target_alignment=sum(alignments) / n_pairs,
            mean_kuramoto_r=sum(kuramotos) / n_pairs,
            mean_convergence_delta=sum(deltas) / n_pairs,
            params_snapshot=self.net.parameter_summary(),
        )


# =============================================================================
# Komponente D: PhaseToSemanticsDecoder (Phasenraum -> Logik & Sprache)
# =============================================================================


class PhaseToSemanticsDecoder:
    """
    Dekodiert einen konvergierten komplexen Attraktorzustand Z_T in C^N auf drei Ebenen:

        1. Quadritäre Sektor-Projektion (kosinusbasierte Ähnlichkeit zu {0, pi/2, pi, 3pi/2})
           inklusive Erkennung von Koexistenz- und Spannungszuständen.
        2. Metakognitiver Kohärenz- & Spannungs-Index:
           Kuramoto-Ordnungsparameter R = |(1/N) sum Z_{T,k}| sowie
           Phasen-Entropie H_theta über 16 äquidistante Winkel-Bins.
        3. Semantische Rekonstruktion via adjungierter Projektion P^H Z_T:
           score_w = Re((P^H Z_T)_w) mit individuellem Phasenwinkel theta_w und
           quadritärer Klassifikation der Top-k resonierenden Konzepte.
    """

    def __init__(
        self,
        encoder: PromptPhaseEncoder,
        num_entropy_bins: int = 16,
        coexistence_threshold: float = 0.22,
        coexistence_ratio_threshold: float = 0.40,
    ) -> None:
        self.encoder: PromptPhaseEncoder = encoder
        self.num_entropy_bins: int = num_entropy_bins
        self.coexistence_threshold: float = coexistence_threshold
        self.coexistence_ratio_threshold: float = coexistence_ratio_threshold
        self.cardinal_angles: torch.Tensor = torch.tensor(
            CARDINAL_ANGLES_RAD,
            dtype=encoder.real_dtype,
            device=encoder.device,
        )

    @torch.no_grad()
    def decode(self, z_t: torch.Tensor, top_k: int = 5) -> DecodedState:
        """Führt alle drei Dekodierungsebenen vollständig vektorisiert aus."""
        z_unit = normalize_unit_circle(z_t)
        n = z_unit.numel()

        # Phasenwinkel in [0, 2*pi)
        angles = torch.remainder(torch.angle(z_unit), 2.0 * math.pi)

        # ------------------------------------------------------------------
        # Ebene 1: Quadritäre Sektor-Projektion (Logik-Klassifikation)
        # ------------------------------------------------------------------
        # cos(theta_k - phi_q) für alle q in {0,1,2,3} und alle k in {0..N-1}
        cos_sim = torch.cos(
            angles.unsqueeze(0) - self.cardinal_angles.unsqueeze(1)
        )  # Form: (4, N)

        nearest_sector = torch.argmax(cos_sim, dim=0)  # Form: (N,)
        sector_counts = torch.bincount(nearest_sector, minlength=4).to(
            self.encoder.real_dtype
        )
        sector_fracs = sector_counts / float(n)
        sector_cos_means = cos_sim.mean(dim=1)

        sector_percentages = {
            QUADRITARY_LABELS[q]: float(sector_fracs[q].item() * 100.0)
            for q in range(4)
        }
        sector_cosine_means = {
            QUADRITARY_LABELS[q]: float(sector_cos_means[q].item())
            for q in range(4)
        }

        # Sortierung der Sektoren nach Besetzung
        sorted_indices = torch.argsort(sector_fracs, descending=True).tolist()
        dom_idx = sorted_indices[0]
        sec_idx = sorted_indices[1]
        dom_frac = float(sector_fracs[dom_idx].item())
        sec_frac = float(sector_fracs[sec_idx].item())

        coexistence_state: Optional[str] = None
        active_strong = [q for q in sorted_indices if float(sector_fracs[q].item()) >= 0.18]
        if len(active_strong) >= 3 and dom_frac < 0.45:
            coexistence_state = (
                "Multivalente Überlagerung ("
                + " / ".join(QUADRITARY_SHORT_LABELS[q] for q in active_strong)
                + ")"
            )
        elif (
            sec_frac >= self.coexistence_threshold
            and (sec_frac / max(dom_frac, EPS)) >= self.coexistence_ratio_threshold
        ):
            pair_key = (min(dom_idx, sec_idx), max(dom_idx, sec_idx))
            coexistence_state = COEXISTENCE_DESCRIPTIONS.get(
                pair_key,
                f"Koexistenz ({QUADRITARY_SHORT_LABELS[dom_idx]} <-> {QUADRITARY_SHORT_LABELS[sec_idx]})",
            )

        # ------------------------------------------------------------------
        # Ebene 2: Metakognitiver Kohärenz- & Spannungs-Index
        # ------------------------------------------------------------------
        mean_phasor = z_unit.mean()
        kuramoto_r = float(torch.abs(mean_phasor).item())
        mean_phase_rad = float(
            torch.remainder(torch.angle(mean_phasor), 2.0 * math.pi).item()
        )
        mean_phase_deg = math.degrees(mean_phase_rad)

        # Phasen-Entropie H_theta über 16 Winkel-Bins
        bin_width = (2.0 * math.pi) / float(self.num_entropy_bins)
        bin_indices = torch.clamp(
            torch.floor(angles / bin_width).to(torch.long),
            min=0,
            max=self.num_entropy_bins - 1,
        )
        hist = torch.bincount(bin_indices, minlength=self.num_entropy_bins)
        probs = hist.to(self.encoder.real_dtype) / float(n)
        nonzero_probs = probs[probs > 0]
        entropy_bits = float(-(nonzero_probs * torch.log2(nonzero_probs)).sum().item())
        max_entropy_bits = math.log2(self.num_entropy_bins)
        entropy_norm = entropy_bits / max_entropy_bits

        # Spannungs-Index in [0, 1]: hoch bei niedrigem R und/oder hoher Entropie
        tension_index = 0.6 * (1.0 - kuramoto_r) + 0.4 * entropy_norm

        # ------------------------------------------------------------------
        # Ebene 3: Semantische Rekonstruktion (Adjungierte Rückprojektion P^H)
        # ------------------------------------------------------------------
        # score_w = Re((P^H Z_T)_w)
        complex_proj = torch.mv(self.encoder.P.conj().T, z_unit)  # Form: (D_vocab,)
        scores = complex_proj.real
        norm_resonance = scores / (self.encoder.column_l1_norms + EPS)

        # Individueller realisierter Phasenwinkel je Konzept im Attraktor Z_T:
        # theta_w_hat = (theta_canonical_w + arg((P^H Z_T)_w)) mod 2*pi
        realized_phases = torch.remainder(
            self.encoder.token_angles + torch.angle(complex_proj),
            2.0 * math.pi,
        )

        k = min(top_k, self.encoder.vocab_size)
        top_vals, top_idxs = torch.topk(scores, k=k, largest=True)

        top_concepts: List[DecodedConcept] = []
        for score_t, idx_t in zip(top_vals.tolist(), top_idxs.tolist()):
            theta_w = float(realized_phases[idx_t].item())
            q_idx, q_short, q_label = classify_angle_quadritary(theta_w)
            top_concepts.append(
                DecodedConcept(
                    token=self.encoder.tokens[idx_t],
                    score=float(score_t),
                    normalized_resonance=float(norm_resonance[idx_t].item()),
                    phase_rad=theta_w,
                    phase_deg=math.degrees(theta_w),
                    quadritary_index=q_idx,
                    quadritary_short=q_short,
                    quadritary_label=q_label,
                )
            )

        summary_text = self._compose_human_summary(
            dominant_label=QUADRITARY_LABELS[dom_idx],
            coexistence_state=coexistence_state,
            kuramoto_r=kuramoto_r,
            entropy_bits=entropy_bits,
            tension_index=tension_index,
            top_concepts=top_concepts,
        )

        return DecodedState(
            sector_percentages=sector_percentages,
            sector_cosine_means=sector_cosine_means,
            dominant_sector_index=dom_idx,
            dominant_sector_label=QUADRITARY_LABELS[dom_idx],
            coexistence_state=coexistence_state,
            kuramoto_r=kuramoto_r,
            mean_phase_rad=mean_phase_rad,
            mean_phase_deg=mean_phase_deg,
            phase_entropy_bits=entropy_bits,
            phase_entropy_normalized=entropy_norm,
            tension_index=tension_index,
            phase_histogram_16=hist.tolist(),
            top_concepts=top_concepts,
            summary_text=summary_text,
        )

    @staticmethod
    def _compose_human_summary(
        dominant_label: str,
        coexistence_state: Optional[str],
        kuramoto_r: float,
        entropy_bits: float,
        tension_index: float,
        top_concepts: Sequence[DecodedConcept],
    ) -> str:
        """Synthetisiert eine menschenlesbare, logisch-semantische Antwort."""
        if kuramoto_r >= 0.70:
            coherence_desc = "eindeutig konvergierter, hochkohärenter Attraktor"
        elif kuramoto_r >= 0.40:
            coherence_desc = "differenzierter, teilkohärenter Resonanzzustand"
        else:
            coherence_desc = "parakonsistente Überlagerung mit hoher logischer Spannung"

        concept_str = ", ".join(
            f"'{c.token}' ({c.quadritary_short}, {c.phase_deg:.1f}°)"
            for c in top_concepts[:3]
        )

        lines = [
            f"Systemurteil: {dominant_label} ({coherence_desc}; R={kuramoto_r:.3f}, H_theta={entropy_bits:.2f} Bit, Spannung={tension_index:.3f})."
        ]
        if coexistence_state:
            lines.append(f"Koexistenz-Befund: {coexistence_state}.")
        lines.append(f"Leitkonzepte im Attraktor: {concept_str}.")
        return " ".join(lines)


# =============================================================================
# Demo-Vokabular, Trainings-Assoziationen & Telemetrie-Ausgabe
# =============================================================================


def build_demo_vocabulary() -> Dict[str, float]:
    """
    Definiert ein semantisches Vokabular über alle vier quadritären Hauptachsen
    inklusive kontinuierlicher Zwischenwinkel für semantische Nuancen.
    """
    deg = math.radians
    return {
        # --- Achse 0° (Affirmativ / Ja, Z = +1) ---
        "ja": deg(0.0),
        "wahrheit": deg(4.0),
        "zustimmung": deg(8.0),
        "harmonie": deg(12.0),
        "klarheit": deg(354.0),
        "gewissheit": deg(358.0),
        "aufbau": deg(16.0),
        "ordnung": deg(348.0),
        # --- Achse 90° (Negation / Nein, Z = +i) ---
        "nein": deg(90.0),
        "widerspruch": deg(95.0),
        "ablehnung": deg(85.0),
        "falschheit": deg(100.0),
        "grenze": deg(80.0),
        "abbruch": deg(104.0),
        "zweifel": deg(112.0),
        "kritik": deg(76.0),
        # --- Achse 180° (Ambivalenz / Weder-Noch, Z = -1) ---
        "weder-noch": deg(180.0),
        "ambivalenz": deg(185.0),
        "schwebe": deg(175.0),
        "offenheit": deg(192.0),
        "unbestimmtheit": deg(168.0),
        "paradoxon": deg(196.0),
        "neutralität": deg(172.0),
        "leere": deg(188.0),
        # --- Achse 270° (Holistische Überlagerung / Alles-auf-einmal, Z = -i) ---
        "alles": deg(270.0),
        "synthese": deg(275.0),
        "ganzheit": deg(265.0),
        "einheit": deg(280.0),
        "kohärenz": deg(260.0),
        "resonanz": deg(286.0),
        "transzendenz": deg(254.0),
        "überlagerung": deg(272.0),
    }


def format_bar(percentage: float, width: int = 24) -> str:
    """ASCII-Fortschrittsbalken für die Sektor-Telemetrie."""
    filled = int(round((percentage / 100.0) * width))
    filled = max(0, min(width, filled))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def print_decoded_telemetry(
    title: str,
    prompt: str,
    recognized_tokens: Sequence[str],
    dyn: DynamicsResult,
    decoded: DecodedState,
) -> None:
    """Gibt strukturierte Konsolen-Telemetrie für einen kompletten QNN-Durchlauf aus."""
    sep = "=" * 78
    sub = "-" * 78
    print(f"\n{sep}")
    print(f" {title}")
    print(sep)
    print(f" Prompt             : {prompt}")
    print(f" Erkannte Konzepte  : {', '.join(recognized_tokens) if recognized_tokens else '(OOV-Phasenhash)'}")
    print(
        f" Konvergenz-Delta   : ||Z_T - Z_(T-1)||_2 = {dyn.convergence_delta_l2:.5f} "
        f"(RMS/Neuron = {dyn.convergence_delta_rms:.6f}, T = {dyn.steps})"
    )
    print(
        f" Kuramoto-Parameter : R = {decoded.kuramoto_r:.4f} | "
        f"Mittlere Phase = {decoded.mean_phase_deg:6.2f}° ({decoded.mean_phase_rad:.3f} rad)"
    )
    print(
        f" Phasen-Entropie    : H_theta = {decoded.phase_entropy_bits:.4f} / 4.0000 Bit "
        f"(normiert = {decoded.phase_entropy_normalized:.3f}) | Spannung = {decoded.tension_index:.4f}"
    )
    print(f" Dominanter Zustand : {decoded.dominant_sector_label}")
    if decoded.coexistence_state:
        print(f" Koexistenz-Zustand : {decoded.coexistence_state}")

    print(sub)
    print(" Quadritäre Sektor-Verteilung (10.000 Neuronen):")
    for label in QUADRITARY_LABELS:
        pct = decoded.sector_percentages[label]
        cos_m = decoded.sector_cosine_means[label]
        print(f"   {label:<44} {format_bar(pct)} {pct:6.2f}%  (cos={cos_m:+.3f})")

    print(sub)
    print(" Top-Resonierende Semantische Konzepte (Adjungierte Rückprojektion P^H Z_T):")
    print(f"   {'Rang':<5} {'Konzept':<16} {'Score':>9} {'Resonanz':>9} {'Phase (deg)':>12}  {'Klassifikation'}")
    for rank_i, c in enumerate(decoded.top_concepts, start=1):
        print(
            f"   {rank_i:<5} {c.token:<16} {c.score:9.3f} {c.normalized_resonance:9.4f} "
            f"{c.phase_deg:11.2f}°  {c.quadritary_short} ({c.quadritary_label})"
        )

    print(sub)
    print(f" Antwort: {decoded.summary_text}")
    print(sep)


def main() -> None:
    """
    End-to-End-Demonstration des Quadritären Neuronalen Netzwerks (10.000 Neuronen):
      1. Aufbau des 4-Achsen-Vokabulars & deterministischer Phasen-Encoder
      2. Initialisierung des QNN (konfigurierbar: low_rank / dense, complex64 / complex128)
      3. Training über 10 Epochen auf logische Assoziationen (Hebb + Equilibrium Phase-Nudging)
      4. Vollständiger Inferenzzyklus (Encode -> Iterate -> Decode) für zwei Test-Prompts
    """
    parser = argparse.ArgumentParser(
        description="Quadritäres Neuronales Netzwerk (QNN) — 10.000 Neuronen End-to-End"
    )
    parser.add_argument(
        "--mode",
        choices=("low_rank", "dense"),
        default="low_rank",
        help="Kopplungsmodus: 'low_rank' (U V^H, r=128) oder 'dense' (10000x10000).",
    )
    parser.add_argument(
        "--dtype",
        choices=("complex64", "complex128"),
        default="complex64",
        help="Komplexer Zahlentyp.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Anzahl der Trainings-Epochen (Standard: 10).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=12,
        help="Anzahl diskreter Zeitschritte T pro Vorwärtsdurchlauf (Standard: 12).",
    )
    args = parser.parse_args()

    device = get_device()
    dtype = torch.complex64 if args.dtype == "complex64" else torch.complex128
    num_neurons = 10_000

    print("=" * 78)
    print(" QUADRITÄRES NEURONALES NETZWERK (QNN) — END-TO-END-SYSTEM")
    print("=" * 78)
    print(
        f" Gerät: {device} | Datentyp: {dtype} | Neuronen: {num_neurons:,} | "
        f"Kopplung: {args.mode}" + (f" (r=128)" if args.mode == "low_rank" else " (10000x10000)")
    )

    t0 = time.perf_counter()

    # 1. Vokabular & Encoder (Komponente A)
    vocab = build_demo_vocabulary()
    encoder = PromptPhaseEncoder(
        vocab_angles=vocab,
        num_neurons=num_neurons,
        dtype=dtype,
        device=device,
        seed=42,
    )

    # 2. Quadritäres Neuronales Netzwerk (Komponente B)
    qnn = QuadritaryNeuralNetwork(
        num_neurons=num_neurons,
        mode=args.mode,
        rank=128,
        dtype=dtype,
        device=device,
        seed=1337,
    )
    qnn.seed_subspace(encoder.P, scale=5.5)

    # 3. Trainer (Komponente C) & Decoder (Komponente D)
    trainer = PhaseResonanceTrainer(
        network=qnn,
        eta_hebb=0.025,
        oja_lambda=0.05,
        eta_sup=0.22,
        beta=0.35,
        eta_params=0.015,
        max_factor_norm=6.0,
    )
    decoder = PhaseToSemanticsDecoder(encoder=encoder, num_entropy_bins=16)

    # 4. Logische Trainings-Assoziationen (symmetrisch über alle 4 quadritären Achsen)
    association_specs: List[Tuple[str, str]] = [
        # Achse 0° — Affirmation -> Harmonie & Klarheit
        ("ja wahrheit klarheit", "harmonie gewissheit wahrheit"),
        ("zustimmung aufbau ordnung", "harmonie ordnung ja"),
        # Achse 90° — Negation -> Kritik & Grenze
        ("nein widerspruch falschheit", "kritik ablehnung widerspruch"),
        ("abbruch zweifel grenze", "nein kritik grenze"),
        # Achse 180° — Ambivalenz -> Schwebe & Offenheit
        ("weder-noch ambivalenz paradoxon", "schwebe offenheit ambivalenz"),
        ("unbestimmtheit neutralität leere", "weder-noch schwebe neutralität"),
        # Achse 270° — Holistische Überlagerung -> Kohärente Synthese & Einheit
        ("alles ganzheit transzendenz", "einheit kohärenz synthese"),
        ("überlagerung resonanz ganzheit", "synthese einheit alles"),
    ]

    training_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for src_prompt, tgt_prompt in association_specs:
        z_src, _ = encoder.encode(src_prompt)
        z_tgt, _ = encoder.encode(tgt_prompt)
        training_pairs.append((z_src, z_tgt))

    print("-" * 78)
    print(f" Training über {args.epochs} Epochen ({len(training_pairs)} logische Assoziationen, T={args.steps})...")
    print(
        f" {'Epoche':<7} {'|Phasenfehler|':>15} {'Ziel-Cos':>10} {'Kuramoto R':>11} "
        f"{'Delta ||dZ||':>13} {'arg(a)':>9}"
    )

    for epoch in range(1, args.epochs + 1):
        metrics = trainer.train_epoch(
            epoch=epoch,
            training_pairs=training_pairs,
            steps=args.steps,
        )
        arg_a_deg = math.degrees(math.atan2(metrics.params_snapshot["a"].imag, metrics.params_snapshot["a"].real))
        print(
            f" {metrics.epoch:<7} {metrics.mean_abs_phase_error_rad:11.4f} rad "
            f"{metrics.mean_target_alignment:10.4f} {metrics.mean_kuramoto_r:11.4f} "
            f"{metrics.mean_convergence_delta:13.4f} {arg_a_deg:8.2f}°"
        )

    final_params = qnn.parameter_summary()
    print("-" * 78)
    print(" Konvergierte komplexe Steuerparameter:")
    for name, val in final_params.items():
        mag = abs(val)
        ang = math.degrees(math.atan2(val.imag, val.real))
        print(f"   {name} = {val.real:+.4f} {val.imag:+.4f}j   (|{name}|={mag:.4f}, arg={ang:+.2f}°)")

    # 5. Zwei Test-Prompts durch den vollständigen Zyklus: Encode -> Iterate -> Decode
    test_prompts: List[Tuple[str, str]] = [
        (
            "TEST-PROMPT 1 — Affirmativ-Kohärente Assoziation (Eindeutiges Urteil)",
            "ja wahrheit klarheit und aufbau",
        ),
        (
            "TEST-PROMPT 2 — Dialektische Spannung (Koexistenz von Ja & Nein)",
            "ja wahrheit aber auch nein widerspruch zweifel",
        ),
    ]

    for title, prompt in test_prompts:
        z_0, recognized = encoder.encode(prompt)
        dyn_result, _ = qnn.forward(z_0, steps=args.steps, return_trajectory=False)
        decoded_state = decoder.decode(dyn_result.z_final, top_k=6)
        print_decoded_telemetry(
            title=title,
            prompt=prompt,
            recognized_tokens=recognized,
            dyn=dyn_result,
            decoded=decoded_state,
        )

    elapsed = time.perf_counter() - t0
    print(f"\nGesamtlaufzeit: {elapsed:.2f} s\n")


if __name__ == "__main__":
    main()
