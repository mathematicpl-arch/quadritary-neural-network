#!/usr/bin/env python3
"""
QNN Sprachdialog-, Gedächtnis- & Traum-Konsolidierungs-Server (`qnn_chat_server.py`).

Vollständig eigenständige FastAPI-Web-Applikation inklusive integriertem Dark-Mode
Split-Screen-Frontend auf Basis der kalibrierten `qnn_end_to_end.py`
(N = 10.000 Neuronen, 100.000.000 effektive Synapsen, mode="low_rank", r = 128,
kalibriertes b = 0.015 - 0.005j, Replay-gestützter PhaseResonanceTrainer).

Funktionen:
    - Autonome Phasendynamik: Z_init = normalize(0.45 * Z_last + 0.55 * Z_input), T = 18
    - Strikte Stoppwort-Sperre & 3-Runden-Refraktärhemmung gegen Konzepte-Schleifen
    - Natürlicher QuadritaryLanguageGenerator (2-4 klare, kontextbezogene deutsche Sätze)
    - Arbeitsgedächtnis-Intensität (Präsenz vs. Verblassung, 0-100 %) & Konzept-Balken
    - Langzeitgedächtnis-Intensität (Speicherfestigkeit, 0-100 %) & Top-8 verankerte Begriffe
    - Offline Traum-Konsolidierung (POST /api/dream): Rauschen sigma=0.22 rad, T_dream=40,
      Replay-Überführung in U, V & memory_buffer, Traum-Reflexion im Chat
    - Automatisches Speichern & Laden des kompletten Gehirns in `qnn_brain_state.pt`

Start:
    python3 qnn_chat_server.py
    # Browser: http://localhost:8000
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from qnn_end_to_end import (
    CARDINAL_ANGLES_RAD,
    EPS,
    QUADRITARY_LABELS,
    QUADRITARY_SHORT_LABELS,
    DecodedState,
    DynamicsResult,
    PhaseResonanceTrainer,
    PhaseToSemanticsDecoder,
    PromptPhaseEncoder,
    QuadritaryNeuralNetwork,
    classify_angle_quadritary,
    get_device,
    normalize_unit_circle,
)

# =============================================================================
# Konstanten, Stoppwort-Sperre & 320-Begriffe-Semantiklexikon
# =============================================================================

NUM_NEURONS: int = 10_000
EFFECTIVE_SYNAPSES: int = NUM_NEURONS * NUM_NEURONS  # 100.000.000 effektive Synapsen
RADAR_SAMPLE_COUNT: int = 500
MAX_DYNAMIC_VOCAB: int = 600
BRAIN_STATE_FILENAME: str = "qnn_brain_state.pt"
BRAIN_STATE_VERSION: str = "3.0"
DEFAULT_LMSTUDIO_BASE_URL: str = "http://127.0.0.1:1234/v1"

# Strikte deutsche Funktions- und Füllwort-Sperre (OOV-Lernen & Konzeptauswahl)
GERMAN_STOPWORDS: frozenset[str] = frozenset(
    {
        # Explizit geforderte Funktions- & Füllwörter
        "du", "bist", "hast", "kannst", "dazu", "gerade", "wo", "was", "wie", "ist",
        "ein", "der", "die", "das", "und", "aber", "also", "ich", "mir", "mal", "noch",
        # Artikel, Pronomen, Präpositionen, Konjunktionen, Hilfsverben, Füllwörter
        "den", "dem", "des", "eine", "einer", "einem", "einen", "eines", "oder", "doch",
        "denn", "weil", "dass", "wenn", "als", "wer", "wann", "warum", "wieso", "weshalb",
        "sind", "war", "waren", "sein", "bin", "hat", "haben", "hatte", "hatten", "wird",
        "werden", "wurde", "wurden", "kann", "können", "konnte", "muss", "müssen", "musste",
        "soll", "sollen", "sollte", "will", "wollen", "wollte", "darf", "dürfen", "mag",
        "er", "sie", "es", "wir", "ihr", "mich", "dich", "sich", "uns", "euch", "ihm",
        "ihn", "ihnen", "mein", "dein", "unser", "euer", "meine", "deine", "seine", "ihre",
        "unsere", "eure", "meinen", "deinen", "seinen", "ihren", "dies", "diese", "dieser",
        "dieses", "diesem", "diesen", "jeder", "jede", "jedes", "jedem", "jeden", "hier",
        "dort", "dann", "nun", "jetzt", "schon", "nur", "auch", "sehr", "mehr", "etwa",
        "man", "mit", "von", "vom", "zu", "zum", "zur", "in", "im", "ins", "an", "am",
        "ans", "auf", "für", "aus", "bei", "beim", "nach", "vor", "über", "unter", "durch",
        "ohne", "um", "seit", "bis", "so", "etwas", "bitte", "danke", "hallo", "guten",
        "tag", "gibt", "geht", "wäre", "hätte", "würde", "könnte", "überhaupt", "eigentlich",
        "eher", "wichtig", "gute", "guter", "gutes", "viel", "viele", "enthält", "klare",
        "klarer", "ernsten", "bewusste", "lebendigen", "einerseits", "andererseits", "bereits",
        "immer", "wieder", "selbst", "jedoch", "trotzdem", "deshalb", "darum", "einfach",
        "wirklich", "genau", "schaffen", "machen", "lassen", "bleiben", "stellen", "stehen",
        "sehe", "sagen", "sagst", "denkst", "meinst", "findest", "glaubst", "habe", "hab",
        "klaren", "echte", "echten", "echter", "ganz", "gar", "wohl", "eben", "halt",
        "dabei", "damit", "davon", "daran", "darauf", "darin", "darüber", "dafür", "dagegen",
        "daher", "deswegen", "tatsächlich", "irgendwie", "ziemlich", "besonders", "oft", "bleibt",
    }
)


@dataclass(frozen=True)
class LexiconEntry:
    """Semantische Metadaten eines Lexikon-Eintrags für natürliche deutsche Satzbildung."""

    token: str
    display: str
    pos: str  # "N", "V", "ADJ", "OP"
    quadrant: int


def build_extended_chat_lexicon() -> Tuple[Dict[str, float], Dict[str, LexiconEntry]]:
    """
    Kuratiertes deutsches Semantik-Lexikon mit 320 Begriffen (80 je quadritärer Achse)
    inkl. kontinuierlicher Phasenwinkel um {0°, 90°, 180°, 270°}.
    """
    raw_quadrants: Dict[int, List[Tuple[str, str]]] = {
        # Achse 0° — Affirmativ / Ja (Z = +1)
        0: [
            ("ja", "OP"), ("sicher", "ADJ"), ("richtig", "ADJ"), ("wahr", "ADJ"),
            ("eindeutig", "ADJ"), ("positiv", "ADJ"), ("klar", "ADJ"), ("stimmig", "ADJ"),
            ("Wahrheit", "N"), ("Zustimmung", "N"), ("Harmonie", "N"), ("Klarheit", "N"),
            ("Gewissheit", "N"), ("Aufbau", "N"), ("Ordnung", "N"), ("Bejahung", "N"),
            ("Vertrauen", "N"), ("Evidenz", "N"), ("Konsens", "N"), ("Logik", "N"),
            ("Stimmigkeit", "N"), ("Präzision", "N"), ("Fundament", "N"), ("Stabilität", "N"),
            ("Fortschritt", "N"), ("Sinn", "N"), ("Erkenntnis", "N"), ("Gültigkeit", "N"),
            ("Kohäsion", "N"), ("Bestätigung", "N"), ("Vernunft", "N"), ("Konstruktion", "N"),
            ("Struktur", "N"), ("Prinzip", "N"), ("Gelingen", "N"), ("Lösung", "N"),
            ("Einsicht", "N"), ("Beweis", "N"), ("Fakt", "N"), ("Realität", "N"),
            ("Existenz", "N"), ("Leben", "N"), ("Licht", "N"), ("Wahrhaftigkeit", "N"),
            ("Mut", "N"), ("Hoffnung", "N"), ("Freude", "N"), ("Orientierung", "N"),
            ("Zuversicht", "N"), ("Erfolg", "N"), ("Bedeutung", "N"), ("Verlässlichkeit", "N"),
            ("Verantwortung", "N"), ("Kraft", "N"), ("Überzeugung", "N"), ("Richtung", "N"),
            ("Zusammenhalt", "N"), ("Ergebnis", "N"), ("Begründung", "N"), ("Sicherheit", "N"),
            ("bestätigen", "V"), ("aufbauen", "V"), ("gelingen", "V"), ("vertrauen", "V"),
            ("klären", "V"), ("beweisen", "V"), ("stärken", "V"), ("erkennen", "V"),
            ("verstehen", "V"), ("bejahen", "V"), ("tragen", "V"), ("fördern", "V"),
            ("zuversichtlich", "ADJ"), ("verlässlich", "ADJ"), ("konstruktiv", "ADJ"),
            ("plausibel", "ADJ"), ("tragfähig", "ADJ"), ("überzeugend", "ADJ"),
            ("zielgerichtet", "ADJ"), ("konkret", "ADJ"),
        ],
        # Achse 90° — Negation / Nein (Z = +i)
        1: [
            ("nein", "OP"), ("nicht", "OP"), ("keinesfalls", "OP"), ("niemals", "OP"),
            ("falsch", "ADJ"), ("unwahr", "ADJ"), ("unmöglich", "ADJ"), ("kritisch", "ADJ"),
            ("Widerspruch", "N"), ("Ablehnung", "N"), ("Falschheit", "N"), ("Grenze", "N"),
            ("Abbruch", "N"), ("Zweifel", "N"), ("Kritik", "N"), ("Negation", "N"),
            ("Einwand", "N"), ("Widerlegung", "N"), ("Fehler", "N"), ("Irrtum", "N"),
            ("Konflikt", "N"), ("Bruch", "N"), ("Skepsis", "N"), ("Verneinung", "N"),
            ("Blockade", "N"), ("Störung", "N"), ("Antithese", "N"), ("Opposition", "N"),
            ("Distanz", "N"), ("Trennlinie", "N"), ("Verbot", "N"), ("Mangel", "N"),
            ("Defizit", "N"), ("Widerstand", "N"), ("Risiko", "N"), ("Gefahr", "N"),
            ("Krise", "N"), ("Verlust", "N"), ("Zerfall", "N"), ("Grenzwert", "N"),
            ("Abweichung", "N"), ("Kontrast", "N"), ("Schatten", "N"), ("Hürde", "N"),
            ("Problem", "N"), ("Fehlschluss", "N"), ("Täuschung", "N"), ("Illusion", "N"),
            ("Druck", "N"), ("Angst", "N"), ("Misstrauen", "N"), ("Scheitern", "N"),
            ("Ausnahme", "N"), ("Reibung", "N"), ("Spaltung", "N"), ("Knappheit", "N"),
            ("Veto", "N"), ("Abbau", "N"), ("Korrektur", "N"), ("Gegenbeispiel", "N"),
            ("widersprechen", "V"), ("ablehnen", "V"), ("bezweifeln", "V"), ("hinterfragen", "V"),
            ("widerlegen", "V"), ("begrenzen", "V"), ("abgrenzen", "V"), ("warnen", "V"),
            ("korrigieren", "V"), ("trennen", "V"), ("prüfen", "V"), ("verweigern", "V"),
            ("fragil", "ADJ"), ("problematisch", "ADJ"), ("widersprüchlich", "ADJ"),
            ("riskant", "ADJ"), ("streng", "ADJ"), ("skeptisch", "ADJ"),
            ("begrenzt", "ADJ"), ("unhaltbar", "ADJ"),
        ],
        # Achse 180° — Ambivalenz / Weder-Noch (Z = -1)
        2: [
            ("weder-noch", "OP"), ("vielleicht", "OP"), ("offen", "ADJ"), ("dazwischen", "OP"),
            ("ungewiss", "ADJ"), ("mehrdeutig", "ADJ"), ("neutral", "ADJ"), ("relativ", "ADJ"),
            ("Ambivalenz", "N"), ("Schwebe", "N"), ("Offenheit", "N"), ("Unbestimmtheit", "N"),
            ("Paradoxon", "N"), ("Neutralität", "N"), ("Leere", "N"), ("Unsicherheit", "N"),
            ("Möglichkeit", "N"), ("Übergang", "N"), ("Frage", "N"), ("Rätsel", "N"),
            ("Mehrdeutigkeit", "N"), ("Ungewissheit", "N"), ("Dilemma", "N"), ("Spannung", "N"),
            ("Gleichgewicht", "N"), ("Stille", "N"), ("Pause", "N"), ("Reflexion", "N"),
            ("Abwägung", "N"), ("Hypothese", "N"), ("Spekulation", "N"), ("Kontingenz", "N"),
            ("Relativität", "N"), ("Perspektive", "N"), ("Nuance", "N"), ("Grauzone", "N"),
            ("Beobachtung", "N"), ("Enthaltung", "N"), ("Distanzierung", "N"), ("Epoché", "N"),
            ("Aporie", "N"), ("Schwelle", "N"), ("Liminalität", "N"), ("Potenzial", "N"),
            ("Latenz", "N"), ("Gedanke", "N"), ("Suche", "N"), ("Deutung", "N"),
            ("Blickwinkel", "N"), ("Kontext", "N"), ("Spielraum", "N"), ("Zögern", "N"),
            ("Wahl", "N"), ("Entscheidung", "N"), ("Ruhe", "N"), ("Geduld", "N"),
            ("Neugier", "N"), ("Ausblick", "N"), ("Wahrscheinlichkeit", "N"), ("Zwischenraum", "N"),
            ("abwägen", "V"), ("schweben", "V"), ("reflektieren", "V"), ("fragen", "V"),
            ("beobachten", "V"), ("suchen", "V"), ("deuten", "V"), ("vermuten", "V"),
            ("zögern", "V"), ("offenhalten", "V"), ("vergleichen", "V"), ("erkunden", "V"),
            ("ambivalent", "ADJ"), ("vorläufig", "ADJ"), ("feinsinnig", "ADJ"),
            ("abwägend", "ADJ"), ("kontextabhängig", "ADJ"), ("behutsam", "ADJ"),
            ("vielschichtig", "ADJ"), ("unentschieden", "ADJ"),
        ],
        # Achse 270° — Holistische Überlagerung / Alles-auf-einmal (Z = -i)
        3: [
            ("alles", "OP"), ("sowohl-als-auch", "OP"), ("sowohl", "OP"), ("zugleich", "OP"),
            ("gemeinsam", "ADJ"), ("umfassend", "ADJ"), ("holistisch", "ADJ"), ("ganzheitlich", "ADJ"),
            ("Synthese", "N"), ("Ganzheit", "N"), ("Einheit", "N"), ("Kohärenz", "N"),
            ("Resonanz", "N"), ("Transzendenz", "N"), ("Überlagerung", "N"), ("System", "N"),
            ("Emergenz", "N"), ("Integration", "N"), ("Verbindung", "N"), ("Kosmos", "N"),
            ("Dialektik", "N"), ("Komplexität", "N"), ("Vernetzung", "N"), ("Synergie", "N"),
            ("Wechselwirkung", "N"), ("Dynamik", "N"), ("Fluss", "N"), ("Totalität", "N"),
            ("Universum", "N"), ("Bewusstsein", "N"), ("Metakognition", "N"), ("Selbstreferenz", "N"),
            ("Zirkularität", "N"), ("Rückkopplung", "N"), ("Attraktor", "N"), ("Phasenraum", "N"),
            ("Feld", "N"), ("Spektrum", "N"), ("Symphonie", "N"), ("Balance", "N"),
            ("Transformation", "N"), ("Evolution", "N"), ("Schöpfung", "N"), ("Mensch", "N"),
            ("Welt", "N"), ("Zeit", "N"), ("Sprache", "N"), ("Dialog", "N"),
            ("Freiheit", "N"), ("Zukunft", "N"), ("Wandel", "N"), ("Gefühl", "N"),
            ("Kreativität", "N"), ("Gemeinschaft", "N"), ("Zusammenhang", "N"), ("Horizont", "N"),
            ("Beziehung", "N"), ("Alltag", "N"), ("Erfahrung", "N"), ("Weisheit", "N"),
            ("verbinden", "V"), ("integrieren", "V"), ("vereinen", "V"), ("wandeln", "V"),
            ("entstehen", "V"), ("wachsen", "V"), ("schwingen", "V"), ("entdecken", "V"),
            ("gestalten", "V"), ("erleben", "V"), ("zusammendenken", "V"), ("entfalten", "V"),
            ("systemisch", "ADJ"), ("lebendig", "ADJ"), ("vernetzt", "ADJ"),
            ("integrativ", "ADJ"), ("dynamisch", "ADJ"), ("emergent", "ADJ"),
            ("schöpferisch", "ADJ"), ("übergreifend", "ADJ"),
        ],
    }

    vocab: Dict[str, float] = {}
    meta: Dict[str, LexiconEntry] = {}

    for q_idx, entries in raw_quadrants.items():
        base_deg = math.degrees(CARDINAL_ANGLES_RAD[q_idx])
        count = len(entries)
        for i, (display, pos) in enumerate(entries):
            tok = display.lower().strip()
            if tok in vocab or tok in GERMAN_STOPWORDS:
                continue
            # Symmetrisch alternierende Nuancen in [-18°, +18°] direkt um die Hauptachse
            if i == 0:
                offset_deg = 0.0
            else:
                step_rank = (i + 1) // 2
                sign = 1.0 if (i % 2 == 1) else -1.0
                offset_deg = sign * (step_rank / float(max(1, (count + 1) // 2))) * 18.0
            vocab[tok] = math.radians((base_deg + offset_deg) % 360.0)
            meta[tok] = LexiconEntry(token=tok, display=display, pos=pos, quadrant=q_idx)

    return vocab, meta


STARTUP_ASSOCIATIONS: List[Tuple[str, str]] = [
    # Achse 0° — Affirmation
    ("ja wahrheit klarheit evidenz", "harmonie gewissheit konsens wahrheit"),
    ("zustimmung aufbau ordnung logik", "stimmigkeit lösung einsicht vertrauen"),
    ("mut hoffnung zuversicht kraft", "gelingen orientierung sinn erfolg"),
    # Achse 90° — Negation
    ("nein widerspruch falschheit einwand", "kritik ablehnung widerlegung widerspruch"),
    ("abbruch zweifel grenze skepsis", "nein kritik konflikt grenze"),
    ("fehler irrtum risiko krise", "korrektur prüfung warnen gegenbeispiel"),
    # Achse 180° — Ambivalenz
    ("weder-noch ambivalenz paradoxon aporie", "schwebe offenheit reflexion ambivalenz"),
    ("unbestimmtheit neutralität leere dilemma", "weder-noch abwägung kontingenz schwebe"),
    ("frage rätsel perspektive spielraum", "deutung suche beobachtung zwischenraum"),
    # Achse 270° — Holistische Überlagerung
    ("alles ganzheit transzendenz emergenz", "einheit kohärenz synthese ganzheit"),
    ("überlagerung resonanz system dialektik", "synthese integration bewusstsein zusammenhang"),
    ("mensch welt sprache dialog freiheit", "beziehung erfahrung wandel weisheit"),
]


# =============================================================================
# Natürlicher QuadritaryLanguageGenerator (2-4 Sätze, 3-Runden-Refraktärhemmung)
# =============================================================================


class QuadritaryLanguageGenerator:
    """
    Autoregressive Sprach-Engine direkt aus den 10.000 QNN-Neuronen:
      - 3-Runden-Refraktärhemmung auf kürzlich genutzte Top-Konzepte (verhindert Endlosschleifen)
      - Strikte Stoppwort-Sperre bei der Konzeptauswahl
      - Phasen-Refraktärhemmung innerhalb jedes Zuges: Z <- normalize(Z - alpha * P_w^eff)
      - Klare, schablonenfreie 2 bis 4 deutsche Sätze passend zu Fragetyp & Phasenzustand
    """

    QUESTION_PREFIXES: Tuple[str, ...] = (
        "was", "warum", "wieso", "weshalb", "wie", "wer", "wo", "wann", "welch",
        "ob", "ist", "sind", "kann", "kannst", "glaubst", "denkst", "meinst", "stimmt",
    )
    IMPERATIVE_MARKERS: Tuple[str, ...] = (
        "erkläre", "erklär", "zeige", "zeig", "hilf", "sag", "sage", "prüfe", "prüf",
        "vergleiche", "entwickle", "bewerte", "analysiere", "beschreibe", "nenne",
        "überlege", "denke", "fasse", "gib", "mach", "entscheide",
    )

    def __init__(
        self,
        encoder: PromptPhaseEncoder,
        qnn: QuadritaryNeuralNetwork,
        lexicon_meta: Dict[str, LexiconEntry],
        refractory_alpha: float = 0.68,
        relax_steps: int = 2,
    ) -> None:
        self.encoder = encoder
        self.qnn = qnn
        self.lexicon_meta = lexicon_meta
        self.refractory_alpha = refractory_alpha
        self.relax_steps = relax_steps
        # 3-Runden-Refraktärspeicher zuletzt genutzter Konzepte
        self.recent_turns: Deque[List[str]] = deque(maxlen=3)

    def clear_history(self) -> None:
        self.recent_turns.clear()

    def _recent_penalties(self) -> Dict[str, float]:
        """Berechnet abgestufte Dämpfung für Konzepte der letzten 3 Gesprächsrunden."""
        penalties: Dict[str, float] = {}
        weights = (0.10, 0.18, 0.28)  # älteste -> jüngste Runde
        turns_list = list(self.recent_turns)
        offset = len(weights) - len(turns_list)
        for i, toks in enumerate(turns_list):
            w = weights[offset + i]
            for tok in toks:
                penalties[tok] = max(penalties.get(tok, 0.0), w)
        return penalties

    @staticmethod
    def _detect_intent(user_message: str, z_msg: torch.Tensor) -> str:
        lower = user_message.strip().lower()
        words = re.findall(r"[a-zA-ZäöüÄÖÜß]+(?:-[a-zA-ZäöüÄÖÜß]+)*", lower)
        first = words[0] if words else ""

        if "?" in user_message or any(first.startswith(p) for p in QuadritaryLanguageGenerator.QUESTION_PREFIXES):
            return "question"
        if any(w in QuadritaryLanguageGenerator.IMPERATIVE_MARKERS for w in words[:4]):
            return "imperative"

        mean_phasor = normalize_unit_circle(z_msg).mean()
        in_angle = float(torch.remainder(torch.angle(mean_phasor), 2.0 * math.pi).item())
        in_quad, _, _ = classify_angle_quadritary(in_angle)

        if in_quad == 1:
            return "contradiction"
        if in_quad == 0 and float(torch.abs(mean_phasor).item()) >= 0.42:
            return "affirmation"
        return "reflection"

    def _extract_user_keywords(self, user_message: str, max_kw: int = 2) -> List[str]:
        raw = re.findall(r"[a-zA-ZäöüÄÖÜß]+(?:-[a-zA-ZäöüÄÖÜß]+)*", user_message)
        nouns: List[str] = []
        others: List[str] = []
        seen = set()

        for pos_idx, word in enumerate(raw):
            low = word.lower()
            if len(low) < 4 or low in GERMAN_STOPWORDS or low in seen:
                continue
            if low in ("weder-noch", "sowohl-als-auch", "vielleicht", "nicht", "alles", "nein"):
                continue
            seen.add(low)
            entry = self.lexicon_meta.get(low)
            if entry is not None:
                if entry.pos == "N":
                    nouns.append(entry.display)
                elif entry.pos == "ADJ":
                    others.append(entry.display)
            elif pos_idx > 0 and word[0].isupper():
                nouns.append(word)
            elif len(low) >= 6:
                others.append(word)

        return (nouns + others)[:max_kw]

    def _entry_for(self, token: str) -> LexiconEntry:
        low = token.lower()
        if low in self.lexicon_meta:
            return self.lexicon_meta[low]
        return LexiconEntry(token=low, display=token.capitalize(), pos="N", quadrant=3)

    @torch.no_grad()
    def extract_focus_trajectory(
        self,
        z_t: torch.Tensor,
        z_prev: torch.Tensor,
        num_steps: int = 4,
        apply_recent_refractory: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Autoregressive Phasen-Trajektorie mit Phasen-Refraktärhemmung, Stoppwort-Sperre
        und 3-Runden-Dämpfung gegen Wiederholungsschleifen.
        """
        z_focus = normalize_unit_circle(z_t.clone())
        z_hist = z_prev.clone()
        chosen_indices: set[int] = set()
        trajectory: List[Dict[str, Any]] = []

        p_mat = self.encoder.P
        col_l1 = self.encoder.column_l1_norms
        token_angles = self.encoder.token_angles
        recent_pen = self._recent_penalties() if apply_recent_refractory else {}

        # Wortarten-Gewichtung + Stoppwort-Sperre + 3-Runden-Refraktärstrafe
        token_bias = torch.zeros(
            self.encoder.vocab_size, dtype=self.encoder.real_dtype, device=self.encoder.device
        )
        for idx, tok in enumerate(self.encoder.tokens):
            if tok in GERMAN_STOPWORDS or len(tok) < 3:
                token_bias[idx] = -1e6
                continue
            entry = self.lexicon_meta.get(tok)
            base = 0.08 if (entry and entry.pos == "N") else 0.02 if (entry and entry.pos in ("V", "ADJ")) else -0.09
            base -= recent_pen.get(tok, 0.0)
            token_bias[idx] = base

        for step_idx in range(num_steps):
            complex_proj = (z_focus.conj() @ p_mat).conj()  # P^H Z_focus
            raw_scores = complex_proj.real
            norm_res = raw_scores / (col_l1 + EPS)
            selection_scores = norm_res + token_bias

            for prev_idx in chosen_indices:
                selection_scores[prev_idx] = -1e9

            best_idx = int(torch.argmax(selection_scores).item())
            chosen_indices.add(best_idx)

            tok = self.encoder.tokens[best_idx]
            entry = self._entry_for(tok)
            realized_rad = float(
                torch.remainder(
                    token_angles[best_idx] + torch.angle(complex_proj[best_idx]),
                    2.0 * math.pi,
                ).item()
            )
            q_idx, q_short, _ = classify_angle_quadritary(realized_rad)
            kuramoto_step = float(torch.abs(z_focus.mean()).item())

            trajectory.append(
                {
                    "step": step_idx + 1,
                    "token": tok,
                    "display": entry.display,
                    "pos": entry.pos,
                    "score": round(float(raw_scores[best_idx].item()), 3),
                    "resonance": round(float(norm_res[best_idx].item()), 4),
                    "phase_deg": round(math.degrees(realized_rad), 1),
                    "quadritary_index": q_idx,
                    "quadritary_short": q_short,
                    "kuramoto_r": round(kuramoto_step, 4),
                }
            )

            # Phasen-Refraktärhemmung innerhalb des Gedankengangs
            p_col = p_mat[:, best_idx]
            p_eff = p_col / (torch.abs(p_col).max() + EPS)
            z_inhibited = normalize_unit_circle(z_focus - self.refractory_alpha * p_eff)

            z_curr = z_inhibited
            for _ in range(self.relax_steps):
                z_next = self.qnn.step(z_curr, z_hist)
                z_hist = z_curr
                z_curr = z_next
            z_focus = z_curr

        return trajectory

    @staticmethod
    def _fmt(item: Dict[str, Any], case: str = "nom") -> str:
        disp = item["display"]
        pos = item["pos"]
        if pos == "N":
            return disp
        if pos == "V":
            return f"dem {disp.capitalize()}" if case == "dat" else f"das {disp.capitalize()}"
        if pos == "ADJ":
            return f"einer {disp}en Haltung" if case == "dat" else f"eine {disp}e Haltung"
        return f"„{disp}“"

    @staticmethod
    def _pick(variants: Sequence[str], seed_int: int) -> str:
        return variants[seed_int % len(variants)]

    def generate(
        self,
        user_message: str,
        z_msg: torch.Tensor,
        dyn: DynamicsResult,
        decoded: DecodedState,
        ingested_oov: Sequence[str],
        turn_count: int,
        phase_shift_deg: Optional[float],
    ) -> Dict[str, Any]:
        """Erzeugt 2 bis 4 klare, direkt auf Fragetyp und Phasenzustand abgestimmte Sätze."""
        intent = self._detect_intent(user_message, z_msg)
        keywords = self._extract_user_keywords(user_message, max_kw=2)
        num_steps = 4 if (decoded.coexistence_state or decoded.phase_entropy_bits >= 3.10) else 3
        trajectory = self.extract_focus_trajectory(
            dyn.z_final, dyn.z_prev, num_steps=num_steps, apply_recent_refractory=True
        )

        # Für 3-Runden-Refraktärhemmung merken
        self.recent_turns.append([item["token"] for item in trajectory])

        dom_idx = decoded.dominant_sector_index
        coex = decoded.coexistence_state
        r_val = decoded.kuramoto_r
        theta_deg = decoded.mean_phase_deg

        if coex and ("Dialektische Spannung" in coex or "Polarität" in coex):
            badge_label, badge_key = "Dialektische Spannung", "dialectic"
        else:
            badge_label, badge_key = {
                0: ("Affirmativ", "ja"),
                1: ("Negation", "nein"),
                2: ("Weder-Noch", "ambiv"),
                3: ("Alles-auf-einmal", "holo"),
            }[dom_idx]

        seed_i = int(abs(theta_deg * 19.0 + r_val * 991.0 + turn_count * 37.0))

        topic = (
            f"{keywords[0]} und {keywords[1]}"
            if len(keywords) >= 2
            else keywords[0]
            if len(keywords) == 1
            else self._fmt(trajectory[0], "dat")
        )

        c1_nom, c1_dat = self._fmt(trajectory[0], "nom"), self._fmt(trajectory[0], "dat")
        t2 = trajectory[1] if len(trajectory) > 1 else trajectory[0]
        c2_nom, c2_dat = self._fmt(t2, "nom"), self._fmt(t2, "dat")
        t3 = trajectory[2] if len(trajectory) > 2 else t2
        c3_nom, c3_dat = self._fmt(t3, "nom"), self._fmt(t3, "dat")
        t_last = trajectory[-1]
        c_last_nom, c_last_dat = self._fmt(t_last, "nom"), self._fmt(t_last, "dat")

        sentences: List[str] = []

        # Satz 1: Direkte, klare Stellungnahme passend zu Intention & Logik-Sektor
        if coex:
            if intent == "question":
                s1 = self._pick(
                    [
                        f"Bei {topic} ziehe ich bewusst keine einseitige Linie, weil hier Zustimmung und Einwand gleichzeitig tragen.",
                        f"Deine Frage nach {topic} lässt sich nicht auf ein schlichtes Ja oder Nein verkürzen – beide Seiten bleiben wirksam.",
                    ],
                    seed_i,
                )
            else:
                s1 = self._pick(
                    [
                        f"In deinem Gedanken zu {topic} prallen zwei reale Kräfte aufeinander, die sich gegenseitig schärfen statt auszulöschen.",
                        f"Ich spüre bei {topic} eine klare Spannung zwischen Zustimmung und Vorbehalt.",
                    ],
                    seed_i,
                )
        elif dom_idx == 0:  # Affirmativ
            if intent == "question":
                s1 = self._pick(
                    [
                        f"Ja – bei {topic} überwiegt eine klare, belastbare Grundlage, auf der sich direkt aufbauen lässt.",
                        f"Das lässt sich für {topic} eindeutig bejahen: Die Argumente greifen stimmig ineinander.",
                    ],
                    seed_i,
                )
            elif intent == "imperative":
                s1 = self._pick(
                    [
                        f"Gern ordne ich {topic} klar ein – die Richtung trägt und lässt sich sauber begründen.",
                        f"Bei {topic} liegt der konstruktive Kern offen auf der Hand.",
                    ],
                    seed_i,
                )
            else:
                s1 = self._pick(
                    [
                        f"Da stimme ich dir bei {topic} klar zu – dieser Punkt hat Substanz.",
                        f"Ja, dein Gedanke zu {topic} wirkt in sich schlüssig und verlässlich.",
                    ],
                    seed_i,
                )
        elif dom_idx == 1:  # Negation
            if intent == "question":
                s1 = self._pick(
                    [
                        f"Nein, bei {topic} sehe ich klare Gegengründe, die eine einfache Zustimmung verhindern.",
                        f"Hier muss ich bei {topic} widersprechen – zentrale Annahmen stoßen an reale Grenzen.",
                    ],
                    seed_i,
                )
            else:
                s1 = self._pick(
                    [
                        f"Bei {topic} halte ich kritisch dagegen: Die Brüche und Risiken wiegen zu schwer.",
                        f"Deinen Einwand zu {topic} teile ich ausdrücklich – eine scharfe Abgrenzung ist hier nötig.",
                    ],
                    seed_i,
                )
        elif dom_idx == 2:  # Ambivalenz
            if intent == "question":
                s1 = self._pick(
                    [
                        f"Bei {topic} bleibt das Urteil bewusst offen – weder ein vorschnelles Ja noch ein pauschales Nein trifft den Kern.",
                        f"Ob {topic} eindeutig gekippt werden sollte, halte ich in der Schwebe, weil der Kontext den Ausschlag gibt.",
                    ],
                    seed_i,
                )
            else:
                s1 = self._pick(
                    [
                        f"Dein Gedanke zu {topic} bewegt sich genau in jener offenen Grauzone, die sorgfältiges Abwägen verlangt.",
                        f"Ich lasse {topic} bewusst unentschieden stehen, damit keine vorschnelle Festlegung wichtige Zwischentöne verdeckt.",
                    ],
                    seed_i,
                )
        else:  # Holistisch
            if intent == "question":
                s1 = self._pick(
                    [
                        f"{topic} erschließt sich erst im Zusammenspiel – die Antwort entsteht aus der Verbindung der einzelnen Ebenen.",
                        f"Ich sehe {topic} als Ganzes: Einzelne Aspekte wirken hier zusammen, statt sich auszuschließen.",
                    ],
                    seed_i,
                )
            else:
                s1 = self._pick(
                    [
                        f"Dein Impuls zu {topic} verbindet mehrere Blickwinkel zu einem lebendigen Gesamtbild.",
                        f"Ich fasse {topic} integrativ auf – gerade das Zusammenspiel macht die eigentliche Stärke aus.",
                    ],
                    seed_i,
                )
        sentences.append(s1)

        # Satz 2: Konkrete inhaltliche Verknüpfung über Fokus 1 & Fokus 2
        if coex:
            s2 = self._pick(
                [
                    f"Während {c1_nom} den einen Pol trägt, bringt {c2_nom} das nötige Gegengewicht ein.",
                    f"Zwischen {c1_dat} und {c2_dat} zeigt sich, warum beide Perspektiven im Gespräch bleiben müssen.",
                ],
                seed_i + 3,
            )
        elif dom_idx == 1:
            s2 = self._pick(
                [
                    f"Im Kern treffen hier {c1_nom} und {c2_nom} aufeinander und legen die Schwachstelle offen.",
                    f"Spätestens bei {c1_dat} zeigt sich im Zusammenspiel mit {c2_dat}, wo eine Korrektur ansetzen muss.",
                ],
                seed_i + 5,
            )
        elif dom_idx == 2:
            s2 = self._pick(
                [
                    f"Zwischen {c1_dat} und {c2_dat} entsteht ein Spielraum, der unterschiedliche Deutungen zulässt.",
                    f"Erst wenn man {c1_nom} neben {c2_nom} hält, werden die feineren Nuancen sichtbar.",
                ],
                seed_i + 7,
            )
        else:
            s2 = self._pick(
                [
                    f"Tragend sind dabei vor allem {c1_nom} und {c2_nom}, die sich unmittelbar gegenseitig stützen.",
                    f"Aus {c1_dat} erwächst direkt {c2_nom} als konkreter nächster Bezugspunkt.",
                ],
                seed_i + 11,
            )
        sentences.append(s2)

        # Satz 3: Vertiefung mit Fokus 3 (oder Kontext-Wechsel bei Gesprächsfortführung)
        if turn_count > 1 and phase_shift_deg is not None and abs(phase_shift_deg) >= 35.0:
            s3 = self._pick(
                [
                    f"Damit wechselt unser Gespräch klar die Richtung – {c3_nom} setzt jetzt den neuen Schwerpunkt.",
                    f"Gegenüber dem vorigen Gedanken lenkt {c3_nom} den Fokus auf eine ganz andere Ebene.",
                ],
                seed_i + 13,
            )
            sentences.append(s3)
        elif c3_nom != c2_nom:
            if r_val >= 0.62:
                s3 = f"Mit {c3_dat} schließt sich dieser Gedanke konsistent ab."
            else:
                s3 = f"Zugleich hält {c3_nom} noch genug Offenheit bereit, um das Thema von einer zweiten Seite zu prüfen."
            sentences.append(s3)

        # Optionaler 4. Satz: OOV-Aufnahme oder knappe dialogische Weiterführung (gesamt 2-4 Sätze)
        if ingested_oov and len(sentences) < 4:
            if len(ingested_oov) == 1:
                sentences.append(
                    f"Den Begriff „{ingested_oov[0]}“ habe ich mir neu gemerkt und mit {c_last_dat} verknüpft."
                )
            else:
                sentences.append(
                    f"Die neuen Begriffe „{ingested_oov[0]}“ und „{ingested_oov[1]}“ habe ich aufgenommen und mit {c_last_dat} verbunden."
                )
        elif intent == "question" and len(sentences) < 4:
            follow = {
                0: f"Möchtest du {c_last_nom} als Nächstes an einem konkreten Beispiel vertiefen?",
                1: f"An welcher Stelle würdest du {c_last_nom} zuerst nachschärfen?",
                2: f"Welche Gewichtung von {c_last_nom} erscheint dir für deine Situation stimmiger?",
                3: f"Welchen Teil rund um {c_last_nom} wollen wir als Nächstes stärker herausarbeiten?",
            }[dom_idx]
            sentences.append(follow)

        sentences = sentences[:4]
        return {
            "reply": " ".join(sentences),
            "intent": intent,
            "keywords": keywords,
            "badge_label": badge_label,
            "badge_key": badge_key,
            "trajectory": trajectory,
        }

    def synthesize_dream_reflection(
        self,
        dream_concepts: Sequence[Dict[str, Any]],
        dominant_label: str,
        ltm_before: float,
        ltm_after: float,
    ) -> str:
        """Formuliert eine kurze, natürliche Traum-Reflexion über die konsolidierten Konzepte."""
        names = [c["display"] for c in dream_concepts[:4]]
        if len(names) >= 3:
            chain = f"„{names[0]}“, „{names[1]}“ und „{names[2]}“"
        elif len(names) == 2:
            chain = f"„{names[0]}“ und „{names[1]}“"
        elif names:
            chain = f"„{names[0]}“"
        else:
            chain = "den aktuellen Gesprächsimpuls"

        delta_str = f"+{ltm_after - ltm_before:.1f} %" if ltm_after >= ltm_before else f"{ltm_after - ltm_before:.1f} %"
        return (
            f"In der Traum-Phase habe ich spontan {chain} miteinander verknüpft und "
            f"im Schwerpunkt „{dominant_label}“ als stabiles Muster gefestigt. "
            f"Die flüchtigen Eindrücke wurden ins Langzeitgedächtnis überführt "
            f"(Speicherfestigkeit jetzt {ltm_after:.1f} %, Veränderung {delta_str}) und dauerhaft gesichert."
        )


# =============================================================================
# Phasengesteuerter LM-Studio-Bridge-Client (Zero-Dependency via urllib)
# =============================================================================


class LMStudioBridge:
    """
    Koppelt das Quadritäre Neuronale Netzwerk (QNN) über die OpenAI-kompatible
    REST-API eines lokalen LM Studio Servers (`http://127.0.0.1:1234/v1`).

    Verantwortlichkeiten:
      - Verbindungs- & Modellprüfung gegen `<base_url>/models` (Timeout 1.5s)
      - Kognitive Zustands-Injektion des live berechneten QNN-Phasenzustands
        (Logik-Modus, Kuramoto R, Winkel theta_bar, Arbeits-/Langzeitgedächtnis,
        aktive Resonanz-Konzepte) in `<base_url>/chat/completions`
      - Traum-Synthese für `POST /api/dream`
      - Nahtloser Fallback auf den nativen `QuadritaryLanguageGenerator`, sobald
        LM Studio offline oder der Hybrid-Modus deaktiviert ist.
    """

    LOGIC_STANCE_DIRECTIVES: Dict[int, str] = {
        0: (
            "Affirmativ / Ja — Nimm eine klar bejahende, konstruktive und zustimmende "
            "Haltung ein. Bekräftige tragfähige Zusammenhänge und baue direkt auf dem Gedanken auf."
        ),
        1: (
            "Negation / Nein — Nimm eine klar kritische, widersprechende und abgrenzende "
            "Haltung ein. Benenne konkrete Einwände, Grenzen, Risiken oder Denkfehler deutlich."
        ),
        2: (
            "Ambivalent / Weder-Noch — Nimm eine bewusst abwägende, offene und unentschiedene "
            "Haltung ein. Widersetze dich vorschnellen Entweder-oder-Urteilen und zeige das Spannungsfeld."
        ),
        3: (
            "Holistisch / Alles-auf-einmal — Nimm eine ganzheitliche, integrativ-synthetisierende "
            "Haltung ein. Verbinde scheinbare Gegensätze auf einer übergeordneten Systemebene."
        ),
    }

    def __init__(
        self,
        base_url: str = DEFAULT_LMSTUDIO_BASE_URL,
        hybrid_enabled: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.base_url: str = self._normalize_url(base_url)
        self.hybrid_enabled: bool = hybrid_enabled
        self.connected: bool = False
        self.active_model: Optional[str] = None
        self.available_models: List[str] = []
        self.last_error: Optional[str] = None
        self.last_checked_ts: float = 0.0

    @staticmethod
    def _normalize_url(url: str) -> str:
        clean = (url or DEFAULT_LMSTUDIO_BASE_URL).strip().rstrip("/")
        if not clean.startswith(("http://", "https://")):
            clean = "http://" + clean
        if not clean.endswith("/v1"):
            clean = clean + "/v1"
        return clean

    def set_config(
        self,
        base_url: Optional[str] = None,
        hybrid_enabled: Optional[bool] = None,
        recheck: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            if base_url is not None and base_url.strip():
                self.base_url = self._normalize_url(base_url)
            if hybrid_enabled is not None:
                self.hybrid_enabled = bool(hybrid_enabled)
        if recheck:
            return self.check_status(timeout=1.5)
        return self.get_cached_status()

    def get_cached_status(self) -> Dict[str, Any]:
        with self._lock:
            active_mode = (
                "hybrid"
                if (self.hybrid_enabled and self.connected and self.active_model)
                else "native"
            )
            return {
                "connected": self.connected,
                "base_url": self.base_url,
                "model": self.active_model,
                "available_models": list(self.available_models),
                "hybrid_enabled": self.hybrid_enabled,
                "active_mode": active_mode,
                "error": self.last_error,
                "last_checked_ts": self.last_checked_ts,
            }

    def check_status(self, timeout: float = 1.5) -> Dict[str, Any]:
        """Prüft `<base_url>/models` mit kurzem Timeout (1.5s) und ermittelt das geladene Modell."""
        with self._lock:
            url = f"{self.base_url}/models"

        connected = False
        model_name: Optional[str] = None
        models_list: List[str] = []
        error_msg: Optional[str] = None

        try:
            req = urllib.request.Request(
                url,
                headers={"Accept": "application/json"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                payload = json.loads(raw)
                data_items = payload.get("data", []) if isinstance(payload, dict) else []
                models_list = [
                    str(item["id"])
                    for item in data_items
                    if isinstance(item, dict) and item.get("id")
                ]
                if models_list:
                    connected = True
                    model_name = models_list[0]
                else:
                    connected = False
                    error_msg = "Kein Modell in LM Studio geladen"
        except urllib.error.URLError as exc:
            error_msg = str(getattr(exc, "reason", exc))
        except TimeoutError:
            error_msg = "Zeitüberschreitung (1.5s)"
        except Exception as exc:
            error_msg = str(exc)

        with self._lock:
            self.connected = connected
            self.active_model = model_name
            self.available_models = models_list
            self.last_error = error_msg
            self.last_checked_ts = time.time()
            return self.get_cached_status()

    @staticmethod
    def _clean_llm_output(text: str) -> str:
        """Entfernt optionale Denk-Blöcke (<think>, <thought>, <|channel>thought...<channel|>) und bereinigt Whitespace."""
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(
            r"<\|channel>\s*thought.*?<channel\|>", "", cleaned, flags=re.DOTALL | re.IGNORECASE
        )
        return cleaned.strip()

    def build_chat_system_prompt(
        self,
        decoded: DecodedState,
        state_payload: Dict[str, Any],
        trajectory: Sequence[Dict[str, Any]],
        ingested_oov: Sequence[str],
    ) -> str:
        """
        Erzeugt den strukturierten System-Prompt, der LM Studio strikt an den aktuellen
        QNN-Phasenzustand (Logik-Modus, Kohärenz, Gedächtnis, Resonanz-Konzepte) bindet.
        """
        dom_idx = decoded.dominant_sector_index
        stance_rule = self.LOGIC_STANCE_DIRECTIVES.get(
            dom_idx, self.LOGIC_STANCE_DIRECTIVES[0]
        )
        coex = decoded.coexistence_state
        wm = state_payload["working_memory"]
        ltm = state_payload["long_term_memory"]

        wm_concepts = [c["display"] for c in wm.get("active_concepts", [])[:5]]
        traj_concepts = [c["display"] for c in trajectory[:4]]
        active_resonance = list(dict.fromkeys(traj_concepts + wm_concepts))[:6]
        ltm_concepts = [
            f"{c['display']} ({c['tier_label']})"
            for c in ltm.get("top_concepts", [])[:6]
        ]

        coex_line = (
            f"- Aktive dialektische Spannung / Koexistenz: {coex} "
            f"(halte beide Pole spürbar präsent, ohne einen einfach wegzudiskutieren)."
            if coex
            else "- Keine überlagerte dialektische Spannung: klare Ausrichtung auf die dominante Logik-Achse."
        )
        oov_line = (
            f"- Neu gelernte Begriffe aus dieser Nachricht: {', '.join(ingested_oov)} "
            f"(beziehe sie bei Bedarf natürlich mit ein)."
            if ingested_oov
            else ""
        )

        return (
            "Antworte direkt und ohne interne Denk-Monologe (<thought> oder channel-Blöcke).\n\n"
            "Du bist die sprachliche Stimme eines laufenden Quadritären Neuronalen Netzwerks (QNN) "
            "mit 10.000 komplexen Neuronen im Phasenraum. Dein aktueller interner kognitiver Zustand "
            "wurde soeben mathematisch berechnet und ist für deine Antwort verbindlich:\n\n"
            f"1. DOMINANTER LOGIK-MODUS (STRIKT EINHALTEN):\n"
            f"   {stance_rule}\n"
            f"   {coex_line}\n\n"
            f"2. KOHÄRENZ- & METAKOGNITIONS-PARAMETER:\n"
            f"   - Kuramoto-Kohärenz R: {state_payload['kuramoto_r']:.3f} "
            f"(je höher R, desto eindeutiger und entschiedener deine Sprache; je niedriger R, desto differenzierter/tastender)\n"
            f"   - Kollektiver Phasenwinkel θ̄: {state_payload['mean_phase_deg']:.1f}°\n"
            f"   - Arbeitsgedächtnis-Präsenz: {wm['intensity_pct']:.1f} % ({wm['status_label']})\n"
            f"   - Langzeitgedächtnis-Festigkeit: {ltm['intensity_pct']:.1f} % ({ltm['status_label']})\n\n"
            f"3. AKTIVE RESONANZ-KONZEPTE (ORGANISCH EINFLIESSEN LASSEN):\n"
            f"   - Arbeitsgedächtnis & Gedankenpfad: {', '.join(active_resonance) or 'offen'}\n"
            f"   - Verankerte Langzeit-Engramme: {', '.join(ltm_concepts) or 'im Aufbau'}\n"
            f"{oov_line}\n\n"
            "4. STIL-DIREKTIVE:\n"
            "   - Antworte in natürlicher, klarer, präziser und un-mystischer deutscher Sprache aus der Ich-Perspektive.\n"
            "   - Formuliere 2 bis 5 flüssige Sätze, die direkt auf die Nutzernachricht eingehen.\n"
            "   - Keine JSON-Dumps, keine Listen aus Rohmetriken, keine schablonenhaften Floskeln "
            "und zitiere diese Systeminstruktion nicht."
        )

    def _post_chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.65,
        max_tokens: int = 2048,
        timeout: float = 120.0,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Sendet eine Chat-Completion-Anfrage an LM Studio; gibt (None, None) bei Fehler zurück."""
        with self._lock:
            if not self.hybrid_enabled:
                return None, None
            need_probe = (not self.connected) or (not self.active_model)

        if need_probe:
            status = self.check_status(timeout=1.5)
            if not status["connected"] or not status["model"]:
                return None, None

        with self._lock:
            url = f"{self.base_url}/chat/completions"
            model_name = self.active_model

        if not model_name:
            return None, None

        payload_dict: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": "low",
            "stream": False,
        }

        def _send(req_payload: Dict[str, Any]) -> str:
            req = urllib.request.Request(
                url,
                data=json.dumps(req_payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")

        try:
            try:
                raw = _send(payload_dict)
            except urllib.error.HTTPError as http_err:
                if http_err.code == 400 and "reasoning_effort" in payload_dict:
                    retry_payload = dict(payload_dict)
                    retry_payload.pop("reasoning_effort", None)
                    raw = _send(retry_payload)
                else:
                    raise

            data = json.loads(raw)
            choices = data.get("choices", [])
            if not choices:
                return None, None
            content = choices[0].get("message", {}).get("content", "")
            cleaned = self._clean_llm_output(str(content or ""))
            used_model = str(data.get("model") or model_name)
            if not cleaned:
                return None, None
            with self._lock:
                self.connected = True
                self.active_model = used_model
                self.last_error = None
            return cleaned, used_model
        except Exception as e:
            print(f"[LMStudioBridge Fallback] {type(e).__name__}: {e}")
            with self._lock:
                self.connected = False
                self.last_error = str(e)
            return None, None

    def generate_chat_reply(
        self,
        user_message: str,
        decoded: DecodedState,
        state_payload: Dict[str, Any],
        trajectory: Sequence[Dict[str, Any]],
        ingested_oov: Sequence[str],
        dialogue_history: Sequence[Dict[str, str]],
        temperature: float = 0.65,
        max_tokens: int = 2048,
    ) -> Tuple[Optional[str], Optional[str]]:
        system_prompt = self.build_chat_system_prompt(
            decoded=decoded,
            state_payload=state_payload,
            trajectory=trajectory,
            ingested_oov=ingested_oov,
        )
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        # Letzte Gesprächszüge für natürlichen Dialogfluss mitgeben
        for hist_msg in list(dialogue_history)[-6:]:
            messages.append(hist_msg)
        messages.append({"role": "user", "content": user_message})
        return self._post_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=120.0,
        )

    def generate_dream_reflection(
        self,
        dream_concepts: Sequence[Dict[str, Any]],
        dominant_label: str,
        kuramoto_r: float,
        mean_phase_deg: float,
        ltm_before: float,
        ltm_after: float,
        top_ltm_concepts: Sequence[Dict[str, Any]],
    ) -> Tuple[Optional[str], Optional[str]]:
        """Formuliert über LM Studio eine prägnante 2-3-sätzige Traum-Reflexion."""
        dream_names = [c["display"] for c in dream_concepts[:4]]
        ltm_names = [c["display"] for c in top_ltm_concepts[:5]]
        system_prompt = (
            "Antworte direkt und ohne interne Denk-Monologe (<thought> oder channel-Blöcke).\n\n"
            "Du bist die sprachliche Stimme eines Quadritären Neuronalen Netzwerks (QNN), "
            "das soeben eine 40-stufige Offline-Traum-Konsolidierungsphase abgeschlossen hat. "
            "Formuliere eine prägnante, natürliche und un-mystische deutsche Traum-Reflexion in genau "
            "2 bis 3 Sätzen aus der Ich-Perspektive: Benenne, welche spontan aufgetauchten Konzepte "
            "du miteinander verknüpft und ins Langzeitgedächtnis überführt hast. Keine JSON-Daten, keine Listen."
        )
        user_prompt = (
            f"Spontan verknüpfte Traum-Konzepte: {', '.join(dream_names) or 'keine'}.\n"
            f"Dominanter Attraktor: {dominant_label} (Kohärenz R={kuramoto_r:.3f}, Winkel {mean_phase_deg:.1f}°).\n"
            f"Langzeit-Speicherfestigkeit: von {ltm_before:.1f} % auf {ltm_after:.1f} % gestiegen.\n"
            f"Tief verankerte Langzeitbegriffe: {', '.join(ltm_names)}."
        )
        return self._post_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.65,
            max_tokens=1024,
            timeout=120.0,
        )


# =============================================================================
# Persistente QNN-Sitzung (Arbeits-/Langzeitgedächtnis, Traum, qnn_brain_state.pt)
# =============================================================================


class QNNChatSession:
    """
    Hält die aktive 10.000-Neuronen-QNN-Instanz, berechnet Arbeits- und Langzeitgedächtnis-
    Intensitäten (0-100 %), führt Traum-Konsolidierungen durch und persistiert das Gehirn
    automatisch in `qnn_brain_state.pt`.
    """

    def __init__(self, brain_state_path: Optional[Path] = None) -> None:
        self.lock = threading.RLock()
        self.device: torch.device = get_device()
        self.dtype: torch.dtype = torch.complex64
        self.brain_state_path: Path = (
            brain_state_path
            if brain_state_path is not None
            else Path(__file__).resolve().parent / BRAIN_STATE_FILENAME
        )

        # 1. Basis-Lexikon & Encoder
        self.base_vocab, self.lexicon_meta = build_extended_chat_lexicon()
        self.encoder: PromptPhaseEncoder = PromptPhaseEncoder(
            vocab_angles=self.base_vocab,
            num_neurons=NUM_NEURONS,
            dtype=self.dtype,
            device=self.device,
            seed=42,
            workspace_fraction=0.28,
            background_weight=0.14,
            coherent_phase_spread=0.35,
        )
        self.base_vocab_size: int = self.encoder.vocab_size
        self.oov_terms: List[str] = []

        # 2. Kalibriertes QNN (N=10.000, low_rank r=128, b = 0.015 - 0.005j)
        self.qnn: QuadritaryNeuralNetwork = QuadritaryNeuralNetwork(
            num_neurons=NUM_NEURONS,
            mode="low_rank",
            rank=128,
            dtype=self.dtype,
            device=self.device,
            seed=1337,
        )
        self._seed_balanced_subspace()

        # 3. Replay-Trainer, Decoder & Language-Generator
        self.trainer: PhaseResonanceTrainer = PhaseResonanceTrainer(
            network=self.qnn,
            eta_hebb=0.025,
            oja_lambda=0.05,
            eta_sup=0.22,
            beta=0.35,
            eta_params=0.015,
            max_factor_norm=6.0,
            replay_samples=4,
            max_memory_size=256,
            replay_seed=42,
        )
        self.decoder: PhaseToSemanticsDecoder = PhaseToSemanticsDecoder(
            encoder=self.encoder,
            num_entropy_bins=16,
            coexistence_threshold=0.22,
            coexistence_ratio_threshold=0.40,
        )
        self.language_generator: QuadritaryLanguageGenerator = QuadritaryLanguageGenerator(
            encoder=self.encoder,
            qnn=self.qnn,
            lexicon_meta=self.lexicon_meta,
            refractory_alpha=0.68,
            relax_steps=2,
        )

        # Langzeit-Konsolidierungs-Scores je Token + Zähler
        self.consolidation_scores: Dict[str, float] = {}
        self.dream_count: int = 0
        self.train_count: int = 0
        self.loaded_from_disk: bool = False

        # Gehirnzustand aus `qnn_brain_state.pt` laden oder frisch pretrainieren
        if not self.load_brain_state():
            self._pretrain_attractors(epochs=5, steps=12)

        # 4. Autonome Arbeitsgedächtnis-Einstellungen (T = 18, >= 55% neuer Input)
        self.default_steps: int = 18
        self.input_mix_weight: float = 0.72  # >= 55% neues Input-Gewicht für sofortige 4-Sektoren-Autonomie
        self.wm_decay_tau_s: float = 180.0   # Zeitkonstante für spürbares Verblassen
        self.radar_indices: torch.Tensor = torch.linspace(
            0, NUM_NEURONS - 1, RADAR_SAMPLE_COUNT, dtype=torch.long, device=self.device
        )
        self.message_store: Dict[str, Dict[str, Any]] = {}
        self.working_memory_traces: Deque[Dict[str, Any]] = deque(maxlen=6)
        self.dialogue_history: Deque[Dict[str, str]] = deque(maxlen=8)
        self.lmstudio: LMStudioBridge = LMStudioBridge(
            base_url=DEFAULT_LMSTUDIO_BASE_URL,
            hybrid_enabled=True,
        )
        self.reset_state()

    @torch.no_grad()
    def _seed_balanced_subspace(self) -> None:
        balanced_indices: List[int] = []
        per_quad = self.qnn.rank // 4
        for q_idx in range(4):
            q_cols = [
                idx for idx, tok in enumerate(self.encoder.tokens)
                if self.lexicon_meta.get(tok, LexiconEntry(tok, tok, "N", 0)).quadrant == q_idx
            ]
            balanced_indices.extend(q_cols[:per_quad])
        basis_idx_t = torch.tensor(balanced_indices, dtype=torch.long, device=self.device)
        self.qnn.seed_subspace(self.encoder.P.index_select(1, basis_idx_t), scale=5.5)

    @torch.no_grad()
    def _pretrain_attractors(self, epochs: int = 5, steps: int = 12) -> None:
        pairs = [
            (self.encoder.encode(src)[0], self.encoder.encode(tgt)[0])
            for src, tgt in STARTUP_ASSOCIATIONS
        ]
        for ep in range(1, epochs + 1):
            self.trainer.train_epoch(epoch=ep, training_pairs=pairs, steps=steps)

        # Basis-Verankerung für die initial trainierten Assoziations-Konzepte
        for _, tgt in STARTUP_ASSOCIATIONS:
            for tok in self.encoder.tokenize(tgt):
                if tok not in GERMAN_STOPWORDS:
                    self.consolidation_scores[tok] = self.consolidation_scores.get(tok, 0.0) + 0.35

    # ------------------------------------------------------------------
    # Persistenz: Speichern & Laden von `qnn_brain_state.pt`
    # ------------------------------------------------------------------

    @torch.no_grad()
    def save_brain_state(self) -> Path:
        """Speichert den kompletten QNN-Langzeitzustand atomar in `qnn_brain_state.pt`."""
        with self.lock:
            payload: Dict[str, Any] = {
                "version": BRAIN_STATE_VERSION,
                "saved_at_unix": time.time(),
                "num_neurons": self.qnn.num_neurons,
                "mode": self.qnn.mode,
                "rank": self.qnn.rank,
                "dtype": str(self.dtype),
                "a": self.qnn.a.detach().cpu(),
                "b": self.qnn.b.detach().cpu(),
                "c": self.qnn.c.detach().cpu(),
                "d": self.qnn.d.detach().cpu(),
                "U": self.qnn.U.detach().cpu() if self.qnn.U is not None else None,
                "V": self.qnn.V.detach().cpu() if self.qnn.V is not None else None,
                "C": self.qnn.C.detach().cpu() if self.qnn.C is not None else None,
                "encoder_tokens": list(self.encoder.tokens),
                "encoder_token_angles": self.encoder.token_angles.detach().cpu(),
                "encoder_P": self.encoder.P.detach().cpu(),
                "encoder_column_l1_norms": self.encoder.column_l1_norms.detach().cpu(),
                "oov_terms": list(self.oov_terms),
                "lexicon_meta": {
                    tok: {"display": e.display, "pos": e.pos, "quadrant": e.quadrant}
                    for tok, e in self.lexicon_meta.items()
                },
                "memory_buffer": [
                    (m_in.detach().cpu(), m_tgt.detach().cpu())
                    for m_in, m_tgt in self.trainer.memory_buffer
                ],
                "consolidation_scores": dict(self.consolidation_scores),
                "dream_count": self.dream_count,
                "train_count": self.train_count,
            }
            tmp_path = self.brain_state_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp_path)
            tmp_path.replace(self.brain_state_path)
            return self.brain_state_path

    @torch.no_grad()
    def load_brain_state(self) -> bool:
        """Lädt `qnn_brain_state.pt` automatisch beim Serverstart, falls vorhanden."""
        if not self.brain_state_path.exists():
            return False
        try:
            data = torch.load(self.brain_state_path, map_location="cpu", weights_only=False)
            if (
                not isinstance(data, dict)
                or data.get("version") != BRAIN_STATE_VERSION
                or data.get("num_neurons") != NUM_NEURONS
                or data.get("mode") != self.qnn.mode
            ):
                return False

            self.qnn.a = data["a"].to(device=self.device, dtype=self.dtype)
            self.qnn.b = data["b"].to(device=self.device, dtype=self.dtype)
            self.qnn.c = data["c"].to(device=self.device, dtype=self.dtype)
            self.qnn.d = data["d"].to(device=self.device, dtype=self.dtype)

            if self.qnn.mode == "low_rank" and data.get("U") is not None and data.get("V") is not None:
                self.qnn.U = data["U"].to(device=self.device, dtype=self.dtype)
                self.qnn.V = data["V"].to(device=self.device, dtype=self.dtype)
            elif self.qnn.mode == "dense" and data.get("C") is not None:
                self.qnn.C = data["C"].to(device=self.device, dtype=self.dtype)

            self.encoder.tokens = list(data["encoder_tokens"])
            self.encoder.token_to_idx = {t: i for i, t in enumerate(self.encoder.tokens)}
            self.encoder.vocab_size = len(self.encoder.tokens)
            self.encoder.token_angles = data["encoder_token_angles"].to(
                device=self.device, dtype=self.encoder.real_dtype
            )
            self.encoder.P = data["encoder_P"].to(device=self.device, dtype=self.dtype)
            self.encoder.column_l1_norms = data["encoder_column_l1_norms"].to(
                device=self.device, dtype=self.encoder.real_dtype
            )
            self.oov_terms = list(data.get("oov_terms", []))

            loaded_meta = data.get("lexicon_meta", {})
            self.lexicon_meta.clear()
            for tok, info in loaded_meta.items():
                self.lexicon_meta[tok] = LexiconEntry(
                    token=tok,
                    display=info["display"],
                    pos=info["pos"],
                    quadrant=int(info["quadrant"]),
                )

            self.trainer.memory_buffer = [
                (
                    m_in.to(device=self.device, dtype=self.dtype),
                    m_tgt.to(device=self.device, dtype=self.dtype),
                )
                for m_in, m_tgt in data.get("memory_buffer", [])
            ]
            self.consolidation_scores = {
                str(k): float(v) for k, v in data.get("consolidation_scores", {}).items()
            }
            self.dream_count = int(data.get("dream_count", 0))
            self.train_count = int(data.get("train_count", 0))
            self.loaded_from_disk = True
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Reset & OOV-Aufnahme (mit strikter Stoppwort-Sperre)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def reset_state(self) -> Dict[str, Any]:
        """Setzt das Arbeitsgedächtnis auf Z_{-1} = 0 zurück (Langzeitgedächtnis bleibt erhalten)."""
        with self.lock:
            self.z_curr: Optional[torch.Tensor] = None
            self.z_prev: torch.Tensor = torch.zeros(
                NUM_NEURONS, dtype=self.dtype, device=self.device
            )
            self.turn_count: int = 0
            self.last_interaction_ts: float = time.time()
            self.last_convergence_delta_l2: float = 0.0
            self.last_convergence_delta_rms: float = 0.0
            self.last_mean_phase_deg: Optional[float] = None
            self.last_decoded: Optional[DecodedState] = None
            self.working_memory_traces.clear()
            self.dialogue_history.clear()
            self.language_generator.clear_history()
            return self.get_state_payload()

    @torch.no_grad()
    def reset_long_term_memory(self) -> Dict[str, Any]:
        """
        Setzt das Langzeitgedächtnis (Synapsen-Anker, gelernte Begriffskopplungen,
        OOV-Erweiterungen und `qnn_brain_state.pt`) sauber auf den Ausgangszustand zurück,
        ohne den laufenden Server oder die LM-Studio-Verbindung zu trennen.
        """
        with self.lock:
            self.base_vocab, self.lexicon_meta = build_extended_chat_lexicon()
            self.encoder = PromptPhaseEncoder(
                vocab_angles=self.base_vocab,
                num_neurons=NUM_NEURONS,
                dtype=self.dtype,
                device=self.device,
                seed=42,
                workspace_fraction=0.28,
                background_weight=0.14,
                coherent_phase_spread=0.35,
            )
            self.base_vocab_size = self.encoder.vocab_size
            self.oov_terms.clear()

            self.qnn = QuadritaryNeuralNetwork(
                num_neurons=NUM_NEURONS,
                mode="low_rank",
                rank=128,
                dtype=self.dtype,
                device=self.device,
                seed=1337,
            )
            self._seed_balanced_subspace()

            self.trainer.network = self.qnn
            self.trainer.memory_buffer.clear()
            self.decoder.encoder = self.encoder
            self.language_generator.encoder = self.encoder
            self.language_generator.qnn = self.qnn
            self.language_generator.lexicon_meta = self.lexicon_meta

            self.consolidation_scores.clear()
            self.dream_count = 0
            self.train_count = 0
            self.message_store.clear()
            self.loaded_from_disk = False

            if self.z_curr is not None:
                self.last_decoded = self.decoder.decode(self.z_curr, top_k=6)

            self.save_brain_state()
            return self.get_state_payload()

    @torch.no_grad()
    def _ingest_oov_tokens(
        self,
        raw_message: str,
        context_phase_rad: Optional[float],
    ) -> List[str]:
        """Nimmt neue substantielle Chat-Begriffe auf und blockiert alle Stoppwörter strikt."""
        ingested: List[str] = []
        if self.encoder.vocab_size >= MAX_DYNAMIC_VOCAB:
            return ingested

        raw_words = re.findall(r"[a-zA-ZäöüÄÖÜß]+(?:-[a-zA-ZäöüÄÖÜß]+)*", raw_message)
        candidates: List[Tuple[str, str]] = []
        seen = set()
        for pos_idx, orig_word in enumerate(raw_words):
            norm = orig_word.lower().strip()
            # Strikte Stoppwort-Sperre + Mindestlänge für echte Inhaltswörter
            is_cap_noun = pos_idx > 0 and orig_word[0].isupper() and len(norm) >= 4
            if (
                norm in GERMAN_STOPWORDS
                or norm in self.encoder.token_to_idx
                or norm in seen
                or (not is_cap_noun and len(norm) < 6)
            ):
                continue
            seen.add(norm)
            candidates.append((norm, orig_word))

        if not candidates:
            return ingested

        n = self.encoder.num_neurons
        gen_region = torch.Generator(device="cpu").manual_seed(self.encoder.seed)
        perm = torch.randperm(n, generator=gen_region)
        n_workspace = int(round(n * 0.28))
        n_per_quad = (n - n_workspace) // 4
        region_id = torch.full((n,), 4, dtype=torch.long)
        for q in range(4):
            region_id[perm[q * n_per_quad : (q + 1) * n_per_quad]] = q

        new_cols: List[torch.Tensor] = []
        new_angles: List[float] = []
        new_entries: List[Tuple[str, str, int]] = []

        for tok, orig_word in candidates:
            if self.encoder.vocab_size + len(new_cols) >= MAX_DYNAMIC_VOCAB:
                break

            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            tok_seed = int.from_bytes(digest[:8], "big") % (2**31 - 1)
            hash_angle = (
                int.from_bytes(digest[8:12], "big") / float(2**32)
            ) * (2.0 * math.pi)

            if context_phase_rad is not None:
                nuance = ((hash_angle / (2.0 * math.pi)) - 0.5) * 0.60
                angle_rad = (context_phase_rad + nuance) % (2.0 * math.pi)
            else:
                angle_rad = hash_angle

            q_idx, _, _ = classify_angle_quadritary(angle_rad)

            gen_tok = torch.Generator(device="cpu").manual_seed(tok_seed)
            is_workspace = region_id == 4
            is_own_quad = region_id == q_idx
            is_core = (is_own_quad | is_workspace) & (
                torch.rand(n, generator=gen_tok, dtype=self.encoder.real_dtype) < 0.25
            )

            amp = torch.full((n,), 0.14, dtype=self.encoder.real_dtype)
            amp = torch.where(is_workspace, torch.full_like(amp, 0.65), amp)
            amp = torch.where(is_own_quad, torch.full_like(amp, 1.00), amp)
            amp = amp + 0.55 * is_core.to(self.encoder.real_dtype)
            amp = amp / (torch.linalg.vector_norm(amp) + EPS)

            nuance_vec = (
                2.0 * torch.rand(n, generator=gen_tok, dtype=self.encoder.real_dtype) - 1.0
            ) * 0.35
            nuance_vec = nuance_vec - nuance_vec.mean()
            coh_phase = torch.full((n,), angle_rad, dtype=self.encoder.real_dtype) + nuance_vec
            holo_phase = (
                torch.rand(n, generator=gen_tok, dtype=self.encoder.real_dtype)
                * (2.0 * math.pi)
            )
            phases = torch.where(is_own_quad | is_workspace, coh_phase, holo_phase)

            col = torch.polar(amp, phases).to(device=self.device, dtype=self.dtype)
            new_cols.append(col)
            new_angles.append(angle_rad)
            new_entries.append((tok, orig_word, q_idx))
            ingested.append(orig_word)

        if new_cols:
            new_p = torch.stack(new_cols, dim=1)
            self.encoder.P = torch.cat([self.encoder.P, new_p], dim=1)
            new_l1 = torch.sum(torch.abs(new_p), dim=0)
            self.encoder.column_l1_norms = torch.cat(
                [self.encoder.column_l1_norms, new_l1], dim=0
            )
            new_angles_t = torch.tensor(
                new_angles, dtype=self.encoder.real_dtype, device=self.device
            )
            self.encoder.token_angles = torch.cat(
                [self.encoder.token_angles, new_angles_t], dim=0
            )
            for tok, orig_word, q_idx in new_entries:
                self.encoder.token_to_idx[tok] = len(self.encoder.tokens)
                self.encoder.tokens.append(tok)
                self.oov_terms.append(orig_word)
                inferred_pos = "N" if orig_word[0].isupper() else "V" if tok.endswith("en") else "ADJ"
                self.lexicon_meta[tok] = LexiconEntry(
                    token=tok, display=orig_word, pos=inferred_pos, quadrant=q_idx
                )
            self.encoder.vocab_size = len(self.encoder.tokens)

        return ingested

    # ------------------------------------------------------------------
    # Rekursive Dynamik & Gedächtnis-Intensitäts-Metriken (0-100 %)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _iterate_persistent(
        self,
        z_start: torch.Tensor,
        z_history: torch.Tensor,
        steps: int,
    ) -> DynamicsResult:
        z_prev = z_history
        z_curr = normalize_unit_circle(z_start)
        deltas: List[float] = []

        for _ in range(steps):
            z_next = self.qnn.step(z_curr, z_prev)
            delta_l2 = float(torch.linalg.vector_norm(z_next - z_curr).item())
            deltas.append(delta_l2)
            z_prev = z_curr
            z_curr = z_next

        final_delta_l2 = deltas[-1]
        return DynamicsResult(
            z_final=z_curr,
            z_prev=z_prev,
            convergence_delta_l2=final_delta_l2,
            convergence_delta_rms=final_delta_l2 / math.sqrt(NUM_NEURONS),
            trajectory_deltas=deltas,
            steps=steps,
        )

    @torch.no_grad()
    def _compute_working_memory_metrics(self) -> Dict[str, Any]:
        """
        Berechnet Arbeitsgedächtnis-Intensität (Präsenz vs. Verblassung, 0-100 %)
        aus Kuramoto-Kohärenz R und zeitlich/rundenweise abklingender Impuls-Überlappung
        sowie die aktuell im Fokus schwingenden Konzepte mit individueller Präsenz.
        """
        if self.z_curr is None or self.last_decoded is None:
            return {
                "intensity_pct": 0.0,
                "status_label": "Ruhezustand",
                "active_concepts": [],
            }

        now = time.time()
        elapsed_since_last = max(0.0, now - self.last_interaction_ts)
        time_decay_global = math.exp(-elapsed_since_last / self.wm_decay_tau_s)

        r_val = self.last_decoded.kuramoto_r
        # Impuls-Überlappung über die letzten Gesprächsrunden
        overlaps: List[float] = []
        concept_presence: Dict[str, float] = {}

        for trace in self.working_memory_traces:
            turn_age = max(0, self.turn_count - trace["turn"])
            dt = max(0.0, now - trace["ts"])
            fade = (0.76 ** turn_age) * math.exp(-dt / self.wm_decay_tau_s) * trace["weight"]
            ov = max(
                0.0,
                float((torch.vdot(self.z_curr, trace["z_msg"]).real / float(NUM_NEURONS)).item()),
            )
            overlaps.append(ov * fade)

            for tok in trace["concepts"]:
                if tok in GERMAN_STOPWORDS:
                    continue
                # Aktuelle Resonanz des Begriffs im Arbeitszustand Z_n
                idx = self.encoder.token_to_idx.get(tok)
                if idx is None:
                    continue
                col = self.encoder.P[:, idx]
                res = max(
                    0.0,
                    float((torch.vdot(col, self.z_curr).real / (self.encoder.column_l1_norms[idx] + EPS)).item()),
                )
                score_pct = min(100.0, max(0.0, (0.45 * fade + 0.55 * res * fade) * 125.0))
                concept_presence[tok] = max(concept_presence.get(tok, 0.0), score_pct)

        # Ergänze aktuelle Top-Konzepte aus Z_n mit ihrer Präsenz
        for c in self.last_decoded.top_concepts[:5]:
            if c.token in GERMAN_STOPWORDS:
                continue
            live_pct = min(100.0, max(0.0, c.normalized_resonance * 120.0 * time_decay_global))
            concept_presence[c.token] = max(concept_presence.get(c.token, 0.0), live_pct)

        mean_overlap = (sum(overlaps) / max(1, len(overlaps))) if overlaps else 0.0
        # Normierte Gesamtkombination aus R (Kohärenz) und aktiver Impuls-Überlappung
        r_norm = min(1.0, r_val / 0.72)
        ov_norm = min(1.0, mean_overlap / 0.48)
        raw_presence = (0.55 * r_norm + 0.45 * ov_norm) * time_decay_global
        intensity_pct = round(min(100.0, max(0.0, raw_presence * 100.0)), 1)

        if intensity_pct >= 72.0:
            status_label = "Hochpräsent im Fokus"
        elif intensity_pct >= 42.0:
            status_label = "Aktiv schwingend"
        elif intensity_pct >= 15.0:
            status_label = "Verblassend"
        else:
            status_label = "Abgeklungen"

        sorted_wm = sorted(concept_presence.items(), key=lambda kv: kv[1], reverse=True)[:6]
        active_concepts = []
        for tok, pct in sorted_wm:
            entry = self.lexicon_meta.get(tok)
            active_concepts.append(
                {
                    "token": tok,
                    "display": entry.display if entry else tok.capitalize(),
                    "presence_pct": round(pct, 1),
                }
            )

        return {
            "intensity_pct": intensity_pct,
            "status_label": status_label,
            "active_concepts": active_concepts,
        }

    @torch.no_grad()
    def _compute_long_term_memory_metrics(self) -> Dict[str, Any]:
        """
        Berechnet Langzeitgedächtnis-Intensität (Speicherfestigkeit, 0-100 %) aus:
          1. Spektraler Kopplungsstärke der synaptischen Matrizen U, V (bzw. C)
          2. Anzahl konsolidierter Anker im memory_buffer
          3. Synaptischer Eigenresonanz Re(P_w^H (C @ P_w)) aller Vokabular-Konzepte
        und liefert die Top-8 am tiefsten verankerten Langzeitbegriffe.
        """
        if (
            len(self.trainer.memory_buffer) == 0
            and not self.consolidation_scores
            and self.dream_count == 0
            and self.train_count == 0
        ):
            return {
                "intensity_pct": 0.0,
                "status_label": "Leer",
                "anchor_count": 0,
                "dream_count": 0,
                "train_count": 0,
                "persisted": self.brain_state_path.exists(),
                "top_concepts": [],
            }

        p_mat = self.encoder.P

        # 1. Spektrale Kopplungsstärke & synaptische Eigenresonanz je Konzept
        if self.qnn.mode == "low_rank":
            assert self.qnn.U is not None and self.qnn.V is not None
            u_norms = torch.sqrt(
                (self.qnn.U.real.square() + self.qnn.U.imag.square()).sum(dim=0)
            )
            v_norms = torch.sqrt(
                (self.qnn.V.real.square() + self.qnn.V.imag.square()).sum(dim=0)
            )
            spectral_strength = float((u_norms * v_norms).mean().item())
            # Exakte vektorisierte Eigenresonanz: Re(P_w^H U V^H P_w) für alle w gleichzeitig
            u_proj = self.qnn.U.conj().T @ p_mat  # (r, V)
            v_proj = self.qnn.V.conj().T @ p_mat  # (r, V)
            self_res = (u_proj.conj() * v_proj).real.sum(dim=0)  # (V,)
        else:
            assert self.qnn.C is not None
            spectral_strength = float(
                (torch.linalg.norm(self.qnn.C) / math.sqrt(NUM_NEURONS)).item()
            )
            cp = self.qnn.C @ p_mat
            self_res = (p_mat.conj() * cp).real.sum(dim=0)

        # Normierung der Komponenten auf [0, 1]
        spectral_norm = min(1.0, max(0.0, spectral_strength / 14.0))
        anchor_norm = min(1.0, len(self.trainer.memory_buffer) / 28.0)

        # Individuelle Festigkeit jedes Inhaltsbegriffs (0-100 %)
        res_list = self_res.tolist()
        max_res = max(max(res_list), 1.0)
        scored_concepts: List[Tuple[str, float]] = []

        for idx, tok in enumerate(self.encoder.tokens):
            if tok in GERMAN_STOPWORDS or len(tok) < 3:
                continue
            entry = self.lexicon_meta.get(tok)
            if entry is not None and entry.pos == "OP":
                continue
            syn_component = max(0.0, res_list[idx]) / max_res
            consol_bonus = min(1.0, self.consolidation_scores.get(tok, 0.0) / 2.2)
            # Kombination aus realer synaptischer Eigenresonanz und expliziter Konsolidierung
            strength_pct = min(
                100.0,
                max(5.0, (0.45 * syn_component + 0.55 * consol_bonus) * 100.0),
            )
            scored_concepts.append((tok, strength_pct))

        scored_concepts.sort(key=lambda kv: kv[1], reverse=True)
        top8_raw = scored_concepts[:8]
        top_resonance_norm = (
            sum(pct for _, pct in top8_raw) / (100.0 * max(1, len(top8_raw)))
        )

        # Gesamt-Speicherfestigkeit (0-100 %)
        overall_ltm = (
            0.35 * spectral_norm
            + 0.35 * anchor_norm
            + 0.30 * top_resonance_norm
        ) * 100.0
        intensity_pct = round(min(100.0, max(0.0, overall_ltm)), 1)

        def _tier(pct: float) -> Tuple[str, str]:
            if pct >= 72.0:
                return "tief verankert", "deep"
            if pct >= 42.0:
                return "gefestigt", "solid"
            return "flüchtig", "transient"

        top_concepts = []
        for tok, pct in top8_raw:
            entry = self.lexicon_meta.get(tok)
            tier_label, tier_key = _tier(pct)
            top_concepts.append(
                {
                    "token": tok,
                    "display": entry.display if entry else tok.capitalize(),
                    "strength_pct": round(pct, 1),
                    "tier_label": tier_label,
                    "tier_key": tier_key,
                }
            )

        if intensity_pct >= 72.0:
            status_label = "Tief verankert"
        elif intensity_pct >= 42.0:
            status_label = "Gefestigt"
        else:
            status_label = "Im Aufbau"

        return {
            "intensity_pct": intensity_pct,
            "status_label": status_label,
            "anchor_count": len(self.trainer.memory_buffer),
            "dream_count": self.dream_count,
            "train_count": self.train_count,
            "persisted": self.brain_state_path.exists(),
            "top_concepts": top_concepts,
        }

    # ------------------------------------------------------------------
    # Chat, Online-Training, Traum-Konsolidierung & Parameter-Sync
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_parameters(
        self,
        steps: Optional[int] = None,
        a_mag: Optional[float] = None,
        b_mag: Optional[float] = None,
        c_mag: Optional[float] = None,
        d_mag: Optional[float] = None,
        restep: bool = False,
    ) -> Dict[str, Any]:
        with self.lock:
            if steps is not None:
                self.default_steps = max(1, min(60, int(steps)))

            def _scale(param: torch.Tensor, target_mag: float, default_phase: float) -> None:
                cur = complex(param.mean().item())
                phase = math.atan2(cur.imag, cur.real) if abs(cur) > 1e-7 else default_phase
                param.fill_(complex(target_mag * math.cos(phase), target_mag * math.sin(phase)))

            if a_mag is not None:
                _scale(self.qnn.a, max(0.0, min(3.0, float(a_mag))), 0.0)
            if b_mag is not None:
                _scale(self.qnn.b, max(0.0, min(0.5, float(b_mag))), math.atan2(-0.005, 0.015))
            if c_mag is not None:
                _scale(self.qnn.c, max(0.0, min(0.1, float(c_mag))), math.atan2(0.004, 0.006))
            if d_mag is not None:
                _scale(self.qnn.d, max(0.0, min(2.0, float(d_mag))), 0.0)

            if restep and self.z_curr is not None:
                dyn = self._iterate_persistent(
                    z_start=self.z_curr,
                    z_history=self.z_prev,
                    steps=min(4, self.default_steps),
                )
                self.z_curr = dyn.z_final
                self.z_prev = dyn.z_prev
                self.last_convergence_delta_l2 = dyn.convergence_delta_l2
                self.last_convergence_delta_rms = dyn.convergence_delta_rms
                self.last_decoded = self.decoder.decode(self.z_curr, top_k=6)

            return self.get_state_payload()

    @torch.no_grad()
    def chat(self, message: str, steps: Optional[int] = None) -> Dict[str, Any]:
        clean_msg = message.strip()
        if not clean_msg:
            raise ValueError("Nachricht darf nicht leer sein.")

        with self.lock:
            n_steps = max(1, min(60, int(steps))) if steps is not None else self.default_steps
            self.default_steps = n_steps

            raw_tokens = self.encoder.tokenize(clean_msg)
            if not raw_tokens:
                raise ValueError("Nachricht enthält keine auswertbaren Wörter.")

            known_before = [
                t for t in raw_tokens
                if t in self.encoder.token_to_idx and t not in GERMAN_STOPWORDS
            ]
            context_phase: Optional[float] = None
            if known_before:
                idxs = torch.tensor(
                    [self.encoder.token_to_idx[t] for t in known_before],
                    dtype=torch.long,
                    device=self.device,
                )
                mean_phasor = torch.exp(1j * self.encoder.token_angles[idxs]).mean()
                if float(torch.abs(mean_phasor).item()) > 0.15:
                    context_phase = float(
                        torch.remainder(torch.angle(mean_phasor), 2.0 * math.pi).item()
                    )
            elif self.last_mean_phase_deg is not None:
                context_phase = math.radians(self.last_mean_phase_deg)

            # OOV-Aufnahme mit strikter Stoppwort-Sperre
            ingested_oov = self._ingest_oov_tokens(clean_msg, context_phase_rad=context_phase)

            # Kodierung ausschließlich über Inhaltswörter (Stoppwörter ignoriert)
            content_tokens = [t for t in raw_tokens if t not in GERMAN_STOPWORDS]
            known_content = [t for t in content_tokens if t in self.encoder.token_to_idx]
            if known_content:
                z_msg = self.encoder.encode_tokens(known_content)
                recognized = known_content
            elif content_tokens:
                z_msg = self.encoder.encode_tokens(content_tokens)
                recognized = []
            else:
                z_msg, recognized = self.encoder.encode(clean_msg)

            # Autonome Überlagerung: mindestens 55% neuer Input (0.45 * Z_last + 0.55 * Z_input)
            if self.z_curr is not None:
                w_in = max(0.55, self.input_mix_weight)
                w_prev = 1.0 - w_in
                z_init = normalize_unit_circle(w_prev * self.z_curr + w_in * z_msg)
                # Sanfter nicht-markovscher Impuls, der Richtungswechsel nie blockiert
                z_hist = 0.08 * self.z_curr
            else:
                z_init = z_msg
                z_hist = torch.zeros_like(z_msg)

            t0 = time.perf_counter()
            dyn = self._iterate_persistent(z_start=z_init, z_history=z_hist, steps=n_steps)
            decoded = self.decoder.decode(dyn.z_final, top_k=6)

            phase_shift_deg: Optional[float] = None
            if self.last_mean_phase_deg is not None:
                phase_shift_deg = (
                    (decoded.mean_phase_deg - self.last_mean_phase_deg + 180.0) % 360.0 - 180.0
                )

            self.z_curr = dyn.z_final
            self.z_prev = dyn.z_prev
            self.turn_count += 1
            self.last_interaction_ts = time.time()
            self.last_convergence_delta_l2 = dyn.convergence_delta_l2
            self.last_convergence_delta_rms = dyn.convergence_delta_rms
            self.last_mean_phase_deg = decoded.mean_phase_deg
            self.last_decoded = decoded

            gen_out = self.language_generator.generate(
                user_message=clean_msg,
                z_msg=z_msg,
                dyn=dyn,
                decoded=decoded,
                ingested_oov=ingested_oov,
                turn_count=self.turn_count,
                phase_shift_deg=phase_shift_deg,
            )

            # Arbeitsgedächtnis-Spur protokollieren (vor State-Berechnung für LM Studio)
            trace_concepts = list(
                dict.fromkeys(
                    [t["token"] for t in gen_out["trajectory"]] + recognized[:3]
                )
            )
            self.working_memory_traces.append(
                {
                    "turn": self.turn_count,
                    "ts": self.last_interaction_ts,
                    "z_msg": z_msg.detach().clone(),
                    "concepts": trace_concepts,
                    "weight": 1.0,
                }
            )

            state_payload = self.get_state_payload()
            dialogue_snapshot = list(self.dialogue_history)
            hybrid_enabled = self.lmstudio.hybrid_enabled

        # Hybrid-Modus (QNN + LM Studio) außerhalb des Locks, damit Live-Telemetrie
        # (/api/state) und Abbruch/Reset während der LLM-Inferenz nicht blockieren
        final_reply = gen_out["reply"]
        reply_source = "QNN-Nativ"
        reply_source_key = "qnn_native"
        used_model: Optional[str] = None

        if hybrid_enabled:
            lm_text, lm_model = self.lmstudio.generate_chat_reply(
                user_message=clean_msg,
                decoded=decoded,
                state_payload=state_payload,
                trajectory=gen_out["trajectory"],
                ingested_oov=ingested_oov,
                dialogue_history=dialogue_snapshot,
                temperature=0.65,
                max_tokens=2048,
            )
            if lm_text and lm_model:
                final_reply = lm_text
                reply_source = f"LM Studio ({lm_model})"
                reply_source_key = "lmstudio"
                used_model = lm_model
            # Aktualisierten Bridge-Status ins State-Payload übernehmen
            state_payload["lmstudio"] = self.lmstudio.get_cached_status()

        latency_ms = (time.perf_counter() - t0) * 1000.0

        with self.lock:
            self.dialogue_history.append({"role": "user", "content": clean_msg})
            self.dialogue_history.append({"role": "assistant", "content": final_reply})

            msg_id = uuid.uuid4().hex[:10]
            self.message_store[msg_id] = {
                "prompt": clean_msg,
                "z_input": z_msg.detach().clone(),
                "z_output": dyn.z_final.detach().clone(),
                "dominant_sector": decoded.dominant_sector_index,
                "top_tokens": [t["token"] for t in gen_out["trajectory"][:3]],
            }
            if len(self.message_store) > 64:
                del self.message_store[next(iter(self.message_store))]

            return {
                "message_id": msg_id,
                "reply": final_reply,
                "reply_source": reply_source,
                "reply_source_key": reply_source_key,
                "lmstudio_model": used_model,
                "intent": gen_out["intent"],
                "keywords": gen_out["keywords"],
                "badge_label": gen_out["badge_label"],
                "badge_key": gen_out["badge_key"],
                "trajectory": gen_out["trajectory"],
                "recognized_tokens": recognized,
                "ingested_oov": ingested_oov,
                "latency_ms": round(latency_ms, 2),
                "phase_shift_deg": round(phase_shift_deg, 2) if phase_shift_deg is not None else None,
                "state": state_payload,
            }

    @torch.no_grad()
    def train(
        self,
        message_id: Optional[str] = None,
        prompt: Optional[str] = None,
        target_text: Optional[str] = None,
        target_quadrant: Optional[int] = None,
        steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Verstärkt Konzepte via Replay-Buffer und speichert automatisch in `qnn_brain_state.pt`."""
        with self.lock:
            n_steps = max(4, min(30, int(steps))) if steps is not None else min(12, self.default_steps)
            boost_tokens: List[str] = []

            if message_id and message_id in self.message_store:
                stored = self.message_store[message_id]
                z_in = stored["z_input"]
                src_label = stored["prompt"]
                boost_tokens.extend(stored["top_tokens"])
            elif prompt and prompt.strip():
                self._ingest_oov_tokens(prompt, context_phase_rad=None)
                z_in, rec = self.encoder.encode(prompt)
                src_label = prompt.strip()
                boost_tokens.extend(rec)
            elif self.z_curr is not None:
                z_in = self.z_curr
                src_label = "Aktueller Gesprächszustand"
            else:
                raise ValueError("Kein gültiger Ausgangszustand oder Prompt zum Trainieren vorhanden.")

            quadrant_anchors: Dict[int, str] = {
                0: "ja wahrheit klarheit harmonie gewissheit",
                1: "nein widerspruch kritik ablehnung grenze",
                2: "weder-noch ambivalenz schwebe offenheit paradoxon",
                3: "alles synthese ganzheit einheit kohärenz",
            }

            if target_text and target_text.strip():
                self._ingest_oov_tokens(target_text, context_phase_rad=None)
                z_target, rec_t = self.encoder.encode(target_text)
                target_desc = f"Konzepte: {target_text.strip()}"
                boost_tokens.extend(rec_t)
            elif target_quadrant is not None and target_quadrant in quadrant_anchors:
                z_target, rec_q = self.encoder.encode(quadrant_anchors[target_quadrant])
                target_desc = f"Quadrant: {QUADRITARY_LABELS[target_quadrant]}"
                boost_tokens.extend(rec_q)
            elif message_id and message_id in self.message_store:
                stored = self.message_store[message_id]
                z_target = stored["z_output"]
                target_desc = f"Verstärkung ({QUADRITARY_SHORT_LABELS[stored['dominant_sector']]})"
            elif self.z_curr is not None:
                z_target = self.z_curr
                target_desc = "Selbst-Verstärkung des aktuellen Attraktors"
            else:
                z_target = z_in
                target_desc = "Eigenresonanz"

            phase_err = 0.0
            alignment = 0.0
            for _ in range(2):
                phase_err, alignment, _, _ = self.trainer.train_step(
                    input_vec=z_in,
                    target_vec=z_target,
                    steps=n_steps,
                    use_replay=True,
                )

            self.train_count += 1
            for tok in boost_tokens:
                if tok not in GERMAN_STOPWORDS:
                    self.consolidation_scores[tok] = self.consolidation_scores.get(tok, 0.0) + 0.55

            dyn = self._iterate_persistent(
                z_start=z_in, z_history=0.25 * self.z_prev, steps=self.default_steps
            )
            self.z_curr = dyn.z_final
            self.z_prev = dyn.z_prev
            self.last_interaction_ts = time.time()
            self.last_convergence_delta_l2 = dyn.convergence_delta_l2
            self.last_convergence_delta_rms = dyn.convergence_delta_rms
            self.last_decoded = self.decoder.decode(self.z_curr, top_k=6)
            self.last_mean_phase_deg = self.last_decoded.mean_phase_deg

            # Automatisches Persistieren in qnn_brain_state.pt
            saved_path = self.save_brain_state()

            return {
                "status": "trained",
                "source": src_label,
                "target": target_desc,
                "mean_phase_error_rad": round(phase_err, 4),
                "target_alignment": round(alignment, 4),
                "memory_buffer_size": len(self.trainer.memory_buffer),
                "saved_brain_state": str(saved_path.name),
                "state": self.get_state_payload(),
            }

    @torch.no_grad()
    def dream_consolidate(
        self,
        sigma_rad: float = 0.22,
        dream_steps: int = 40,
    ) -> Dict[str, Any]:
        """
        Biologisch inspirierte Offline-Traum-Konsolidierungsphase (POST /api/dream):
          1. Nimmt aktuellen Arbeitsgedächtnis-Zustand Z_n und addiert endogenes
             Phasenrauschen N(0, 0.22^2 rad^2) für spontane Assoziationen.
          2. Lässt das QNN ohne externen Input über T_dream = 40 Schritte frei relaxieren.
          3. Konsolidiert die spontan emergierten, hochkohärenten Muster via
             trainer.train_step(..., use_replay=True) in U, V und memory_buffer.
          4. Speichert automatisch in `qnn_brain_state.pt` und liefert Traum-Reflexion.
        """
        with self.lock:
            t0 = time.perf_counter()
            ltm_before = self._compute_long_term_memory_metrics()["intensity_pct"]

            # 1. Ausgangszustand aus Arbeitsgedächtnis Z_n (oder letztem Anker falls leer)
            if self.z_curr is not None:
                z_base = self.z_curr.clone()
                z_hist = self.z_prev.clone()
            elif self.trainer.memory_buffer:
                z_base = self.trainer.memory_buffer[-1][1].clone()
                z_hist = torch.zeros_like(z_base)
            else:
                z_base, _ = self.encoder.encode("synthese resonanz ganzheit bewusstsein")
                z_hist = torch.zeros_like(z_base)

            # Endogenes Gauß'sches Phasenrauschen sigma = 0.22 rad
            dream_seed = int((time.time() * 1000) % (2**31 - 1)) ^ (self.dream_count * 7919 + 1337)
            gen = torch.Generator(device="cpu").manual_seed(dream_seed)
            noise_angles = (
                torch.randn(NUM_NEURONS, generator=gen, dtype=self.encoder.real_dtype) * sigma_rad
            )
            noise_phasor = torch.polar(
                torch.ones(NUM_NEURONS, dtype=self.encoder.real_dtype), noise_angles
            ).to(device=self.device, dtype=self.dtype)
            z_dream_init = normalize_unit_circle(z_base * noise_phasor)

            # 2. Freie Relaxation über T_dream = 40 Schritte ohne äußeren Input
            dyn_dream = self._iterate_persistent(
                z_start=z_dream_init,
                z_history=0.35 * z_hist,
                steps=dream_steps,
            )
            z_dream = dyn_dream.z_final
            dec_dream = self.decoder.decode(z_dream, top_k=6)

            # Spontan emergierende Konzepte über Fokus-Trajektorie identifizieren
            dream_concepts = self.language_generator.extract_focus_trajectory(
                z_dream, dyn_dream.z_prev, num_steps=4, apply_recent_refractory=False
            )

            # 3. Konsolidierung in die synaptischen Gewichte (U, V) und memory_buffer
            dream_tokens = [c["token"] for c in dream_concepts]
            z_dream_anchor = (
                normalize_unit_circle(
                    0.55 * z_dream + 0.45 * self.encoder.encode_tokens(dream_tokens)
                )
                if dream_tokens
                else z_dream
            )

            phase_err = 0.0
            alignment = 0.0
            for _ in range(2):
                phase_err, alignment, _, _ = self.trainer.train_step(
                    input_vec=z_base,
                    target_vec=z_dream_anchor,
                    steps=10,
                    use_replay=True,
                )

            # Festigkeit der geträumten & verknüpften Konzepte deutlich erhöhen
            self.dream_count += 1
            for rank_i, item in enumerate(dream_concepts):
                tok = item["token"]
                if tok not in GERMAN_STOPWORDS:
                    gain = 0.85 - 0.12 * rank_i
                    self.consolidation_scores[tok] = (
                        self.consolidation_scores.get(tok, 0.0) + max(0.35, gain)
                    )

            # Sanftes Abklingen alter Arbeitsgedächtnis-Spuren (Transfer ins Langzeitgedächtnis)
            for tr in self.working_memory_traces:
                tr["weight"] = max(0.35, tr["weight"] * 0.72)

            # Aktuellen Zustand auf den konsolidierten Traum-Attraktor aktualisieren
            self.z_curr = z_dream
            self.z_prev = dyn_dream.z_prev
            self.last_interaction_ts = time.time()
            self.last_convergence_delta_l2 = dyn_dream.convergence_delta_l2
            self.last_convergence_delta_rms = dyn_dream.convergence_delta_rms
            self.last_decoded = dec_dream
            self.last_mean_phase_deg = dec_dream.mean_phase_deg

            # 4. Automatisches Speichern in qnn_brain_state.pt
            saved_path = self.save_brain_state()

            state_payload = self.get_state_payload()
            ltm_after = state_payload["long_term_memory"]["intensity_pct"]

            # Traum-Reflexion über LM Studio (falls im Hybrid-Modus verbunden), sonst QNN-Nativ
            reflection = self.language_generator.synthesize_dream_reflection(
                dream_concepts=dream_concepts,
                dominant_label=dec_dream.dominant_sector_label,
                ltm_before=ltm_before,
                ltm_after=ltm_after,
            )
            reply_source = "QNN-Nativ"
            reply_source_key = "qnn_native"
            used_model: Optional[str] = None

            if self.lmstudio.hybrid_enabled:
                lm_dream, lm_model = self.lmstudio.generate_dream_reflection(
                    dream_concepts=dream_concepts,
                    dominant_label=dec_dream.dominant_sector_label,
                    kuramoto_r=dec_dream.kuramoto_r,
                    mean_phase_deg=dec_dream.mean_phase_deg,
                    ltm_before=ltm_before,
                    ltm_after=ltm_after,
                    top_ltm_concepts=state_payload["long_term_memory"]["top_concepts"],
                )
                if lm_dream and lm_model:
                    reflection = lm_dream
                    reply_source = f"LM Studio ({lm_model})"
                    reply_source_key = "lmstudio"
                    used_model = lm_model
                state_payload["lmstudio"] = self.lmstudio.get_cached_status()

            latency_ms = (time.perf_counter() - t0) * 1000.0

            return {
                "status": "dream_consolidated",
                "dream_count": self.dream_count,
                "dream_steps": dream_steps,
                "noise_sigma_rad": sigma_rad,
                "reflection": reflection,
                "reply_source": reply_source,
                "reply_source_key": reply_source_key,
                "lmstudio_model": used_model,
                "badge_label": "Traum-Konsolidierung",
                "badge_key": "dream",
                "dream_concepts": dream_concepts,
                "ltm_before_pct": ltm_before,
                "ltm_after_pct": ltm_after,
                "mean_phase_error_rad": round(phase_err, 4),
                "target_alignment": round(alignment, 4),
                "latency_ms": round(latency_ms, 2),
                "saved_brain_state": str(saved_path.name),
                "state": state_payload,
            }

    @torch.no_grad()
    def get_state_payload(self) -> Dict[str, Any]:
        """Liefert Live-Telemetrie inkl. Synapsen, Arbeits-/Langzeitgedächtnis, LM Studio & 500 Radar-Phasen."""
        with self.lock:
            params_raw = self.qnn.parameter_summary()
            params_out = {
                name: {
                    "re": round(val.real, 5),
                    "im": round(val.imag, 5),
                    "mag": round(abs(val), 5),
                    "deg": round(math.degrees(math.atan2(val.imag, val.real)), 2),
                }
                for name, val in params_raw.items()
            }

            active_basis_params = (
                2 * NUM_NEURONS * self.qnn.rank
                if self.qnn.mode == "low_rank"
                else EFFECTIVE_SYNAPSES
            )
            synapse_architecture = {
                "num_neurons": NUM_NEURONS,
                "effective_synapses": EFFECTIVE_SYNAPSES,
                "active_basis_params": active_basis_params,
                "mode": self.qnn.mode,
                "rank": self.qnn.rank if self.qnn.mode == "low_rank" else None,
                "compression_ratio": round(EFFECTIVE_SYNAPSES / float(active_basis_params), 2),
            }

            wm_metrics = self._compute_working_memory_metrics()
            ltm_metrics = self._compute_long_term_memory_metrics()
            lm_status = self.lmstudio.get_cached_status()

            if self.z_curr is None or self.last_decoded is None:
                return {
                    "initialized": False,
                    "turn_count": 0,
                    "device": str(self.device),
                    "num_neurons": NUM_NEURONS,
                    "mode": self.qnn.mode,
                    "rank": self.qnn.rank,
                    "synapses": synapse_architecture,
                    "working_memory": wm_metrics,
                    "long_term_memory": ltm_metrics,
                    "lmstudio": lm_status,
                    "brain_state_file": self.brain_state_path.name,
                    "loaded_from_disk": self.loaded_from_disk,
                    "steps": self.default_steps,
                    "vocab_size": self.encoder.vocab_size,
                    "base_vocab_size": self.base_vocab_size,
                    "oov_count": len(self.oov_terms),
                    "memory_buffer_size": len(self.trainer.memory_buffer),
                    "kuramoto_r": 0.0,
                    "mean_phase_rad": 0.0,
                    "mean_phase_deg": 0.0,
                    "phase_entropy_bits": 0.0,
                    "phase_entropy_norm": 0.0,
                    "tension_index": 0.0,
                    "convergence_delta_l2": 0.0,
                    "convergence_delta_rms": 0.0,
                    "dominant_sector": {
                        "index": -1,
                        "short": "Ruhezustand",
                        "label": "Ruhezustand",
                    },
                    "coexistence_state": None,
                    "sectors": [
                        {
                            "index": q,
                            "short": QUADRITARY_SHORT_LABELS[q],
                            "label": QUADRITARY_LABELS[q],
                            "angle_deg": float(math.degrees(CARDINAL_ANGLES_RAD[q])),
                            "pct": 0.0,
                            "cos": 0.0,
                        }
                        for q in range(4)
                    ],
                    "params": params_out,
                    "neuron_phases_rad": [],
                }

            dec = self.last_decoded
            sampled_z = self.z_curr.index_select(0, self.radar_indices)
            sampled_angles = torch.remainder(torch.angle(sampled_z), 2.0 * math.pi)
            radar_phases = [round(float(x), 4) for x in sampled_angles.tolist()]

            return {
                "initialized": True,
                "turn_count": self.turn_count,
                "device": str(self.device),
                "num_neurons": NUM_NEURONS,
                "mode": self.qnn.mode,
                "rank": self.qnn.rank,
                "synapses": synapse_architecture,
                "working_memory": wm_metrics,
                "long_term_memory": ltm_metrics,
                "lmstudio": lm_status,
                "brain_state_file": self.brain_state_path.name,
                "loaded_from_disk": self.loaded_from_disk,
                "steps": self.default_steps,
                "vocab_size": self.encoder.vocab_size,
                "base_vocab_size": self.base_vocab_size,
                "oov_count": len(self.oov_terms),
                "memory_buffer_size": len(self.trainer.memory_buffer),
                "kuramoto_r": round(dec.kuramoto_r, 4),
                "mean_phase_rad": round(dec.mean_phase_rad, 4),
                "mean_phase_deg": round(dec.mean_phase_deg, 2),
                "phase_entropy_bits": round(dec.phase_entropy_bits, 4),
                "phase_entropy_norm": round(dec.phase_entropy_normalized, 4),
                "tension_index": round(dec.tension_index, 4),
                "convergence_delta_l2": round(self.last_convergence_delta_l2, 4),
                "convergence_delta_rms": round(self.last_convergence_delta_rms, 6),
                "dominant_sector": {
                    "index": dec.dominant_sector_index,
                    "short": QUADRITARY_SHORT_LABELS[dec.dominant_sector_index],
                    "label": dec.dominant_sector_label,
                },
                "coexistence_state": dec.coexistence_state,
                "sectors": [
                    {
                        "index": q,
                        "short": QUADRITARY_SHORT_LABELS[q],
                        "label": QUADRITARY_LABELS[q],
                        "angle_deg": float(math.degrees(CARDINAL_ANGLES_RAD[q])),
                        "pct": round(dec.sector_percentages[QUADRITARY_LABELS[q]], 2),
                        "cos": round(dec.sector_cosine_means[QUADRITARY_LABELS[q]], 3),
                    }
                    for q in range(4)
                ],
                "params": params_out,
                "neuron_phases_rad": radar_phases,
            }


# =============================================================================
# Integriertes Dark-Mode Split-Screen Frontend (HTML5 Canvas, Memory-Panels, Dream)
# =============================================================================

FRONTEND_HTML: str = r"""<!DOCTYPE html>
<html lang="de">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="description" content="QNN Sprachdialog, Arbeits- und Langzeitgedächtnis-Intensität sowie Traum-Konsolidierung im komplexen Phasenraum." />
  <title>QNN Sprachdialog · Gedächtnis &amp; Traum-Konsolidierung</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg-app: #0b0d10;
      --bg-panel: #111419;
      --bg-surface: #171b22;
      --bg-surface-hover: #1e232c;
      --bg-input: #0e1116;

      --border-subtle: rgba(255, 255, 255, 0.08);
      --border-strong: rgba(255, 255, 255, 0.16);

      --text-primary: #edf1f5;
      --text-secondary: #9aa4b2;
      --text-muted: #657181;

      --axis-ja: #2dd4bf;
      --axis-ja-soft: rgba(45, 212, 191, 0.13);
      --axis-nein: #f06449;
      --axis-nein-soft: rgba(240, 100, 73, 0.14);
      --axis-ambiv: #e2b340;
      --axis-ambiv-soft: rgba(226, 179, 64, 0.14);
      --axis-holo: #38bdf8;
      --axis-holo-soft: rgba(56, 189, 248, 0.14);
      --axis-dialectic: #f59e0b;
      --axis-dialectic-soft: rgba(245, 158, 11, 0.15);
      --axis-dream: #60a5fa;
      --axis-dream-soft: rgba(96, 165, 250, 0.15);

      --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --radius-sm: 6px;
      --radius-md: 10px;
      --radius-lg: 14px;
    }

    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    html, body {
      height: 100%;
      background: var(--bg-app);
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.58;
      -webkit-font-smoothing: antialiased;
    }

    .app-shell {
      display: grid;
      grid-template-columns: minmax(0, 1.12fr) minmax(390px, 0.88fr);
      height: 100dvh;
      overflow: hidden;
    }

    /* ==================== LINKE SPALTE: DIALOG ==================== */
    .chat-pane {
      display: flex;
      flex-direction: column;
      height: 100%;
      min-height: 0;
      background: var(--bg-app);
      border-right: 1px solid var(--border-subtle);
    }

    .pane-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      padding: 15px 24px;
      background: var(--bg-panel);
      border-bottom: 1px solid var(--border-subtle);
      flex-shrink: 0;
    }

    .brand h1 {
      font-size: 15px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }

    .brand p {
      font-size: 12px;
      color: var(--text-muted);
      margin-top: 2px;
    }

    .header-right {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .session-meta {
      display: flex;
      align-items: center;
      gap: 11px;
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--text-secondary);
      white-space: nowrap;
    }

    .session-meta strong { color: var(--text-primary); }

    .voice-toggle {
      appearance: none;
      background: var(--bg-surface);
      color: var(--text-secondary);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 5px 9px;
      font-size: 11.5px;
      font-family: var(--font-sans);
      cursor: pointer;
      transition: background 140ms ease, color 140ms ease;
    }

    .voice-toggle:hover { background: var(--bg-surface-hover); color: var(--text-primary); }
    .voice-toggle.active {
      background: var(--axis-ja-soft);
      color: var(--axis-ja);
      border-color: rgba(45, 212, 191, 0.35);
    }

    .chat-feed {
      flex: 1 1 auto;
      min-height: 0;
      overflow-y: auto;
      padding: 22px 24px 16px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      scroll-behavior: smooth;
    }

    .chat-feed::-webkit-scrollbar,
    .telemetry-pane::-webkit-scrollbar { width: 6px; }
    .chat-feed::-webkit-scrollbar-thumb,
    .telemetry-pane::-webkit-scrollbar-thumb {
      background: rgba(255, 255, 255, 0.12);
      border-radius: 3px;
    }

    .empty-state {
      margin: auto 0;
      padding: 24px;
      background: var(--bg-panel);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      max-width: 640px;
    }

    .empty-state h2 { font-size: 15px; font-weight: 600; margin-bottom: 6px; }
    .empty-state p { color: var(--text-secondary); font-size: 13px; margin-bottom: 16px; }

    .starter-grid { display: flex; flex-wrap: wrap; gap: 8px; }

    .starter-chip {
      appearance: none;
      background: var(--bg-surface);
      color: var(--text-secondary);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 7px 11px;
      font-size: 12.5px;
      font-family: var(--font-sans);
      cursor: pointer;
      transition: background 140ms ease, color 140ms ease, border-color 140ms ease;
    }

    .starter-chip:hover {
      background: var(--bg-surface-hover);
      color: var(--text-primary);
      border-color: var(--border-strong);
    }

    .msg-row {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-width: 86%;
      animation: fadeSlide 180ms ease-out;
    }

    @keyframes fadeSlide {
      from { opacity: 0; transform: translateY(5px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .msg-row.user { align-self: flex-end; align-items: flex-end; }
    .msg-row.assistant { align-self: flex-start; align-items: stretch; max-width: 92%; width: 100%; }

    .msg-bubble.user {
      background: #1c2430;
      border: 1px solid rgba(255, 255, 255, 0.1);
      padding: 11px 15px;
      border-radius: var(--radius-md) var(--radius-md) 3px var(--radius-md);
      font-size: 13.5px;
      white-space: pre-wrap;
    }

    .msg-bubble.assistant {
      background: var(--bg-panel);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 15px 17px;
      display: flex;
      flex-direction: column;
      gap: 11px;
    }

    .msg-bubble.assistant.dream-bubble {
      background: #121821;
      border-color: rgba(96, 165, 250, 0.24);
    }

    .assistant-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }

    .logic-badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11.5px;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 4px;
      font-family: var(--font-mono);
    }

    .logic-badge .dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
    .logic-badge.ja { background: var(--axis-ja-soft); color: var(--axis-ja); }
    .logic-badge.nein { background: var(--axis-nein-soft); color: var(--axis-nein); }
    .logic-badge.ambiv { background: var(--axis-ambiv-soft); color: var(--axis-ambiv); }
    .logic-badge.holo { background: var(--axis-holo-soft); color: var(--axis-holo); }
    .logic-badge.dialectic { background: var(--axis-dialectic-soft); color: var(--axis-dialectic); }
    .logic-badge.dream { background: var(--axis-dream-soft); color: var(--axis-dream); }

    .assistant-top-tools { display: flex; align-items: center; gap: 8px; }

    .btn-speak {
      appearance: none;
      background: var(--bg-surface);
      color: var(--text-secondary);
      border: 1px solid var(--border-subtle);
      border-radius: 4px;
      padding: 3px 8px;
      font-size: 11.5px;
      font-family: var(--font-sans);
      cursor: pointer;
    }

    .btn-speak:hover { background: var(--bg-surface-hover); color: var(--text-primary); }
    .btn-speak.speaking {
      background: var(--axis-holo-soft);
      color: var(--axis-holo);
      border-color: rgba(56, 189, 248, 0.35);
    }

    .assistant-text {
      color: var(--text-primary);
      font-size: 14px;
      line-height: 1.66;
      min-height: 22px;
    }

    .streaming-caret {
      display: inline-block;
      width: 2px;
      height: 14px;
      margin-left: 3px;
      vertical-align: -2px;
      background: var(--text-secondary);
      animation: blink 750ms steps(2, start) infinite;
    }

    @keyframes blink { to { opacity: 0; } }

    .assistant-footer {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
      padding-top: 9px;
      border-top: 1px solid var(--border-subtle);
    }

    .action-group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

    .btn-ghost {
      appearance: none;
      background: var(--bg-surface);
      color: var(--text-secondary);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 4px 9px;
      font-size: 11.5px;
      font-family: var(--font-sans);
      font-weight: 500;
      cursor: pointer;
    }

    .btn-ghost:hover:not(:disabled) {
      background: var(--bg-surface-hover);
      color: var(--text-primary);
      border-color: var(--border-strong);
    }

    .btn-ghost:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-phase-log { font-family: var(--font-mono); font-size: 11px; color: var(--text-muted); }
    .train-status { font-family: var(--font-mono); font-size: 11px; color: var(--axis-ja); }

    .phase-log-drawer {
      display: none;
      flex-direction: column;
      gap: 7px;
      padding: 10px 12px;
      background: var(--bg-app);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-secondary);
    }

    .phase-log-drawer.open { display: flex; }
    .phase-log-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .phase-log-label { color: var(--text-muted); font-size: 10px; text-transform: uppercase; letter-spacing: 0.04em; }

    .traj-chain { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
    .traj-step {
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: 4px;
      padding: 2px 6px;
      color: var(--text-primary);
    }
    .traj-step .deg { color: var(--text-muted); margin-left: 4px; }
    .traj-arrow { color: var(--text-muted); }

    .train-drawer {
      display: none;
      flex-direction: column;
      gap: 8px;
      padding: 10px 12px;
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
    }
    .train-drawer.open { display: flex; }
    .train-drawer-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

    .quad-btn {
      appearance: none;
      background: var(--bg-panel);
      color: var(--text-secondary);
      border: 1px solid var(--border-subtle);
      border-radius: 4px;
      padding: 4px 8px;
      font-size: 11.5px;
      cursor: pointer;
    }
    .quad-btn:hover { background: var(--bg-surface-hover); color: var(--text-primary); }

    .train-input {
      flex: 1 1 160px;
      background: var(--bg-input);
      color: var(--text-primary);
      border: 1px solid var(--border-subtle);
      border-radius: 4px;
      padding: 5px 9px;
      font-size: 12px;
      outline: none;
    }

    .composer {
      padding: 14px 24px 16px;
      background: var(--bg-panel);
      border-top: 1px solid var(--border-subtle);
      flex-shrink: 0;
    }

    .composer-form {
      display: flex;
      align-items: flex-end;
      gap: 8px;
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 8px 10px 8px 14px;
    }
    .composer-form:focus-within { border-color: var(--border-strong); }

    #chat-input {
      flex: 1 1 auto;
      background: transparent;
      border: none;
      outline: none;
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 13.5px;
      line-height: 1.45;
      resize: none;
      max-height: 120px;
      padding: 4px 0;
    }
    #chat-input::placeholder { color: var(--text-muted); }

    #mic-btn {
      appearance: none;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 34px;
      height: 34px;
      background: var(--bg-surface);
      color: var(--text-secondary);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      cursor: pointer;
      flex-shrink: 0;
    }
    #mic-btn:hover:not(:disabled) { background: var(--bg-surface-hover); color: var(--text-primary); }
    #mic-btn.listening {
      background: var(--axis-nein-soft);
      color: var(--axis-nein);
      border-color: rgba(240, 100, 73, 0.45);
    }
    #mic-btn:disabled { opacity: 0.35; cursor: not-allowed; }

    #send-btn {
      appearance: none;
      background: var(--text-primary);
      color: #0b0d10;
      border: none;
      border-radius: var(--radius-sm);
      padding: 8px 16px;
      height: 34px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      flex-shrink: 0;
    }
    #send-btn:disabled { opacity: 0.35; cursor: not-allowed; }
    #send-btn.stop-mode {
      background: rgba(240, 100, 73, 0.22);
      color: #fca5a5;
      border: 1px solid rgba(240, 100, 73, 0.55);
    }
    #send-btn.stop-mode:hover {
      background: rgba(240, 100, 73, 0.34);
      color: #ffffff;
    }

    /* Live-Gedankenprozess-Box während der Antwortgenerierung */
    .thought-live-box {
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding: 12px 14px;
      background: var(--bg-surface);
      border: 1px solid rgba(56, 189, 248, 0.28);
      border-radius: var(--radius-md);
      font-size: 12px;
      color: var(--text-secondary);
    }
    .thought-live-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--axis-holo);
    }
    .thought-live-title {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-weight: 600;
    }
    .thought-pulse {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--axis-holo);
      box-shadow: 0 0 8px rgba(56, 189, 248, 0.75);
      animation: qnnPulse 1.2s ease-in-out infinite;
    }
    @keyframes qnnPulse {
      0%, 100% { opacity: 0.35; transform: scale(0.85); }
      50% { opacity: 1; transform: scale(1.15); }
    }
    .thought-steps {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .thought-step {
      display: flex;
      align-items: flex-start;
      gap: 8px;
      padding: 6px 8px;
      border-radius: var(--radius-sm);
      background: var(--bg-app);
      border: 1px solid var(--border-subtle);
      transition: border-color 180ms ease, opacity 180ms ease;
    }
    .thought-step.pending { opacity: 0.52; }
    .thought-step.active {
      opacity: 1;
      border-color: rgba(56, 189, 248, 0.42);
    }
    .thought-step.done {
      opacity: 0.92;
      border-color: rgba(45, 212, 191, 0.35);
    }
    .thought-step-icon {
      font-family: var(--font-mono);
      font-size: 11px;
      min-width: 14px;
      color: var(--text-muted);
      padding-top: 1px;
    }
    .thought-step.active .thought-step-icon { color: var(--axis-holo); }
    .thought-step.done .thought-step-icon { color: var(--axis-ja); }
    .thought-step-body { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
    .thought-step-name { font-weight: 600; font-size: 12px; color: var(--text-primary); }
    .thought-step-detail {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-muted);
      word-break: break-word;
    }
    .abort-note {
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--text-muted);
      padding: 6px 10px;
      border-left: 2px solid var(--axis-nein);
      background: rgba(240, 100, 73, 0.06);
      border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    }

    .stt-hint {
      margin-top: 5px;
      font-size: 11px;
      font-family: var(--font-mono);
      color: var(--text-muted);
      min-height: 14px;
    }

    /* ==================== RECHTE SPALTE: GEDÄCHTNIS, RADAR & TRAUM ==================== */
    .telemetry-pane {
      display: flex;
      flex-direction: column;
      gap: 14px;
      height: 100%;
      min-height: 0;
      overflow-y: auto;
      padding: 16px 22px 24px;
      background: var(--bg-panel);
    }

    .section-block { display: flex; flex-direction: column; gap: 8px; }
    .section-header { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    .section-title {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
    }
    .section-sub { font-size: 11.5px; color: var(--text-secondary); }

    /* Synapsen-Karte */
    .synapse-card {
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 10px 14px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .synapse-primary { font-family: var(--font-mono); font-size: 12px; font-weight: 600; color: var(--text-primary); }
    .synapse-primary .sep { color: var(--text-muted); margin: 0 6px; }
    .synapse-secondary { font-size: 11.5px; color: var(--text-secondary); }

    /* Gedächtnis-Panels (Arbeits- & Langzeitgedächtnis) */
    .memory-card {
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .memory-meter-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
    }

    .memory-status {
      font-size: 12.5px;
      font-weight: 500;
      color: var(--text-primary);
    }

    .memory-pct {
      font-family: var(--font-mono);
      font-size: 14px;
      font-weight: 600;
      color: var(--text-primary);
    }

    .meter-track {
      height: 8px;
      width: 100%;
      background: rgba(255, 255, 255, 0.07);
      border-radius: 4px;
      overflow: hidden;
    }

    .meter-fill {
      height: 100%;
      width: 0%;
      border-radius: 4px;
      transition: width 420ms cubic-bezier(0.22, 1, 0.36, 1);
    }

    .meter-fill.wm { background: linear-gradient(90deg, #e2b340, #2dd4bf); }
    .meter-fill.ltm { background: linear-gradient(90deg, #38bdf8, #2dd4bf); }

    .mini-concept-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .mini-concept-row {
      display: grid;
      grid-template-columns: minmax(90px, 1fr) 92px auto;
      align-items: center;
      gap: 8px;
      font-size: 12px;
    }

    .mini-concept-name {
      color: var(--text-secondary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .mini-bar-track {
      height: 5px;
      background: rgba(255, 255, 255, 0.06);
      border-radius: 3px;
      overflow: hidden;
    }

    .mini-bar-fill {
      height: 100%;
      border-radius: 3px;
      transition: width 350ms ease;
    }

    .mini-bar-fill.wm { background: var(--axis-ambiv); }
    .mini-bar-fill.deep { background: var(--axis-ja); }
    .mini-bar-fill.solid { background: var(--axis-holo); }
    .mini-bar-fill.transient { background: var(--text-muted); }

    .mini-concept-tag {
      font-size: 10.5px;
      font-family: var(--font-mono);
      color: var(--text-muted);
      text-align: right;
      min-width: 84px;
    }

    .mini-concept-tag.deep { color: var(--axis-ja); }
    .mini-concept-tag.solid { color: var(--axis-holo); }
    .mini-concept-tag.transient { color: var(--text-muted); }

    .empty-mini {
      font-size: 12px;
      color: var(--text-muted);
    }

    /* Traum-Button */
    #dream-btn {
      appearance: none;
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      background: rgba(56, 189, 248, 0.14);
      color: #bae6fd;
      border: 1px solid rgba(56, 189, 248, 0.34);
      border-radius: var(--radius-md);
      padding: 10px 14px;
      font-size: 13px;
      font-weight: 600;
      font-family: var(--font-sans);
      cursor: pointer;
      transition: background 160ms ease, transform 100ms ease;
    }

    #dream-btn:hover:not(:disabled) {
      background: rgba(56, 189, 248, 0.22);
    }

    #dream-btn:active:not(:disabled) { transform: translateY(1px); }
    #dream-btn:disabled { opacity: 0.5; cursor: wait; }

    #ltm-reset-btn {
      appearance: none;
      width: 100%;
      background: rgba(240, 100, 73, 0.10);
      color: var(--axis-nein);
      border: 1px solid rgba(240, 100, 73, 0.28);
      border-radius: var(--radius-sm);
      padding: 7px 12px;
      font-size: 12px;
      font-weight: 500;
      font-family: var(--font-sans);
      cursor: pointer;
      transition: background 150ms ease;
    }
    #ltm-reset-btn:hover:not(:disabled) { background: rgba(240, 100, 73, 0.20); }
    #ltm-reset-btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .ltm-reset-status {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--axis-ja);
      min-height: 0;
    }

    /* Radar */
    .radar-wrap {
      position: relative;
      width: 100%;
      max-width: 280px;
      aspect-ratio: 1 / 1;
      margin: 0 auto;
      background: var(--bg-app);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      padding: 8px;
    }

    #phase-radar { width: 100%; height: 100%; display: block; }

    /* 4-Sektoren-Verteilung */
    .sector-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 11px 14px;
    }

    .sector-item { display: flex; flex-direction: column; gap: 4px; }
    .sector-row-head { display: flex; justify-content: space-between; font-size: 12px; }
    .sector-name { color: var(--text-secondary); }
    .sector-pct { font-family: var(--font-mono); font-size: 11.5px; color: var(--text-primary); }

    .bar-track { height: 6px; background: rgba(255, 255, 255, 0.06); border-radius: 3px; overflow: hidden; }
    .bar-fill { height: 100%; width: 0%; border-radius: 3px; transition: width 320ms cubic-bezier(0.22, 1, 0.36, 1); }
    .bar-fill.ja { background: var(--axis-ja); }
    .bar-fill.nein { background: var(--axis-nein); }
    .bar-fill.ambiv { background: var(--axis-ambiv); }
    .bar-fill.holo { background: var(--axis-holo); }

    /* LM Studio Hybrid-Kopplung */
    .lm-panel {
      display: flex;
      flex-direction: column;
      gap: 9px;
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 12px 14px;
    }

    .lm-status-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }

    .lm-badge {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12px;
      font-weight: 500;
      color: var(--text-primary);
      min-width: 0;
    }

    .lm-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      flex-shrink: 0;
      background: var(--axis-nein);
    }

    .lm-dot.online { background: var(--axis-ja); }

    .lm-model-name {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-secondary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 210px;
    }

    .lm-url-row {
      display: flex;
      align-items: center;
      gap: 6px;
    }

    #lm-url-input {
      flex: 1 1 auto;
      min-width: 0;
      background: var(--bg-input);
      color: var(--text-primary);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 5px 8px;
      font-family: var(--font-mono);
      font-size: 11px;
      outline: none;
    }

    #lm-url-input:focus { border-color: var(--border-strong); }

    #lm-check-btn {
      appearance: none;
      background: var(--bg-panel);
      color: var(--text-secondary);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 5px 10px;
      font-size: 11.5px;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      flex-shrink: 0;
    }

    #lm-check-btn:hover:not(:disabled) {
      background: var(--bg-surface-hover);
      color: var(--text-primary);
      border-color: var(--border-strong);
    }

    .mode-switch {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 4px;
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 3px;
    }

    .mode-btn {
      appearance: none;
      background: transparent;
      color: var(--text-muted);
      border: none;
      border-radius: 4px;
      padding: 6px 8px;
      font-size: 11.5px;
      font-weight: 500;
      font-family: var(--font-sans);
      cursor: pointer;
      transition: background 140ms ease, color 140ms ease;
    }

    .mode-btn:hover { color: var(--text-secondary); }
    .mode-btn.active {
      background: var(--bg-surface-hover);
      color: var(--text-primary);
    }

    .origin-tag {
      display: inline-block;
      padding: 1px 6px;
      border-radius: 4px;
      font-family: var(--font-mono);
      font-size: 10.5px;
    }
    .origin-tag.lmstudio { background: var(--axis-ja-soft); color: var(--axis-ja); }
    .origin-tag.qnn_native { background: var(--axis-holo-soft); color: var(--axis-holo); }

    /* Dynamik-Steuerung */
    .controls-panel {
      display: flex;
      flex-direction: column;
      gap: 9px;
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 12px 14px;
    }

    .slider-row {
      display: grid;
      grid-template-columns: 124px 1fr 56px;
      align-items: center;
      gap: 10px;
    }

    .slider-label { font-size: 12px; color: var(--text-secondary); }
    .slider-val { font-family: var(--font-mono); font-size: 11.5px; color: var(--text-primary); text-align: right; }

    input[type="range"] {
      -webkit-appearance: none;
      appearance: none;
      width: 100%;
      height: 4px;
      background: rgba(255, 255, 255, 0.14);
      border-radius: 2px;
      outline: none;
      cursor: pointer;
    }
    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 13px;
      height: 13px;
      border-radius: 50%;
      background: var(--text-primary);
      border: 2px solid var(--bg-app);
    }
    input[type="range"]::-moz-range-thumb {
      width: 13px;
      height: 13px;
      border-radius: 50%;
      background: var(--text-primary);
      border: 2px solid var(--bg-app);
    }

    .controls-footer {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding-top: 8px;
      border-top: 1px solid var(--border-subtle);
    }

    .param-hint { font-size: 11.5px; color: var(--text-muted); }

    #reset-btn {
      appearance: none;
      background: rgba(240, 100, 73, 0.12);
      color: var(--axis-nein);
      border: 1px solid rgba(240, 100, 73, 0.28);
      border-radius: var(--radius-sm);
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
    }
    #reset-btn:hover { background: rgba(240, 100, 73, 0.22); }

    @media (max-width: 980px) {
      .app-shell { grid-template-columns: 1fr; height: auto; overflow: visible; }
      .chat-pane { height: 70dvh; border-right: none; border-bottom: 1px solid var(--border-subtle); }
      .telemetry-pane { height: auto; overflow: visible; }
    }
  </style>
</head>
<body>
  <main class="app-shell">
    <!-- LINKE SPALTE: NATÜRLICHER DIALOG -->
    <section class="chat-pane" aria-label="QNN Sprachdialog">
      <header class="pane-header">
        <div class="brand">
          <h1>QNN Sprachdialog</h1>
          <p>Autonomes Quadritäres Netzwerk mit Arbeits- &amp; Langzeitgedächtnis</p>
        </div>
        <div class="header-right">
          <div class="session-meta">
            <span>Zug <strong id="meta-turn">0</strong></span>
            <span>Lexikon <strong id="meta-vocab">317</strong></span>
            <span>Träume <strong id="meta-dreams">0</strong></span>
          </div>
          <button id="auto-tts-btn" type="button" class="voice-toggle">Auto-Vorlesen</button>
        </div>
      </header>

      <div id="chat-feed" class="chat-feed">
        <div id="empty-state" class="empty-state">
          <h2>Bereit für einen freien Dialog</h2>
          <p>
            Schreibe eine Frage, widersprich, wäge ab oder nutze das Mikrofon. Das QNN reagiert
            autonom auf alle vier logischen Richtungen und merkt sich wichtige Konzepte über
            Training oder die Traum-Konsolidierung dauerhaft.
          </p>
          <div class="starter-grid">
            <button type="button" class="starter-chip" data-prompt="Warum sind Wahrheit, Klarheit und Vertrauen so wichtig für gute Entscheidungen?">Zustimmung · Wahrheit &amp; Vertrauen</button>
            <button type="button" class="starter-chip" data-prompt="Nein, dieser Plan hat einen ernsten Widerspruch, zu viel Risiko und klare Grenzen.">Widerspruch · Risiko &amp; Grenze</button>
            <button type="button" class="starter-chip" data-prompt="Ist ein Paradoxon in der Schwebe eher Ambivalenz, Offenheit oder Ungewissheit?">Ambivalenz · Paradoxon</button>
            <button type="button" class="starter-chip" data-prompt="Wie verbinden sich Mensch, Sprache, Synthese und Bewusstsein zu einer Ganzheit?">Holistisch · Bewusstsein</button>
            <button type="button" class="starter-chip" data-prompt="Einerseits spüre ich Hoffnung und Klarheit, andererseits auch Zweifel und Kritik.">Dialektik · Hoffnung vs. Zweifel</button>
          </div>
        </div>
      </div>

      <footer class="composer">
        <form id="chat-form" class="composer-form">
          <textarea
            id="chat-input"
            rows="1"
            placeholder="Nachricht schreiben oder per Mikrofon sprechen… (Enter = Senden)"
            aria-label="Nachricht eingeben"
          ></textarea>
          <button id="mic-btn" type="button" title="Spracheingabe (de-DE)" aria-label="Mikrofon starten">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/>
              <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
              <line x1="12" x2="12" y1="19" y2="22"/>
            </svg>
          </button>
          <button id="send-btn" type="submit">Senden</button>
        </form>
        <div id="stt-hint" class="stt-hint"></div>
      </footer>
    </section>

    <!-- RECHTE SPALTE: GEDÄCHTNIS-INTENSITÄT, TRAUM & RADAR -->
    <aside class="telemetry-pane" aria-label="Gedächtnis und Phasenraum">
      <div class="section-block">
        <div class="section-header">
          <span class="section-title">Synapsen-Architektur</span>
          <span id="device-badge" class="section-sub">low_rank · cpu</span>
        </div>
        <div class="synapse-card">
          <div id="synapse-primary" class="synapse-primary">
            10.000 Neuronen <span class="sep">|</span> 100.000.000 effektive Synapsen
          </div>
          <div id="synapse-secondary" class="synapse-secondary">
            2,56 Mio. aktive Rang-128-Basisparameter
          </div>
        </div>
      </div>

      <!-- ARBEITSGEDÄCHTNIS-PANEL -->
      <div class="section-block">
        <div class="section-header">
          <span class="section-title">Arbeitsgedächtnis (Präsenz &amp; Verblassung)</span>
          <span id="wm-status-label" class="section-sub">Ruhezustand</span>
        </div>
        <div class="memory-card">
          <div class="memory-meter-head">
            <span class="memory-status">Aktuelle Gedanken-Präsenz</span>
            <span id="wm-pct" class="memory-pct">0,0 %</span>
          </div>
          <div class="meter-track">
            <div id="wm-bar" class="meter-fill wm"></div>
          </div>
          <div id="wm-concepts" class="mini-concept-list">
            <span class="empty-mini">Noch keine aktiven Gesprächsbegriffe im Fokus.</span>
          </div>
        </div>
      </div>

      <!-- LANGZEITGEDÄCHTNIS-PANEL -->
      <div class="section-block">
        <div class="section-header">
          <span class="section-title">Langzeitgedächtnis (Speicherfestigkeit)</span>
          <span id="ltm-status-label" class="section-sub">Im Aufbau</span>
        </div>
        <div class="memory-card">
          <div class="memory-meter-head">
            <span class="memory-status">Synaptische Verankerung</span>
            <span id="ltm-pct" class="memory-pct">0,0 %</span>
          </div>
          <div class="meter-track">
            <div id="ltm-bar" class="meter-fill ltm"></div>
          </div>
          <div id="ltm-concepts" class="mini-concept-list">
            <span class="empty-mini">Wird geladen…</span>
          </div>
          <button id="dream-btn" type="button">
            Traum-Konsolidierung (Arbeits- → Langzeitgedächtnis)
          </button>
          <button id="ltm-reset-btn" type="button">
            Langzeitgedächtnis zurücksetzen
          </button>
          <div id="ltm-reset-status" class="ltm-reset-status" aria-live="polite"></div>
        </div>
      </div>

      <!-- EINHEITSKREIS-RADAR -->
      <div class="section-block">
        <div class="section-header">
          <span class="section-title">Phasenraum-Radar (500 Neuronen)</span>
          <span id="radar-dominant-label" class="section-sub">Ruhezustand</span>
        </div>
        <div class="radar-wrap">
          <canvas id="phase-radar" aria-label="Einheitskreis-Phasenradar"></canvas>
        </div>
      </div>

      <!-- 4-SEKTOREN-BALANCE -->
      <div class="section-block">
        <div class="section-header">
          <span class="section-title">Logik-Balance</span>
          <span id="coexistence-pill" class="section-sub">Ausgeglichen</span>
        </div>
        <div class="sector-list">
          <div class="sector-item">
            <div class="sector-row-head">
              <span class="sector-name">Affirmativ / Ja</span>
              <span id="sec-pct-0" class="sector-pct">0,0 %</span>
            </div>
            <div class="bar-track"><div id="sec-bar-0" class="bar-fill ja"></div></div>
          </div>
          <div class="sector-item">
            <div class="sector-row-head">
              <span class="sector-name">Negation / Nein</span>
              <span id="sec-pct-1" class="sector-pct">0,0 %</span>
            </div>
            <div class="bar-track"><div id="sec-bar-1" class="bar-fill nein"></div></div>
          </div>
          <div class="sector-item">
            <div class="sector-row-head">
              <span class="sector-name">Ambivalenz / Weder-Noch</span>
              <span id="sec-pct-2" class="sector-pct">0,0 %</span>
            </div>
            <div class="bar-track"><div id="sec-bar-2" class="bar-fill ambiv"></div></div>
          </div>
          <div class="sector-item">
            <div class="sector-row-head">
              <span class="sector-name">Holistisch / Alles-auf-einmal</span>
              <span id="sec-pct-3" class="sector-pct">0,0 %</span>
            </div>
            <div class="bar-track"><div id="sec-bar-3" class="bar-fill holo"></div></div>
          </div>
        </div>
      </div>

      <!-- LM STUDIO HYBRID-KOPPLUNG -->
      <div class="section-block">
        <div class="section-header">
          <span class="section-title">Sprachmodell-Kopplung (LM Studio)</span>
          <span id="lm-active-mode-label" class="section-sub">Prüfe…</span>
        </div>
        <div class="lm-panel">
          <div class="lm-status-row">
            <div class="lm-badge">
              <span id="lm-dot" class="lm-dot"></span>
              <span id="lm-status-text">Nicht verbunden</span>
            </div>
            <span id="lm-model-name" class="lm-model-name" title="Geladenes LM Studio Modell">—</span>
          </div>
          <div class="lm-url-row">
            <input
              id="lm-url-input"
              type="text"
              value="http://127.0.0.1:1234/v1"
              placeholder="http://127.0.0.1:1234/v1"
              aria-label="LM Studio Server-URL"
            />
            <button id="lm-check-btn" type="button">Neu prüfen</button>
          </div>
          <div class="mode-switch" role="group" aria-label="Sprachgenerierungs-Modus">
            <button id="mode-hybrid-btn" type="button" class="mode-btn active">Hybrid: QNN + LM Studio</button>
            <button id="mode-native-btn" type="button" class="mode-btn">Nativ: Reines QNN</button>
          </div>
        </div>
      </div>

      <!-- DYNAMIK-STEUERUNG -->
      <div class="section-block">
        <div class="section-header">
          <span class="section-title">Dynamik-Steuerung</span>
          <span id="persist-badge" class="section-sub">qnn_brain_state.pt</span>
        </div>
        <div class="controls-panel">
          <div class="slider-row">
            <label class="slider-label" for="slider-steps">Denkschritte</label>
            <input id="slider-steps" type="range" min="4" max="50" step="1" value="18" />
            <span id="val-steps" class="slider-val">18</span>
          </div>
          <div class="slider-row">
            <label class="slider-label" for="slider-a">Eigenresonanz</label>
            <input id="slider-a" type="range" min="0.00" max="2.50" step="0.05" value="1.20" />
            <span id="val-a" class="slider-val">1.20</span>
          </div>
          <div class="slider-row">
            <label class="slider-label" for="slider-b">Kontrast-Anteil</label>
            <input id="slider-b" type="range" min="0.000" max="0.100" step="0.002" value="0.016" />
            <span id="val-b" class="slider-val">0.016</span>
          </div>
          <div class="slider-row">
            <label class="slider-label" for="slider-c">Nichtlinearität</label>
            <input id="slider-c" type="range" min="0.000" max="0.040" step="0.001" value="0.007" />
            <span id="val-c" class="slider-val">0.007</span>
          </div>
          <div class="slider-row">
            <label class="slider-label" for="slider-d">Gedächtnis-Tiefe</label>
            <input id="slider-d" type="range" min="0.00" max="1.50" step="0.05" value="0.55" />
            <span id="val-d" class="slider-val">0.55</span>
          </div>
          <div class="controls-footer">
            <span id="param-sync-status" class="param-hint">Bereit</span>
            <button id="reset-btn" type="button">Arbeitsgedächtnis leeren</button>
          </div>
        </div>
      </div>
    </aside>
  </main>

  <script>
    (() => {
      const AXIS_COLORS = ["#2dd4bf", "#f06449", "#e2b340", "#38bdf8"];

      const chatFeed = document.getElementById("chat-feed");
      const emptyState = document.getElementById("empty-state");
      const chatForm = document.getElementById("chat-form");
      const chatInput = document.getElementById("chat-input");
      const sendBtn = document.getElementById("send-btn");
      const micBtn = document.getElementById("mic-btn");
      const sttHint = document.getElementById("stt-hint");
      const autoTtsBtn = document.getElementById("auto-tts-btn");
      const resetBtn = document.getElementById("reset-btn");
      const dreamBtn = document.getElementById("dream-btn");

      const lmDot = document.getElementById("lm-dot");
      const lmStatusText = document.getElementById("lm-status-text");
      const lmModelName = document.getElementById("lm-model-name");
      const lmActiveModeLabel = document.getElementById("lm-active-mode-label");
      const lmUrlInput = document.getElementById("lm-url-input");
      const lmCheckBtn = document.getElementById("lm-check-btn");
      const modeHybridBtn = document.getElementById("mode-hybrid-btn");
      const modeNativeBtn = document.getElementById("mode-native-btn");

      const metaTurn = document.getElementById("meta-turn");
      const metaVocab = document.getElementById("meta-vocab");
      const metaDreams = document.getElementById("meta-dreams");
      const deviceBadge = document.getElementById("device-badge");
      const synapsePrimary = document.getElementById("synapse-primary");
      const synapseSecondary = document.getElementById("synapse-secondary");
      const persistBadge = document.getElementById("persist-badge");

      const wmStatusLabel = document.getElementById("wm-status-label");
      const wmPct = document.getElementById("wm-pct");
      const wmBar = document.getElementById("wm-bar");
      const wmConcepts = document.getElementById("wm-concepts");

      const ltmStatusLabel = document.getElementById("ltm-status-label");
      const ltmPct = document.getElementById("ltm-pct");
      const ltmBar = document.getElementById("ltm-bar");
      const ltmConcepts = document.getElementById("ltm-concepts");
      const ltmResetBtn = document.getElementById("ltm-reset-btn");
      const ltmResetStatus = document.getElementById("ltm-reset-status");

      const radarCanvas = document.getElementById("phase-radar");
      const radarCtx = radarCanvas.getContext("2d");
      const radarDominantLabel = document.getElementById("radar-dominant-label");
      const coexistencePill = document.getElementById("coexistence-pill");

      const sliderSteps = document.getElementById("slider-steps");
      const sliderA = document.getElementById("slider-a");
      const sliderB = document.getElementById("slider-b");
      const sliderC = document.getElementById("slider-c");
      const sliderD = document.getElementById("slider-d");
      const valSteps = document.getElementById("val-steps");
      const valA = document.getElementById("val-a");
      const valB = document.getElementById("val-b");
      const valC = document.getElementById("val-c");
      const valD = document.getElementById("val-d");
      const paramSyncStatus = document.getElementById("param-sync-status");

      let autoSpeak = false;
      let activeSpeakBtn = null;
      let targetPhases = [];
      let currentPhases = [];
      let targetR = 0;
      let currentR = 0;
      let targetMeanAngle = 0;
      let currentMeanAngle = 0;
      let isInitialized = false;
      let dreamPulseProgress = 0; // > 0 animiert visuellen Traum-Impuls auf dem Radar
      let isDreaming = false;
      let lastTurnCount = 0;
      let latestLMStatus = null;
      let activeChatAbortController = null;
      let activeChatRequestId = 0;
      let activeThoughtCtx = null;

      const radialOffsets = Array.from({ length: 500 }, (_, i) => {
        const s = Math.sin(i * 12.9898) * 43758.5453;
        return 0.78 + (s - Math.floor(s)) * 0.22;
      });

      function escapeHtml(text) {
        return String(text)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");
      }

      function fmtPct(v) {
        return `${Number(v || 0).toFixed(1).replace(".", ",")} %`;
      }

      function classifyAngleIndex(rad) {
        const w = ((rad % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
        if (w < Math.PI / 4 || w >= (7 * Math.PI) / 4) return 0;
        if (w < (3 * Math.PI) / 4) return 1;
        if (w < (5 * Math.PI) / 4) return 2;
        return 3;
      }

      function shortestAngleLerp(curr, target, alpha) {
        let diff = ((target - curr + Math.PI) % (2 * Math.PI)) - Math.PI;
        if (diff < -Math.PI) diff += 2 * Math.PI;
        return curr + diff * alpha;
      }

      // ==================== WEB SPEECH API (TTS & STT) ====================
      const hasTTS = typeof window !== "undefined" && "speechSynthesis" in window;
      const SpeechRec = typeof window !== "undefined"
        ? (window.SpeechRecognition || window.webkitSpeechRecognition)
        : null;

      function stopSpeaking() {
        if (hasTTS) window.speechSynthesis.cancel();
        if (activeSpeakBtn) {
          activeSpeakBtn.classList.remove("speaking");
          activeSpeakBtn.textContent = "Vorlesen";
          activeSpeakBtn = null;
        }
      }

      function speakText(text, btnEl) {
        if (!hasTTS) return;
        if (activeSpeakBtn === btnEl && window.speechSynthesis.speaking) {
          stopSpeaking();
          return;
        }
        stopSpeaking();
        const utter = new SpeechSynthesisUtterance(text);
        utter.lang = "de-DE";
        utter.rate = 1.02;
        const voices = window.speechSynthesis.getVoices();
        const deVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("de"));
        if (deVoice) utter.voice = deVoice;
        if (btnEl) {
          activeSpeakBtn = btnEl;
          btnEl.classList.add("speaking");
          btnEl.textContent = "Stopp";
        }
        utter.onend = () => stopSpeaking();
        utter.onerror = () => stopSpeaking();
        window.speechSynthesis.speak(utter);
      }

      autoTtsBtn.addEventListener("click", () => {
        if (!hasTTS) return;
        autoSpeak = !autoSpeak;
        autoTtsBtn.classList.toggle("active", autoSpeak);
        autoTtsBtn.textContent = autoSpeak ? "Auto-Vorlesen: An" : "Auto-Vorlesen";
        if (!autoSpeak) stopSpeaking();
      });

      let recognition = null;
      let isListening = false;
      if (SpeechRec) {
        recognition = new SpeechRec();
        recognition.lang = "de-DE";
        recognition.interimResults = true;
        recognition.continuous = false;
        recognition.onstart = () => {
          isListening = true;
          micBtn.classList.add("listening");
          sttHint.textContent = "Mikrofon aktiv – bitte sprechen…";
        };
        recognition.onresult = (event) => {
          let transcript = "";
          let isFinal = false;
          for (let i = event.resultIndex; i < event.results.length; i++) {
            transcript += event.results[i][0].transcript;
            if (event.results[i].isFinal) isFinal = true;
          }
          chatInput.value = transcript.trim();
          if (isFinal && chatInput.value.trim()) {
            sendMessage(chatInput.value);
          }
        };
        recognition.onerror = (e) => { sttHint.textContent = `Mikrofon: ${e.error}`; };
        recognition.onend = () => {
          isListening = false;
          micBtn.classList.remove("listening");
          setTimeout(() => { if (!isListening) sttHint.textContent = ""; }, 1800);
        };
        micBtn.addEventListener("click", () => {
          if (isListening) recognition.stop();
          else { stopSpeaking(); try { recognition.start(); } catch {} }
        });
      } else {
        micBtn.disabled = true;
      }

      // ==================== HTML5 CANVAS RADAR (INKL. TRAUM-IMPULS) ====================
      function resizeRadar() {
        const rect = radarCanvas.parentElement.getBoundingClientRect();
        const size = Math.max(180, Math.floor(rect.width - 16));
        const dpr = window.devicePixelRatio || 1;
        radarCanvas.width = Math.floor(size * dpr);
        radarCanvas.height = Math.floor(size * dpr);
        radarCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      function drawRadar() {
        const dpr = window.devicePixelRatio || 1;
        const w = radarCanvas.width / dpr;
        const h = radarCanvas.height / dpr;
        const cx = w / 2;
        const cy = h / 2;
        const radius = Math.min(w, h) * 0.37;

        radarCtx.clearRect(0, 0, w, h);

        currentR += (targetR - currentR) * 0.14;
        currentMeanAngle = shortestAngleLerp(currentMeanAngle, targetMeanAngle, 0.14);

        if (targetPhases.length > 0) {
          if (currentPhases.length !== targetPhases.length) {
            currentPhases = targetPhases.slice();
          } else {
            for (let i = 0; i < targetPhases.length; i++) {
              const drift = isDreaming ? Math.sin(performance.now() * 0.006 + i) * 0.04 : 0;
              currentPhases[i] = shortestAngleLerp(currentPhases[i], targetPhases[i] + drift, 0.15);
            }
          }
        } else {
          currentPhases = [];
        }

        // Konzentrische Referenzkreise
        [0.25, 0.5, 0.75, 1.0].forEach((frac, idx) => {
          radarCtx.beginPath();
          radarCtx.arc(cx, cy, radius * frac, 0, Math.PI * 2);
          radarCtx.strokeStyle = idx === 3 ? "rgba(255, 255, 255, 0.2)" : "rgba(255, 255, 255, 0.065)";
          radarCtx.lineWidth = idx === 3 ? 1.2 : 1;
          radarCtx.stroke();
        });

        // Visueller Traum-Impuls (sanft expandierende Welle)
        if (isDreaming || dreamPulseProgress > 0) {
          if (isDreaming) {
            dreamPulseProgress = ((performance.now() * 0.00085) % 1.0);
          } else {
            dreamPulseProgress += 0.018;
            if (dreamPulseProgress >= 1.0) dreamPulseProgress = 0;
          }
          if (dreamPulseProgress > 0) {
            const pRad = radius * (0.12 + dreamPulseProgress * 1.05);
            radarCtx.beginPath();
            radarCtx.arc(cx, cy, pRad, 0, Math.PI * 2);
            radarCtx.strokeStyle = `rgba(96, 165, 250, ${(1 - dreamPulseProgress) * 0.65})`;
            radarCtx.lineWidth = 2.2;
            radarCtx.stroke();
          }
        }

        const axes = [
          { angle: 0, label: "0° Ja", color: AXIS_COLORS[0], align: "left", base: "middle", dx: 9, dy: 0 },
          { angle: Math.PI / 2, label: "90° Nein", color: AXIS_COLORS[1], align: "center", base: "bottom", dx: 0, dy: -8 },
          { angle: Math.PI, label: "180° Weder", color: AXIS_COLORS[2], align: "right", base: "middle", dx: -9, dy: 0 },
          { angle: 1.5 * Math.PI, label: "270° Alles", color: AXIS_COLORS[3], align: "center", base: "top", dx: 0, dy: 8 },
        ];

        axes.forEach((ax) => {
          const xEnd = cx + Math.cos(ax.angle) * radius;
          const yEnd = cy - Math.sin(ax.angle) * radius;
          radarCtx.beginPath();
          radarCtx.moveTo(cx, cy);
          radarCtx.lineTo(xEnd, yEnd);
          radarCtx.strokeStyle = "rgba(255, 255, 255, 0.13)";
          radarCtx.lineWidth = 1;
          radarCtx.stroke();

          radarCtx.beginPath();
          radarCtx.arc(xEnd, yEnd, 2.5, 0, Math.PI * 2);
          radarCtx.fillStyle = ax.color;
          radarCtx.fill();

          radarCtx.font = "500 10px 'JetBrains Mono', monospace";
          radarCtx.fillStyle = ax.color;
          radarCtx.textAlign = ax.align;
          radarCtx.textBaseline = ax.base;
          radarCtx.fillText(ax.label, xEnd + ax.dx, yEnd + ax.dy);
        });

        for (let i = 0; i < currentPhases.length; i++) {
          const ph = currentPhases[i];
          const rDot = radius * radialOffsets[i];
          const px = cx + Math.cos(ph) * rDot;
          const py = cy - Math.sin(ph) * rDot;
          radarCtx.beginPath();
          radarCtx.arc(px, py, 1.6, 0, Math.PI * 2);
          radarCtx.fillStyle = AXIS_COLORS[classifyAngleIndex(ph)];
          radarCtx.globalAlpha = 0.54;
          radarCtx.fill();
        }
        radarCtx.globalAlpha = 1.0;

        if (isInitialized && currentR > 0.005) {
          const vx = cx + Math.cos(currentMeanAngle) * radius * currentR;
          const vy = cy - Math.sin(currentMeanAngle) * radius * currentR;
          const vecColor = AXIS_COLORS[classifyAngleIndex(currentMeanAngle)];
          radarCtx.beginPath();
          radarCtx.moveTo(cx, cy);
          radarCtx.lineTo(vx, vy);
          radarCtx.strokeStyle = "#edf1f5";
          radarCtx.lineWidth = 2.1;
          radarCtx.stroke();

          const headLen = 8.5;
          const ang = Math.atan2(vy - cy, vx - cx);
          radarCtx.beginPath();
          radarCtx.moveTo(vx, vy);
          radarCtx.lineTo(vx - headLen * Math.cos(ang - 0.36), vy - headLen * Math.sin(ang - 0.36));
          radarCtx.lineTo(vx - headLen * Math.cos(ang + 0.36), vy - headLen * Math.sin(ang + 0.36));
          radarCtx.closePath();
          radarCtx.fillStyle = vecColor;
          radarCtx.fill();
        }

        radarCtx.beginPath();
        radarCtx.arc(cx, cy, 3, 0, Math.PI * 2);
        radarCtx.fillStyle = isInitialized ? "#edf1f5" : "rgba(255, 255, 255, 0.35)";
        radarCtx.fill();

        requestAnimationFrame(drawRadar);
      }

      // ==================== TELEMETRIE- & GEDÄCHTNIS-UPDATE ====================
      function applyLMStudioStatus(lm) {
        if (!lm) return;
        latestLMStatus = lm;
        const isOnline = Boolean(lm.connected && lm.model);
        lmDot.classList.toggle("online", isOnline);
        lmStatusText.textContent = isOnline ? "Verbunden" : "Nicht verbunden";
        lmModelName.textContent = isOnline ? lm.model : (lm.error ? "Offline" : "Kein Modell");
        lmModelName.title = isOnline ? lm.model : (lm.error || "LM Studio nicht erreichbar");

        if (document.activeElement !== lmUrlInput && lm.base_url) {
          lmUrlInput.value = lm.base_url;
        }

        const hybridOn = Boolean(lm.hybrid_enabled);
        modeHybridBtn.classList.toggle("active", hybridOn);
        modeNativeBtn.classList.toggle("active", !hybridOn);

        if (lm.active_mode === "hybrid") {
          lmActiveModeLabel.textContent = "Hybrid aktiv";
          lmActiveModeLabel.style.color = "var(--axis-ja)";
        } else if (hybridOn && !isOnline) {
          lmActiveModeLabel.textContent = "Fallback: QNN-Nativ";
          lmActiveModeLabel.style.color = "var(--axis-ambiv)";
        } else {
          lmActiveModeLabel.textContent = "Nativ: Reines QNN";
          lmActiveModeLabel.style.color = "var(--axis-holo)";
        }
      }

      function applyState(state, syncSliders = false) {
        if (!state) return;
        isInitialized = Boolean(state.initialized);
        lastTurnCount = Number(state.turn_count ?? 0);
        targetR = state.kuramoto_r || 0;
        targetMeanAngle = state.mean_phase_rad || 0;
        targetPhases = Array.isArray(state.neuron_phases_rad) ? state.neuron_phases_rad : [];

        if (state.lmstudio) {
          applyLMStudioStatus(state.lmstudio);
        }

        metaTurn.textContent = String(state.turn_count ?? 0);
        metaVocab.textContent = `${state.vocab_size}${state.oov_count > 0 ? ` (+${state.oov_count})` : ""}`;
        if (state.long_term_memory) {
          metaDreams.textContent = String(state.long_term_memory.dream_count ?? 0);
        }

        if (state.synapses) {
          const syn = state.synapses;
          const nFmt = Number(syn.num_neurons).toLocaleString("de-DE");
          const effFmt = Number(syn.effective_synapses).toLocaleString("de-DE");
          synapsePrimary.innerHTML = `${nFmt} Neuronen <span class="sep">|</span> ${effFmt} effektive Synapsen`;
          if (syn.mode === "low_rank") {
            const mio = (syn.active_basis_params / 1e6).toFixed(2).replace(".", ",");
            synapseSecondary.textContent = `${mio} Mio. aktive Rang-${syn.rank}-Basisparameter`;
            deviceBadge.textContent = `low_rank r=${syn.rank} · ${state.device || "cpu"}`;
          } else {
            synapseSecondary.textContent = "Volle Synapsenmatrix aktiv";
            deviceBadge.textContent = `dense · ${state.device || "cpu"}`;
          }
        }

        // Arbeitsgedächtnis-Panel
        if (state.working_memory) {
          const wm = state.working_memory;
          wmStatusLabel.textContent = wm.status_label || "Ruhezustand";
          wmPct.textContent = fmtPct(wm.intensity_pct);
          wmBar.style.width = `${Math.max(0, Math.min(100, wm.intensity_pct || 0))}%`;

          if (Array.isArray(wm.active_concepts) && wm.active_concepts.length > 0) {
            wmConcepts.innerHTML = wm.active_concepts
              .map(
                (c) => `
                  <div class="mini-concept-row">
                    <span class="mini-concept-name">${escapeHtml(c.display)}</span>
                    <div class="mini-bar-track"><div class="mini-bar-fill wm" style="width:${c.presence_pct}%"></div></div>
                    <span class="mini-concept-tag">${fmtPct(c.presence_pct)}</span>
                  </div>`
              )
              .join("");
          } else {
            wmConcepts.innerHTML = `<span class="empty-mini">Noch keine aktiven Gesprächsbegriffe im Fokus.</span>`;
          }
        }

        // Langzeitgedächtnis-Panel
        if (state.long_term_memory) {
          const ltm = state.long_term_memory;
          ltmStatusLabel.textContent = `${ltm.status_label} · ${ltm.anchor_count} Anker`;
          ltmPct.textContent = fmtPct(ltm.intensity_pct);
          ltmBar.style.width = `${Math.max(0, Math.min(100, ltm.intensity_pct || 0))}%`;
          persistBadge.textContent = ltm.persisted ? "Gespeichert (qnn_brain_state.pt)" : "Im Arbeitsspeicher";

          if (Array.isArray(ltm.top_concepts) && ltm.top_concepts.length > 0) {
            ltmConcepts.innerHTML = ltm.top_concepts
              .map(
                (c) => `
                  <div class="mini-concept-row">
                    <span class="mini-concept-name">${escapeHtml(c.display)}</span>
                    <div class="mini-bar-track"><div class="mini-bar-fill ${escapeHtml(c.tier_key)}" style="width:${c.strength_pct}%"></div></div>
                    <span class="mini-concept-tag ${escapeHtml(c.tier_key)}">${escapeHtml(c.tier_label)}</span>
                  </div>`
              )
              .join("");
          } else {
            ltmConcepts.innerHTML = `<span class="empty-mini">Noch keine Langzeit-Engramme gespeichert.</span>`;
          }
        }

        radarDominantLabel.textContent = state.dominant_sector ? state.dominant_sector.label : "Ruhezustand";
        coexistencePill.textContent = state.coexistence_state || "Klar ausgerichtet";
        coexistencePill.style.color = state.coexistence_state ? "var(--axis-dialectic)" : "var(--text-secondary)";

        if (Array.isArray(state.sectors)) {
          state.sectors.forEach((sec) => {
            const pctEl = document.getElementById(`sec-pct-${sec.index}`);
            const barEl = document.getElementById(`sec-bar-${sec.index}`);
            if (pctEl) pctEl.textContent = fmtPct(sec.pct);
            if (barEl) barEl.style.width = `${Math.max(0, Math.min(100, sec.pct))}%`;
          });
        }

        if (syncSliders && state.params) {
          sliderSteps.value = String(state.steps ?? 18);
          valSteps.textContent = String(state.steps ?? 18);
          sliderA.value = state.params.a.mag.toFixed(2);
          valA.textContent = state.params.a.mag.toFixed(2);
          sliderB.value = state.params.b.mag.toFixed(3);
          valB.textContent = state.params.b.mag.toFixed(3);
          sliderC.value = state.params.c.mag.toFixed(3);
          valC.textContent = state.params.c.mag.toFixed(3);
          sliderD.value = state.params.d.mag.toFixed(2);
          valD.textContent = state.params.d.mag.toFixed(2);
        }
      }

      // ==================== CHAT & STREAMING ====================
      function hideEmptyState() {
        if (emptyState && emptyState.parentElement) emptyState.remove();
      }

      function streamTextIntoElement(el, fullText, onComplete) {
        const words = fullText.split(/(\s+)/);
        let idx = 0;
        el.innerHTML = `<span class="streaming-caret"></span>`;
        function tick() {
          if (idx >= words.length) {
            el.textContent = fullText;
            if (onComplete) onComplete();
            return;
          }
          const chunk = words.slice(0, idx + 2).join("");
          idx += 2;
          el.innerHTML = `${escapeHtml(chunk)}<span class="streaming-caret"></span>`;
          chatFeed.scrollTop = chatFeed.scrollHeight;
          setTimeout(tick, 20);
        }
        tick();
      }

      function appendUserMessage(text) {
        hideEmptyState();
        const row = document.createElement("div");
        row.className = "msg-row user";
        const bubble = document.createElement("div");
        bubble.className = "msg-bubble user";
        bubble.textContent = text;
        row.appendChild(bubble);
        chatFeed.appendChild(row);
        chatFeed.scrollTop = chatFeed.scrollHeight;
      }

      function appendAssistantMessage(data, isDream = false) {
        hideEmptyState();
        const st = data.state;
        const textToShow = isDream ? data.reflection : data.reply;
        const traj = isDream ? (data.dream_concepts || []) : (data.trajectory || []);

        const row = document.createElement("div");
        row.className = "msg-row assistant";
        const bubble = document.createElement("div");
        bubble.className = `msg-bubble assistant${isDream ? " dream-bubble" : ""}`;

        const trajHtml = traj
          .map(
            (step, i) =>
              `<span class="traj-step">${escapeHtml(step.display)}<span class="deg">${step.phase_deg.toFixed(0)}°</span></span>` +
              (i < traj.length - 1 ? `<span class="traj-arrow">→</span>` : "")
          )
          .join("");

        const sectorSummary = (st.sectors || [])
          .map((s) => `${s.short}: ${s.pct.toFixed(1)}%`)
          .join(" · ");

        const trainControlsHtml = isDream
          ? ""
          : `<button type="button" class="btn-ghost btn-reinforce">Ins Langzeitgedächtnis verstärken</button>
             <button type="button" class="btn-ghost btn-toggle-drawer">Ziel ▾</button>`;

        const originLabel = data.reply_source || "QNN-Nativ";
        const originKey = data.reply_source_key === "lmstudio" ? "lmstudio" : "qnn_native";
        const shortOrigin = originKey === "lmstudio" ? "LM Studio" : "QNN-Nativ";

        bubble.innerHTML = `
          <div class="assistant-top">
            <span class="logic-badge ${escapeHtml(data.badge_key || "ja")}">
              <span class="dot"></span>${escapeHtml(data.badge_label || "Affirmativ")}
            </span>
            <div class="assistant-top-tools">
              <button type="button" class="btn-speak" ${hasTTS ? "" : "disabled"}>Vorlesen</button>
            </div>
          </div>
          <div class="assistant-text"></div>
          <div class="assistant-footer">
            <div class="action-group">
              <button type="button" class="btn-ghost btn-phase-log">Phasen-Log · ${escapeHtml(shortOrigin)} ▸</button>
              ${trainControlsHtml}
            </div>
            <span class="train-status"></span>
          </div>
          <div class="phase-log-drawer">
            <div class="phase-log-row">
              <span class="phase-log-label">Herkunft:</span>
              <span class="origin-tag ${originKey}">${escapeHtml(originLabel)}</span>
            </div>
            <div class="phase-log-row">
              <span class="phase-log-label">Kohärenz &amp; Phase:</span>
              <span>R = ${st.kuramoto_r.toFixed(3)} · Winkel ${st.mean_phase_deg.toFixed(1)}° · Entropie ${st.phase_entropy_bits.toFixed(2)} Bit · ${data.latency_ms.toFixed(0)} ms</span>
            </div>
            <div class="phase-log-row">
              <span class="phase-log-label">Sektoren:</span>
              <span>${escapeHtml(sectorSummary)}</span>
            </div>
            <div class="phase-log-row">
              <span class="phase-log-label">Gedankenpfad:</span>
              <div class="traj-chain">${trajHtml}</div>
            </div>
          </div>
          ${
            isDream
              ? ""
              : `<div class="train-drawer">
                   <div class="train-drawer-row">
                     <button type="button" class="quad-btn" data-quad="0">→ Affirmativ (Ja)</button>
                     <button type="button" class="quad-btn" data-quad="1">→ Negation (Nein)</button>
                     <button type="button" class="quad-btn" data-quad="2">→ Ambivalenz</button>
                     <button type="button" class="quad-btn" data-quad="3">→ Holistisch</button>
                   </div>
                   <div class="train-drawer-row">
                     <input type="text" class="train-input" placeholder="Oder Zielbegriffe eingeben…" />
                     <button type="button" class="btn-ghost btn-train-custom">Trainieren</button>
                   </div>
                 </div>`
          }
        `;

        const textEl = bubble.querySelector(".assistant-text");
        const speakBtn = bubble.querySelector(".btn-speak");
        const phaseLogBtn = bubble.querySelector(".btn-phase-log");
        const phaseLogDrawer = bubble.querySelector(".phase-log-drawer");

        speakBtn.addEventListener("click", () => speakText(textToShow, speakBtn));
        phaseLogBtn.addEventListener("click", () => {
          const opened = phaseLogDrawer.classList.toggle("open");
          phaseLogBtn.textContent = opened
            ? `Phasen-Log · ${shortOrigin} ▾`
            : `Phasen-Log · ${shortOrigin} ▸`;
        });

        if (!isDream) {
          const reinforceBtn = bubble.querySelector(".btn-reinforce");
          const toggleDrawerBtn = bubble.querySelector(".btn-toggle-drawer");
          const trainDrawer = bubble.querySelector(".train-drawer");
          const statusEl = bubble.querySelector(".train-status");
          const customInput = bubble.querySelector(".train-input");
          const customBtn = bubble.querySelector(".btn-train-custom");
          const quadBtns = bubble.querySelectorAll(".quad-btn");

          async function runTrain(payload, triggerBtn) {
            if (triggerBtn) triggerBtn.disabled = true;
            statusEl.textContent = "Verankere…";
            try {
              const resp = await fetch("/api/train", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message_id: data.message_id, ...payload }),
              });
              if (!resp.ok) throw new Error("Trainingsfehler");
              const res = await resp.json();
              applyState(res.state, false);
              statusEl.textContent = `✓ Gespeichert (${res.memory_buffer_size} Anker)`;
            } catch (err) {
              statusEl.textContent = `Fehler: ${err.message}`;
            } finally {
              if (triggerBtn) triggerBtn.disabled = false;
            }
          }

          reinforceBtn.addEventListener("click", () => runTrain({}, reinforceBtn));
          toggleDrawerBtn.addEventListener("click", () => trainDrawer.classList.toggle("open"));
          quadBtns.forEach((btn) => {
            btn.addEventListener("click", () => runTrain({ target_quadrant: parseInt(btn.dataset.quad, 10) }, btn));
          });
          customBtn.addEventListener("click", () => {
            const val = customInput.value.trim();
            if (val) runTrain({ target_text: val }, customBtn);
          });
        }

        row.appendChild(bubble);
        chatFeed.appendChild(row);
        chatFeed.scrollTop = chatFeed.scrollHeight;

        streamTextIntoElement(textEl, textToShow, () => {
          if (autoSpeak && hasTTS) speakText(textToShow, speakBtn);
        });
      }

      function setGeneratingUI(isGenerating) {
        if (isGenerating) {
          sendBtn.classList.add("stop-mode");
          sendBtn.type = "button";
          sendBtn.textContent = "■ Stopp";
          sendBtn.disabled = false;
          chatInput.disabled = true;
          micBtn.disabled = true;
        } else {
          sendBtn.classList.remove("stop-mode");
          sendBtn.type = "submit";
          sendBtn.textContent = "Senden";
          sendBtn.disabled = false;
          chatInput.disabled = false;
          micBtn.disabled = !SpeechRec;
        }
      }

      function createLiveThoughtBox(prevTurnCount, controller) {
        hideEmptyState();
        const engineLabel =
          latestLMStatus && latestLMStatus.active_mode === "hybrid" && latestLMStatus.model
            ? `LMStudioBridge (${latestLMStatus.model})`
            : "QNN-Nativ";

        const row = document.createElement("div");
        row.className = "msg-row assistant";
        row.innerHTML = `
          <div class="thought-live-box" role="status" aria-live="polite">
            <div class="thought-live-head">
              <span class="thought-live-title"><span class="thought-pulse"></span>QNN Gedankenprozess · Live</span>
              <span class="thought-elapsed">0,0 s</span>
            </div>
            <div class="thought-steps">
              <div class="thought-step active" data-step="1">
                <span class="thought-step-icon">▸</span>
                <div class="thought-step-body">
                  <span class="thought-step-name">1. Oszillator- &amp; Phasendynamik</span>
                  <span class="thought-step-detail">Einspeisung des Impulses · berechne Kuramoto-R, Phasenwinkel θ und quadritären Sektor…</span>
                </div>
              </div>
              <div class="thought-step pending" data-step="2">
                <span class="thought-step-icon">○</span>
                <div class="thought-step-body">
                  <span class="thought-step-name">2. Gedächtnis- &amp; Pfad-Synthese</span>
                  <span class="thought-step-detail">Aktiviere semantische Knoten im Arbeits- und Langzeitgedächtnis…</span>
                </div>
              </div>
              <div class="thought-step pending" data-step="3">
                <span class="thought-step-icon">○</span>
                <div class="thought-step-body">
                  <span class="thought-step-name">3. Sprach-Rendering</span>
                  <span class="thought-step-detail">Übergabe der Phasen-Telemetrie an ${escapeHtml(engineLabel)}…</span>
                </div>
              </div>
            </div>
          </div>
        `;
        chatFeed.appendChild(row);
        chatFeed.scrollTop = chatFeed.scrollHeight;

        const elapsedEl = row.querySelector(".thought-elapsed");
        const stepEls = {
          1: row.querySelector('[data-step="1"]'),
          2: row.querySelector('[data-step="2"]'),
          3: row.querySelector('[data-step="3"]'),
        };

        function setStep(num, state, detailText) {
          const el = stepEls[num];
          if (!el) return;
          el.classList.remove("pending", "active", "done");
          el.classList.add(state);
          const iconEl = el.querySelector(".thought-step-icon");
          if (iconEl) iconEl.textContent = state === "done" ? "✓" : (state === "active" ? "▸" : "○");
          if (detailText) {
            const detEl = el.querySelector(".thought-step-detail");
            if (detEl) detEl.textContent = detailText;
          }
        }

        const startTs = performance.now();
        let liveSynced = false;
        const elapsedInterval = setInterval(() => {
          const sec = ((performance.now() - startTs) / 1000).toFixed(1).replace(".", ",");
          elapsedEl.textContent = `${sec} s`;
        }, 100);

        const t2 = setTimeout(() => {
          if (!liveSynced) {
            setStep(1, "done");
            setStep(2, "active");
          }
        }, 240);

        const t3 = setTimeout(() => {
          if (!liveSynced) {
            setStep(1, "done");
            setStep(2, "done");
            setStep(3, "active", `Sprach-Rendering über ${engineLabel} läuft…`);
          }
        }, 560);

        const pollInterval = setInterval(async () => {
          if (liveSynced || controller.signal.aborted) return;
          try {
            const r = await fetch("/api/state", { signal: controller.signal });
            if (!r.ok || controller.signal.aborted) return;
            const st = await r.json();
            if (Number(st.turn_count ?? 0) > prevTurnCount) {
              liveSynced = true;
              applyState(st, false);
              const domLabel = st.dominant_sector ? st.dominant_sector.label : "Aktiv";
              const rVal = Number(st.kuramoto_r || 0).toFixed(3);
              const degVal = Number(st.mean_phase_deg || 0).toFixed(1);
              setStep(1, "done", `R = ${rVal} · θ = ${degVal}° · Sektor: ${domLabel}`);

              const wmList = (st.working_memory?.active_concepts || []).slice(0, 3).map((c) => c.display);
              const ltmCount = st.long_term_memory?.anchor_count ?? 0;
              const ltmVal = fmtPct(st.long_term_memory?.intensity_pct ?? 0);
              const wmText = wmList.length ? wmList.join(", ") : "aktiv";
              setStep(2, "done", `AG-Knoten: ${wmText} · LZG: ${ltmCount} Anker (${ltmVal})`);

              const liveEngine =
                st.lmstudio && st.lmstudio.active_mode === "hybrid" && st.lmstudio.model
                  ? `LMStudioBridge (${st.lmstudio.model})`
                  : "QNN-Nativ";
              setStep(3, "active", `Übergebe Phasen-Telemetrie an ${liveEngine}…`);
              chatFeed.scrollTop = chatFeed.scrollHeight;
            }
          } catch {}
        }, 280);

        return {
          cleanup() {
            clearInterval(elapsedInterval);
            clearInterval(pollInterval);
            clearTimeout(t2);
            clearTimeout(t3);
            if (row.parentElement) row.remove();
          },
        };
      }

      function abortActiveGeneration() {
        if (!activeChatAbortController) return;
        activeChatRequestId += 1;
        const controller = activeChatAbortController;
        activeChatAbortController = null;
        controller.abort();
        if (activeThoughtCtx) {
          activeThoughtCtx.cleanup();
          activeThoughtCtx = null;
        }
        const abortRow = document.createElement("div");
        abortRow.className = "msg-row assistant";
        abortRow.innerHTML = `<div class="abort-note">Generierung vom Nutzer abgebrochen</div>`;
        chatFeed.appendChild(abortRow);
        chatFeed.scrollTop = chatFeed.scrollHeight;
        setGeneratingUI(false);
        chatInput.focus();
      }

      sendBtn.addEventListener("click", (e) => {
        if (activeChatAbortController) {
          e.preventDefault();
          abortActiveGeneration();
        }
      });

      async function sendMessage(text) {
        if (activeChatAbortController) return;
        const clean = text.trim();
        if (!clean) return;
        stopSpeaking();
        appendUserMessage(clean);
        chatInput.value = "";
        chatInput.style.height = "auto";

        const reqId = ++activeChatRequestId;
        const controller = new AbortController();
        activeChatAbortController = controller;
        setGeneratingUI(true);

        const prevTurn = lastTurnCount;
        const thoughtCtx = createLiveThoughtBox(prevTurn, controller);
        activeThoughtCtx = thoughtCtx;

        try {
          const resp = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: clean, steps: parseInt(sliderSteps.value, 10) }),
            signal: controller.signal,
          });
          if (reqId !== activeChatRequestId) return;
          if (!resp.ok) {
            const err = await resp.json().catch(() => ({ detail: resp.statusText }));
            throw new Error(err.detail || "Chat-Fehler");
          }
          const data = await resp.json();
          if (reqId !== activeChatRequestId) return;
          thoughtCtx.cleanup();
          activeThoughtCtx = null;
          applyState(data.state, false);
          appendAssistantMessage(data, false);
        } catch (err) {
          if (err && err.name === "AbortError") return;
          if (reqId !== activeChatRequestId) return;
          thoughtCtx.cleanup();
          activeThoughtCtx = null;
          const errRow = document.createElement("div");
          errRow.className = "msg-row assistant";
          errRow.innerHTML = `<div class="msg-bubble assistant"><div class="assistant-text">Fehler: ${escapeHtml(err.message)}</div></div>`;
          chatFeed.appendChild(errRow);
        } finally {
          if (reqId === activeChatRequestId) {
            if (activeThoughtCtx) {
              activeThoughtCtx.cleanup();
              activeThoughtCtx = null;
            }
            activeChatAbortController = null;
            setGeneratingUI(false);
            chatInput.focus();
          }
        }
      }

      // ==================== TRAUM-KONSOLIDIERUNG ====================
      dreamBtn.addEventListener("click", async () => {
        if (isDreaming) return;
        stopSpeaking();
        isDreaming = true;
        dreamPulseProgress = 0.01;
        dreamBtn.disabled = true;
        dreamBtn.textContent = "Traum-Phase läuft (40 freie Schritte)…";

        try {
          const resp = await fetch("/api/dream", { method: "POST" });
          if (!resp.ok) throw new Error("Traum-Phase fehlgeschlagen");
          const data = await resp.json();
          applyState(data.state, false);
          appendAssistantMessage(data, true);
        } catch (err) {
          sttHint.textContent = `Traum-Fehler: ${err.message}`;
        } finally {
          isDreaming = false;
          dreamBtn.disabled = false;
          dreamBtn.textContent = "Traum-Konsolidierung (Arbeits- → Langzeitgedächtnis)";
        }
      });

      // ==================== LANGZEITGEDÄCHTNIS-RESET ====================
      let ltmResetTimer = null;
      ltmResetBtn.addEventListener("click", async () => {
        const confirmed = confirm(
          "Möchtest du das Langzeitgedächtnis (alle Synapsen-Anker, gelernten Begriffskopplungen und qnn_brain_state.pt) wirklich vollständig zurücksetzen?"
        );
        if (!confirmed) return;
        ltmResetBtn.disabled = true;
        ltmResetStatus.textContent = "Setze Langzeitgedächtnis zurück…";
        try {
          const resp = await fetch("/api/memory/reset", { method: "POST" });
          if (!resp.ok) throw new Error("Reset fehlgeschlagen");
          const res = await resp.json();
          if (res.state) {
            applyState(res.state, true);
          }
          ltmResetStatus.textContent = "✓ Langzeitgedächtnis zurückgesetzt";
          clearTimeout(ltmResetTimer);
          ltmResetTimer = setTimeout(() => {
            ltmResetStatus.textContent = "";
          }, 5000);
        } catch (err) {
          ltmResetStatus.textContent = `Fehler: ${err.message}`;
        } finally {
          ltmResetBtn.disabled = false;
        }
      });

      // ==================== EVENT-HANDLER & VERBLASSUNGS-POLL ====================
      chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        if (activeChatAbortController) {
          abortActiveGeneration();
          return;
        }
        sendMessage(chatInput.value);
      });

      chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          sendMessage(chatInput.value);
        }
      });

      chatInput.addEventListener("input", () => {
        chatInput.style.height = "auto";
        chatInput.style.height = `${Math.min(120, chatInput.scrollHeight)}px`;
      });

      document.querySelectorAll(".starter-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          const prompt = chip.getAttribute("data-prompt");
          if (prompt) sendMessage(prompt);
        });
      });

      let paramTimer = null;
      function scheduleParamSync() {
        valSteps.textContent = sliderSteps.value;
        valA.textContent = parseFloat(sliderA.value).toFixed(2);
        valB.textContent = parseFloat(sliderB.value).toFixed(3);
        valC.textContent = parseFloat(sliderC.value).toFixed(3);
        valD.textContent = parseFloat(sliderD.value).toFixed(2);
        paramSyncStatus.textContent = "Synchronisiere…";

        clearTimeout(paramTimer);
        paramTimer = setTimeout(async () => {
          try {
            const resp = await fetch("/api/params", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                steps: parseInt(sliderSteps.value, 10),
                a: parseFloat(sliderA.value),
                b: parseFloat(sliderB.value),
                c: parseFloat(sliderC.value),
                d: parseFloat(sliderD.value),
                restep: isInitialized,
              }),
            });
            if (resp.ok) {
              const res = await resp.json();
              applyState(res.state, false);
              paramSyncStatus.textContent = "Aktiv";
            }
          } catch {
            paramSyncStatus.textContent = "Offline";
          }
        }, 120);
      }

      [sliderSteps, sliderA, sliderB, sliderC, sliderD].forEach((el) => {
        el.addEventListener("input", scheduleParamSync);
      });

      resetBtn.addEventListener("click", async () => {
        stopSpeaking();
        resetBtn.disabled = true;
        try {
          const resp = await fetch("/api/reset", { method: "POST" });
          if (resp.ok) {
            const res = await resp.json();
            applyState(res.state, true);
            hideEmptyState();
            const note = document.createElement("div");
            note.className = "msg-row assistant";
            note.innerHTML = `<div class="msg-bubble assistant"><div class="assistant-text">Das Arbeitsgedächtnis wurde geleert. Alle im Langzeitgedächtnis konsolidierten Muster bleiben erhalten.</div></div>`;
            chatFeed.appendChild(note);
            chatFeed.scrollTop = chatFeed.scrollHeight;
          }
        } finally {
          resetBtn.disabled = false;
        }
      });

      // ==================== LM STUDIO STATUS & MODUS-UMSCHALTER ====================
      async function syncLMStudioConfig(payload) {
        lmCheckBtn.disabled = true;
        lmActiveModeLabel.textContent = "Prüfe…";
        try {
          const resp = await fetch("/api/lmstudio/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (resp.ok) {
            const res = await resp.json();
            applyLMStudioStatus(res.lmstudio);
          }
        } catch {
          lmActiveModeLabel.textContent = "Offline";
        } finally {
          lmCheckBtn.disabled = false;
        }
      }

      async function checkLMStudioLive() {
        lmCheckBtn.disabled = true;
        lmActiveModeLabel.textContent = "Prüfe…";
        try {
          const urlVal = encodeURIComponent(lmUrlInput.value.trim());
          const resp = await fetch(`/api/lmstudio/status?base_url=${urlVal}`);
          if (resp.ok) {
            applyLMStudioStatus(await resp.json());
          }
        } catch {
          lmActiveModeLabel.textContent = "Offline";
        } finally {
          lmCheckBtn.disabled = false;
        }
      }

      lmCheckBtn.addEventListener("click", checkLMStudioLive);
      lmUrlInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          checkLMStudioLive();
        }
      });
      modeHybridBtn.addEventListener("click", () => {
        syncLMStudioConfig({ hybrid_enabled: true, base_url: lmUrlInput.value.trim() });
      });
      modeNativeBtn.addEventListener("click", () => {
        syncLMStudioConfig({ hybrid_enabled: false, base_url: lmUrlInput.value.trim() });
      });

      // Sanftes Live-Aktualisieren der Verblassungs-Anzeige alle 5 Sekunden
      setInterval(async () => {
        if (!isInitialized || isDreaming) return;
        try {
          const resp = await fetch("/api/state");
          if (resp.ok) {
            const st = await resp.json();
            applyState(st, false);
          }
        } catch {}
      }, 5000);

      async function init() {
        resizeRadar();
        window.addEventListener("resize", resizeRadar);
        requestAnimationFrame(drawRadar);
        try {
          const [stateResp, lmResp] = await Promise.all([
            fetch("/api/state"),
            fetch("/api/lmstudio/status"),
          ]);
          if (stateResp.ok) applyState(await stateResp.json(), true);
          if (lmResp.ok) applyLMStudioStatus(await lmResp.json());
        } catch {
          paramSyncStatus.textContent = "Server nicht erreichbar";
        }
      }

      init();
    })();
  </script>
</body>
</html>
"""


# =============================================================================
# Pydantic Schemas & FastAPI-Endpunkte
# =============================================================================


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    steps: Optional[int] = Field(default=None, ge=1, le=60)


class TrainRequest(BaseModel):
    message_id: Optional[str] = None
    prompt: Optional[str] = None
    target_text: Optional[str] = None
    target_quadrant: Optional[int] = Field(default=None, ge=0, le=3)
    steps: Optional[int] = Field(default=None, ge=4, le=30)


class DreamRequest(BaseModel):
    sigma_rad: float = Field(default=0.22, ge=0.01, le=1.0)
    dream_steps: int = Field(default=40, ge=5, le=100)


class ParamsRequest(BaseModel):
    steps: Optional[int] = Field(default=None, ge=1, le=60)
    a: Optional[float] = Field(default=None, ge=0.0, le=3.0)
    b: Optional[float] = Field(default=None, ge=0.0, le=0.5)
    c: Optional[float] = Field(default=None, ge=0.0, le=0.1)
    d: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    restep: bool = False


class LMStudioConfigRequest(BaseModel):
    base_url: Optional[str] = Field(default=None, max_length=300)
    hybrid_enabled: Optional[bool] = None


session: Optional[QNNChatSession] = None


def get_session() -> QNNChatSession:
    global session
    if session is None:
        session = QNNChatSession()
    return session


def run_startup_lmstudio_selftest(sess: QNNChatSession) -> Dict[str, Any]:
    """
    Führt beim Serverstart einen kurzen Selbsttest gegen `<base_url>/models` (1.5s Timeout)
    aus und gibt Verbindungsstatus, geladenes Modell sowie aktiven Modus im Terminal aus.
    """
    status = sess.lmstudio.check_status(timeout=1.5)
    models_url = f"{status['base_url']}/models"
    print("=" * 78)
    print(" QNN + LM STUDIO HYBRID-START-SELBSTTEST")
    print("=" * 78)
    if status["connected"] and status["model"]:
        mode_str = (
            "Hybrid (QNN + LM Studio)"
            if status["active_mode"] == "hybrid"
            else "Nativ (Reines QNN — manuell gewählt)"
        )
        print(f" LM Studio Probe : VERBUNDEN ({models_url})")
        print(f" Geladenes Modell: {status['model']}")
        print(f" Aktiver Modus   : {mode_str}")
    else:
        reason = status.get("error") or "keine Antwort"
        print(f" LM Studio Probe : NICHT ERREICHBAR ({models_url})")
        print(f" Ursache         : {reason}")
        print(" Aktiver Modus   : Nativ (Reines QNN — automatischer Fallback aktiv)")
    print("=" * 78)
    return status


@asynccontextmanager
async def lifespan(_app: FastAPI):
    sess = get_session()
    run_startup_lmstudio_selftest(sess)
    yield


app = FastAPI(
    title="QNN Hybrid-Sprachdialog (QNN + LM Studio), Gedächtnis & Traum-Konsolidierung",
    version="3.1.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    return HTMLResponse(content=FRONTEND_HTML)


@app.get("/api/state")
async def api_state() -> Dict[str, Any]:
    return get_session().get_state_payload()


@app.get("/api/lmstudio/status")
async def api_lmstudio_status(
    base_url: Optional[str] = Query(default=None, max_length=300),
) -> Dict[str, Any]:
    sess = get_session()
    if base_url is not None and base_url.strip():
        return sess.lmstudio.set_config(base_url=base_url, recheck=True)
    return sess.lmstudio.check_status(timeout=1.5)


@app.post("/api/lmstudio/config")
async def api_lmstudio_config(req: LMStudioConfigRequest) -> Dict[str, Any]:
    sess = get_session()
    status = sess.lmstudio.set_config(
        base_url=req.base_url,
        hybrid_enabled=req.hybrid_enabled,
        recheck=True,
    )
    return {"status": "updated", "lmstudio": status}


@app.post("/api/chat")
async def api_chat(req: ChatRequest, request: Request) -> Any:
    try:
        result = await asyncio.to_thread(
            get_session().chat, message=req.message, steps=req.steps
        )
        if await request.is_disconnected():
            print("[API /api/chat] Client-Verbindung während der Generierung abgebrochen.")
            return Response(status_code=499)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (BrokenPipeError, ConnectionResetError, asyncio.CancelledError):
        print("[API /api/chat] Client-Request abgebrochen (Verbindung getrennt).")
        return Response(status_code=499)


@app.post("/api/train")
async def api_train(req: TrainRequest) -> Dict[str, Any]:
    try:
        return get_session().train(
            message_id=req.message_id,
            prompt=req.prompt,
            target_text=req.target_text,
            target_quadrant=req.target_quadrant,
            steps=req.steps,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/dream")
async def api_dream(req: Optional[DreamRequest] = None) -> Dict[str, Any]:
    cfg = req or DreamRequest()
    return get_session().dream_consolidate(
        sigma_rad=cfg.sigma_rad,
        dream_steps=cfg.dream_steps,
    )


@app.post("/api/reset")
async def api_reset() -> Dict[str, Any]:
    return {"status": "reset", "state": get_session().reset_state()}


@app.post("/api/memory/reset")
@app.post("/api/ltm/reset")
async def api_memory_reset() -> Dict[str, Any]:
    state = get_session().reset_long_term_memory()
    return {
        "status": "reset",
        "anchors": int(state["long_term_memory"]["anchor_count"]),
        "state": state,
    }


@app.post("/api/params")
async def api_params(req: ParamsRequest) -> Dict[str, Any]:
    state = get_session().update_parameters(
        steps=req.steps,
        a_mag=req.a,
        b_mag=req.b,
        c_mag=req.c,
        d_mag=req.d,
        restep=req.restep,
    )
    return {"status": "updated", "state": state}


if __name__ == "__main__":
    print("Starte QNN Hybrid-Sprachdialog-Server auf http://localhost:8000 ...")
    uvicorn.run("qnn_chat_server:app", host="0.0.0.0", port=8000, reload=False)
