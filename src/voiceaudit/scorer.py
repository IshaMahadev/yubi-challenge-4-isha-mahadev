"""Zero-dependency pure-Python fast inference scorer with SHA-256 artifact loading."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import orjson

from voiceaudit.normalize import normalize_text

_WORD_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


@dataclass(frozen=True, slots=True)
class FastTextScorer:
    """Lightweight, picklable linear+Platt scorer with zero sklearn/numpy runtime dependencies."""

    threshold: float
    calibration_ece: float
    intercept: float
    platt_a: float
    platt_b: float
    word_weights: dict[str, tuple[float, float]]
    char_weights: dict[str, tuple[float, float]]
    artifact_sha256: str = ""

    def _fast_raw_score(self, norm: str) -> float:
        words = _WORD_TOKEN_RE.findall(norm)
        w_counts: dict[str, int] = {}
        for w in words:
            w_counts[w] = w_counts.get(w, 0) + 1
        for i in range(len(words) - 1):
            bg = f"{words[i]} {words[i + 1]}"
            w_counts[bg] = w_counts.get(bg, 0) + 1

        w_norm_sq = 0.0
        w_dot = 0.0
        w_weights = self.word_weights
        for tok, tf in w_counts.items():
            entry = w_weights.get(tok)
            if entry is not None:
                idf, w_coef = entry
                val = tf * idf
                w_norm_sq += val * val
                w_dot += tf * w_coef

        c_counts: dict[str, int] = {}
        for w in norm.split():
            padded = f" {w} "
            plen = len(padded)
            for n in (3, 4, 5):
                if plen >= n:
                    for i in range(plen - n + 1):
                        cg = padded[i : i + n]
                        c_counts[cg] = c_counts.get(cg, 0) + 1

        c_norm_sq = 0.0
        c_dot = 0.0
        c_weights = self.char_weights
        for tok, tf in c_counts.items():
            entry = c_weights.get(tok)
            if entry is not None:
                idf, c_coef = entry
                val = tf * idf
                c_norm_sq += val * val
                c_dot += tf * c_coef

        score = self.intercept
        if w_norm_sq > 0.0:
            score += w_dot / math.sqrt(w_norm_sq)
        if c_norm_sq > 0.0:
            score += c_dot / math.sqrt(c_norm_sq)
        return score

    def predict_proba_text(self, text: str) -> float:
        """Predict calibrated P(violation | text) deterministically."""
        norm = normalize_text(text).deobfuscated
        if not norm:
            return 0.0
        raw_score = self._fast_raw_score(norm)
        z = self.platt_a * raw_score + self.platt_b
        if z >= 0:
            ez = math.exp(-z)
            return float(ez / (1.0 + ez))
        ez = math.exp(z)
        return float(1.0 / (1.0 + ez))

    def save_verified(self, out_dir: str | Path) -> tuple[Path, Path]:
        """Serialize scorer weights as JSON with a SHA-256 manifest (no pickle)."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        scorer_path = target_dir / "tier1_scorer.json"
        manifest_path = target_dir / "tier1_manifest.json"

        payload = {
            "threshold": self.threshold,
            "calibration_ece": self.calibration_ece,
            "intercept": self.intercept,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "word_weights": {k: [v[0], v[1]] for k, v in sorted(self.word_weights.items())},
            "char_weights": {k: [v[0], v[1]] for k, v in sorted(self.char_weights.items())},
        }
        raw_bytes = orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        scorer_path.write_bytes(raw_bytes)
        manifest_path.write_bytes(
            orjson.dumps({"scorer_file": "tier1_scorer.json", "sha256": digest}, option=orjson.OPT_INDENT_2)
        )
        return scorer_path, manifest_path


def default_model_dir() -> Path:
    """Resolve packaged models directory."""
    return Path(str(resources.files("voiceaudit").joinpath("models")))


def load_verified_scorer(model_dir: str | Path | None = None) -> FastTextScorer:
    """Load pre-trained Tier 1 JSON scorer and verify its SHA-256 digest."""
    base = Path(model_dir) if model_dir is not None else default_model_dir()
    scorer_path = base / "tier1_scorer.json"
    manifest_path = base / "tier1_manifest.json"
    if not scorer_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"Missing scorer or manifest in {base}")

    manifest = orjson.loads(manifest_path.read_bytes())
    raw_bytes = scorer_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    expected_sha = str(manifest.get("sha256", ""))
    if actual_sha != expected_sha:
        raise ValueError(
            f"Classifier artifact SHA-256 mismatch: expected={expected_sha}, actual={actual_sha}"
        )

    data = orjson.loads(raw_bytes)
    return FastTextScorer(
        threshold=float(data["threshold"]),
        calibration_ece=float(data["calibration_ece"]),
        intercept=float(data["intercept"]),
        platt_a=float(data["platt_a"]),
        platt_b=float(data["platt_b"]),
        word_weights={str(k): (float(v[0]), float(v[1])) for k, v in data["word_weights"].items()},
        char_weights={str(k): (float(v[0]), float(v[1])) for k, v in data["char_weights"].items()},
        artifact_sha256=actual_sha,
    )
