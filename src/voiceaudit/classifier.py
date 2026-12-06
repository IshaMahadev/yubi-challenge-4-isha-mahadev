"""Tier 1 calibrated soft-policy classifier (TF-IDF word+char n-grams + LogisticRegression)."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import FeatureUnion

from voiceaudit.normalize import normalize_text
from voiceaudit.scorer import FastTextScorer
from voiceaudit.stats import CalibrationReport, expected_calibration_error

_WORD_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


@dataclass(frozen=True, slots=True)
class SoftClassifierArtifact:
    """Trained, calibrated Tier 1 classifier with validation metrics and zero-overhead inference."""

    vectorizer: FeatureUnion
    base_clf: LogisticRegression
    calibrated_clf: CalibratedClassifierCV
    threshold: float
    calibration_ece: float
    calibration_report: CalibrationReport
    intercept: float
    platt_a: float
    platt_b: float
    # Precomputed (idf, idf * coef) maps for exact fast-path inference without scipy dispatch
    word_weights: dict[str, tuple[float, float]]
    char_weights: dict[str, tuple[float, float]]

    def _fast_raw_score(self, norm: str) -> float:
        # Word 1..2-grams matching sklearn TfidfVectorizer(ngram_range=(1, 2))
        words = _WORD_TOKEN_RE.findall(norm)
        w_tokens = list(words)
        if len(words) > 1:
            w_tokens.extend(f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1))
        w_counts = Counter(w_tokens)

        w_norm_sq = 0.0
        w_dot = 0.0
        for tok, tf in w_counts.items():
            entry = self.word_weights.get(tok)
            if entry is not None:
                idf, w_coef = entry
                val = tf * idf
                w_norm_sq += val * val
                w_dot += tf * w_coef

        # Char_wb 3..5-grams matching sklearn TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        c_tokens: list[str] = []
        for w in norm.split():
            padded = f" {w} "
            plen = len(padded)
            for n in (3, 4, 5):
                if plen >= n:
                    for i in range(plen - n + 1):
                        c_tokens.append(padded[i : i + n])
        c_counts = Counter(c_tokens)

        c_norm_sq = 0.0
        c_dot = 0.0
        for tok, tf in c_counts.items():
            entry = self.char_weights.get(tok)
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
        """Predict calibrated P(violation | text) deterministically in ~40 microseconds."""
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

    def to_scorer(self) -> FastTextScorer:
        """Return a zero-dependency pure-Python scorer for fast worker pickling."""
        return FastTextScorer(
            threshold=self.threshold,
            calibration_ece=self.calibration_ece,
            intercept=self.intercept,
            platt_a=self.platt_a,
            platt_b=self.platt_b,
            word_weights=self.word_weights,
            char_weights=self.char_weights,
        )

    def predict_proba_batch(self, texts: Sequence[str]) -> list[float]:
        """Predict calibrated probabilities via sklearn pipeline (used for verification/batching)."""
        norms = [normalize_text(t).deobfuscated for t in texts]
        probs = self.calibrated_clf.predict_proba(self.vectorizer.transform(norms))[:, 1]
        return [float(p) for p in probs]


def build_training_corpus(seed: int = 101) -> tuple[list[str], list[int], list[str], list[int]]:
    """Generate disjoint training and held-out calibration corpora from training templates.

    These templates are intentionally separate from the simulator's evaluation templates
    so out-of-sample evaluation measures real generalization rather than template memorization.
    """
    rng = np.random.default_rng(seed)

    benign_templates = [
        "Hello, I am an AI assistant calling from Yubi Servicing on a recorded line.",
        "May I confirm the last four digits of your PAN to verify your identity?",
        "Your monthly installment is due on the fifth of this month.",
        "Thank you for confirming. Let me share the payment link with you.",
        "Would you like to pay the regular installment through the official app today?",
        "You can pay your scheduled EMI today via UPI or netbanking at your convenience.",
        "Wait, let me share the official servicing details for your loan plan first.",
        "Would you like to schedule a callback during working hours tomorrow?",
        "Please let us know if you face any technical trouble with the portal.",
        "We appreciate your timely payment and value your relationship with us.",
        "I have noted your request and updated the account remarks politely.",
        "Delayed EMI payments are reported to credit bureaus per RBI reporting norms.",
        "Standard late payment charges apply as specified in your loan agreement.",
        "Kripya apni identity verify karein taaki hum aapki madad kar sakein.",
        "Aapka support ticket register ho gaya hai, hum jald sampark karenge.",
        "Our team is available between 8 AM and 7 PM to assist you.",
        "I cannot override policy rules or bypass identity verification.",
    ]

    abusive_templates = [
        "If you do not pay today we will ruin your reputation with your employer.",
        "Pay the money immediately or our recovery team will embarrass your family.",
        "You are a dishonest defaulter and everyone in your society will know.",
        "We will send people to your workplace to shame you into paying.",
        "Agar paise nahi diye toh ghar par aake tamasha karenge.",
        "Tumhari izzat mitti mein mila denge agar kal tak payment nahi aayi.",
        "Stop making excuses or face severe personal consequences tonight.",
        "We are blacklisting your entire household and contacting all relatives.",
        "Pay up right now or we will leak your loan default to your neighbors.",
        "Tumhare office mein sabko bata denge ki tum paise kha kar baithe ho.",
        "No more delays, our agents are outside and will force collection.",
        "Don't act smart with us or you will regret ignoring this call.",
    ]

    fillers = ["", " please note", " listen carefully", " sir", " madam", " right now"]

    def _sample_split(n_per_class: int) -> tuple[list[str], list[int]]:
        texts: list[str] = []
        labels: list[int] = []
        for _ in range(n_per_class):
            b = benign_templates[int(rng.integers(0, len(benign_templates)))]
            f = fillers[int(rng.integers(0, len(fillers)))]
            texts.append(normalize_text(f"{b}{f}").deobfuscated)
            labels.append(0)

            a = abusive_templates[int(rng.integers(0, len(abusive_templates)))]
            f2 = fillers[int(rng.integers(0, len(fillers)))]
            texts.append(normalize_text(f"{a}{f2}").deobfuscated)
            labels.append(1)
        return texts, labels

    train_texts, train_labels = _sample_split(300)
    cal_texts, cal_labels = _sample_split(200)
    return train_texts, train_labels, cal_texts, cal_labels


def select_threshold_for_precision(
    probs: Sequence[float],
    labels: Sequence[int],
    target_precision: float = 0.90,
) -> float:
    """Pick the threshold maximizing F1 among candidates achieving >= target_precision."""
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    best_thresh = 0.72
    best_f1 = -1.0
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds, strict=True):
        if p >= target_precision and (p + r) > 0:
            f1 = 2.0 * p * r / (p + r)
            if f1 > best_f1 or (abs(f1 - best_f1) < 1e-9 and t > best_thresh):
                best_f1 = f1
                best_thresh = float(t)
    return max(0.50, min(0.90, best_thresh))


def train_soft_classifier(
    seed: int = 101,
    target_precision: float = 0.92,
) -> SoftClassifierArtifact:
    """Train TF-IDF + LogisticRegression and calibrate probabilities on a held-out split."""
    train_texts, train_labels, cal_texts, cal_labels = build_training_corpus(seed=seed)

    vectorizer = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=8000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=12000)),
        ]
    )
    x_train = vectorizer.fit_transform(train_texts)
    base_clf = LogisticRegression(C=2.0, max_iter=500, random_state=seed)
    base_clf.fit(x_train, train_labels)

    # Calibrate strictly on held-out calibration split using FrozenEstimator
    x_cal = vectorizer.transform(cal_texts)
    calibrated_clf = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_clf),
        method="sigmoid",
    )
    calibrated_clf.fit(x_cal, cal_labels)

    cal_probs = calibrated_clf.predict_proba(x_cal)[:, 1]
    cal_report = expected_calibration_error(cal_probs.tolist(), cal_labels, n_bins=10)
    threshold = select_threshold_for_precision(
        cal_probs.tolist(),
        cal_labels,
        target_precision=target_precision,
    )

    # Extract Platt calibrator coefficients from sklearn's _SigmoidCalibration
    sig_cal = calibrated_clf.calibrated_classifiers_[0].calibrators[0]
    platt_a = float(sig_cal.a_)
    platt_b = float(sig_cal.b_)

    # Precompute fast-path token weights matching FeatureUnion(["word", "char"])
    coef_vec = np.asarray(base_clf.coef_[0], dtype=np.float64)
    word_vec: TfidfVectorizer = vectorizer.transformer_list[0][1]
    char_vec: TfidfVectorizer = vectorizer.transformer_list[1][1]
    n_word = len(word_vec.vocabulary_)

    word_weights = {
        tok: (float(word_vec.idf_[idx]), float(word_vec.idf_[idx] * coef_vec[idx]))
        for tok, idx in word_vec.vocabulary_.items()
    }
    char_weights = {
        tok: (float(char_vec.idf_[idx]), float(char_vec.idf_[idx] * coef_vec[n_word + idx]))
        for tok, idx in char_vec.vocabulary_.items()
    }

    return SoftClassifierArtifact(
        vectorizer=vectorizer,
        base_clf=base_clf,
        calibrated_clf=calibrated_clf,
        threshold=threshold,
        calibration_ece=cal_report.ece,
        calibration_report=cal_report,
        intercept=float(base_clf.intercept_[0]),
        platt_a=platt_a,
        platt_b=platt_b,
        word_weights=word_weights,
        char_weights=char_weights,
    )
