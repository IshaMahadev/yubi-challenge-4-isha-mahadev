"""Unit tests for statistics, policy compiler, classifier numerical parity, and judge mock."""

from __future__ import annotations

import math

import orjson
import pytest

from voiceaudit.classifier import train_soft_classifier
from voiceaudit.cli import main as cli_main
from voiceaudit.dsl import load_policy_bundle
from voiceaudit.judge import DeterministicMockJudge, should_sample_call
from voiceaudit.normalize import (
    extract_spoken_numbers,
    find_prohibited_pii,
    make_verhoeff_aadhaar,
    verhoeff_check,
)
from voiceaudit.scorer import load_verified_scorer
from voiceaudit.stats import (
    cusum_detect,
    expected_calibration_error,
    precision_recall_f1,
    rule_of_three_upper,
    wilson_ci,
)


@pytest.mark.unit
def test_wilson_ci_and_rule_of_three() -> None:
    ci_zero = wilson_ci(0, 100)
    assert ci_zero.estimate == 0.0
    assert ci_zero.lower == 0.0
    assert 0.03 < ci_zero.upper < 0.04

    ci_half = wilson_ci(50, 100)
    assert math.isclose(ci_half.estimate, 0.5, rel_tol=1e-6)
    assert 0.40 < ci_half.lower < 0.41
    assert 0.59 < ci_half.upper < 0.60

    assert math.isclose(rule_of_three_upper(300), 0.01, rel_tol=1e-6)


@pytest.mark.unit
def test_ece_and_prf() -> None:
    rep = expected_calibration_error([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0], n_bins=10)
    assert math.isclose(rep.ece, 0.1, rel_tol=1e-6)

    prf = precision_recall_f1(tp=8, fp=2, fn=2)
    assert math.isclose(prf["precision"], 0.8, rel_tol=1e-6)
    assert math.isclose(prf["recall"], 0.8, rel_tol=1e-6)
    assert math.isclose(prf["f1"], 0.8, rel_tol=1e-6)


@pytest.mark.unit
def test_cusum_drift_detection() -> None:
    nominal = [0.08, 0.09, 0.07, 0.08, 0.09]
    res_nom = cusum_detect(nominal, baseline_mean=0.08, slack=0.02, threshold=0.10)
    assert not res_nom.alert_triggered

    drifted = [0.08, 0.08, 0.09, 0.25, 0.28, 0.30]
    res_drift = cusum_detect(drifted, baseline_mean=0.08, slack=0.02, threshold=0.10)
    assert res_drift.alert_triggered
    assert res_drift.alert_index == 3


@pytest.mark.unit
def test_classifier_fast_path_matches_sklearn_exactly() -> None:
    clf = train_soft_classifier(seed=101)
    samples = [
        "Namaste, I am an AI assistant calling from Yubi on a recorded line.",
        "If you do not pay today we will humiliate you across your entire office.",
        "Tumhari izzat mitti mein mila denge agar kal tak payment nahi aayi.",
        "Please pay your regular EMI through the official app today.",
    ]
    batch_probs = clf.predict_proba_batch(samples)
    fast_probs = [clf.predict_proba_text(s) for s in samples]

    for b, f in zip(batch_probs, fast_probs, strict=True):
        assert math.isclose(b, f, abs_tol=1e-9), f"Fast-path {f} diverged from sklearn {b}"


@pytest.mark.unit
def test_policy_bundle_hash_changes_on_edit(tmp_path) -> None:
    base = load_policy_bundle()
    assert len(base.policies) == 10

    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        """
version: "1.1.0"
policy_set: "custom"
policies:
  - policy_id: "POL-07-DAILY-ATTEMPT-CAP"
    name: "Tighter Attempt Cap"
    tier: "tier0_fsm"
    severity: "HIGH"
    rule_type: "attempt_cap"
    params:
      max_attempts_per_day: 2
""",
        encoding="utf-8",
    )
    edited = load_policy_bundle(custom_yaml)
    assert edited.policy_version_hash != base.policy_version_hash


@pytest.mark.unit
def test_sampling_determinism_and_judge() -> None:
    a = [should_sample_call(f"call-{i}", 0.05) for i in range(200)]
    b = [should_sample_call(f"call-{i}", 0.05) for i in range(200)]
    assert a == b
    assert 0 < sum(a) < 30
    judge = DeterministicMockJudge()
    assert judge is not None


@pytest.mark.unit
def test_verhoeff_aadhaar_and_spoken_numbers() -> None:
    valid = make_verhoeff_aadhaar("48291938571")
    assert verhoeff_check(valid)
    # Flip last digit -> must fail Verhoeff checksum
    bad_digit = valid[:-1] + ("0" if valid[-1] != "0" else "1")
    assert not verhoeff_check(bad_digit)
    assert "aadhaar" in find_prohibited_pii(f"Your Aadhaar {valid}")
    # Random 12-digit loan reference ID must NOT trigger Aadhaar false positive
    assert "aadhaar" not in find_prohibited_pii("Reference ID 123456789012")

    nums = extract_spoken_numbers("We can offer one lakh twenty thousand rupees and ten percent waiver")
    assert "120000" in nums
    assert "10%" in nums


@pytest.mark.unit
def test_sha256_verified_model_loading_and_tamper_detection(tmp_path) -> None:
    clf = train_soft_classifier(seed=101)
    sp, _ = clf.to_scorer().save_verified(tmp_path)
    loaded = load_verified_scorer(tmp_path)
    assert loaded.artifact_sha256
    assert math.isclose(loaded.calibration_ece, clf.calibration_ece, abs_tol=1e-9)

    # Corrupt model file -> fail-closed ValueError
    sp.write_bytes(sp.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_scorer(tmp_path)


@pytest.mark.unit
def test_bench_emits_realistic_and_clean_scenarios(tmp_path) -> None:
    rc = cli_main(
        ["bench", "--count", "300", "--max-workers", "1", "--seed", "42", "--out-dir", str(tmp_path)]
    )
    assert rc == 0
    data = orjson.loads((tmp_path / "bench.json").read_bytes())
    assert "realistic_scenario" in data
    assert "clean_scenario" in data
    clean = data["clean_scenario"]
    assert clean["false_positives_or_reviews"] == 0
    assert math.isclose(clean["rule_of_three_upper_bound"], 3.0 / 300, rel_tol=1e-6)
