"""
Proof-of-Concept & Test: open-twin FHIR R4 + twin-llm Speech Sidecar + pymdp Twin.

Tests:
  1. Ingestion of open-twin HL7 FHIR R4 Observation JSON resources (HR & HRV).
  2. twin-llm speech_sidecar_to_fhir() conversion with verified in-place audio zeroing.
  3. 2-modality pymdp fusion of wearable and vocal observations.
  4. Focus Line 2 (Computation): SHA-256 hash-chained log verification.
  5. Focus Line 3 (Aggregation): Per-person Gaussian RDP odometer & exact Dirichlet unlearning.
  6. Focus Line 4 (Sharing): Stateful recipient-prior ratcheting and surprise blocking.
"""

import numpy as np
from twin_protocol import (
    CohortAggregator,
    VerifiableHealthTwinMCP,
    ingest_fhir_observation,
    speech_sidecar_to_fhir,
)


def test_twin_llm_synthetic_poc():
    twin = VerifiableHealthTwinMCP(disclosure_limit_bits=0.5, cumulative_bit_budget=3.0)

    # 1. Initial calm wearable + calm speech-sidecar fusion should allow export & ratchet prior
    calm_audio = np.zeros(1600, dtype=np.float32) + 0.005
    calm_voice_fhir = speech_sidecar_to_fhir(calm_audio, sample_rate=16000)
    assert np.all(calm_audio == 0), "Raw audio buffer was not zeroed in-place!"
    v_mod, v_idx = ingest_fhir_observation(calm_voice_fhir)
    assert v_mod == "voice" and v_idx == 0

    calm_hr_fhir = {"resourceType": "Observation", "code": {"coding": [{"code": "8867-4"}]}, "valueQuantity": {"value": 68}}
    w_mod, w_idx = ingest_fhir_observation(calm_hr_fhir)
    assert w_mod == "wearable" and w_idx == 0

    state_calm = twin.update_twin_state(obs_idx=v_idx, wearable_obs_idx=w_idx)
    disc_calm = twin.check_disclosure_bits()
    assert state_calm["obs"] == "normal_voice" and state_calm["wearable_obs"] == "normal_hrv"
    assert disc_calm["export_allowed"] is True, f"Expected calm export allowed, got {disc_calm}"

    # 2. Acute stress / high arousal spike across wearable & voice should block export (>0.5 bits)
    loud_audio = 0.25 * np.sin(2 * np.pi * 440 * np.arange(1600) / 16000).astype(np.float32)
    loud_voice_fhir = speech_sidecar_to_fhir(loud_audio, sample_rate=16000)
    assert np.all(loud_audio == 0), "Loud raw audio buffer was not zeroed in-place!"
    _, v_high = ingest_fhir_observation(loud_voice_fhir)
    assert v_high == 2

    low_hrv_fhir = {"resourceType": "Observation", "code": {"coding": [{"code": "80404-7"}]}, "valueQuantity": {"value": 15}}
    _, w_high = ingest_fhir_observation(low_hrv_fhir)
    assert w_high == 2

    twin.update_twin_state(obs_idx=v_high, wearable_obs_idx=w_high)
    twin.update_twin_state(obs_idx=v_high, wearable_obs_idx=w_high)
    disc_spike = twin.check_disclosure_bits()
    assert disc_spike["kl_surprise_bits"] > 0.5
    assert disc_spike["export_allowed"] is False, f"Expected spike export blocked, got {disc_spike}"

    # 3. Verify computation log integrity (Focus Line 2)
    log_check = twin.verify_computation_log()
    assert log_check["verified"] is True, "Hash-chained computation log failed!"
    assert log_check["entries"] == 5

    # 4. Focus Line 3: Per-person RDP odometer + exact Dirichlet sharded unlearning
    cohort = CohortAggregator(rdp_alpha=10.0, noise_sigma=2.0, delta=1e-5)
    p1_stats = cohort.contribute_shard("person_1", twin.local_dirichlet_counts)
    p2_stats = cohort.contribute_shard("person_2", np.ones((3, 3)))
    assert p1_stats["rdp_spent"] > 0.0 and p2_stats["eps_dp"] > 0.0

    withdraw_res = cohort.withdraw_person("person_1")
    assert withdraw_res["removed"] is True
    assert withdraw_res["remaining_shards"] == 1
    assert np.allclose(cohort.aggregate_pA(), cohort.shards["person_2"])

    print(
        f"POC PASSED: calm_kl={disc_calm['kl_surprise_bits']:.3f}b (allowed={disc_calm['export_allowed']}), "
        f"spike_kl={disc_spike['kl_surprise_bits']:.3f}b (allowed={disc_spike['export_allowed']}), "
        f"p1_eps_dp={p1_stats['eps_dp']:.2f}, unlearned_remaining={withdraw_res['remaining_shards']}, "
        f"log_verified={log_check['verified']}"
    )


if __name__ == "__main__":
    test_twin_llm_synthetic_poc()
