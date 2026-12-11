# Verifiable Personal Voice in an Affective Digital Health Twin

An open-source proof of concept for a continuously updated, on-device **Personal Voice & Affective Digital Health Twin** built with Active Inference (`inferactively-pymdp`, JAX-backed) and Interactive Inference. It is designed to bridge the Open Science Foundation's [open-twin](https://github.com/Opening-Science/open-twin) (HL7 FHIR R4 wearable/clinical contracts) and [twin-llm](https://github.com/Opening-Science/twin-llm) (local LLM query engine and speech sidecar) with person-verifiable guarantees across **Computation**, **Aggregation**, and **Sharing**.

## Active Inference Agents & Architecture

### 1. Two-Modality `pymdp` Agent (`VerifiableHealthTwinMCP`)
Defined in [`src/twin_protocol.py`](src/twin_protocol.py), `VerifiableHealthTwinMCP` wraps a JAX-jitted (`equinox.filter_jit`) two-modality `pymdp` Active Inference agent:

- **Latent Affective / Stress States (`STATE_LABELS`):** `calm`, `elevated_stress`, `overload` (initialized to resting belief `[0.80, 0.15, 0.05]`).
- **Modality 1: Wearable Observations (`WEARABLE_OBS_LABELS`):** `normal_hrv`, `elevated_hr`, `high_arousal_hrv` (plus an `unobserved` index when only one modality arrives), parsed from `open-twin`-compatible HL7 FHIR R4 `Observation` payloads (heart rate LOINC `8867-4` and HRV RMSSD) via `ingest_fhir_observation()`.
- **Modality 2: Vocal Prosody Observations (`OBS_LABELS`):** `normal_voice`, `vocal_strain`, `high_arousal` (plus `unobserved`), extracted from ephemeral 2-second audio windows via `speech_sidecar_to_fhir()` using on-device RMS energy and zero-crossing rate (ZCR). Raw audio buffers are zeroed in-place before state inference.
- **Policy Actions (`ACTION_LABELS`):** `keep_local`, `share_deidentified`, `block_export`, inferred at each step via `infer_states()` and `infer_policies()`.

### 2. Three Person-Verifiable Privacy Mechanisms
- **Computation (On-Device Confinement & Audit Log):** Raw microphone buffers are discretized and zeroed in memory on-device (`raw_audio_zeroed_on_device=true`), and every belief update and disclosure check is appended to a tamper-evident SHA-256 hash chain verified by `verify_computation_log()`.
- **Aggregation (`CohortAggregator`):** Learns population-level likelihood parameters via additive conjugate Dirichlet counts (`pA`). Each participant shard receives Gaussian Renyi Differential Privacy (RDP) noise with per-person $(\varepsilon, \delta)$ odometer accounting (`contribute_shard()`). Calling `withdraw_person()` excises a participant's shard with zero residual error on the remaining cohort, verifiable against SHA-256 shard and aggregate hashes.
- **Sharing (`check_disclosure_bits()`):** Evaluates the Kullback-Leibler divergence $KL(P_{\text{twin}} \parallel G_{\text{recipient}})$ in bits against a stateful Bayesian model of the recipient's prior knowledge (`recipient_prior`). Permitted releases ratchet the recipient prior forward and increment `cumulative_bits_spent`; queries exceeding the per-query threshold $\tau$ or cumulative budget $B_{\max}$ are blocked (`export_allowed=False`).

### 3. Simulated Twin Profiles (Verification Dashboard)
[`src/server_dashboard.py`](src/server_dashboard.py) runs four synthetic physiological archetypes side by side using a shared XLA-compiled `pymdp` agent:

| Profile | Description | Verification Target |
| :--- | :--- | :--- |
| **Resting** | Steady normal heart rate (65 to 72 bpm) and calm voice windows | Low surprise ($< 0.5\text{ bits}$) and steady export approval |
| **VocalStrain** | Normal wearable HR/HRV paired with periodic vocal strain | Voice-driven posterior shift and prior ratcheting |
| **AcuteSpike** | Calm baseline interrupted mid-run by tachycardia, low HRV, and high vocal arousal | Single-step KL gate triggering ($KL > \tau$) |
| **ChronicDrift** | Gradual shift from calm to elevated stress to overload | Stateful recipient ratcheting and cumulative bit-budget capping |

## Codebase Structure

- [`src/twin_protocol.py`](src/twin_protocol.py): Core `VerifiableHealthTwinMCP` and `CohortAggregator` classes, JAX-jitted `pymdp` stepping, FHIR R4 / speech-sidecar ingestion, SHA-256 hash-chain verification, RDP odometer, exact Dirichlet unlearning, and KL-surprise disclosure gating.
- [`src/test_twin_llm_poc.py`](src/test_twin_llm_poc.py): Deterministic headless proof-of-concept test validating FHIR R4 wearable + zeroed speech-sidecar fusion, calm export approval, acute-spike blocking, hash-chain integrity, Gaussian RDP accounting, and exact shard unlearning.
- [`src/server_dashboard.py`](src/server_dashboard.py) & [`src/dashboard.html`](src/dashboard.html): Local Flask + Canvas verification dashboard supporting single-run inspection, $N$-seed Monte Carlo statistical analysis, interactive shard withdrawal, and a live FHIR / speech-sidecar stepper.
- [`src/demo_mic_20s.py`](src/demo_mic_20s.py): Optional 20-second local microphone self-test (10 x 2s windows) routed through `speech_sidecar_to_fhir()` with in-place audio zeroing (no recordings are saved).
- [`figs/`](figs/): Reference screenshots of the verification dashboard (`sim01.png`, `res01.png`, `res0N.png`).

![Verification Dashboard Setup](figs/sim01.png)

## Quickstart & Reproduction

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). All synthetic benchmarks run offline with no external API keys or hardware sensors required.

### 1. Install dependencies

```bash
uv sync
```

### 2. Run the headless proof-of-concept test

```bash
uv run python src/test_twin_llm_poc.py
```

Expected output:

```text
POC PASSED: calm_kl=0.257b (allowed=True), spike_kl=8.745b (allowed=False), p1_eps_dp=2.53, unlearned_remaining=1, log_verified=True
```

### 3. Launch the local verification dashboard

```bash
uv run python src/server_dashboard.py --port 5055
```

Then open `http://127.0.0.1:5055` in a browser to run single-session simulations, $N$-seed statistical benchmarks, live FHIR / speech-sidecar stepping, and one-click shard unlearning.

### 4. Optional: local 20-second microphone self-test

```bash
uv run python src/demo_mic_20s.py
```

Records ten 2-second windows locally, zeroes each raw audio buffer in-place before `pymdp` state inference, prints per-step belief and KL disclosure bits, and verifies the SHA-256 computation log.

## License

This code is based on a prototype from 

Luca M. Possati
Design for Entropy. Active Inference and Technology
Cambridge, MA: MIT Press, 2026,

especially built on https://github.com/DesignAInf/DAU-software-tool/tree/main/prototypes/dau_v3_dashboard

The updated code is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)). Documentation and reports are licensed under **CC BY 4.0**.
