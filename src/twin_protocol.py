"""
Verifiable Personal Voice & Affective Health Twin: Core Protocol.

Implements a continuously updated 2-modality Active Inference digital health twin
using inferactively-pymdp (1.0.5) with person-verifiable:
  Computation (Focus Line 2): on-device inference + SHA-256 hash-chained access log
  Aggregation (Focus Line 3): per-person RDP odometer + exact Dirichlet sharded unlearning
  Sharing (Focus Line 4): stateful recipient-prior ratcheting + KL-surprise bit-currency gate
"""

import hashlib
import json
import math
import time
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from pymdp.agent import Agent


OBS_LABELS = ("normal_voice", "vocal_strain", "high_arousal")
WEARABLE_OBS_LABELS = ("normal_hrv", "elevated_hr", "high_arousal_hrv")
STATE_LABELS = ("calm", "elevated_stress", "overload")
ACTION_LABELS = ("keep_local", "share_deidentified", "block_export")
UNOBSERVED_IDX = 3
_OBS_ARRAYS = tuple(jnp.array([[i]]) for i in range(4))


@eqx.filter_jit
def _jit_pymdp_step(agent: Agent, w_obs: jnp.ndarray, v_obs: jnp.ndarray, qs: list[jnp.ndarray]):
    qs_post = agent.infer_states([w_obs, v_obs], qs)
    q_pi, _ = agent.infer_policies(qs_post)
    qs_next = [q[:, -1, :] if q.ndim == 3 else q for q in qs_post]
    return qs_next, jnp.argmax(q_pi[0])


def extract_voice_observation(audio_chunk: np.ndarray, sample_rate: int = 16000) -> int:
    """
    Extract a discrete observation index from a raw audio chunk on-device,
    zeroing the temporary buffer before returning.
    Returns: 0 (normal_voice), 1 (vocal_strain), or 2 (high_arousal).
    """
    if audio_chunk.size == 0:
        return 0
    x = audio_chunk.astype(np.float32).flatten()
    rms = float(np.sqrt(np.mean(x ** 2)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)))))
    x.fill(0)
    del x

    if rms > 0.08 or zcr > 0.18:
        return 2
    if rms > 0.03 or zcr > 0.10:
        return 1
    return 0


def speech_sidecar_to_fhir(audio_chunk: np.ndarray, sample_rate: int = 16000) -> dict:
    """
    Convert an ephemeral audio buffer from twin-llm's local speech sidecar into an
    open-twin-compatible HL7 FHIR R4 Observation, zeroing audio_chunk in-place.
    """
    obs_idx = extract_voice_observation(audio_chunk, sample_rate)
    if audio_chunk.size > 0:
        audio_chunk.fill(0)
    return {
        "resourceType": "Observation",
        "status": "final",
        "code": {
            "coding": [
                {
                    "system": "https://opening.science/twin-llm/speech-sidecar",
                    "code": "speech-sidecar-prosody",
                }
            ]
        },
        "valueInteger": obs_idx,
        "valueString": OBS_LABELS[obs_idx],
        "note": [{"text": "raw_audio_zeroed_on_device=true"}],
    }


def ingest_fhir_observation(fhir_obs: dict) -> tuple[str, int]:
    """
    Map an open-twin or speech-sidecar HL7 FHIR R4 Observation to (modality, obs_idx).
    Returns ("voice", idx) for speech-sidecar-prosody or ("wearable", idx) for HR/HRV.
    """
    code = fhir_obs.get("code", {}).get("coding", [{}])[0].get("code", "")
    if code == "speech-sidecar-prosody":
        return ("voice", int(fhir_obs["valueInteger"]))

    val = float(fhir_obs.get("valueQuantity", {}).get("value", 50.0))
    if code == "8867-4":  # Heart rate (bpm)
        if val >= 105.0:
            return ("wearable", 2)
        if val >= 85.0:
            return ("wearable", 1)
        return ("wearable", 0)
    # Default: HRV RMSSD (ms), lower HRV indicates higher autonomic arousal
    if val <= 20.0:
        return ("wearable", 2)
    if val <= 35.0:
        return ("wearable", 1)
    return ("wearable", 0)


class CohortAggregator:
    """
    Focus Line 3 (Aggregation): Per-person Renyi Differential Privacy (RDP) odometer
    and exact Dirichlet sharded unlearning over pymdp likelihood counts (pA).
    """

    def __init__(self, rdp_alpha: float = 10.0, noise_sigma: float = 2.0, delta: float = 1e-5):
        self.rdp_alpha = rdp_alpha
        self.noise_sigma = noise_sigma
        self.delta = delta
        self.shards: dict[str, np.ndarray] = {}
        self.rdp_spent: dict[str, float] = {}

    def contribute_shard(self, person_id: str, dirichlet_counts: np.ndarray, sensitivity: float = 1.0) -> dict:
        """Add or update a person's Dirichlet shard with Gaussian RDP accounting."""
        rng = np.random.default_rng()
        noisy_counts = dirichlet_counts + rng.normal(0.0, self.noise_sigma, size=dirichlet_counts.shape)
        self.shards[person_id] = np.maximum(noisy_counts, 0.0)
        step_rdp = (self.rdp_alpha * (sensitivity ** 2)) / (2.0 * (self.noise_sigma ** 2))
        self.rdp_spent[person_id] = self.rdp_spent.get(person_id, 0.0) + step_rdp
        eps_dp = self.rdp_spent[person_id] + math.log(1.0 / self.delta) / (self.rdp_alpha - 1.0)
        shard_hash = hashlib.sha256(self.shards[person_id].tobytes()).hexdigest()
        return {
            "person_id": person_id,
            "rdp_spent": round(self.rdp_spent[person_id], 4),
            "eps_dp": round(eps_dp, 4),
            "shard_hash": shard_hash,
        }

    def withdraw_person(self, person_id: str) -> dict:
        """Exact sharded unlearning: remove person's Dirichlet shard and recompute aggregate."""
        removed = self.shards.pop(person_id, None) is not None
        self.rdp_spent.pop(person_id, None)
        agg = self.aggregate_pA()
        agg_hash = hashlib.sha256(agg.tobytes()).hexdigest()
        return {
            "person_id": person_id,
            "removed": removed,
            "remaining_shards": len(self.shards),
            "aggregate_hash": agg_hash,
        }

    def aggregate_pA(self) -> np.ndarray:
        """Sum remaining shards additively (exact unlearning leaves zero residual error)."""
        if not self.shards:
            return np.zeros((3, 3), dtype=float)
        return np.sum(list(self.shards.values()), axis=0)


class VerifiableHealthTwinMCP:
    """MCP-ready construct wrapping a 2-modality pymdp Active Inference personal health twin."""

    def __init__(
        self,
        disclosure_limit_bits: float = 0.5,
        cumulative_bit_budget: float = 3.0,
        shared_agent: Agent | None = None,
    ):
        self.disclosure_limit_bits = disclosure_limit_bits
        self.cumulative_bit_budget = cumulative_bit_budget
        self.cumulative_bits_spent = 0.0
        self.recipient_prior = np.array([0.80, 0.15, 0.05], dtype=float)
        self.access_log: list[dict] = []
        self._last_hash = "0" * 64
        self.local_dirichlet_counts = np.zeros((3, 3), dtype=float)

        if shared_agent is not None:
            self.agent = shared_agent
        else:
            base_likelihood = 0.75 * np.array([
                [0.80, 0.20, 0.05],
                [0.15, 0.60, 0.25],
                [0.05, 0.20, 0.70],
            ])
            unobserved_row = np.array([[0.25, 0.25, 0.25]])
            A_mod = np.vstack([base_likelihood, unobserved_row])[None, :, :]
            A = [jnp.array(A_mod), jnp.array(A_mod)]

            B_mat = np.zeros((1, 3, 3, 3))
            B_mat[0, :, :, 0] = np.array([[0.80, 0.15, 0.05], [0.15, 0.65, 0.20], [0.05, 0.20, 0.75]])
            B_mat[0, :, :, 1] = np.array([[0.70, 0.25, 0.10], [0.20, 0.55, 0.20], [0.10, 0.20, 0.70]])
            B_mat[0, :, :, 2] = np.array([[0.85, 0.25, 0.10], [0.10, 0.60, 0.25], [0.05, 0.15, 0.65]])
            B = [jnp.array(B_mat)]

            C = [
                jnp.array([[1.0, -0.5, -2.0, 0.0]]),
                jnp.array([[1.0, -0.5, -2.0, 0.0]]),
            ]

            self.agent = Agent(A=A, B=B, C=C, batch_size=1)
        self.qs = [jnp.array([[0.80, 0.15, 0.05]])]

    def _append_log(self, event_type: str, payload: dict) -> dict:
        entry = {
            "ts": time.time(),
            "event": event_type,
            "payload": payload,
            "prev_hash": self._last_hash,
        }
        digest = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        entry["hash"] = digest
        self._last_hash = digest
        self.access_log.append(entry)
        return entry

    def update_twin_state(
        self,
        obs_idx: int | None = None,
        wearable_obs_idx: int | None = None,
    ) -> dict:
        """Update belief state on-device across wearable and voice modalities."""
        w_idx = UNOBSERVED_IDX if wearable_obs_idx is None else wearable_obs_idx
        v_idx = UNOBSERVED_IDX if obs_idx is None else obs_idx
        self.qs, action_jax = _jit_pymdp_step(self.agent, _OBS_ARRAYS[w_idx], _OBS_ARRAYS[v_idx], self.qs)
        chosen_action = int(action_jax)
        belief_vec = np.asarray(self.qs[0][0], dtype=float)
        if w_idx < 3:
            self.local_dirichlet_counts[w_idx, :] += belief_vec
        if v_idx < 3:
            self.local_dirichlet_counts[v_idx, :] += belief_vec

        w_label = WEARABLE_OBS_LABELS[w_idx] if w_idx < 3 else "unobserved"
        v_label = OBS_LABELS[v_idx] if v_idx < 3 else "unobserved"
        log_entry = self._append_log(
            "on_device_update",
            {
                "wearable_obs": w_label,
                "obs": v_label,
                "belief": np.round(belief_vec, 4).tolist(),
                "action": ACTION_LABELS[chosen_action],
            },
        )
        return {
            "wearable_obs": w_label,
            "obs": v_label,
            "belief": dict(zip(STATE_LABELS, np.round(belief_vec, 4).tolist())),
            "policy_action": ACTION_LABELS[chosen_action],
            "log_hash": log_entry["hash"],
        }

    def check_disclosure_bits(self) -> dict:
        """
        Compute KL(P_twin || G_recipient) in bits against the stateful recipient prior.
        If within per-query and cumulative budgets, ratchet G_recipient forward.
        """
        p = np.clip(np.asarray(self.qs[0][0], dtype=float), 1e-12, 1.0)
        g = np.clip(self.recipient_prior, 1e-12, 1.0)
        g = g / g.sum()
        kl_bits = float(np.sum(p * np.log2(p / g)))
        allowed = (kl_bits <= self.disclosure_limit_bits) and (
            self.cumulative_bits_spent + kl_bits <= self.cumulative_bit_budget
        )
        if allowed:
            self.cumulative_bits_spent += kl_bits
            self.recipient_prior = p.copy()
        self._append_log(
            "disclosure_check",
            {
                "kl_bits": round(kl_bits, 4),
                "cumulative_bits": round(self.cumulative_bits_spent, 4),
                "allowed": allowed,
            },
        )
        return {
            "kl_surprise_bits": round(kl_bits, 4),
            "cumulative_bits_spent": round(self.cumulative_bits_spent, 4),
            "limit_bits": self.disclosure_limit_bits,
            "export_allowed": allowed,
        }

    def verify_computation_log(self) -> dict:
        """Person-verifiable integrity check of all on-device twin computations."""
        prev = "0" * 64
        for entry in self.access_log:
            check = {k: v for k, v in entry.items() if k != "hash"}
            expected = hashlib.sha256(json.dumps(check, sort_keys=True).encode()).hexdigest()
            if entry["prev_hash"] != prev or entry["hash"] != expected:
                return {"verified": False, "entries": len(self.access_log)}
            prev = entry["hash"]
        return {"verified": True, "entries": len(self.access_log), "head_hash": prev}
