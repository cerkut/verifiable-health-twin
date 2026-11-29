"""
20-Second Microphone Demo for the Verifiable Personal Voice & Affective Health Twin.

Records 20 seconds of microphone audio in 2-second chunks (10 steps), routes each
buffer through speech_sidecar_to_fhir() (which zeroes the raw audio in-place),
updates the on-device 2-modality pymdp twin, checks KL-surprise disclosure in bits,
and verifies the tamper-evident computation log.
"""

import sounddevice as sd
from twin_protocol import (
    VerifiableHealthTwinMCP,
    ingest_fhir_observation,
    speech_sidecar_to_fhir,
)

SAMPLE_RATE = 16000
CHUNK_SECONDS = 2
TOTAL_CHUNKS = 10


def main():
    twin = VerifiableHealthTwinMCP(disclosure_limit_bits=0.5, cumulative_bit_budget=3.0)

    print(f"Recording {CHUNK_SECONDS * TOTAL_CHUNKS}s from microphone in {CHUNK_SECONDS}s windows...")
    print("Speak normally, then try speaking louder/faster to observe state & disclosure changes.\n")

    for step in range(1, TOTAL_CHUNKS + 1):
        audio = sd.rec(
            int(CHUNK_SECONDS * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()

        fhir_obs = speech_sidecar_to_fhir(audio, SAMPLE_RATE)
        del audio

        _, obs_idx = ingest_fhir_observation(fhir_obs)
        state = twin.update_twin_state(obs_idx=obs_idx)
        disclosure = twin.check_disclosure_bits()
        print(
            f"[{step * CHUNK_SECONDS:2d}s] obs={state['obs']:<12} "
            f"belief={state['belief']} "
            f"KL={disclosure['kl_surprise_bits']:.3f} bits "
            f"export_allowed={disclosure['export_allowed']}"
        )

    verification = twin.verify_computation_log()
    print("\nPerson-Verifiable Computation Log Check:", verification)


if __name__ == "__main__":
    main()
