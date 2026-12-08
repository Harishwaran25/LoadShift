# Bearing fault detection — evaluation report

## Question

Can a classifier identify a CWRU bearing fault under conditions it did not see in training?

## Models

| Model | Features |
|---|---|
| **YAMNet** | Frozen 1024-d embeddings (peak-normalized 16 kHz) |
| **Physics** | Envelope spectrum at BPFO / BPFI / BSF / **2×BSF** / FTF in Hz + order domain, using **channel-correct** geometry (DE=6205, FE=6203) + RPM |
| **Stats** | RMS, peak-to-peak, kurtosis, coarse band energies |

Shared 0.96 s / 0.48 s framing. Recording vote = quality filter + confidence weights. Abstain if confidence &lt; 0.55 **or** top‑two margin &lt; 0.10.

## Expert-checklist status

| Gap | Status |
|---|---|
| Physics envelope baseline (BPFO/BPFI/BSF) | Done (+ 2×BSF, order domain) |
| Matched framing / fairer compare | Done |
| Size×load + bootstrap CI + McNemar | Done |
| Leave-one-severity + FE transfer | Done |
| RPM + correct bearing geometry per sensor | Done (FE was wrongly using DE geometry — fixed) |
| Abstain / reject option | Done (confidence + margin; operating curve) |
| Non-CWRU smoke | Done (synthetic BPFO; not a second plant dataset) |
| Cost / false-alarm view | Done (`industrial_metrics.json`) |
| Streaming / latency shape | Done (`streaming_latency.json`) |
| Real second dataset (Paderborn/MFPT) | **Still open** — needs external data |
| Full plant deployment (drift, calibration) | **Out of scope** for this lab demo |

## Leave-one-load-out (DE) — primary

| Model | Correct / 40 | Acc | Healthy FA rate | Fault→healthy |
|---|---:|---:|---:|---:|
| YAMNet | 36 / 40 | 90% | 25% (1/4) | 0% |
| Physics | 35 / 40 | 87.5% | 0% | 0% |
| Stats | 27 / 40 | 67.5% | 0% | 0% |

McNemar: YAMNet vs stats significant; YAMNet vs physics **not**.

## Leave-one-severity-out (DE)

| Model | Correct / 36 | Acc |
|---|---:|---:|
| Physics | **20 / 36** | **55.6%** |
| YAMNet | 14 / 36 | 38.9% |
| Stats | 8 / 36 | 22.2% |

Correct FE geometry + 2×BSF lifted physics here.

## Leave-one-load-out (FE sensor, 6203 geometry)

| Model | Correct / 40 | Acc |
|---|---:|---:|
| YAMNet | 33 / 40 | 82.5% |
| Physics | 32 / 40 | 80.0% |
| Stats | 21 / 40 | 52.5% |

## SNR robustness (DE)

At 5 dB: physics **87.5%** vs YAMNet 65%. Physics wins under noise.

## Abstain @ default (conf≥0.55, margin≥0.10)

| Model | Coverage | Selective acc | Healthy FA (when deciding) |
|---|---:|---:|---:|
| YAMNet | 92.5% | 91.9% | 0% |
| Physics | 87.5% | 88.6% | 0% |
| Stats | 70% | 82.1% | 0% |

## Streaming latency (0.48 s hop budget)

| Model | Mean ms / buffer | Real-time? |
|---|---:|---|
| Physics | ~2.4 ms | Yes (~200×) |
| Stats | ~1.1 ms | Yes |
| YAMNet | ~17 ms warm (cold ≫) | Yes when warm |

## Remaining industry limits (honest)

1. **Still CWRU-only for classification** — high scores ≠ plant readiness; need Paderborn/MFPT/PU next.
2. **Tiny N** — CIs are wide; one-file gaps are not decisive.
3. **No calibration drift / sensor change over time** modeled.
4. **YAMNet peak-normalization** discards absolute level (helps clean transfer, hurts noisy SNR fairness vs physics).

---

## Phase 2 — IMS + XJTU maintenance (replace vs monitor)

Fault class ≠ remaining useful life. Phase 2 uses NASA IMS run-to-failure bearings
(Set1 B3 IR, Set1 B4 roller, Set2 B1 OR, Set3 B3 OR) with strided HI tables
(`scripts/download_ims.py --stride 6`), plus **5 IMS healthy co-running negatives** for
false-replace pressure in training, and **XJTU-SY** (15 RTF bearings) as an external dataset.

### CWRU → IMS transfer gate

| Signal | Pass fraction (corr≥0.3 on ≥50% runs) |
|---|---:|
| YAMNet fault-mass | **0%** (do not feed RL state) |
| Physics target-band energy | **75%** |
| RMS | strong on all runs (~0.8) |

Gate artifact: `reports/ims_transfer.json`. Reported RL uses **HI-only** state.

### Cost model (IMS)

- Premature replace: 10 (scaled up if very early); false-replace on healthy: 12
- Missed failure: 50
- Monitor step: 0.0005
- Timely lead window: 48 h before end-of-test; timely shaping bonus: 12
- Planned stops every 72 h

### IMS leave-one-run-out + ablations

| Policy | Catch | Premature | Miss | Mean cost |
|---|---:|---:|---:|---:|
| RMS threshold (4× / 2.5× early median) | 75% | 0% | 25% | 12.74 |
| RL default (warm-start + RMS floor + healthy mix) | 25% | 0% | 75% | 37.74 |
| RL no floor | 50% | 25% | 25% | 17.54 |
| RL no warm-start | 25% | 0% | 75% | 37.74 |
| RL no floor + no warm-start | 0% | 50% | 50% | 40.07 |

Artifacts: `maintenance_baseline.json`, `maintenance_rl*.json`, `maintenance_ablations.json`, `maintenance_comparison.json`.

**Claim (honest):** on these four held-out IMS runs, **no ablation beat the threshold** under the win rule (higher catch or lower mean cost without higher premature). Removing the interlock alone is not enough; N=4 remains tiny.

### External RTF — XJTU-SY (15 bearings)

Leave-one-bearing; `lead_hours=2`, `stop_interval=6` (fair for short accelerated lives); RL without RMS floor.

| Policy | Catch | Premature | Miss | Mean cost |
|---|---:|---:|---:|---:|
| RMS threshold | ~73% | ~20% | ~7% | ~7.6 |
| TF DQN (no floor) | ~27% | ~40% | ~33% | ~26.6 |

Artifact: `maintenance_xjtu.json`. Threshold currently stronger on this calibration.
