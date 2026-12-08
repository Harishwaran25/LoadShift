# Bearing fault detection with YAMNet + IMS/XJTU maintenance RL

Two-phase industrial credibility experiment (RL-first Phase 2):

1. **Phase 1 — Detect the fault (CWRU)**  
   Classify motor bearing vibration into `healthy` / `inner_race` / `outer_race` / `ball_fault`, and test transfer across **load**, **fault size**, and **sensor** (DE 6205 vs FE 6203).

2. **Phase 2 — Decide when to act (IMS + XJTU-SY)**  
   On run-to-failure recordings, decide **replace now vs keep monitoring** given vibration trends and time until the next planned stop. Baseline: RMS threshold. Learner: TensorFlow DQN with ablations (warm-start / RMS floor on or off) and IMS healthy negatives for false-replace pressure. External RTF: **XJTU-SY** (15 bearings).

A fault label alone does not say how long a bearing can keep running — that is why Phase 2 uses run-to-failure data, not CWRU snapshots.

## Models (Phase 1)

- **YAMNet** — frozen AudioSet embeddings + logistic head  
- **Physics** — RPM-aware envelope at BPFO / BPFI / BSF / 2×BSF / FTF (Hz + order), **channel-correct geometry**  
- **Stats** — RMS / peak-to-peak / kurtosis / band energies  

Shared framing. Quality-filtered confidence-weighted vote. Abstain on low confidence **or** thin margin.

## Maintenance policies (Phase 2)

- **RMS threshold** — replace when RMS ≫ early-life median, or when moderately elevated near a planned stop  
- **TensorFlow DQN** — HI trend + hours-to-planned-stop; optional threshold warm-start; optional RMS floor interlock  
- **Healthy negatives** — IMS co-running bearings that did not fail (train-only false-replace pressure)  
- **Ablations** — `rl_default`, `rl_no_floor`, `rl_no_warmstart`, `rl_no_floor_no_warmstart` → [`reports/maintenance_ablations.json`](reports/maintenance_ablations.json)

YAMNet class probs are **not** used in the RL state by default: the CWRU→IMS transfer gate failed for YAMNet (`reports/ims_transfer.json`).

## Setup

```bash
cd /home/harish/bearing-yamnet
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_pipeline.py
python scripts/smoke_non_cwru.py
python scripts/eval_snr.py
python scripts/eval_industrial.py
python scripts/bench_streaming.py

# Phase 2 IMS (needs unrar on PATH or .local/bin/unrar)
python scripts/download_ims.py --stride 6
python scripts/eval_ims_transfer.py
python scripts/eval_maintenance_baseline.py
python scripts/run_maintenance_ablations.py --episodes 100
python scripts/eval_maintenance_rl.py

# External XJTU-SY RTF
python scripts/download_xjtu.py --stride 6
python scripts/eval_maintenance_xjtu.py --episodes 30 --no-rms-floor

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ims_maintenance.py -q
```

## Demo (multi-page)

```bash
python scripts/download_data.py   # if raw CWRU .mat missing
python demo/app.py
```

Open http://127.0.0.1:5050 — Maintenance shows action strips, callouts, ablations, and XJTU summary. Nila (right-edge −) answers project questions.

| Page | URL |
|---|---|
| Overview | `/` |
| Signals | `/signals` |
| Lab | `/lab` |
| Results | `/results` |
| Robustness | `/robustness` |
| Cases | `/cases` |
| Maintenance | `/maintenance` |
| Chat | `/chat` |

## Primary results

### Phase 1 — leave-one-load DE

| Model | Acc | Notes |
|---|---:|---|
| YAMNet | 90% | 1 healthy false alarm when forced |
| Physics | 87.5% | Best under noise; best severity transfer (56%) |
| Stats | 67.5% | Weak baseline |

### Phase 2 — IMS leave-one-run + ablations

| Policy | Catch | Premature | Miss | Mean cost |
|---|---:|---:|---:|---:|
| RMS threshold | 75% | 0% | 25% | ~12.7 |
| RL default (warm-start + floor, + healthy mix) | 25% | 0% | 75% | ~37.7 |
| RL no floor | 50% | 25% | 25% | ~17.5 |
| RL no warm-start | 25% | 0% | 75% | ~37.7 |
| RL no floor + no warm-start | 0% | 50% | 50% | ~40.1 |

**Honest claim:** on this 4-run IMS fold, **no ablation beat the threshold** under the win rule (better catch or lower cost without higher premature). Removing the RMS floor alone does not yield a safe win. See [`reports/maintenance_ablations.json`](reports/maintenance_ablations.json).

### External RTF — XJTU-SY (15 bearings, lead=2 h)

| Policy | Catch | Premature | Miss | Mean cost |
|---|---:|---:|---:|---:|
| RMS threshold | ~73% | ~20% | ~7% | ~7.6 |
| TF DQN (no RMS floor) | ~27% | ~40% | ~33% | ~26.6 |

Threshold currently stronger on XJTU under this calibration. Artifact: [`reports/maintenance_xjtu.json`](reports/maintenance_xjtu.json).

Details: [`reports/report.md`](reports/report.md)

## Still open (industry)

- Stronger RL than threshold on IMS and XJTU under fair lead windows  
- Long-term drift / calibration  
- Plant false-alarm cost tuning with more healthy hours  
- Additional RTF sources (Paderborn/MFPT) if needed beyond XJTU  
