# InsNotes STFT new-instrument IBI pilot acceptance

Reviewed 2026-11-30 (Asia/Dubai). All three seed-0 arms completed 10,000
updates on November 29. Each arm selected step 10,000 by minimum target
validation reconstruction MSE. Validation-best and final have matching
checkpoint tensor storage checksums and identical test confusion counts and
readout accuracies. Test MSE reruns differ by at most 0.000002.

The runs use the same source checkpoint SHA-256, source and target manifests,
and train/calibration/evaluation take lists. The wrapper's completion marker
comes after the matching-batch and frozen-VQ checks and both test evaluations.
Slurm accounting was unavailable. Completion was verified from the logs,
checkpoints, 20 validation records per arm, and final test artifacts.

## Held-out tests

Each source test uses 8,640 notes and each target test uses 4,800 notes.
Reconstruction MSE is measured in log-STFT units. Fixed pitch accuracy uses
the original source-train Hungarian mapping. Source-current and target-current
train calibration recover the same mapping as the fixed mapping for every
arm. All 12 codes remain active.

| Arm | Job | Source fixed pitch | Target fixed pitch | Source MSE | Target MSE | Target macro codebook accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot | 342570 | 99.99% | 60.40% | 0.29955 | 3.03298 | 65.45% |
| Keep V3, organized | 342571 | 98.21% | 87.50% | 2.53222 | 0.31009 | 90.14% |
| Remove V3, organized | 342572 | 98.36% | 83.33% | 3.22970 | 0.31254 | 88.33% |
| Remove V3, mixed | 342573 | 98.39% | 83.33% | 3.19361 | 0.30906 | 88.33% |

All arms pass the below-zero-shot target MSE and above-95% source pitch
criteria. Target MSE decreases by 89.7–89.8%. All arms miss the 95% target pitch
criterion. On target validation, the reconstruction arms stay at 83.33% from
the first logged point (500 updates) through 10,000. Keeping V3 reaches 91.67%
at 500–3,000 steps, 89.58% at 3,500–7,000, and 87.50% at 7,500–10,000. The
target validation MSE generally decreases over this period.

## Where target pitch mapping fails

| GM program | Zero-shot | Keep V3 | Remove V3 | Remove V3, mixed |
|---|---:|---:|---:|---:|
| 0, piano | 58.75% | 100% | 100% | 100% |
| 4, electric piano | 54.92% | 100% | 100% | 100% |
| 73, flute | 100% | 100% | 100% | 100% |
| 78, whistle | 27.92% | 50% | 33.33% | 33.33% |

Whistle accounts for all 600 retained-V3 errors and all 800 reconstruction
errors. The two reconstruction arms have identical target confusion counts.
For each arm, all 100 whistle examples of each failed pitch go to the same
wrong code. For example, whistle C4 and C#4 both go to D4, which also correctly
represents D4. The failed pitches are C4, C#4, E4, F#4, G#4 and A#4 with V3
retained, and C4, C#4, E4, F#4, G4, G#4, A4 and B4 in both reconstruction arms.
These collisions persist under current mapping and coexist with all 12 codes
active across the four target instruments.

## Exchange and readouts

Source swaps use 864 held-out pairs and target swaps use 480. The classifiers
are fitted on separate training recordings. They classify pitch and instrument
of the paired synthesized references at 100% in each domain. The reported
scores measure pitch and instrument readout from rendered swap spectrograms.

| Arm | Source swap pitch | Source swap instrument | Target swap pitch | Target swap instrument |
|---|---:|---:|---:|---:|
| Zero-shot | 100.00% | 67.01% | 60.83% | 26.88% |
| Keep V3, organized | 98.03% | 8.22% | 74.58% | 97.92% |
| Remove V3, organized | 93.87% | 5.44% | 75.00% | 87.08% |
| Remove V3, mixed | 94.33% | 6.02% | 75.00% | 89.17% |

Old-instrument reconstruction MSE rises to 8.45–10.78 times the baseline and old
instrument swap readout falls to about the balanced 12-way chance level.
Old pitch codes remain mostly correct. After fine-tuning, the style-vector
pitch probe remains 96.01–97.31% on source and 97.35–98.33% on target. The
target code-to-instrument probe remains above the balanced 25% chance
level at 35.42–39.58%.

## Decision and artifacts

The pilot shows reconstruction-driven transfer and retention of old pitch
identities. It falls short of the preregistered joint IBI criterion.
Retaining V3 improves overall target fixed-map accuracy by 4.17 points and
target instrument swap readout by 8.75–10.83 points relative to the two
reconstruction arms. This single matched seed measures effects during target
fine-tuning. The causes of the whistle collisions and old-timbre degradation
remain unresolved. The mixed arm permutes the same notes under a per-note
reconstruction objective. Its matching pitch results apply to batch reordering
under that objective.

Remote artifacts live under `logs/20261129__VVI-IBI-INSNOTES-STFT-{PREFLIGHT,V3,RECON,MIXED}/`.
The preflight directory contains `baseline_test.json`. Each fine-tuning
directory contains `protocol.json`, `validation_history.json`,
`test_results.json`, validation-best/final checkpoints and swap spectrograms.
