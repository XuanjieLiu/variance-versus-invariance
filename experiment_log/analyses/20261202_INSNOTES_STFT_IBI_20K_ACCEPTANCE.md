# InsNotes STFT IBI continuation through 20,000 updates

Reviewed 2026-12-02 (Asia/Dubai). Jobs345824–345826 each completed 10,000
additional updates from their own final-10k model and BN state. Job345827
verified inherited 0–10k history and generated the 40-point curves and
test comparison. AdamW moments were reset at 10k because the original
checkpoints store model state only. The LR and other training settings
follow the registered continuation protocol.

## Held-out final checkpoints

All comparisons use the same 4,800 target and 8,640 source test notes and
the original fixed source code-to-pitch mapping.

| Arm | Target log-STFT MSE 10k → 20k | Relative reduction | Target pitch 10k → 20k | Source pitch 10k → 20k |
|---|---:|---:|---:|---:|
| Keep V3 | .310090 → .290170 | 6.42% | 87.50% → 83.33% | 98.21% → 88.54% |
| Recon only | .312537 → .295097 | 5.58% | 83.33% → 83.33% | 98.36% → 94.98% |
| Mixed recon | .309061 → .290731 | 5.93% | 83.33% → 83.33% | 98.39% → 93.84% |

## Validation-selected checkpoints

Best selection uses target validation reconstruction MSE across all 40
recorded points. The test measurement at the best step is independent of
checkpoint selection.

| Arm | Best step | Target validation MSE | Target test MSE | Target fixed test pitch | Source fixed test pitch |
|---|---:|---:|---:|---:|---:|
| Keep V3 | 20,000 | .290519 | .290170 | 83.33% | 88.54% |
| Recon only | 18,500 | .293607 | .293220 | 83.33% | 95.97% |
| Mixed recon | 19,000 | .289828 | .289380 | 83.33% | 94.31% |

The additional budget improves target reconstruction in every arm. Training
loss remains lower at the end, with noisy target validation MSE. The Keep V3
arm records .295069 at 19k, .435942 at 19.5k and .290519 at 20k. The other
two arms record their minima before 20k, then fluctuate. These trajectories
leave convergence unresolved.

Both reconstruction arms sustain 83.33% target fixed pitch. At 20k, piano,
electric piano and flute each score 100%, while whistle remains 33.33%.
Keep V3 falls from 87.50% to 83.33% around the same 15k interval as the
drop in source fixed pitch. At 20k it uses 11 codes in each test domain.
Code2 represents F4 in the original mapping and receives no notes in either
domain; piano, electric piano and flute each score 91.67%, and whistle
improves from 50.00% to 58.33%. Recalibrated mappings still give the same
aggregate accuracy as the fixed mapping.

## Swap diagnostics and decision

| Arm | Target swap pitch 10k → 20k | Target swap instrument 10k → 20k | Source swap instrument 10k → 20k |
|---|---:|---:|---:|
| Keep V3 | 74.58% → 72.08% | 97.92% → 100.00% | 8.22% → 9.26% |
| Recon only | 75.00% → 75.00% | 87.08% → 85.42% | 5.44% → 6.83% |
| Mixed recon | 75.00% → 74.17% | 89.17% → 83.54% | 6.02% → 6.13% |

The extra budget improves reconstruction but leaves the joint IBI
criterion unmet at both best and final. All arms miss the 95% target
fixed-map criterion, and source timbre swap scores remain close to 12-way
chance. The single-seed continuation includes a common AdamW reset.

The three run directories contain `validation_history.json`,
`resume_lineage.json` and `test_results.json`. The report artifacts
`loss-curves.png`, `validation-metrics.png` and `comparison.json` are in
`logs/20261201__VVI-IBI-INSNOTES-STFT-R1-REPORT`.
