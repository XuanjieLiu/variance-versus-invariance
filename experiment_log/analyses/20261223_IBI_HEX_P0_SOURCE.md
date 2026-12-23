# HexDigits IBI source controls · seed 0

Reviewed 2026-12-23 for V5 RQ6. Both jobs exited with code 0 on December 20
after 60 epochs, 150,000 updates and 76.8 million image presentations.
Use `cp_current_epoch59.pt` in each run for the registered comparison.
All epoch numbers below are zero-based. Times are Asia/Dubai.

| Source | Slurm | Node | Start | Finish | Retained macro-best |
|---|---|---|---|---|---|
| B · Reconstruction | 388197 | ws-l4-007 | 11:52:13 | 16:10:23 | `cp_best_macro_atom_purity_epoch47.pt` |
| E · Character and color labels | 388198 | ws-l5-018 | 11:52:51 | 16:13:35 | `cp_best_macro_atom_purity_epoch30.pt` |

Run directories under `/home/xuanjie.liu/Projects/variance-versus-invariance/logs/`
are `20261220__VVI-IBI-HEX-RECONSTRUCTION-S0` and
`20261220__VVI-IBI-HEX-LABELS-S0`. Both report revision `eff05e3`, identical
initial backbone parameters and buffers (`sha256` field in `initial_model_state.json`
`00d3ef1c717de57f8b412a9ce89603b7a2af5c95b36629f22c44a43de8b6444d`)
and matching per-epoch glyph order hashes in `log.txt`.

## Source validation at epoch 59

The full validation set has 160,000 glyphs on 10,000 pages. The historical
reference `20261008-1623__VVI-HEX-K16-MEAN-RANK2-S0` uses page-mean style
decoding and structural losses. B and E both decode individual styles.
Only the B/E pair isolates the addition of the two supervised objectives.

| Measure | B | E | V3 MEAN-RANK2 |
|---|---:|---:|---:|
| Reconstruction MSE | 0.002343 | 0.009608 | 0.043285 |
| Hungarian one-to-one | 16.057% | 100% | 99.998% |
| Codebook purity | 17.765% | 100% | 99.998% |
| Active codes | 16 | 16 | 16 |
| Distinct dominant character labels | 10 | 16 | 16 |
| Effective code count (perplexity) | 14.46 | 16.00 | 16.00 |

E's training heads score 100% on characters and 99.895% on color at the final
validation. Hungarian accuracy reached 100% at 58 of 60 validation checks.
Each check fits a fresh assignment, so this count cannot establish that the
same codes retained their identities throughout training. Color accuracy
fell to 31.53% at epoch 56 before recovering. Validation reconstruction MSE also jumped to 0.18528 at epoch 56. As a secondary sensitivity check compare saved epoch 30 (MSE 0.002345, Hungarian 100%) against the registered final source. B used all 16 codes but only
10 characters were dominant in any code. B's best Hungarian score across
all epoch checks was 31.02% at epoch 0. Its final purity and label coverage
failed the macro checkpoint health gate.

## What information remains in each branch?

All three probe protocols use the same 256 validation pages to fit and 256
disjoint pages to score (4,096 glyphs each). The linear probe uses ridge
0.01. The raw variant centers and globally rescales the features. The
whitened variant rescales the leading 64 principal components separately.
Color from discrete codes uses a smoothed frequency table.

| Validation probe | B | E | V3 MEAN-RANK2 | Chance |
|---|---:|---:|---:|---:|
| Character from style, raw | 100% | 75.71% | 9.47% | 6.25% |
| Character from style, whitened | 100% | 100% | 98.46% | 6.25% |
| Color from style, raw | 60.91% | 98.61% | 44.53% | 12.50% |
| Color from quantized content | 24.00% | 12.50% | 12.50% | 12.50% |

E learns a complete character dictionary without same-color pages. The
probe can also read characters from its style vectors. Even the V3 reference
retains character information that becomes easier to read after whitening.
These measurements establish decodability. Determining which features the
decoder uses requires swaps or other interventions.

B supplies a useful generic pretraining control with weak source mapping.
Include current assignment and probe scores alongside fixed-code changes.
For E, remove the heads and supervision before measuring adaptation. Neither
source run answers the downstream IBI question by itself.

The underlying validation records are `loss_epoch_history.csv`,
`codebook_epoch_history.csv`, `per_style_codebook_epoch_history.csv`,
`disentanglement_probe_protocol.json` and `disentanglement_probe_history.csv`.
