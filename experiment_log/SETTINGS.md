# Experiment settings

| Setting | Direction | Hypothesis | State |
|---|---|---|---|
| VVI-IBI-HEX-S1 | V5 RQ6, HexDigits | IBP-H3 and H4 | 388197 and 388198 completed 2026-12-20. [Source review](analyses/20261223_IBI_HEX_P0_SOURCE.md) on 2026-12-23. OOD comparisons pending. |
| VVI-HEX-DIVEQ-S1 | RQ1-A/native-D; RQ2 quantizer | RQ1-H14; RQ2-H26 | running224397/224398 from2026-10-10 15:49+04; preflight passed |
| VVI-H0 | RQ1/RQ2 | historical references | completed |
| VVI-S1 | RQ1-A | RQ1-H1 | completed |
| VVI-S2 | RQ1-B | RQ1-H2 | completed |
| VVI-S3 | RQ2; RQ3 source | RQ2-H1 | completed |
| VVI-RQ2-S1 | RQ2 | RQ2-H2 | completed; not supported |
| VVI-RQ3-S1 | RQ3 | RQ3-H1, RQ3-H3 | completed; successful |
| VVI-RQ2-S2 | RQ2 | RQ2-H3 | planned; matched branch pair |
| VVI-RQ2-S3 | RQ2; RQ1-A control | RQ2-H8; RQ2-H9 | R1 CTRL/W100 completed/accepted2026-09-11; MEAN cancelled |
| VVI-RQ2-S5 | RQ2 | RQ2-H9; RQ2-H10 | completed; both fail stable content gate |
| VVI-RQ2-S6 | RQ2 | RQ2-H11 | timeout at198; last complete197; accepted negative |
| VVI-PN-S1 | RQ2; paper replication control | RQ2-H12 | completed; REPO partial reproduction, PAPER semantic failure |
| VVI-RQ2-S7 | RQ2; C512 dimensional control | RQ2-H13; RQ2-H14; RQ2-H6 diagnostic | completed199/accepted; both fail content gate |
| VVI-RQ2-S8 | RQ2; independent decoder normalization | RQ2-H6; RQ2-H17; H15 historical reference | completed199/accepted2026-09-14; BN transient semantics, GN early collapse |
| VVI-RQ2-S9 | RQ2; normalization removal | RQ2-H19; RQ2-H20; H6/H18 reference | completed199/accepted2026-09-15; better recon, mixed semantic codes |
| VVI-HEX-S1 | RQ2; hexadecimal progressive extension | RQ2-H21; RQ2-H22 | completed199/accepted2026-09-16; both semantic gates pass, MEAN earlier/better color |
| VVI-RQ2-S10 | RQ2; uppercase Hex-protocol replication | RQ2-H23; RQ2-H24; RQ2-H25a | originals completed199/130k; R1 running197821/197822 to769/500500 |
| VVI-RQ2-S4 | RQ2 | RQ2-H1; RQ2-H7 | cancelled before start; deferred for BN/data diagnosis |
| VVI-RQ3-S2 | RQ3 | RQ3-H2 | planned; cold-start control |
| VVI-RQ13-S1 | RQ1-B; RQ3 | RQ1-H5; RQ3-H4 | completed; both VVI gates passed, addition probes failed |
| VVI-RQ1A-S1 | RQ1-A; RQ2 observation; RQ3 pilot | RQ1-H7; RQ1-H8; RQ1-H9 | completed; seed-0 K26 threshold bracketed in `(64,128]` |
| VVI-RQ13-S2 | RQ1-A; RQ3 | RQ1-H10; RQ1-H11; RQ3-H6 | completed; C32 failed, C128 transient only |
| VVI-RQ13-S3 | RQ1-B; RQ3 | RQ1-H12; RQ3-H7 | planned; K52-WARM to K128/D128 generalized expansion |
| VVI-RQ4-S1 | RQ4 bridge | V5 RQ4-H1; RQ4-H2; RQ4-H3 | transferred to V5; Teacher A gate passed |

## VVI-RQ2-S10 — Hex-Protocol Uppercase Replication

Requested2026-09-16: copy HEX-S1 BN/C512/S512/nativeVQ512/loss/AdamW.001/EMA.98
protocol onto immutable UppercaseLettersV2,K26/N26. Ordinary fragment versus
permanent page mean; no release. Default200 natural epochs/130k steps, not500k;
budget extension is a separate requested user choice, not silently applied.
Seed0/batch32, max11 checkpoints/current+macro+best-val+25-epoch snapshots,
uppercase health/acceptance gates unchanged, full2600-page validation/test.
See [acceptance, comparison and registered protocol](analyses/20260916_HEX_ACCEPTANCE_UPPERCASE.md).

**User-authorized continuation2026-09-17.** Both originals completed199/exit0,
but current validation macro/Hungarian is only.26572/.21571(fragment) and
.47832/.39036(MEAN). These are validation monitoring results, not new full-test
acceptance. Resume each current199, not its macro-best, for570 incremental epochs
(absolute200..769), giving770×650=500,500 cumulative optimizer updates.
Run IDs append `-R1`; configs append `_resume1.yaml`. Preserve all model/data/
loss/EMA/BN/decoder parameters, optimizer moments, scheduler and scaler; no LR
reset or page resampling. Original epoch-based decay remains: start epoch200
lr=.001×.98^10≈.000817073; near epoch769 lr≈.0004599, versus Hex's≈.0008179
at its last epoch199. This tests longer exposure on the existing trajectory,
not equal LR at equal optimizer step. Old checkpoints lack RNG state: matched
seeded epoch-boundary resume, not bitwise uninterrupted continuation.

Keep original health/content gates and full2600-page validation. Inherit all
completed histories plus actual macro-best/best-val weights. Do not replicate
parent snapshots. R1 retains22 snapshots at224,249,...,749, plus current and two
best roles (max25 physical checkpoints per run); diagnostic grids remain every25
completed epochs. Each ws-ia1GPU/32GB/4CPU/24h (partition maximum). If timed out,
archive that terminal attempt and explicitly resume its latest completed epoch
to the same cumulative target; never call a timeout a completed770-epoch result.
At completion full-test macro-best/best-val/current and compare trajectories
by cumulative step, including stable8/10 windows, per-style accuracy, colors,
usage and BN sensitivity. No retrospective change of semantic acceptance gates.
See [continuation and provenance](analyses/20260917_S10_CONTINUATION.md).

## VVI-HEX-S1 — PhoneNums-to-Hex16 Extension

Accepted2026-09-16: both best/current pass semantic gates; MEAN first stable
window3–12 versus REPO158–167 and better current colors. Six full-test roles
saved; no continuation. Detailed comparison in the S10 note above.

Two matched scratch200-epoch runs: `VVI-HEX-K16-REPO-S0` and
`VVI-HEX-K16-REPO-MEAN-S0`. Independent100k-page HexDigitsV2, lowercase0–9/a–f,
16 fragments/K16, C512/S512/nativeVQ512, original BN and PhoneNums REPO bundle
(lr.001/wd.1, r15, EMA.98/dead16). Only decoder fragment versus permanent page-mean
differs; raw z_s still enters V3.500k optimizer steps each; max11 checkpoints.
Full10k-test gate macro/weighted/Hungarian>=.75, active16/perplexity>=13/coverage>=15,
recon<=.30; stable8/10 window requires macro/Hungarian>=.70 and the same usage floors.
Health-gated macro selection remains distinct from acceptance. Color and grouped
0–9/a–f accuracy reported separately, using the global mapping; no group rematching.
Each1GPU/32GB/4CPU/24h after full-epoch GPU smoke. See
[data/protocol/decision details](analyses/20260915_HEX16_PROTOCOL.md).

## VVI-RQ2-S9 — Normalization Removal Isolation

Approved scratch pair: `VVI-RQ2-V2-C512-K26-W50-LR1E4-DNONORM-S0` (encoder BN,
decoder Identity) and `VVI-RQ2-V2-C512-K26-W50-LR1E4-ALLNONORM-S0` (both Identity).
C512/S512/nativeVQ512/K26, W50, lr1e-4, seed0/200 epochs, existing corrected V2,
original initialization/loss/EMA/optimizer unchanged. Preserve fixed input scaling.
No Fixup, residual rescaling, clipping or GN/LN substitution; all shortcuts included.
Both add detached sampled optimization scales and shared-mapping per-style full-
validation usage/purity. Existing aggregate checkpoint gates unchanged; report
color and worst-style failure separately. Retain current/macro-best/best-val and
25-epoch snapshots, max11. Each ws-ia/1GPU/32GB/4CPU/12h after GPU smoke.
See [protocol and decision gate](analyses/20260914_S9_NO_NORMALIZATION.md).

## VVI-RQ2-S8 — Low-LR Decoder Normalization Isolation

Accepted2026-09-14: BN best39 passes the original aggregate gate (test macro.90738,
1:1.79728) but blue style collapses and colors/persistence fail. GN has no eligible
macro-best, current test1:1.05652. Both finish199/exit0; no continuation submitted.
See [full acceptance and proposed branch control](analyses/20260914_S8_ACCEPTANCE.md).

Matched scratch200-epoch C512/S512/nativeVQ512/K26, W50, seed0, corrected V2,
batch32, float32, AdamW lr1e-4/wd.1 and unchanged exponential scheduler/loss/EMA.
Both share the existing manifest hash
`d455680108040b20d4880aff2bba29b4de0878f97cb0d37fd10ca91b8f1dc5b6`.
Only pair difference: original decoder BN versus GroupNorm8 replacing all
decoder BN including shortcuts; encoder BN stays unchanged. Run IDs end in
`W50-LR1E4-BN-S0` / `W50-LR1E4-DGN8-S0`. Configs in
`configs/uppercase/rq2/v2/normalization/`.

Shared parameter initialization and data order are verified; full model hashes
differ because GN removes running-stat buffers. No trained-BN checkpoint is
converted to GN. Normalization config is saved in each run. GN's decoder-only
BN probe is explicitly a no-op, not evidence of empirical improvement.

Retain S7 diagnostics, early grid epochs and up to11 checkpoints. Normal full-test
semantic gate and stable8/10 window unchanged; separately compare normal-eval
recon/color and validation tails. Lower decoder-mode gap alone is not success.
Each run: ws-ia/1GPU/32GB/4CPU/12h. Pair isolates normalization at low lr; comparing
BN against historical S7 W50 tests lower lr, not normalization. See the
[full protocol and decision gate](analyses/20260913_S8_DECODER_NORMALIZATION.md).

## VVI-RQ2-S7 — V2 C512 Decoder-Warmup Replication

Direction RQ2; hypotheses H13 (wide content/nativeVQ on corrected letters), H14
(50-epoch warmup at C512), H6 (diagnostic normalization-mode sensitivity).

| Run ID | Decoder style | Epochs | Seed |
|---|---|---:|---:|
| VVI-RQ2-V2-C512-K26-W0-S0 | fragment throughout |200 (0–199)|0|
| VVI-RQ2-V2-C512-K26-W50-S0 | page mean0–49; fragment50–199 |200 (0–199)|0|

Configs: `configs/uppercase/rq2/v2/`, suffixes
`c512_k26_control_seed0.yaml` and `c512_k26_meanwarm50_seed0.yaml`.
Existing UppercaseLettersV2 manifest SHA256
`d455680108040b20d4880aff2bba29b4de0878f97cb0d37fd10ca91b8f1dc5b6`;
no regeneration. C512/S512/K26/nativeVQ512 without a projection, original
ResNet/BatchNorm, float32, batch32, seed0 and scratch initialization. AdamW
lr.001/wd.1, original exponential scheduler, relativity15, recon/four V3 weights1,
commit.1, EMA.98/dead threshold16. These already match C128-W50's bundle; do not
introduce an additional loss/optimizer change. Shared initial model, sampler and
fixed diagnostic page hashes are checked in GPU preflight. Cross-task budgets
differ: letters200 epochs≈130k steps, digits≈500k; one seed is not causal proof.

**New opt-in diagnostics.** Online VQ usage reuses training indices; CSV records
100-step windows (partial window at each epoch end) and full-epoch aggregate
active/perplexity/max-code fraction. It describes a changing model, not a fixed
checkpoint. Every full validation also evaluates32 fixed pages (4/style) in
normal eval, encoder-only BN batch statistics, decoder-only, and both modes.
Use the complete normal-validation Hungarian mapping for all four, not a fresh
subset assignment. Record recon, foreground RGB/chroma, usage, assignment-change
fraction and fixed-mapping accuracy. VQ stays frozen. Restore all buffers,
module modes and Python/NumPy/Torch CPU/CUDA RNG in `finally`; no optimizer,
loss or checkpoint-selection side effects. Only normal full validation ranks
checkpoints. Keep all existing loss/color/codebook/V3/leakage curves.

**Figures / retention.** Every25 completed epochs plus extra0/10/11/12/15/20/50/100
produce paired recon/mask and balanced confusion with one full-val mapping.
Extra figures do not add snapshots. Retain current, health-gated macro-best,
best-val, and8 snapshots at24/49/74/99/124/149/174/199: at most11 checkpoints.
Macro selection floors: active>=24, perplexity>=18, coverage>=18, weighted>=.20.
Best-val is only a reconstruction comparison, not the primary semantic metric.

**Acceptance / decision.** Full2600-page test at macro-best/best-val/current,
normal eval: macro>=.75, active26, perplexity>=20, coverage>=24, recon<=.30.
Report weighted purity, Hungarian, colors and BN mode gaps separately. Stable
window is8/10 epochs meeting macro>=.70, active26, perplexity>=20, coverage>=24.
Earlier W50 onset plus post-release persistence supports warmup; W0 success with
W50 failure indicates risk from the early constraint. Continued degradation or
large BN gaps motivates a separate normalization architecture control next.

**Operations.** Two ws-ia jobs, each1GPU/32GB/4CPU/**12h**; GPU tests and two
full-validation smoke checks before registering/submitting. Smoke directories
deleted after visual checks. Do not resume C128-W50 or cancelled old S4 C512.
See [acceptance and provenance](analyses/20260913_PN_W50_ACCEPTANCE_C512.md).

**S7 outcome, accepted2026-09-13 evening.** Both completed199/exit0. W0 had no
health-eligible macro candidate in200 epochs; current full-test macro=.39856,
weighted=.12641, perplexity4.25. W50 restored all26 codes/perplexity24.21 but
current macro=.37628; macro-best102=.44149. No stable window in either arm.
Fixed-batch decoder-only BN interventions remove reconstruction spikes without
changing assignments; encoder-only mode changes do not restore semantics.
No continuation. [Detailed acceptance and proposed lr-only next pair](analyses/20260913_S7_ACCEPTANCE_NEXT_LR.md).
The normalization control remains recommended; next hyperparameters are not yet
a registered/submitted setting.

## VVI-PN-S1 — Correct-color PhoneNums: Paper vs Published Config

Reference: upstream `bbbc7c9c26bda7170612814a407b76633cd22875` and paper AppendixB.2.
Direction RQ2 / hypothesis RQ2-H12: the successful content/style regime may depend
on the original task and the training-parameter bundle, not color corruption.

| Run | Optimizer / decay | Four V3 weights | Commit | EMA | Dead threshold |
|---|---|---:|---:|---:|---:|
| VVI-PN-K10-PAPER-S0 | Adam /0 | .1 each | .01 | .95 | 3.2 |
| VVI-PN-K10-REPO-S0 | AdamW /.1 | 1 each | .1 | .98 | 16 |

Shared: corrected PhoneNumsV2,100k pages (80k/10k/10k), each style10k/1250/1250,
each page all digits once. C512/S512/nativeVQ512/K10, original PhoneNums ResNet,
BN,10×32×48 RGB fragments, ordinary decoder, r15/recon1, float32, batch32, seed0,
200 epochs from scratch. Same initialization and sampler hashes. Scheduler:
upstream exponential decay factor.98/20 epochs, floor.02, no warmup; Adam betas
.9/.999 and eps1e-8. Configs under `configs/phonenums/v2/`; pin manifest checksum.

Each job requests1GPU/32GB/4CPU/24h. Retain current, best-val, macro-best and8
25-epoch snapshots (max11). Best-val selects the lowest finite complete-validation
total loss, ties keep the earlier epoch; it has no label/health gate. Macro-best
is diagnostic with active>=9, perplexity>=7, coverage>=7 and weighted>=.20.
Evaluate all three retained roles on full10,000-page test; balanced counts1250
per(digit,style). Record colors, mapping and the paper-style10×8 codebook/class-mean
style recombination, alongside10×16 paired reconstruction. Diagnostic labels do
not enter training. Compare macro with Table8 K10 .892, without equating it to
Hungarian or claiming statistical reproduction at one seed. Do not run legacy
quadratic PR retrieval or OOD baselines in this round.

## VVI-RQ2-S6 — Earlier V2 Page-mean Release at Epoch50

RQ2-H11 / `VVI-RQ2-V2-C128-K26-W50-S0`. Copy S5 W100 with the identical dataset,
seed0, C128/S512/K26, BN, loss/EMA/optimizer/scheduler and health gate. From scratch,
200 epochs: page-mean0–49, fragment50–199. Extras at0/50/100 plus every25 completed
epochs; preserve current, macro-best and8 snapshots (max10).1GPU/32GB/4CPU/8h.
Compare with S5 W100 before release, at49→50 and in the later phase. Keep the
existing stable-window/content gate and separate color diagnostics. Earlier
release is an untested intervention, not a demonstrated rescue.

## VVI-RQ2-S4 — Instrumented S3 C512 Reproduction

Requested2026-09-10 after the [S3 posthoc reconstruction check](analyses/20260910_S3_POSTHOC_RECON.md).
Run ID `VVI-RQ2-C512-K26-CTRL-S0`; config
`configs/uppercase/rq2/cfg_vvi_rq2_c512_k26_control_seed0.yaml`.

Status update 2026-09-10T17:16:20+04:00: user cancelled pending job183428;
no GPU allocation, training, or run directory was created. Preserve this protocol
and config as a deferred proposal; no automatic resubmission.

Preserve original S3 training settings: C512/S512/native K26-D512, seed0,
**150 epochs (0–149)** from scratch, fragment decoder, original BatchNorm,
batch32, EMA.98/dead threshold16, AdamW lr.001/weight decay.1, exponential
scheduler, r15, recon/four V3 weights1, commit.1. The original horizon150 is
kept rather than silently changing to the C128 experiment's200. No warmup,
loss curriculum, codebook projection, dataset fix or pretrained initialization.

Engineering-only additions: the same detached leakage probes and full-validation
statistics as RQ2-S3,25-completed-epoch snapshots and26×16 diagnostic grids,
plus grids at epoch0,139,140 around the old transition. Preserve original S3's
unconstrained validation-macro checkpoint ranking (no added health gate); use
current + macro-best + six permanent snapshots (at most8 files). Apply usage
health requirements during scientific acceptance, not as a new training change.

Compare against historical S3 and C128 CTRL on their common0–149 horizon.
Primary question: does high code purity recur, and does color reconstruction
fail at the same time? Use the same phase-window definition as RQ2-S3, and
report incomplete windows at the end rather than claiming long-term stability.
Final acceptance checks full-test best/current purity, usage, reconstruction,
color grids and cross-label probes. A high-purity brown-output endpoint is not
successful style recovery. All computation on GPU, ws-ia1GPU/32GB/4CPU/8h.

## VVI-RQ2-S3 — C128 Style-Bypass Ablation and Warmup

Requested 2026-09-10. Immediate priority over the proposed historical-epoch80
pair, which remains an unrun follow-up. Question: can removing fragment-specific
style input improve content learning, and does the benefit persist after release?

**Matched protocol.** Copy the original C128 run's training protocol from
`20260807-1506__VVI-RQ1A-C128-K26-S0/config.yaml`: scratch epochs0–199, seed0,
UppercaseLetters20,800 train /2,600 validation /2,600 test pages, all26 letters
per page, eight colors. CSAE C128/S512, native K26/D128, original BatchNorm,
EMA .98/dead threshold16, batch32, AdamW lr=.001/weight decay=.1, original
exponential scheduler, relativity15, recon/four V3 weights1, commit .1. No
dataset fix, loss schedule, or checkpoint initialization.

| Run ID | Decoder style input | Purpose |
|---|---|---|
| VVI-RQ2-C128-K26-CTRL-S0 | raw fragment style, epochs0–199 | contemporary original-C128 reproduction |
| VVI-RQ2-C128-K26-MEAN-S0 | page mean broadcast, epochs0–199 | permanent removal of fragment-specific style shortcut |
| VVI-RQ2-C128-K26-W100-S0 | page mean epochs0–99, raw fragment style epochs100–199 | early constraint then release |

Only decoder input is averaged, with gradients preserved. V3 and all probes
receive raw per-fragment style. At epoch100 do not reset optimizer, scheduler,
EMA, scaler or weights. Checkpoint model state stores decoder epoch for correct
standalone evaluation and resume. The MEAN and W100 arms should track before
epoch100; GPU numerical variation can prevent bitwise trajectory equality.

**Probes.** Reuse full-validation forwards each epoch, without extra model
passes or test labels. Fixed512 pages,64 per color; disjoint256 fit/256 score
pages. Never split fragments of one page across fit/score. Native VQ→style uses
Laplace-smoothed code/style counts (accuracy/CE). Raw style→content, style→style
positive control, and pre-VQ content→style use raw and PCA-whitened64 ridge
readouts, ridge=.01/std floor1e-7. Preprocessing uses fit pages only. Labels do
not alter model gradients, switch timing, or checkpoint ranking. Chance is1/8
for color and1/26 for content; probe accuracy is not exact mutual information.
Record full-validation four raw MPDs and per-hinge active-batch fractions too.
Outputs: `disentanglement_probe_protocol.json`, `disentanglement_probe_history.csv`,
`disentanglement_probes.png`, plus existing loss/codebook/V3 histories.

**Snapshots and images.** User-authorized permanent snapshots at completed
epochs25/50/75/100/125/150/175/200 (internal epoch24/49/74/99/124/149/174/199):
`cp_snapshot_epoch<N>.pt`, complete optimizer/scheduler/scaler/model state.
Current and health-gated macro-best still rotate: at most8+2 checkpoint files.
At the same epochs render fixed26×16 original/recon pairs (eight fixed validation
pages, one per color). Annotate code→label using that epoch's full-validation
Hungarian mapping. Save PNG/JSON/mapping CSV in `reconstruction_diagnostics/`.
Also draw epoch0 and100; the epoch99 snapshot/grid is the pre-release reference.
All three runs use identical images. Existing macro-best health gate is unchanged.

**Decision gate.** Compare onset against concurrent CTRL, not only historical
onset~160. Existing stable-phase definition: at least8 of10 consecutive epochs
with macro>=.70, active=26, perplexity>=20, coverage>=24. Final acceptance uses
full test on macro-best and current, macro>=.75, active=26, perplexity>=20,
coverage>=24, recon<=.30. Scalar recon/purity alone do not establish color recovery.

- MEAN improves purity but W100 loses it after release: continuing constraint is
  needed; not evidence of a persistent semantic state.
- W100 retains healthy purity and improves color after release: promising warmup.
- High purity with brown reconstructions: content-only gain; style remains broken.
- No gain: negative for this seed/protocol; test seeds before general conclusions.

The positive style→style control distinguishes low content leakage from complete
style failure. Low geometric variance does not prove low semantic information.
Page sharing requires same-style fragments: MEAN is not a drop-in V5 mixed-style
triplet model; W100 eventually returns to ordinary per-image decoding.

Tests/smokes only on compute GPU; smoke artifacts removed, never entered in the
ledger. Formal requests: ws-ia,1GPU,32GB,4CPU,8h each. No commit/push.

Preflight passed2026-09-10 on ws-l1-011 (RTX5000 Ada):42 unit tests; all three
decoder regimes; warmup epoch99→100; full-validation probe/grid generation;
strict snapshot reload preserves decoder regime and resume state; permanent
snapshots survive current/best rotation. Three initial model hashes matched
`39cf3f48…0a128`. Disposable smoke directories were removed (~1.9GiB).
Each Slurm job saves submitted config/checksum, source hashes/archive, Git SHA,
dirty status and tracked diff under its run's `reproducibility/` directory.

Submitted13:48+04:00: CTRL183134 on ws-l1-001; W100183133 on ws-l1-011;
MEAN183135 queued with `QOSMaxJobsPerUserLimit` (two running jobs per user).
Do not cancel unrelated jobs or bypass scheduler policy to force concurrency.

**User-requested pause2026-09-10,15:10:58+04:00.** Cancelled jobs183133/183134/
183135 to release resources; queued MEAN must not auto-start. All existing model
files, snapshots, diagnostics and logs are retained. Cancellation is operational,
not a scientific failure or full-test acceptance. Wait for explicit continuation.

| Arm | Retained resume checkpoint | Next absolute epoch | Remaining epochs to199 |
|---|---|---:|---:|
| CTRL | `logs/20260910-1348__VVI-RQ2-C128-K26-CTRL-S0/cp_current_epoch37.pt` | 38 | 162 |
| MEAN | none; never started | 0 | 200 |
| W100 | `logs/20260910-1348__VVI-RQ2-C128-K26-W100-S0/cp_current_epoch40.pt` | 41 | 159 |

Resume from current rather than macro-best to preserve latest completed training
progress. Reload optimizer/scheduler/scaler and keep the W100 switch at absolute
epoch100. Interrupted partial epochs will be replayed from their start; this is
not exact mid-batch continuation. File existence/metadata were checked after
cancellation; future checkpoint loading and all training must run on compute GPU.

**Continuation authorized later2026-09-10.** Submit new R1 runs (keep cancelled
submissions in ARCHIVE). CTRL uses162 incremental epochs starting38; W100 uses159
starting41; MEAN uses200 from0 because it never ran. Decoder policy, optimizer,
scheduler, scaler, objective and checkpoint health gates remain unchanged.
`inherit_resume_history: true` copies only histories through the resume epoch
and the actual old macro-best file (W100 epoch39), with provenance in
`resume_lineage.json`. Old snapshots/grids stay in the parent run. Fixed probe
fit/score/grid selections must match the parent protocol. Source checkpoints
lack RNG state, so this is epoch-boundary state recovery, not bitwise continuation
of the old data order; factor this interruption into causal comparisons.

| New Run ID | Config | Epoch range |
|---|---|---|
| VVI-RQ2-C128-K26-CTRL-S0-R1 | `configs/uppercase/rq2/cfg_vvi_rq2_c128_k26_control_seed0_resume1.yaml` | 38–199 |
| VVI-RQ2-C128-K26-MEAN-S0-R1 | `configs/uppercase/rq2/cfg_vvi_rq2_c128_k26_pagemean_seed0_resume1.yaml` | 0–199 |
| VVI-RQ2-C128-K26-W100-S0-R1 | `configs/uppercase/rq2/cfg_vvi_rq2_c128_k26_meanwarm100_seed0_resume1.yaml` | 41–199 |

**Accepted 2026-09-11.** Both R1 runs complete epoch199 and pass the registered
full-test content/reconstruction gate. CTRL best epoch166 has recon `.15130`,
macro `.91455`, Hungarian `.91178`, active26, perplexity25.81 and coverage26;
its first stable window is150-159. W100 best epoch197 has recon `.14932`, macro
`.93249`, Hungarian `.93135`, active26, perplexity25.81 and coverage26; its first
stable window is76-85 and post-release182-191 is10/10 healthy. Current epoch199
remains healthy but below best in both arms. W100 supports earlier semantic
catalysis and persistence at seed0. Both reconstruction series lose source
colors, so neither passes the qualitative style-reconstruction requirement.

Continuation preflight passed on ws-l1-002:45 unit tests and real-checkpoint
two-batch smoke epochs38/41 plus C512 scratch epoch0. Model state, learning rate,
optimizer/scheduler/scaler, inherited best39, completed-only histories and fixed
probe protocol verified. Temporary smoke artifacts were deleted (~1.6GiB).

Submission state at16:35+04:00: CTRL-R1 job183426 running on ws-l1-002;
W100-R1 job183427 running on ws-l1-011; C512 job183428 and MEAN-R1 job183429 queued.

**Latest user update,2026-09-10T17:16:20+04:00.** Cancelled pending jobs183428/
183429 with a PENDING-only filter. Slurm confirmed CANCELLED, runtime0 and no
resource allocation; neither run directory exists. CTRL183426/W100183427 remain
RUNNING and unchanged, with the original epoch199 endpoint and W100 epoch100
switch. Cancelled attempts are archived, not scientific negatives; the permanent
MEAN comparison is still unavailable. After these two finish and are accepted,
prioritize BN-state isolation and a versioned correction of Gaussian-noise
uint8 overflow. Do not modify the live runs' model, config, or PNG data, and do
not submit further formal experiments automatically.

## VVI-RQ4-S1 - AGUSA dependency bridge

VVI supplies the accepted C128/S512/K26 epoch-165 source model. Teacher A passed
the V5 gate; all adaptation settings, hypotheses, controls, and future results
are canonical in the V5 [RQ4 direction](../../v5/research/directions/RQ4_AGUSA.md).

## VVI-H0 — Historical Uppercase References

Historical reference checkpoints used to calibrate the current stage. Metrics in
the archive were recomputed on the full 2,600-sample test split with the same
acceptance evaluator used for VVI-S1.

| Run ID | Content dim | Style dim | Role |
|---|---:|---:|---|
| VVI-H0-C4S4 | 4 | 4 | failed low-dimensional reference |
| VVI-H0-C512S512 | 512 | 512 | high-dimensional reference |

## VVI-S1 — Uppercase Style-Bottleneck Isolation

**Direction / hypothesis.** RQ1-A / RQ1-H1.

**Question.** Which four-dimensional bottleneck causes codebook collapse:
content, style, or only their combination?

**Hypothesis.** If `c=4, s=512` restores balanced code usage and one-to-one
alignment, the simultaneous four-dimensional style bottleneck was a major cause.
If it remains collapsed, the four-dimensional content/VQ geometry is primary.

**Data.** UppercaseLetters: 20,800 train, 2,600 validation, and 2,600 test
samples. Every sample contains all 26 uppercase letters in one of eight colors.

**Model.** The existing ResNet-like content-style autoencoder with a 26-entry EMA
VQ codebook. The two isolation runs use `c=4, s=512` and `c=512, s=4`; the
decoder receives their concatenation. No VQ, loss, or normalization change is
made in this stage.

**Objective.** Reconstruction plus the four V3 hinge terms and VQ commitment
loss. Weights, relativity `r=15`, AdamW, learning-rate schedule, EMA decay `0.98`,
and dead-code threshold `16` match the failed `4/4` run.

**Diagnostics.** Validation loss components; test reconstruction/V3/total loss;
active codes; usage perplexity; codebook purity; Hungarian one-to-one accuracy;
dominant-label coverage; minimum atom distance; and fixed-batch eval/train
reconstruction ratio.

**Run plan.**

| Run ID | Content dim | Style dim | Seed | Role |
|---|---:|---:|---:|---|
| VVI-S1-C4S512-S0 | 4 | 512 | 0 | isolate removal of the style bottleneck |
| VVI-S1-C512S4-S0 | 512 | 4 | 0 | complementary content/style control |
| VVI-S1-C512S4-S0-R1 | 512 | 4 | 0 | resume interrupted S0 from epoch 15 through epoch 149 |

**Decision gate.**

- Rescue: active codes `=26`, perplexity `>=20`, one-to-one accuracy `>=0.60`,
  and test reconstruction `<=0.30`. Next test: `c=512, s=4`.
- Persistent collapse: perplexity `<=12` and one-to-one accuracy `<=0.30`.
  Next stage: high-dimensional internal content with `codebook_dim=4`.
- Normalization failure: codebook passes the rescue gate but the fixed-batch
  eval/train reconstruction ratio is `>2`. Next stage: replace BatchNorm with
  GroupNorm.
- Intermediate outcome: run the `c=512, s=4, seed=0` control before changing EMA
  or loss weights.

The completed `c=4, s=512` run met the persistent-collapse gate. The completed
`c=512, s=4` control restored all 26 active codes and perplexity 25.06, but its
full-test one-to-one accuracy remained 0.262. Thus the content bottleneck causes
usage collapse, while the style bottleneck permits balanced but semantically
misaligned assignments. Neither run should be continued.

## VVI-S2 — Projected Four-Dimensional Codebook

**Direction / hypothesis.** RQ1-B / RQ1-H2.

**Question.** Can the codebook itself remain four-dimensional when the encoder
and decoder retain a 512-dimensional content representation?

**Hypothesis.** The failure of `d_emb_c=4` is caused by forcing the entire
content pathway through four dimensions, not by storing 26 atoms in 4D. Learned
`512→4` and `4→512` projections around VQ should preserve network capacity while
testing the desired low-dimensional atom geometry.

**Data.** The same UppercaseLetters train/validation/test splits as VVI-S1.

**Model.** The existing CSAE with `d_emb_c=512`, `d_emb_s=512`, 26 EMA atoms,
and `vq_codebook_dim=4`. The VQ layer supplies learned input/output projections;
all other architecture, normalization, EMA, and dead-code settings are fixed.

**Objective and diagnostics.** Identical to VVI-S1, including the full-test
codebook-health acceptance protocol.

**Run plan.**

| Run ID | Internal content | Style | Codebook dim | Seed | Role |
|---|---:|---:|---:|---:|---|
| VVI-S2-C512S512-CB4-S0 | 512 | 512 | 4 | 0 | test low-dimensional VQ without a low-capacity content path |
| VVI-S2-C512S512-CB4-S0-R1 | 512 | 512 | 4 | 0 | resume interrupted S0 from epoch 15 through epoch 149 |
| VVI-S2-C512S512-CB4-S0-R2 | 512 | 512 | 4 | 0 | continue R1 from epoch 149 through epoch 299; retain current plus macro-purity best |

**Decision gate.**

- Rescue uses the VVI-S1 thresholds: active codes `=26`, perplexity `>=20`,
  one-to-one accuracy `>=0.60`, and test reconstruction `<=0.30`.
- If rescued, repeat the projected-codebook setting with additional seeds before
  changing EMA or loss weights.
- If usage still collapses, compare its learning trajectory with
  VVI-H0-C512S512 and next isolate the projection/VQ training strategy.

The projected 4D run restored all 26 active codes, perplexity 25.34, and test
reconstruction 0.141, but its one-to-one accuracy was only 0.306. Both V3 and
the fixed-batch normalization diagnostic passed (`V3=0`, eval/train=1.19).
R2 extends the same trajectory to epoch 299 because macro purity remains the
relevant many-codes-per-content criterion; it starts with epoch 149's validation
macro purity `0.383157` as the best floor. The seed-matched full-dimensional S3
control remains independent and runs concurrently.

## VVI-S3 — Seed-Matched Full-Dimensional Baseline

**Direction / hypothesis.** RQ2 / RQ2-H1; accepted K=26 source for RQ3.

**Question.** Can the current seed-0, 150-epoch protocol reproduce the strong
full-dimensional historical reference before the 4D projection is blamed?

**Model and data.** The same UppercaseLetters splits and CSAE/V3 objective as
VVI-S2, with `d_emb_c=512`, `d_emb_s=512`, 26 atoms, and a 512D codebook. There
is no VQ input/output projection. Seed, optimizer, scheduler, EMA, dead-code
threshold, batch size, and validation protocol match VVI-S2.

**Primary diagnostic.** Validation macro atom purity is the oracle checkpoint
criterion. It permits multiple codes to map to one content. Hungarian remains a
diagnostic; active codes, perplexity, coverage, and usage-weighted purity guard
against superficially pure low-frequency or duplicated codes. Four raw V3 ratios
are recorded to choose a future relativity margin.

**Run plan.**

| Run ID | Content | Style | Codebook | Seed | Epochs | Role |
|---|---:|---:|---:|---:|---:|---|
| VVI-S3-C512S512-CB512-S0 | 512 | 512 | 512 | 0 | 150 | seed-matched reproducibility control |

**Decision gate.**

- Reproduced: macro purity `>=0.75`, active codes `=26`, perplexity `>=20`,
  coverage `>=24`, and test reconstruction `<=0.30`; next test CB4 with a V3
  relativity chosen from the measured ratios.
- Macro purity `<0.50` with a flat late trajectory: test additional seeds before
  attributing the failure to codebook dimension.
- Macro purity `0.50-0.75` and still rising: resume the best retained checkpoint
  toward epoch 450.
- High macro purity with degraded usage or coverage is not a successful rescue.

S3 passed the reproduced gate at macro-best epoch 145: full-test macro=.834,
usage-weighted purity=.820, active=26, perplexity=25.18, coverage=25, and
reconstruction=.154. Its abrupt transition near epoch 140 motivates VVI-RQ2-S1.

## VVI-RQ2-S1 — Relativity Curriculum Catalyst

**Direction / hypothesis.** RQ2 / RQ2-H2.

Full-dimensional K=26 CSAE, seed 0, trained from scratch for 200 epochs. All S3
architecture, optimizer, EMA, commit, and reconstruction settings are fixed.
Relativity follows absolute-epoch knots `(0,15), (60,15), (100,25), (140,25),
(170,15), (199,15)` with linear interpolation. Reconstruction and commitment
weights remain 1 and .1.

Stable phase means a 10-epoch window with at least eight epochs satisfying
macro>=.70, active=26, perplexity>=20, and coverage>=24. Onset<=120 is success,
121–139 weak acceleration, and >=140/absent no support. Persistence after r=15
restoration additionally requires full-test macro>=.75 and recon<=.30.

**Outcome.** No stable phase occurred. Best validation macro=.589 at epoch 86
coincided with usage collapse. Full-test best macro=.564, weighted=.142,
active=25, perplexity=5.32, coverage=9, recon=.298. Epoch 199 had recon=230.25
and eval/train reconstruction ratio=1485. This run does not support RQ2-H2 and
is not suitable for continuation or transfer to CB4.

## VVI-RQ3-S1 — Warm 2x Codebook Expansion

**Direction / hypothesis.** RQ3 / RQ3-H1 and RQ3-H3.

Load S3 macro-best epoch 145 and expand K26→K52 by interleaving symmetric
`center ± delta` pairs. Delta norm is .01 times the source median nearest-neighbor
distance with seed 0. Split each EMA cluster mass equally and recompute
`embed_avg`. Reset macro-best tracking, lower the dead-code threshold 16→8,
validate before updates, then train epochs 146–295 with all other settings fixed.

Initialization must retain macro and weighted purity>=.75 and coverage=26. Final
success requires active>=47, perplexity>=40, coverage=26, both purities>=.75,
recon<=.30, dominant-code min/max within 1/3, and CV<=.35.

**Outcome.** Passed every gate. Macro-best epoch 275 full test: macro=.9572,
weighted=.9663, active=52, perplexity=48.06, coverage=26, recon=.1498,
dominant-code min/max=1/3, CV=.310. Current epoch 295 also passed, confirming
that the expanded state is stable rather than a checkpoint-selection spike.

## VVI-RQ2-S2 — Matched Pre-transition Recon Pulse

**Direction / hypothesis.** RQ2 / RQ2-H3.

Restore S3 epoch 130 (SHA256
`7ab7561366d770b7ab20fa961e3a32611993971327a7609a4da199e52ddf9c92`)
from the system trash into a dedicated ignored checkpoint-source directory. At
that epoch validation recon=.1214, macro=.2850, active=26, perplexity=25.55, and
coverage=21. Launch two branches with the same model, optimizer, scheduler,
scaler, seed, data order, and epochs 131–170:

| Run role | Relativity | Recon-weight schedule |
|---|---:|---|
| matched control | 15 | constant 1 |
| RQ2-H3 pulse | 15 | knots `(131,1), (135,.5), (145,.5), (155,1), (170,1)` |

Both runs validate before the first update and reset branch-local macro-best
tracking. The pulse passes only if stable-phase onset precedes the control by at
least five epochs, persists after epoch 155, and full test has macro>=.75,
active=26, perplexity>=20, coverage>=24, recon<=.30, and eval/train recon<=2.
If the control does not reproduce a transition, first add RNG-state persistence
to checkpoints; if both branches show eval/train spikes, isolate BatchNorm before
drawing a catalyst conclusion.

## VVI-RQ3-S2 — K52 Cold-start Control

**Direction / hypothesis.** RQ3 / RQ3-H2.

Train from scratch for 300 epochs with seed 0, `d_emb_c=d_emb_s=512`, K=52,
512D codebook, dead-code threshold 8, and otherwise the S3 objective, optimizer,
scheduler, EMA, batch size, and validation protocol. Use
`current_and_best_macro` and the same K=52 success gate as VVI-RQ3-S1.

Passing shows that warm initialization accelerates but is not required. Failure
with healthy optimization shows that semantic inheritance is currently required.
This mechanism control is independent of the application-driven PCA-warm K104
experiment below.

## VVI-RQ13-S1 — K104 Native Low-dimensional PCA-warm Pair

**Direction / hypotheses.** RQ1-B and RQ3 / RQ1-H5 and RQ3-H4.

**Application question.** Can the discrete representation exposed to a small
addition model be 4D or 8D while the image encoder, style pathway, and decoder
remain 512D, and can a redundant K104 codebook retain semantic aliases?

**Source and transform.** Start from `VVI-RQ3-K52-WARM-S0` macro-best epoch 275,
SHA256 `1bdf4788b68d6f0ffc106ef6bd691b7295a4b0ebd93488c8ba566e490b04ff88`.
Fit unweighted float64 PCA to the 52 learned atoms with deterministic component
signs. Freeze `project_in(x)=(x-mu)V_D` and
`project_out(z)=zV_D^T+mu`, then split each projected atom into a symmetric pair
with 1% median-nearest-neighbour jitter, seed 0. EMA mass is split evenly.
Encoder/decoder weights are copied, but optimizer, scheduler, scaler, epoch, and
macro-best state reset; training begins at epoch 0.

**Common training.** `d_emb_c=d_emb_s=512`, K104, threshold 4, EMA .98,
relativity 15, standard V3 weights, batch 32, seed 0, fresh AdamW at `1e-4`, and
150 epochs. The two controlled runs differ only in native VQ dimension D=4/8.

| Run ID | K | Native VQ D | Role |
|---|---:|---:|---|
| VVI-RQ13-K104-D4-PCAWARM-S0 | 104 | 4 | minimum target interface for the addition model |
| VVI-RQ13-K104-D8-PCAWARM-S0 | 104 | 8 | higher-dimensional feasibility/control arm |

**Initialization gate.** Active>=100, perplexity>=80, coverage=26, macro and
weighted purity>=.90, dominant-code counts 2–7 with CV<=.30, recon<=.20. Both
GPU smokes passed: D4 init macro=.9636, weighted=.9805, active=103,
perplexity=87.43, recon=.1438; D8 init macro=.9620, weighted=.9777, active=103,
perplexity=87.12, recon=.1439.

**Training gate.** Active>=94, perplexity>=80, coverage=26, both purities>=.90,
dominant counts 2–7, CV<=.35, recon<=.30, alias nearest-neighbour margin>=.90,
and native within/between ratio no more than 20% worse than initialization.
Macro-best candidates additionally require active>=94, perplexity>=75,
coverage=26, weighted purity>=.90, dominant counts 2–8, and CV<=.40.

**Downstream decision gate.** Freeze each accepted VVI checkpoint and use native
D-dimensional atoms directly in the same two-hidden-layer, 64-unit addition MLP
for 20k steps over the 231 pairs from 0..20. Training targets are observed
`x_c` codes; number labels are diagnostics only. Success is train number
accuracy>=.95 and test-style number accuracy>=.80. If D4 and D8 pass, choose D4;
if only D8 passes, use D8 and next test D6. VVI pass plus probe failure identifies
alias/arithmetic geometry rather than atom purity as the bottleneck.

**VVI outcome.** Both macro-best checkpoints pass every full-test gate. D4 epoch
28: macro=.99968, weighted=.99973, active=104, perplexity=98.00, coverage=26,
dominant min/max=3/5, CV=.098, recon=.1221, alias margin=.990, ratio=.254. D8
epoch 38: macro=.99916, weighted=.99919, active=104, perplexity=98.61,
coverage=26, dominant min/max=3/5, CV=.069, recon=.1228, alias margin=.981,
ratio=.256. At epoch149 purity remained high but alias margin fell to .874/.817;
therefore use macro-best, not current, for the addition probes.

## VVI-RQ1A-S1 — K26 Content-Width Phase Threshold

**Direction / hypotheses.** RQ1-A with RQ2 phase observation and an RQ3 pilot /
RQ1-H7, RQ1-H8, and RQ1-H9.

**Question.** With the original K26 V3 objective, how far can the entire content
embedding be narrowed while still entering the high-purity phase? This is
separate from RQ1-B: here `d_emb_c` and the native VQ atom dimension shrink
together; there is no `vq_codebook_dim` projection. Style remains 512D.

**Matched baseline.** S3 seed 0: `d_emb_c=d_emb_s=512`, K26, threshold 16,
EMA=.98, relativity 15, all loss weights unchanged, batch 32, AdamW `lr=1e-3`,
and the same scheduler/data. The primary K26 arms change only `d_emb_c`; the
C64/K52 pilot also halves the dead-code threshold to 8. All runs use 200 epochs
so a transition later than S3's onset near epoch 140 remains observable.

| Run ID | `d_emb_c` | Style | K | Native VQ D | Seed | Epochs |
|---|---:|---:|---:|---:|---:|---:|
| VVI-RQ1A-C128-K26-S0 | 128 | 512 | 26 | 128 | 0 | 200 |
| VVI-RQ1A-C32-K26-S0 | 32 | 512 | 26 | 32 | 0 | 200 |
| VVI-RQ1A-C64-K26-S0 | 64 | 512 | 26 | 64 | 0 | 200 |
| VVI-RQ1A-C64-K52-S0 | 64 | 512 | 52 | 64 | 0 | 200 |

**Stable-phase definition.** In a 10-epoch validation window, at least eight
epochs simultaneously have macro>=.70, active=26, perplexity>=20, and
coverage>=24. Record the first qualifying epoch as onset. A run formally passes
only if its macro-best full test also has macro and weighted purity>=.75,
active=26, perplexity>=20, coverage>=24, recon<=.30, and eval/train recon<=2.

**Outcome.** C128 first met the stable-window definition at epoch 160 and its
epoch-165 macro-best passed full test (macro=.861, weighted=.848, active=26,
perplexity=25.49, coverage=26, recon=.157). C64/K26 never transitioned despite
healthy reconstruction and all 26 codes active at epoch 199; its best macro was
.428. C32 also did not transition and developed severe BatchNorm-style
train/eval mismatch. The clean seed-0 threshold is therefore `(64,128]`; C96 is
the next midpoint. C64/K52 did not compensate for width: best macro=.514 and
weighted=.374, followed by active-code/reconstruction collapse.

Macro-best candidates are restricted to active>=24,
perplexity>=18, coverage>=18, and weighted purity>=.20 so rare-code macro spikes
cannot replace a healthy checkpoint.

## VVI-RQ13-S2 — Native Content Width under K128 Redundancy

**Direction / hypotheses.** RQ1-A and RQ3 / RQ1-H10, RQ1-H11, and RQ3-H6.

**Question.** When the native codebook contains roughly five aliases per content,
can C128 retain the semantic phase seen at K26, and can that redundancy rescue
the otherwise unsuccessful C32 representation?

**Controlled protocol.** Both runs start from scratch with seed 0, style 512D,
native VQ (no `vq_codebook_dim` projection), K128, EMA decay .98, relativity 15,
the standard V3/reconstruction/commit weights, batch 32, AdamW `lr=1e-3`, and
200 epochs. They differ only in `d_emb_c`. Dead-code threshold 3 is approximately
half of the uniform expected 6.5 assignments per atom in a 32-sample batch,
matching the relative pressure used for K26/K52/K104.

| Run ID | `d_emb_c` | Style | K | Native VQ D | Seed | Epochs |
|---|---:|---:|---:|---:|---:|---:|
| VVI-RQ13-C32-K128-S0 | 32 | 512 | 128 | 32 | 0 | 200 |
| VVI-RQ13-C128-K128-S0 | 128 | 512 | 128 | 128 | 0 | 200 |

**Checkpoint health floor.** Macro-best candidates require active>=96,
perplexity>=60, coverage>=20, and usage-weighted purity>=.20. This is only a
checkpoint anti-degeneration floor, not the success gate.

**Success gate.** Full-test macro-best must have macro and weighted purity>=.75,
active>=115, perplexity>=96, coverage=26, reconstruction<=.30, eval/train
reconstruction<=2, dominant-code counts 2–8 per content with CV<=.40, and alias
nearest-same margin>=.80. A stable training phase requires at least eight epochs
in a 10-epoch window satisfying the same semantic/usage conditions except the
full-test reconstruction diagnostics.

**Decision gate.** C128 pass plus C32 fail means redundancy is compatible with
C128 but does not lower the native-width threshold. If both pass, redundancy
rescues C32 and the next test is C16/K128. If both fail with healthy usage,
K128 cold-start optimization rather than content width is the leading cause;
compare warm expansion before changing V3. If usage collapses, first tune the
dead-code threshold rather than interpreting macro purity alone.

**Outcome.** C32 failed despite excellent usage: health-gated best full-test
macro=.423, weighted=.403, active=128, perplexity=121.33, and coverage=25.
C128 reached macro=.771 and weighted=.768 with all 128 codes at epoch195, but it
was the only epoch above .75; epoch199 fell to macro=.450. Its full-test alias
margin=.766 also missed the .80 gate. Thus 128D is sufficient for a transient
redundant semantic state, while flat K128 scratch optimization cannot maintain
it. Neither run should be continued from current.

## VVI-RQ2-S5 — V2 Data-Correction Replication

**Direction / hypotheses.** RQ2 / RQ2-H9 (warmup catalysis), RQ2-H10 (data-version
effect on color and validation stability). Starts from scratch, not resume.

| Run ID | Decoder style | Epochs | Seed |
|---|---|---:|---:|
| VVI-RQ2-V2-C128-K26-CTRL-S0 | original fragment style throughout | 200 (0–199) | 0 |
| VVI-RQ2-V2-C128-K26-W100-S0 | page mean0–99, original from100 | 200 (0–199) | 0 |

Configs live in `configs/uppercase/rq2/v2/`. C128/S512/K26/nativeVQ128, original
BatchNorm, batch32, float32, EMA decay.98/dead threshold16, relativity15,
recon/content/style/sample/fragment weights1, commit.1, AdamW lr.001/weight decay.1,
and the complete existing scheduler match S3 CTRL/W100. Initial model state and
manifest are hashed; identical seed and manifest order give matched shuffles.

**Data.** Separate UppercaseLettersV2: 26,000 RGB pages,26 unique letters/page;
per style train2600/val325/test325. Generation/split seeds0; signed float noise
then clip/cast and complete last blur strip. Manifest pins every PNG, source/font
hash and dependencies. SHA256:
`d455680108040b20d4880aff2bba29b4de0878f97cb0d37fd10ca91b8f1dc5b6`.
Old PNGs and legacy rendering stay unchanged. This comparison is data-version
replication, not isolation of one fix. No clean references or true masks.

**Diagnostics.** Every full validation reuses its existing forwards for foreground
RGB MAE and RGB-chroma RMSE, valid/invalid fragment counts, mask fraction and
prediction-out-of-range fraction, overall and all8 styles. No prediction clipping.
Input-only masks: channel median on outer2px, interior max-channel delta>.15,
valid if at least16 pixels; invalid-only groups produce NaN, not zero. Report
mask/noise limitations. Retain existing detached leakage/raw-MPD probes.

Every25 completed epochs plus epoch0/100, save paired recon/mask and balanced
confusion SVG/PNG/CSV/JSON. Full val/test counts are325 per(letter,style), verified
from actual batches. Hungarian on raw counts, rows=real code IDs, columns=A–Z,
P(code|content); rate comes from raw counts. Display all values to2 decimals using
column-conserving rounding; unrounded data retained. No extra training forward.

**Retention / gates.** Current + health-gated macro-best +8 periodic snapshots
(epoch24/49/74/99/124/149/174/199), at most10 checkpoints. The unchanged best floor
is active>=24, perplexity>=18, coverage>=18, weighted purity>=.20. Content success:
full-test macro/weighted>=.75, active26, perplexity>=20, coverage>=24, recon<=.30,
eval/train recon<=2. Stable onset: at least8/10 consecutive validation epochs with
macro>=.70, active26, perplexity>=20, coverage>=24. Color is reported separately,
without an uncalibrated hard threshold. Evaluate both macro-best and current on
full test, including colors/confusion/reconstruction. Continued val spikes with
smooth train on V2 motivate an independent BN comparison, not another data change.

**Operations.** Two ws-ia jobs, each1GPU/32GB/4CPU/8h after GPU preflight. Do not
restart cancelled permanent-MEAN or C512. [Preparation note](analyses/20260911_V2_REPLICATION.md).

## v3_rank — Native-VQ Effective-Rank Floor (method option, 2026-10-08)

**Status:** implemented;31 GPU tests including train/resume/evaluation smoke
passed. User-authorized formal pair registered below; efficacy remains untested.
**Direction / hypothesis:** RQ1-B / RQ1-H13. Variants `rank2` and
`rank4` mean target participation-ratio dimension2/4, not encoder width or K.
Per-page native quantized codes use `mean(relu(1-r_eff/target))`, added once
with a separate weight (initial default .01). EMA, V3 and model defaults stay
unchanged. Disabled by default; do not retroactively relabel historical runs.

Before a formal test, choose a matched successful Hex protocol and hold its
dataset/decoder/BN/optimizer/budget fixed. Measure geometry alongside semantic
purity, usage, reconstruction and style leakage; arithmetic remains a separate
downstream gate. Exact collapse may be stationary; do not assume rescue from
an old near-line checkpoint. See [method/config documentation](../manuals/v3_rank.md).

## VVI-HEX-RANK-S1 — v3_rank on Hex16 Permanent MEAN

**Direction / hypothesis:** RQ1-B / RQ1-H13. User-authorized2026-10-08.
Reference: `20260915-1121__VVI-HEX-K16-REPO-MEAN-S0`, whose macro-best171 had
full-test one-to-one1.0 but native PC1 fraction .999934 and effective rank1.000132.
The two new configs match `configs/hex/v2/cfg_vvi_hex_k16_repo_mean_seed0.yaml`
exactly except name, `method: v3_rank`, and the rank-regularization block.

| Run ID | Native codebook | Target rank | Rank weight | Decoder | Budget |
|---|---|---:|---:|---|---|
| VVI-HEX-K16-MEAN-RANK4-S0 | K16 / D512 | 4 | .01 | permanent page mean | 200 epochs, scratch seed0 |
| VVI-HEX-K16-MEAN-RANK2-S0 | K16 / D512 | 2 | .01 | permanent page mean | 200 epochs, scratch seed0 |

Immutable HexDigitsV2 manifest SHA256:
`120228b3129feddde5c9d64b0cff06a293bceb163d385ae5ce03bf2c8947254c`.
80k/10k/10k train/val/test pages,16 fragments per page,8 balanced styles.
C512/S512/native512, original encoder/decoder BN, batch32, float32, AdamW
lr.001/weight decay.1, exponential scheduler .98 each20epochs, EMA.98,
dead threshold16, relativity15, recon/four V3 weights1 and commit.1. No resume,
warmup, rank schedule, dimension reduction, extra variance floor or arithmetic.
Each run has2500 steps/epoch and500k total updates. Rank epsilon1e-12.

**Diagnostics / retention:** inherit all Hex MEAN probes, foreground colors,
per-style/content-group reports, BN interventions, online usage and optimization
scales. Add six rank fields to existing loss CSV/PNG/logs. Full-validation matrices
at original recon nodes remain balanced1250 per(content,style). Keep current,
health-gated macro-best, best-val, and8 periodic25-completed-epoch snapshots
(max11 files). Macro-best gate remains active>=15,ppl>=11.2,coverage>=12,
weighted purity>=.20; no geometry-based checkpoint selection.

**Preflight:** GPU formula/protocol tests, then four real train batches and full
10k-page validation for each arm. Verify matched initialization/full sampler
hashes, diagnostic state/RNG neutrality, strict checkpoint/evaluation loading,
all existing diagnostics and new rank fields. Delete smoke runs immediately.
Formal jobs: ws-ia,1GPU,32GB,4CPU,24h each; ledger before submission.

**Acceptance / decision:** full10k-page test on macro-best, best-val and current;
report rank loss and page-level rank alongside the unweighted full-codebook
spectrum, semantic metrics, colors, style leakage and recon. Do not confuse
sampled page rank with all-atom rank. Inherit the Hex semantic gate:
macro/weighted/one-to-one>=.75,active16,ppl>=13,coverage>=15,recon<=.30;
stable window>=8/10 epochs with macro/one-to-one>=.70 and the same usage floors.
For claiming rank preservation, additionally target page and full-codebook
effective rank>=.9*target at current and in late validation, without a material
purity loss versus the near-perfect historical baseline (report .95 as the
stricter semantic-retention diagnostic). These geometry thresholds are this
experiment's engineering criteria, not literature guarantees. Rank increase
with purity/style leakage deterioration is a trade-off, not success. If rank
stays near1, inspect objective/gradient scale before changing unrelated knobs.
Addition usability is a later separate evaluation, not authorized training here.

## VVI-RQ13-S3 — Warm K52 to K128 with a 128D VQ Interface

**Direction / hypotheses.** RQ1-B and RQ3 / RQ1-H12 and RQ3-H7.

**Recommended intervention.** Preserve the 512D encoder/decoder pathway but set
`vq_codebook_dim=128`, because the application only requires the discrete VQ
interface to be compact. Start from K52-WARM macro-best epoch275 (full-test
macro=.957, weighted=.966), project its atoms label-free into D128, then expand
52 parents to 128 children with a deterministic zero-mean local simplex split.
Allocate two or three children per source atom by largest-remainder EMA mass,
split each parent's EMA mass among its children, freeze the VQ projection, reset
training state, and use AdamW `lr=1e-4` as in the successful K104 PCA-warm runs.

Validate before updates and retain initialization as macro-best. Initialization
must have macro and weighted purity>=.90, active>=120, perplexity>=100,
coverage=26, dominant child counts 2–9 with CV<=.40, alias margin>=.85, and
reconstruction<=.20. Train 150 epochs with threshold 3 and otherwise unchanged
V3/EMA settings. Do not first change relativity, reconstruction weight, EMA
decay, or dead-code threshold: the failed scratch runs already had saturated
V3 loss, all codes active, high perplexity, and no under-threshold EMA clusters.

## VVI-HEX-DIVEQ-S1 — DiVeQ Hex16 Width Comparison

Requested2026-10-10, explicitly **without MEAN**. RQ1-H14 asks whether native
DiVeQ4D with style4D retains Hex16 semantics; RQ2-H26 tests DiVeQ512 against the
historical ordinary-fragment EMA REPO control. No rank penalty or warmup.

| Run ID | C/S and native VQ dimension | Decoder style |
|---|---|---|
| VVI-HEX-K16-DIVEQ-C512S512-S0 | 512/512;D512 | ordinary fragment throughout |
| VVI-HEX-K16-DIVEQ-C4S4-S0 | 4/4;D4 | ordinary fragment throughout |

Both use immutable HexDigitsV2 manifest
`120228b3129feddde5c9d64b0cff06a293bceb163d385ae5ce03bf2c8947254c`,
80000/10000/10000 pages with16 fragments/page, strictly balanced16contents×8styles.
Seed0, batch32, float32, workers4, scratch200 epochs0..199 (2500steps/epoch,
500000 updates); C/S512 or4, K16, original ResNet/BN. Preserve Hex REPO
AdamW lr.001/wd.1/betas.9,.999/eps1e-8 and exponential .98 every20epochs;
relativity15, recon/four V3 weights1. Commitweight0 is required by DiVeQ.

Ordinary stochastic DiVeQ is pinned to AaltoML commit
`7e8cc2c3885707576510273da097465949f04063`: trainable uniform[0,1/K) atoms,
noise std.001, noEMA/commit loss, batch-presence replacement every100forwards
with threshold.01 and jitter1e-9. Deferred post-step replacement, device RNG
and diagnostic-hard-eval details are documented in [manual](../manuals/diveq.md).
Compare quantizer bundles, not EMA in isolation. Style width changes along
with content width; record different model/order hashes rather than claim an
identical initialization or training order across architectures.

Retain original full-validation loss, codebook, raw V3 ratios, colors, leakage,
BN diagnostics, per-style/group metrics and online usage/scales. Diagnostics
must preserve model/BN/VQ/optimizer/RNG. Each25completed epochs plus
0/10/11/12/15/20/50/100 generates recon and matched balanced confusion. Current,
health-gated macro-best (active>=15,ppl>=11.2,coverage>=12,weighted>=.20), best-val
and8periodic snapshots: at most11physical checkpoints. Two24h ws-ia jobs,
1GPU/32GB/4CPU each. Configs under `configs/hex/v2/cfg_vvi_hex_k16_diveq_*`.

Acceptance uses full10000-page test at macro-best/best-val/current. Macro,
weighted and Hungarian>=.75, active16,ppl>=13,coverage>=15,recon<=.30;
stable8/10epochs requires macro/Hungarian>=.70 and the same usage floors.
Report foreground colors, leakage and native spectrum separately, with no
unregistered rank/geometry gate. High purity alone is not addition success.
If only512 succeeds, separate content4/style4 constraints next; if both fail,
inspect quantizer scale, directional gradients, replacement and BN effects
before concluding DiVeQ or low-dimensional VQ is impossible. Rank runs remain
cancelled. No arithmetic training, existing-run changes, commit or push.

## INSNOTES-UPSTREAM-STFT-S1 -- Stock audio V3 reproduction

Authorized 2026-11-24. Train one fresh InsNotes K12 model from the pinned
upstream commit bbbc7c9c26bda7170612814a407b76633cd22875 using its
`cfg_v3_insnotes.yaml`, trainer, model, V3 loss and loader. Keep 512-bin
log-STFT, fragment style, batch32 × 12, FP32 config, AdamW 1e-3/WD0.1,
commitment0.1, EMA0.98, dead threshold16, 10,000 epochs/300,000 updates,
and upstream randomized crop and frequency masking in train/val/test.
Keep the YAML's unset training seed. The paper uses a different optimizer/VQ
bundle and reports 99.8% K12 codebook accuracy in Table 8.

Generate the 1,200 takes in a new `InsNotesUpstreamSTFTV1` directory using the
original MIDI, renderer, features and recording split scripts. Use seed0 for
each data generation stage. The renderer's missing `FluidR3_GM.sf2` is taken
from Debian fluid-soundfont-gm 3.1-5.3 and hashed. Resolve contradictory
requirements in an isolated env: NumPy 1.23.5 with SciPy 1.15.2, Pillow11.1.0
and PyYAML6.0.2. Pin the stock torch/torchaudio/VQ versions and record pip freeze.

Select the checkpoint by original validation total loss. Preserve upstream's
top-three plus current behavior. Evaluate the selected and final states on
one seed-0 pass of the stock test loader (120 takes/1,440 notes) and save its
native macro codebook accuracy plus sample-weighted Hungarian one-to-one,
purity, per-instrument accuracy and count matrix. Compare the loss-selected
macro result to the paper's 99.8% and use Hungarian to check that high macro
purity corresponds to one shared pitch code per class. Run only source V3.
If 24-hour Slurm segments are needed, restore optimizer, scheduler, scaler
and RNG at a completed epoch and preserve the original training equations.

2026-11-28 update after job321340 was interrupted at file epoch7570: evaluate
the retained validation-loss best and latest checkpoints with the same stock
test protocol. Resume from the latest checkpoint through epoch9999 only if
the interim codebook accuracy fails to reach the paper's reported 99.8%.

### INSNOTES-UPSTREAM-STFT-S1-R1 -- Complete the original 10k epoch budget

Authorized 2026-12-02. Continue from original file epoch7570 through
epoch9999, adding 2,429 epochs and 72,870 training batches. Keep the pinned
upstream architecture, losses, dataset, loader, checkpoint selection and LR
schedule. Restore model, including BN/VQ, and AdamW from epoch7570. Recover
the scheduler's position from the absolute epoch and verify the saved LR
against the stock schedule (.00002). Use the last available GradScaler
state from file epoch5805. Epoch7570 stores no RNG state. The first
continuation starts fresh unseeded RNG, matching the stock seed setting.
Save the full resume state at every completed epoch and requeue after
14 hours at an epoch boundary.

Continue in a separate directory with the parent validation history and
copies of the stock retained checkpoints. Preserve the original source run
and a separate read-only IBI anchor at `logs/insnotes_ibi_source_anchor/cp_epoch7567.pt`,
SHA-256 `c2871928db426379f3c651f10bd87d34b173ef999ca51e98c22f0bf5bf7a534f`.
At 10k epochs, evaluate validation-loss best and final on the same seed-0
stock test protocol, including native codebook accuracy and Hungarian
one-to-one against the existing 7,568-epoch IBI source result. This run
extends source pretraining.

## IBI-AUDIO-STFT-S1 -- New-instrument constraint removal

Authorized 2026-11-29. Test IBP-H1 and IBP-H2 using the validation-loss
selected stock STFT source checkpoint `cp_epoch7567.pt`. It achieves 100%
fixed one-to-one on the stock source test. Preflight also requires fixed-map
accuracy and weighted purity at least .95, with all 12 codes active, on a
balanced source validation traversal of every note in the selected takes.

Use the source SoundFont and pinned synthesis and log-STFT pipeline to
generate 100 independent takes per new GM program [0,4,73,78], with stable
style indices 12..15. Split complete takes per style 80/10/10
(800/100/100 unique notes per pitch and style). Keep all source pitches.
Compare zero-shot with three seed-0 pilots: organized + V3 loss, organized +
reconstruction/commitment, and mixed-instrument + reconstruction/commitment.
The training batch contains 32 whole-take groups of 12 notes. Mixed groups
repartition the exact same notes within the step. All arms use unmasked
log-STFT, no replay, trainable encoder/decoder/BN, per-note style and frozen K12.
Use AdamW, weight decay .01, constant LR selected by short matched validation
preflight, 10k updates, validate every 500 steps, and pick each arm's best
checkpoint by target validation reconstruction. Retain validation-best
and final. No new-pitch, scratch, or supervised arm in this initial pilot.

Use one source-train Hungarian calibration before fine-tuning, plus current
calibrations from recording-disjoint source/target train takes. Report fixed
and current maps, code usage/purity, per-instrument errors, source retention,
latent readouts and content/style swaps at zero-shot/best/final. Fit swap
spectral readouts on train recordings and score real references to measure
their reliability. Select no checkpoints or settings on test labels.

Pilot evidence requires lower target reconstruction MSE than zero-shot,
at least .95 fixed-map accuracy on both source and target, and preserved
pitch/timbre control on swaps compared with the retained-V3 arm. Inspect
the cross-factor readouts and the real-reference classifier before interpreting
swap scores. Positive seed-0 results justify confirmation, not a claim about
the causal role of V3 pretraining without a matched pretraining control.

### IBI-AUDIO-STFT-S1-R1 -- Extend the matched pilot to 20k updates

Authorized 2026-12-01. Continue all three arms from their own step-10k
`final.pt` through cumulative step 20k. Inherit model weights, BN and frozen
K12 buffers. The original final checkpoints store no AdamW moments, so use
the same fresh AdamW reset in every arm with the original constant LR1e-4
and weight decay .01. Replay the seed-0 sampler and crop draws (and the
mixed arm's permutation draws) across the old steps without training on
them. Confirm original first-batch hashes and check the resumed CUDA update.
Keep data, losses, grouping, trainable parameters and test protocol fixed.
Preserve originals in their parent directories. Save final with optimizer
state and inherit the prior best validation result; any new minimum uses
the same target validation MSE. Evaluate all final and selected stages.

Continue validation every 500 updates with absolute step numbers. Compare
0–20k training/reconstruction and fixed-map pitch trajectories, with the
reset at 10k marked. Compare best and final test results, source retention
and swap readouts to the fixed 10k endpoints. Apply the original IBI gate
and use the late validation trajectory to assess whether loss is still
decreasing.

### IBI-AUDIO-STFT-S2 -- Matched source checkpoint comparison

Authorized 2026-12-06. Repeat the three IBI-AUDIO-STFT-S1 arms and their
20k continuation protocol from stock source file epoch9893 (9,894
completed epochs), SHA-256
`e1f52c908e47ba5fc02522d70e0279fd73bc9f72883aa82e675d3e1b88f53e37`.
Compare to the preserved file epoch7567 (7,568 completed epochs).
New runs use separate directories. Preflight inherits the original
AdamW LR1e-4 and fixed source code-to-pitch map, checks the same dataset
manifests, recording lists and first-batch digests, and measures the new
zero-shot baseline. Keep seed-0 batching, VQ freeze, objective, grouping,
validation and test protocol matched within each arm.

Use 10k updates followed by the same AdamW state reset at step10k as S1-R1
and continue to 20k. Compare zero-shot, validation-best and final at each
budget. Reuse 500-step validation trajectories and the original IBI
criterion; report target reconstruction, source retention, fixed pitch,
swap pitch and timbre, and per-instrument performance. This comparison
uses two checkpoints from one stock source training lineage.

## IBP-AUDIO-S1 -- InsNotes mel source pretraining

Registered2026-11-06. One scratch seed0 mel-input V3 source run, not an OOD
adaptation job. Canonical questions: [V5 RQ6](../../v5/research/directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md).
All implementation/deviation details: [audio manual](../manuals/insnotes_mel_ibp.md).

Data InsNotesMelV1 manifest SHA256
`2a7a96f67fadc07293d064c7ab44b0b814d7037d3a1e288e7f6da4d987d2cdd6`.
Source12MIDI pitches60..71 x12instruments,100takes/instrument,120notes/take.
Stratified recording-disjoint80/10/10 train/val/test;800/100/100notes percell.
128log-mel bins x32frames pernote; no train/eval feature augmentation.
Dataset generator fixes the old missing soundfont and misaligned/unbounded
envelope, disables synthesis effects, records every seed/version/hash.

Paper parameter bundle: Adam.001/wd0, recon1, allfour V3 terms1, commit.01,
relativity15, EMA.95, deadthreshold3.2. Repo exponential.98/20epochs schedule.
C/S512,K12, originalaudioCNN/BN, fragment style decoding, batch32 x12notes,
float32,4workers. Budget2000naturalepochs0..1999 =60000optimizerupdates.
Eval/save/plot every10epochs plusfinal; audio probes/recon/confusion every50
plusfirst/final. Label-derived metadata do not enter losses.

Keep current and health-gated macro-best only (all12active,ppl>=10,
dominant-labelcoverage>=10). This is the VVI retention policy, not the paper's
validation-loss-selected checkpoint. Source acceptance uses both available
roles; no test-based selection. Gate: validation one-to-one and weightedpurity
>=.95,12active,ppl>=10, finite reconstruction; inspect two-way leakage and
swap viability, then one-time full source-test acceptance. Failures first trigger
data/optimization inspection, not automatic 100k+ training or OOD FT.

Resources: one ws-ia RTX5000Ada,32GB,4CPU,24h. Data/setup/smoke also use
SLURM. Dedicated audio Python executable is supplied via VVI_PYTHON; base
xuanjie environment is unchanged. New-style FT, supervised baseline and
new-content experiments are not automatically submitted with the source run.

## IBP-AUDIO-S2 -- Mel REPO fragment versus mean-style pretraining

Authorized2026-11-14 after [S1 acceptance](analyses/20261114_INSNOTES_MEL_SOURCE.md).
Two fresh seed0 source pretrains, not resumes or OOD FT. Same immutable
InsNotesMelV1 hash/splits/features as S1. Same C512/S512/K12/BN, batch32,
12notes/group,4workers,float32,2000epochs/60000updates. No labels in loss.

Restore the repository `cfg_v3_insnotes.yaml` optimizer/VQ parameter bundle:
AdamW lr.001/WD.1, commitment.1, EMA.98, dead-code threshold16. Retain r15,
four V3 weights1, recon1, exponential.98 per20epochs with floorfactor.02.
S1 used Adam/WD0, commit.01, EMA.95, threshold3.2. This is a bundle
comparison against S1, not an isolated weight-decay ablation. Keep requested
mel128 instead of STFT512 and requested2000 instead of repo10000epochs.

Matched pair differs ONLY in name and `model_config.decoder_style_mode`:

| Arm | Decoder style input | V3 statistics input | Config |
|---|---|---|---|
| REPO | per-note z_s | raw per-note z_s | `configs/insnotes/cfg_vvi_insnotes_mel_repo_k12_seed0.yaml` |
| REPO-MEAN | mean of12notes within each same-instrument sample, broadcast to all12 | raw per-note z_s | `configs/insnotes/cfg_vvi_insnotes_mel_repo_mean_k12_seed0.yaml` |

Hypotheses: the repo bundle may stabilize source acquisition; averaging style
may force pitch information through the content path. No BN recalibration or
architecture change is bundled. Both initial model-state hashes must match.
Mean pooling is a source-training intervention, not a posthoc repair, and must
also be removed for a future complete constraint-removal IBP fine-tuning arm.

Eval all14400balanced validation notes every10 zero-based epochs plusfinal.
Keep latest/current, health-gated macro-best, AND independent best validation
total loss (at most3 checkpoints, no snapshots). Macro health failure must not
prevent loss-selected retention. Primary paper-comparison role is best-val;
also inspect final and any macro-best. Test never selects a checkpoint.

Existing loss/codebook/ratio plots remain. Audio probes/mel grids/confusions
every50epochs, first/final. Audio WAV/HTML at epoch0,200,...,1800,1999 and
from the best-validation checkpoint after training. Fixed sixth validation
recording per instrument; listen to styles0/1/4 and pitches C/E/G/B, including
the high end of the octave. Original waveform, input-mel roundtrip and model
reconstruction share a gain per example. Griffin-Lim64iterations, fixed seed;
all exports restore RNG and never update BN/VQ/model/optimizer. No learned
vocoder. Re-rendered reference feature hashes must match the source manifest.

Acceptance gate unchanged: validation Hungarian and weighted purity>=.95,
12active,ppl>=10, finite losses; inspect style decodability/leakage, source
reconstruction and swaps before target FT. Evaluate the full source test only
after a source qualifies. No automatic budget extension or target jobs.
Resources: two ws-ia GPU jobs,32GB/4CPU/24h each. Unit tests and full two-epoch
smokes for both configs precede submission; smoke artifacts are deleted.

## IBP-AUDIO-S2-R1 -- Source budget continuation to10000 epochs

Authorized2026-11-19 after [2000epoch acceptance](analyses/20261119_INSNOTES_REPO_ACCEPTANCE.md).
The repository `cfg_v3_insnotes.yaml` specifies10000epochs. Continue BOTH
matched REPO fragment/MEAN arms from their own current1999, NOT loss-best
or macro-best. Hypothesis: the additional budget may recover shared pitch
identities, including MEAN's instrument-dependent permutations, or stabilize
fragment's degraded endpoint. A failed2000epoch gate does not settle this
long-budget comparison.

- `epochs: 8000` is incremental: absolute2000..9999,240000 new updates;
  total10000 natural epochs/300000updates at30updates/epoch.
- Same immutable mel data, architecture, original BN, optimizer/loss/EMA,
  batch32x12notes, workers4 and seed0. Only continuation metadata/budget changes.
- Restore all model/BN/EMA, AdamW moments, scheduler and scaler. LR at2000
  is .0001326195559; continue .98^(epoch/20) with floor.00002 reached3873.
  Do not reset LR to.001 or perform BN recalibration.
- Independent R1 directories inherit completed scalar histories (including
  audio diagnostics), macro-best and loss-best weights. Parent directories
  and listening examples are unchanged; lineage records their paths/hashes.
- Retain at most current + macro-best + loss-best. Loss-best is compared
  against the entire2000+8000epoch history, not reset at continuation.
- Validation every10epochs; audio probes/grids/confusion every50; WAV/HTML
  every200 and final9999; export the global loss-selected best after completion.
- Checkpoints lack RNG state; both continuations restart with seed0. This is
  optimizer-preserving epoch-boundary continuation, NOT bitwise equivalence
  to an uninterrupted10000epoch trajectory. No promise of original data order.
- Keep the source gate/global Hungarian definition and test isolation from S2.
  Record2000 versus10000 endpoints as separate budget results; do not relabel
  the historical2000epoch runs successful. No OOD FT automatically follows.
- Two ws-ia GPU jobs,32GB/4CPU/24h. Preflight: unit tests plus one full resumed
  epoch per arm, exact restored states/LR, historical best/audio inheritance,
  finite losses/nonzero encoder-decoder gradients, final checkpoint and best
  listening export. Delete temporary smoke artifacts.

Configs: `configs/insnotes/cfg_vvi_insnotes_mel_repo_k12_seed0_r1_10000e.yaml`
and `configs/insnotes/cfg_vvi_insnotes_mel_repo_mean_k12_seed0_r1_10000e.yaml`.

## IBI-RD-HEX-S2 -- Source age and matched reconstruction-only transfer

Authorized2026-11-21. The prior LR1e-4/3e-4 source pair completed200epochs.
Choose LR1e-4 from its lower source-validation RD objective, NOT OOD performance.
Earlier weights were rotated out; reproduce a new trajectory rather than
claim recovered checkpoints. Keep seed0/teacher/data/loss/optimizer unchanged.
Reduce budget to50epochs/125000updates; preserve zero-based0/4/19/49
(completed1/5/20/50epochs,2500/12500/50000/125000updates). These fixed ages
are independent of subsequent FT results. Source recon still fluctuates;
near-perfect mapping in epoch0 is not a claim of complete convergence.

`snapshot_epochs` adds explicit permanent snapshots, retaining current and
both best roles separately (at most7 files). Snapshots use atomic replacement;
current/best rotation never deletes them. The SLURM campaign wrapper launches
the earliest three V5 FT tasks as soon as snapshot0 exists, then three per
later snapshot. It does not pause source optimization or consume its RNG.
Failed validation/preflight blocks source via `afterok`; failed source stops
later dispatch. Receipt contains each downstream Slurm job ID.

FT uses the original V5 no-V3-loss protocols without adding distillation or
arithmetic: new-style random triplets K16 frozen; new-content old-style K32
mixed replay; all22-content new-style K32 mixed replay. Full details/ownership
in [V5 RQ6](../../v5/research/directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md).
Source50epochs runs on ws-ia/32GB/4CPU/8h; each FT10k on ws-ia/32GB/4CPU/24h.
No new source seed replication or audio FT is implied.

### IBI-RD-HEX-S2-R1 -- Continue through completed epoch 100

Authorized 2026-11-22. Resume the seed-0 50-epoch replica from current epoch49,
restoring model, optimizer, scheduler, scaler, RD calibration, histories and
prior validation bests. The training budget is 50 additional epochs, absolute
50–99, ending at 250,000 cumulative updates. This is an epoch-boundary resume
with the configured seed. The parent checkpoint lacks RNG state. Teacher,
data, objectives, optimizer and validation stay matched to S2.

Retain the permanent final snapshot99, current and the two best roles in the
new directory. The first four snapshots stay in the parent directory. Compare
source full-validation mapping, purity, code usage and reconstruction with
the earlier ages. Slurm releases the three matched V5 10k tasks on successful
source completion. Evaluate transfer using that fixed final source snapshot
and the original target metrics and templates.

Config: [100-epoch continuation](../configs/hex/rd/cfg_rd_v3_hex_rank2_lr1e4_seed0_100e_r1.yaml).

## IBI-RD-HEX-S1 -- Representation-distilled image V3 source pair

Authorized2026-11-20. The user selected image HEX, not the failed audio
source, and deferred recon-only pretraining. This tests whether a random
same-architecture student can acquire comparable source representations by
embedding supervision, without personally optimizing V3's discovery objective.
It does not yet test IBI under OOD fine-tuning or isolate all unsupervised
learning: teacher targets carry information from unsupervised V3 pretraining.

Single teacher: HEX MEAN RANK2 macro-best59, SHA256
`0dd986ed363a266653de7e7e4e73c85d0730161d4039fd68d918f5e1c1a636a9`.
GPU audit310464 full10000page VAL:1:1/purity=.99998125,16active,ppl~16,
recon=.04327776. Source factor/leakage diagnostics are also archived, so this
is not a claim that the teacher is perfectly disentangled.

Two independent-student seeds0 with common initial state, same source train
pages/order, same loss and architecture. The ONLY arm difference is initial
AdamW LR1e-4 versus3e-4. WD.1, exp.98 per20epochs/floorfactor.02, batch32x16,
200epochs/500000updates. Teacher eval/no-grad; own student K16 image-EMA
initialization/updates; encoder/decoder BN train; page-mean decoding retained.
No copied teacher weights/codebook and no arithmetic or labels in training.

`L = recon + .1 commit + NMSE(raw content, teacher) + NMSE(raw style, teacher)`.
Fixed scalar normalizers from2048train pages/seed20261120; no val/test fitting.
Original V3/rank losses have no optimization gradients. Raw V3 components and
ratios remain detached diagnostics. Same mapping/purity/usage/leakage/color/BN
diagnostics and reconstruction plots as original V3. Validate complete source
val each epoch; current/macro-best/min-val-RD-total-loss, at most3 checkpoints.
The macro-retention gate is unchanged, but readiness for future FT requires
>=.99 Hungarian/purity,16active,ppl>=15, recon<=1.25xteacher, and inspection
of matched source leakage/per-style behavior (initial tolerance+.05). Source
NMSE is reported, not used to invent a posthoc pass threshold. Test remains
sealed until acceptance; no automatic OOD launch regardless of gate outcome.

One20update real-CUDA smoke per arm (10fresh+10resume), exact saved-loss
reproduction, common init hashes, unchanged teacher/BN/VQ, finite losses,
student encoder/decoder gradients, complete metrics/plots and cleanup passed
in310464. This is engineering evidence only. All compute through SLURM;
formal2x ws-ia GPU,32GB,4CPU,24h. See [RD-V3 manual/config reference](../manuals/representation_distillation.md).

## VVI-IBI-HEX-S1 · HexDigits source controls, seed 0

Registered 2026-12-20 in support of V5 RQ6. Compare
`configs/hex/v2/cfg_ibi_hex_{reconstruction,labels}_s0.yaml`. Both use
HexDigitsV2 train, one shared seeded permutation of individual glyphs per epoch
without replacement, 512 glyphs per batch, 2,500 updates × 60 epochs =
76.8 million image presentations. Verify initial-state and order hashes.
Both use the K16 EMA V3 backbone, BN, 512 dimensions per branch, per-image
style decoding and AdamW. No page loss, rank term or teacher. V3 statistics
on the arbitrary reshaped batches serve only as diagnostics.

Both minimize reconstruction MSE + 0.1 × commitment. The label arm adds
unit-weight 16-way character CE on the straight-through quantized vector and
8-way color CE on style. The two linear heads never feed the decoder and
will be discarded before adaptation. Primary checkpoint is final epoch 59
(zero-based). Keep current and health-gated best macro only.

Inspect source reconstruction, active codes, one-to-one alignment, factor
accuracy, cross-factor leakage and swaps before downstream comparisons.
Weak or collapsed factorization is a source result. It cannot establish
failure of IBI. Compare both to historical V3 with its page and rank
constraints as a bundled reference. Consult V5 RQ6 for the transfer protocol.

Submitted from revision `795dc0f` via `scripts/submit_slurm.sh` on ws-ia,
one GPU, 4 CPUs, 32G and 24 hours per run. Both jobs are independent.
Both runs started at revision `eff05e3` per `reproducibility/git_head.txt`.
The submission receipts and config hashes are in
[V5](../../v5/experiment_records/ibi_hex_p0_20261220.json).

Both completed 150,000 updates. At final validation, label supervision
produced perfect character alignment while ordinary reconstruction produced
16.06% one-to-one accuracy. The [source review](analyses/20261223_IBI_HEX_P0_SOURCE.md)
also found character information in both style branches. Retain the fixed
epoch-59 comparison and distinguish source alignment from the downstream
question of IBI after the classifiers are removed.

## IBI-R18-HEX-S1 — supervised source trajectories

Registered 2026-12-23 in support of V5 RQ6 / IBI-T1. Four separate
scratch arms, seed 0. Matched supervision is the starting point for
studying when a useful representation begins to change subsequent learning.
[Cross-project plan](../../v5/research/directions/RQ6_INDUCTIVE_BIAS_PERSISTENCE.md).
This batch trains sources only. No OOD selection or adaptation.

| Arm | Unit-weight cross entropy added to mean pixel MSE |
|---|---|
| content | Predict character c (16) from the first half |
| factorized | Predict c and color s (8) from their respective halves |
| joint | Predict the single label 8c+s (128) from the whole vector |
| entangled | Predict c and (c+s) mod 8 from the two halves |

All three complete label encodings are invertible. Factorized and entangled
share the number of logits and losses. The joint readout has different
capacity and the content arm has less supervision. Compare true factors
with common posthoc measurements. Do not rank methods by total CE.

- HexDigitsV2 immutable manifest SHA-256
  `120228b3129feddde5c9d64b0cff06a293bceb163d385ae5ce03bf2c8947254c`.
  Full 1,280,000 training glyphs and 160,000 validation glyphs. RGB
  48×32 normalized to [-1,1]. No augmentation or test data. Lexical page
  order followed by independent uniform permutations of single glyphs,
  without replacement per epoch. Compare initial model and order hashes.
- Standard ResNet-18 with small-image stride-1 stem, no initial pooling.
  Continuous 128+128 projection, four transposed-convolution stages, BN
  and tanh. No VQ, grouping, V3, rank, teacher, arithmetic or other
  structural loss. Same random weights including the three readouts.
  Head outputs never feed the decoder. Only active heads receive gradients.
- 100 epochs × 2,500 updates × 512 glyphs, AdamW, LR 3e-4 to 3e-5
  cosine by step, weight decay .01, FP32 with TF32 enabled on CUDA.
  One ws-ia GPU, 4 CPUs, 32 GiB, 24h. GPU smoke on real data verifies
  step-one restart, strict load, hashes, sampling and all four objectives.
- Validation at every full epoch plus all extra snapshot steps. Compare
  source validation MSE, task accuracy, ridge readouts in both directions
  from each branch and nearest RGB template self / swap / real accuracies.
  Use 32 disjoint fit and 32 score pages per color (4,096 crops each).
  Inspect leakage and both donor-following rates. Task label accuracy does
  not certify factorization. Acceptance requires complete histories, matching
  orders, finite metrics, valid real-image controls and readable checkpoints.
  Weak factorization remains an outcome. Track both raw and matched sources.
- User-requested snapshot exception for this continuous model. No atom
  purity exists. Keep 38 fixed-age model states, including BN and heads,
  steps 0, 1, 10, 25, 50, 100, 250, 500, 1250, 1875, then epochs 1–10
  and 15–100 every five. Primary comparison uses these ages. Validation
  objective minimum over saved nonzero ages is secondary and points into
  the same set. One rolling `current.pt` additionally holds the optimizer,
  scheduler, RNG and history. Nothing in snapshot storage rotates.
- All files begin at HOLD. Apply [review rules](../manuals/ibi_checkpoint_review.md)
  after source acceptance, matched transfers and mechanism / replication
  decisions. Keep cited anchors and dependencies, flag unneeded states
  individually with evidence and byte counts. No automatic removal.
- Separate [MPI3D-Real preparation](../manuals/mpi3d_real.md) validates
  physical data and labels only. No MPI3D model launches in this batch.

## IBI-R18-FT-S1 — matched new-color adaptation

Registered 2026-12-25, V5 RQ6 / IBI-T1, seed 0. Use the **epoch 100**
(step 250000) snapshots from IBI-R18-HEX-S1. Check source completion,
paired initialization and orders, validation history, source indices and
SHA-256 before submission. All earlier source snapshots stay on HOLD.
The question at this fixed age is whether source factorization predicts
subsequent learning under an identical, unsupervised reconstruction objective.
Timing requires a later transfer series.

- Cross Factorized, Entangled, Content and Joint with checker, reverse and
  balanced. On HexDigitsV2OODColors use c=0..15 and s in lexical color order.
  Expose even c+s, odd c+s or a seeded connected random mask with 32 even
  and 32 odd cells. Every row has four visible colors, every color eight
  characters. Adapt uses 64 cells × 256 images = 16,384. The complement is
  withheld. Do not infer a pure effect of graph connectivity from a single
  random mask. Checker parity is also related to the mixed label formula.
- Strip the heads. Train the full encoder and decoder including BN with RGB
  MSE on individual [-1,1] crops only. Fresh AdamW, constant 1e-4, decay .01.
  Independent uniform sampling with replacement, same indices across arms.
  510 × 10,000 = 5.1 million presentations. No grouping, replay, VQ or labels.
  Run a separate no-gradient BN calibration on a clone for the first 100
  batches, with the original running statistics as initialization.
- Fit ridge character probes on old val (32 pages/color) at step 0 and freeze.
  Full vector primary, each half secondary. Old test uses 32 disjoint pages
  per color. OOD test uses all 256 examples per cell. Measure at step 0,
  1, 10, 25, 50, 100 and every 250 steps. Report MSE, real and reconstructed
  character/color/joint recognition by disjoint RGB val templates. Templates
  cover all cells for scoring only. Held swaps use visible test donors, each
  of 32 possible donor-cell pairs eight times per target. Track wrong-donor
  following. A branch swap need not be meaningful under Joint supervision.
- Primary outcome is final minus zero-step held-cell frozen character accuracy,
  Factorized minus Entangled within mask. Check absolute levels and ceiling,
  visible validation fit, old retention, calibration and held swap changes.
  Require consistent directions beyond zero-shot and BN-only explanations,
  including the non-parity mask, before prioritizing replication. Treat mixed
  outcomes as inconclusive. Masks are repeated measures on one source seed.
- With continuous latents there is no macro atom purity. Keep current with
  optimizer and one best post-update visible validation MSE checkpoint (4,096
  glyphs), both HOLD. Neither test nor held-out validation picks a checkpoint.
  Final step is primary. Require 46 finite curve rows, matching draw and
  within-mask pool hashes, complete receipts and valid RGB controls for review.
- Entry points: configs/hex/resnet18/transfer_s0.yaml and
  scripts/submit_ibi_transfer.sh --check, --smoke, --submit in order. Formal
  submissions use scripts/submit_slurm.sh on ws-ia, 1 GPU, 4 CPUs, 32G, 8h.
  Recover interrupted submissions by inspecting Slurm, logs and per-job
  receipts before invoking the guard again.

### IBI-R18-FT-S1 / IBI-T1 post hoc BN check, 2026-12-25

Evaluation only, after viewing the 12 endpoints. Preserve the original
100-batch BN control and compare it with the simultaneous step-100 model.
In addition, give frozen source and endpoint weights the source running
buffers, then independently calibrate each on the same last 256 visible
batches (9745–10000), no gradients. Use stored source probes. Under the
verified BN momentum 0.1, prior statistics have coefficient 0.9^256, about
1.93e-12. This approximates the terminal statistics of a frozen model,
without claiming to replay 10k updates. Verify endpoint reproduction and
both retained checkpoint hashes. Swapping calibrated source buffers into
final weights is a sensitivity check only, since the activations change.
No checkpoint writes. Compare within-mask changes and their Factorized
minus Entangled differences for the frozen probe and swap joint accuracy.
Include old-domain generation and readout, and assess visible MSE. This
cannot remove learned affine BN parameters or BN's role during training.
Worker command: python -m ibi_resnet.audit_transfer_bn --pair primary
or secondary, under srun with IBI_GIT set to the source revision.

## IBI-R18-NEXT-S1 — paired replication and BN interventions

Registered 2026-12-25 before launching the 42 formal jobs. V5 RQ6 / IBI-T1.
Carry forward IBI-R18-HEX-S1 and IBI-R18-FT-S1 data, optimization, masks,
checks and retention, with the following changes.

- Six sources. Pair Factorized (F) with Entangled (E) for each initialization
  seed 1, 2, 3. Epoch permutations use 1000 × seed + zero-based epoch.
  Validate initialization and order hashes within each pair. Keep 38 model
  states plus recovery per source, all HOLD. Never overwrite the pilot.
- Eighteen standard reconstruction transfers, one per source and mask,
  after successful source training at 250k steps. Verify the source digest
  against its completed index. Keep transfer sampling at seed 0 and budgets
  at 10k updates of 510 items. Retain current and best visible validation
  MSE, HOLD. No OOD choice of source age, weights or training length.
- Independent replication target (pilot secondary measure, +8.17 pp).
  Recalibrate source and final copies from source BN buffers on identical
  visible batches 9745–10000, momentum .1. Compute final minus source
  held swap joint accuracy, F minus E within each mask. Average three masks
  equally per pair and report all three differences, mean and range. Pilot
  seed 0 is separate. Require positive differences in each independent pair
  and a positive balanced-mask mean for consistent replication. Report mixed
  directions, fit divergence and old-domain losses explicitly. Keep original
  character probe gains, self scores, wrong donor rates and MSE alongside.
- Eighteen controls. Reuse six completed seed-0 standard endpoints and cross
  F/E × three masks with stats (BN eval using source running mean/variance,
  gamma/beta trainable), affine (BN train, fixed gamma/beta), both (BN eval
  and fixed gamma/beta). Apply to encoder and decoder, audit each layer's
  frozen tensors and batch counters. Compare within-mask raw endpoint gains
  and F–E contrasts to standard, report visible MSE and old retention.
  Fixed statistics change training normalization and gradients as well as
  buffer updates. Do not interpret this as a pure buffer intervention.
- Post-fit recovery diagnostic on all 36 new endpoints and the six seed-0
  standard endpoints. Only BN running state changes on a clone, no reset,
  no gradients. Use the same 100 × 510 IID draws from 128 old train pages
  per style, seed 0. Record before/after old self color, joint, fixed probe,
  held swaps, held self and visible fit. Assess the remaining gap to source
  and any OOD tradeoff. Old data are diagnostic only and never enter FT.
  Preserve both original weights and buffers. The pilot gallery scores
  unmodified 10k checkpoints against recorded metrics. Eight cases per
  mask are color-stratified without outcome selection, plus one example
  per observed F/E correctness pattern, shown separately.
- GPU preflight via srun on ws-ia with module ibi_resnet.next_batch --smoke.
  Then scripts/submit_r18_next.sh --check and --submit. Each run uses the
  repository submit_slurm.sh, one GPU, four CPUs, 32 GiB, 24h source or 8h
  transfer. Check slurm_logs/IBI-R18-NEXT-S1 receipts and queue before retrying.

## IBI-R18-AGE-S1 — Bidirectional time course

Registered 2026-12-29 Dubai, RQ6 IBI-T1. Does a preference for composing
held-out factors appear at the same source age as source composition?
The existing 100-epoch COLOR endpoints and source curves are known.
Treat this longitudinal analysis as exploratory, with seed 0 excluded.

- Use three paired seeds 1–3, Factorized F and Entangled E. Each 2,500
  source updates constitute one epoch. Use steps 0, 250, 1250, 2500, 12500,
  50000, 125000 and 250000. Check 48 SHA-256 pins in configs/hex/resnet18/ages.yaml
  and all three paired initialization and permutation histories. The two
  step-zero networks have identical headless state per seed. Share one
  random baseline R per seed, direction and mask. Reuse the 18 accepted
  COLOR 250000 STANDARD runs in NEXT-S1 unchanged. No earlier OOD weights
  or optimizer state initialize any new adaptation.
- COLOR uses the same 16 existing characters and eight novel colors as FT-S1.
  CHAR uses HexDigitsV2NewContent, uppercase A–F in the eight original S_LIST
  colors. In both directions expose half of the cells with checker, reverse
  and a connected balanced mask fixed in code. Both parity masks are
  disconnected. For each cell train on 256 independent-split crops when
  visible. Evaluate 256 test images per held cell, using 64 validation
  images per cell for output templates only. Visible validation MSE alone
  selects best. Both train and held counts are 16,384 for COLOR and 6,144
  for CHAR. A fixed draw budget gives different reuse counts across
  directions. Do not pool directions or interpret absolute direction
  differences as causal.
- Same transfer_s0.yaml across ages. Remove heads. Train encoder and decoder
  with fresh AdamW, LR 1e-4, decay .01, seed 0, 10,000 updates of 510 IID
  visible draws with replacement, single-image RGB MSE only. No labels in
  the loss, swaps, pages, replay or held examples in optimization.
- Primary recognition readout is held_probe. On old validation images
  fit one ridge readout per source for the familiar factor, character (16)
  under COLOR and color (8) under CHAR. Freeze it through FT. Record full
  and branch scores, old retention, visible fit, held self and both swap
  factors plus wrong donors. Use visible test donors only. For each held
  cell, cover all 32 donor pairs 8 times or all 12 pairs 21–22 times.
  Check template accuracy on real inputs. A saturated probe is inconclusive
  about learning. Do not equate it to swap control.
- Timing analysis uses fixed 10k minus zero, with source and endpoint
  copies recalibrated from the original source BN buffers on the same last
  256 visible batches. Report raw 46-point traces, 100-batch BN-only and
  old-domain recovery on clones. Average the three masks per seed first.
  Plot recognition and swap joint gains separately alongside source swap,
  own starting scores, random baseline, held self, visible fit and old cost.
- For each direction report all paired F minus E gain contrasts. Flag
  a sustained directional difference only at two consecutive positive
  source ages with all three paired differences positive at each age,
  positive balanced-mask average and positive F mean gain at both ages.
  Report the interval from the preceding sampled age to the first age of
  that pair. Report left censoring if already present at first positive
  age and no sustained detection if absent. Show reversals, nonpositive
  controls and individual seed trajectories. Contrast separately against
  R. No timing claim from an isolated peak, weak fits or ceiling effects.
  This is a descriptive between-arm criterion, not a causal onset estimator.
- 45 Slurm bundles × 3 or 6 independent transfers = 252 new runs. Each
  bundle starts CHAR balanced, followed where applicable by COLOR balanced,
  then checker and reverse. Use scripts/submit_r18_age.sh --check and
  --submit via scripts/submit_slurm.sh after srun GPU preflight. Receipts
  in slurm_logs/IBI-R18-AGE-S1. One GPU, four CPUs, 32 GiB, 8 h per bundle.
  Every child has a dedicated logs/20261229__IBI-R18-AGE-* directory. Retain
  current and best visible MSE per child, all on HOLD. Never overwrite or
  prune parents. Review with scripts/review_r18_age.py on a workstation or
  Slurm worker. Audit individual child markers even on parent success.

## IBI-R18-EARLY-S1 — Early source snapshots

Registered 2026-12-31 Dubai, V5 RQ6 / IBI-T1. The original grid first
sampled trained weights at 250 updates. Both shifts already passed the
swap criterion at 250 and 1,250. This exploratory follow-up asks how
early the difference can be detected, separately for recognition and
controlled swaps, before and during the rise in source composition.

- Insert source steps 1, 10, 25, 50 and 100 before step 250 on the
  [AGE-S1 grid](#ibi-r18-age-s1--bidirectional-time-course). These correspond
  to 512, 5,120, 12,800, 25,600 and 51,200 training crops at batch 512.
  Use the same six paired F/E trajectories (seeds 1–3), the same 18 shared
  step-zero controls and all existing later endpoints. Pin the 30 new
  source snapshots in `configs/hex/resnet18/early.yaml`.
- All AGE-S1 transfer and evaluation conditions apply. Each parent runs
  CHAR and COLOR independently on balanced, checker and reverse masks.
  Discard heads, reset AdamW for each transfer and train on visible RGB
  reconstruction alone for 10,000 steps at batch 510. Compare held
  character recognition under COLOR and held color recognition under CHAR.
  Report held swap joint separately for each direction. Compare matched
  BN gains from step zero to 10k, with raw traces and retention as controls.
  Keep current and best visible-validation MSE checkpoints on HOLD.
- Apply the original gate to adjacent points in the expanded grid. Each
  point requires three positive F minus E per-seed gain contrasts averaged
  across masks, positive balanced contrast and positive mean F gain. Require
  two consecutive qualifying nonzero ages, with no missing ages between
  them. If the first pair begins at step 1, the lower boundary is unresolved.
  Report the preceding sampled step and the first qualifying step otherwise.
  Test the 100/250 pair as well. A positive contrast alone cannot date
  formation if F loses accuracy, readouts saturate or reconstruction fails.
- Run `ibi_resnet.early_batch --smoke` via srun, then
  `scripts/submit_r18_early.sh --check` and `--submit` via the standard
  Slurm wrapper. Allocate one GPU, 32 GiB RAM, four CPUs and 8 h per bundle.
  Use `slurm_logs/IBI-R18-EARLY-S1/` for receipts. The 30 EARLY bundles
  write 180 separate `logs/20261231__IBI-R18-EARLY-*` directories.
- Five additional bundles replace only the missing AGE-S1 step-125000
  endpoints from 448017–448021. Keep the original AGE-S1 setting, pins,
  hyperparameters and metrics. Use fresh `logs/20261231__IBI-R18-RETRY-*`
  names. Preserve the successful F seed 1 job 448016 and all failed logs.
  Exclude ws-l3-013 for this submission after five CUDA memory failures.
  Count replacements only once in the original grid. Review each child
  independently of its parent exit status.
