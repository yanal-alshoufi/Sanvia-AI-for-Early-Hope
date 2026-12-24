# Unified Colab workflow

The [shared notebook](../notebooks/Sanvia_Stage2_Clean_Transfer.ipynb) now reads the archived Stage 1 comparison, separates source checks from approved pilot and full runs, and provides a download and recovery section for the Stage 3 handoff. Execution stays on training revision `9b3ed87`. No training settings, clinical data or existing results changed.

Local checks validated notebook structure, a clean pinned Git fetch and reuse, the CPU ranking against the reviewed archive, prior and current source policy identities, and rejection of altered selection evidence. Simulated GPU and engine calls checked cancellation, source budgets, and the distinction between training and export. These checks do not establish Colab GPU execution or authorize FULL. The official test remains closed.

---

# FULL protocol revision after the T4 pilot

The approved source allocation and transfer change is documented in the [clean transfer guide](clean_transfer.md#full-source-schedule). Historical pilot results remain separate. This implementation revises source training only. The clean VinDr split, target training, validation selection, seeds, experiment count and test lock are unchanged. A fresh execution identity prevents importing old source weights into this schedule.

The local CPU checks included forcing the frozen checkpoint to win, interrupting after the last optimizer commit, re-entering each strategy, and comparing the six exported synthetic encoders with their final stage tensors. A separate synthetic run executed all 216 updates per strategy with 14 validation events, 27 checkpoint writes, 3,456 draws and 4,736 image views apiece. Both schedules produced identical within-source draw sequences and reproduced their own exports after re-entry. These checks used small substitute encoders. No full clinical training or official test access occurred.

---

# Source pilot and verification on access

The Colab log for revision `125125c` records six successful source runs, 54 optimizer updates and six verified encoder exports on a Tesla T4. All six tracking checks passed. No target fine-tuning or official test ran. These are feasibility results only. The full source byte scan passed in both AUDIT and PILOT. The optimization below was implemented after those measurements.

[Verification on access](stage2_storage.md#verification-on-access) preserves the sealed evidence and image checks at use. Local regression tests cover rejected scopes, policy changes, changed annotations, changed images with an existing cache, and mandatory complete rechecks on local retry. No new training is required to retain the pilot results. FULL remains unapproved.

---

# Performance and recovery update after a014da0

Colab matched the three references and all nine planned experiment positions. Source metadata and file lists matched. See [storage and performance](stage2_storage.md) for the measured CPU sizes, cadence, permissions and remaining runtime checks.

The regression suite was split into two disjoint groups. The 320 other tests and the 20 source-training, runtime and transfer tests passed with nine Matplotlib deprecation warnings in total. Synthetic fault injection verified bitwise agreement of final and best source parameters, sample order and losses after replaying uncommitted updates in both schedules. The target monitor produced identical predictions. The tests also checked a failed pointer update, corrupt states, disabled permission inheritance and restoration of published phases in the nine-result fixture. A separate private check matched the archived evidence and rejected a changed CMMD task. No GPU pilot or FULL run was performed.

---

# Clean Stage 2 implementation ledger

The separate work branch extends the clean benchmark and preserves its historical training archive. See [current status](PROJECT_STATUS.md) and [protocol, experiment registry and recovery](clean_transfer.md). The remaining entries cover earlier branches.

The regression run passed 330 tests with nine plotting-library deprecation warnings. A subsequent focused run passed seven tests after adding the notebook check, independent archive fixture, partial model backup and offline ZIP verifier. The integration fixture exercises six source fits and nine synthetic target results using small substitute encoders. Separate CPU checks with random torchvision weights and 384-pixel inputs verified all three architectures, freeze and optimizer behavior, both heads and exact output recovery. These checks cannot establish clinical performance.

The private evidence replay checked 24 completions and 96 file digests, then recomputed the three candidate validation results. CPU and archived CUDA builds of torch and torchvision differed. Runtime matching remains open. No new clinical training, source authorization or official test access occurred.

---

# SANVIA Stage 2 implementation status

Base commit `050eae24f2d4ee5be9d9f9f3f929e3fa672f6a3a` on `origin/master`. Development branch `stage2-domain-adaptation`. Update this ledger after each acceptance run.

## Optional solo investigator quality check in section 6J

The private CMMD panel uses the records checked by section 6I. It opens hash-verified, in-scope PNGs one study at a time, displays source side, view and separate clinical and imaging annotations, and saves resumable author observations outside the sealed review and correspondence draft. The optional stratified sample is descriptive. A separate scope covers clinical holds. No observation alters eligibility, approves correspondence, counts as independent review or starts training.

The existing 281-test regression suite passed with seven warnings. A separate 26-test run covered the draft reader and nine new author QC tests. The synthetic notebook executed all 30 code cells, with the optional panel off. CLI smoke, source-worker replay, blocked audit and Ruff checks passed. Synthetic widget tests exercised display, deferral, persistence and stale evidence. Live Colab rendering remains to be confirmed privately.

## Independent read-only CMMD draft reconciliation in section 6I

A separate parser checks pinned draft contents, the saved workbook and source inventory fingerprints, previous and clinical holds, linked replay evidence and every proposed row. It rebuilds retry records without calling the writer or replay merge function. All image reads, mapping publication and review decisions remain outside this step. The scientific scope is verification of the recorded correspondence against the saved evidence. Human review and a new source audit are separate requirements.

The full suite passed 281 tests with seven warnings. The new tests cover altered pins, retry parents, clinical holds, study membership and CSV fields. The 28-cell synthetic notebook, CLI smoke test, source-worker replay, blocked audit and Ruff checks passed. No private study records or snapshot identifiers are shipped with the check.

## Private CMMD correspondence draft in section 6H

The optional draft preserves the prior exclusions and withholds complete studies when either side is flagged for clinical review or TOMPEI Exclusion. It reconciles the CSV with the saved PNG inventory and original DICOM SOP tags, checks the exact held studies and labeled breast membership when an in-session plan is supplied, and stores a content-addressed private review bundle. No correspondence configuration, audit approval or training state is set. The replay implementation remains unchanged.

Synthetic tests cover altered fields, switched side or SOP, duplicate or missing files, exclusion membership, unlabeled breasts, repeat runs and refusal to replace changed output. The existing 250-test suite passed with seven warnings. The focused CMMD run passed all 79 tests, including 14 new draft tests. The 27-cell synthetic notebook, CLI smoke test, worker-count replay, blocked audit and Ruff checks passed. A separate full-size synthetic queue reproduced the same draft twice. Verification of the full private draft and independent human review remain outstanding.

## CMMD clinical consistency review in section 6G

The optional helper reads the sealed review, original inventory, hashed clinical workbooks and cached 6F records. It retains prior patient holds, checks linked supplements and unique SOPs, and cross-tabulates the original clinical classes against TOMPEI by breast. A side discrepancy or incompatible label flags the study. TOMPEI breast exclusions remain separately visible. Private issues stay in kernel memory. This step cannot create correspondence, accept an audit or train.

The helper is specific to the pinned 6F replay and workbook layout. It relies on the preceding full verification for image bytes. A partial cache check cannot establish full clinical agreement. Real-data adjudication, independent correspondence review and a new source audit remain pending.

The 238 existing regression tests and 12 new clinical checks passed in separate runs. The synthetic notebook executed all 26 code cells with private features off. CLI smoke, source worker replay and the blocked audit without correspondence passed. Ruff checks and formatting passed. The replay implementation and historical Stage 1 files are unchanged.

## Isolated CMMD cache verification in section 6F

A Colab kernel with newer OpenCV selects a different replay directory because library versions are part of the evidence protocol. Section 6F reopens the existing target and sealed source review in a child process with temporary pinned wheels. It checks the actual imported library versions and source digest before invoking the original replay verifier. The requested study limit equals the protected prefix. This prevents any series download, including an unprotected tail. The working kernel, historical implementation and cache keys remain unchanged. The operator must compare the selected count to the eligible count to establish coverage.

A local isolation test reproduced the version change from OpenCV 5.1.0 to 4.14.0 with NumPy 2.4.6 and pydicom 3.0.2 in the child. The parent retained OpenCV 5.1.0. An intentionally missing synthetic audit stopped the child. Synthetic tests cover the runtime and source guards, explicit counts, missing evidence, audit settings and opt-in execution. All 224 prior tests and 14 new tests passed, along with the 25-cell notebook, CLI smoke, synthetic source replay across worker counts and blocked CMMD audit. Full verification on the private Colab mount and independent clinical review remain pending. No real training or source approval occurred.

## CMMD targeted retry for missed crop sizes

Section 6E can revisit selected one-based positions in the original eligible queue. It checks the sealed review, the source inventory and cached evidence, then retries only PNGs without a hit against all originals in their study. Additional candidate dimensions cover simple resize ratios whose spectral peaks can be weak. Exact full-frame output equality, unique SOP use and whole-study holds remain mandatory. New evidence is stored separately and compatible results from `4c73fe6` remain reusable. Targeted counts cover just the selected studies. A full cache check revalidates cross-study uniqueness.

All 185 general and 39 focused replay tests passed, as did the 24-cell synthetic notebook, CLI smoke, worker-count replay and blocked CMMD audit. Tests cover fractional dimensions, a changed output pixel, invalid retry selections, immutable prior evidence and reuse without another download.

This expansion was developed on unresolved cases. Success on those cases cannot estimate coverage on another dataset. Review of clinical side discrepancies, independent verification of the mapping, a new source audit and eligibility decisions remain outstanding. No source approval or training on real data occurred.

## CMMD unsigned 16-bit originals and protected resume

Section 6E supports unsigned 16/16 MONOCHROME2 alongside 8/8. The matcher retains native samples for exact replay, records the 16-bit source depth and still requires complete equality with the audited 8-bit PNG. The wider input uses crop or frame peaks only. Other encodings or inconsistent tags halt processing. Whole-study holds, sealed decisions and independent mapping review remain in force. The protected prefix option stops before any new series download within the specified number of completed studies. Compatible records and bounded retry supplements from `51b2d45` are read in place.

All 185 general and 31 focused tests passed. Coverage includes 16-bit crop and frame scaling, a single altered pixel, invalid fields, prior bounded evidence and missing protected records. Synthetic notebook and CLI smoke, worker-count replay and the blocked correspondence case passed. The initial notebook output-count check included a previous synthetic run and passed after isolating the two runs. The observed 16-bit case was used for development. Cohort-wide verification, mapping review and source acceptance remain pending. No real training occurred.

## CMMD bounded scale and crop search in section 6E

The zero-hit retry now proposes narrower crops and tests integer intensity divisors between the crop and frame maxima. Each hit still requires exact reconstruction of the complete PNG. The study must pass the one-to-one SOP checks. A compatible earlier study keeps its original evidence, with any extra search attached to the previous result by checksum. The notebook reports missing and ambiguous images separately. The protocol documents how to check the series and instance numbers in a candidate filename. They cannot authorize a correspondence or establish laterality.

Validation passed for 185 general tests, 22 focused replay tests, the 24-cell synthetic notebook, CLI smoke, source audit replay across worker counts and the blocked CMMD case. New tests cover an intermediate divisor, a single altered pixel, a narrow crop and reuse of the previous retry evidence. The CLI smoke check passed after freeing temporary synthetic test space. The search is heuristic. Full-cohort coverage, review of side discrepancies and independent correspondence review remain open. No training on real images or source acceptance occurred.

## CMMD second pass for unmatched PNGs

Section 6E now retries only projections with zero exact hits. The extra transform uses the full original frame maximum to normalize the crop, retaining the original pixel comparison and whole-study assignment rules. The previous implementation is identified by its source digest. Compatible cached studies keep their original records. The additional evidence is checksummed separately and requires the original study record. Fresh studies use one series download across both passes. The fallback was developed on the pilot misses, so the observed pilot result is not an independent estimate of cohort coverage.

The 185 general tests and 19 replay tests passed. Regression cases cover an intensity peak outside the crop, a one-pixel near miss, ambiguous hits, changed originals, immutable cache reuse, mismatched parent evidence and a single download for a new study. The notebook and CLI synthetic smoke tests, audit replay across worker counts and blocked CMMD replay passed. Full-cohort evaluation and independent review of laterality, including TOMPEI correction notes, are still outstanding. No correspondence publication, source acceptance or real training occurred.

## CMMD private pixel replay in section 6E

Added a disabled-by-default TCIA evidence pass using the sealed review and the original audited CMMD inventory. The study-level check compares every PNG to each DICOM, records only exact decoded reconstructions as candidates and requires one-to-one assignment. Evidence is resumable after PNG byte and cache checks. The queue's prior patient holds and independent CMMD exclusions remain in force. This step does not alter historical artifacts, assign pathology, write correspondence or authorize training.

The focused regression suite covers crop replay, a single changed pixel, reordered views, duplicate candidates, SOP reuse, malformed identifiers and tags, protected partitions, inventory checks, sealed decisions, pausing and tamper detection. The original converter is undocumented. The search can miss a valid crop. Full-cohort replay, independent evidence review, reviewed correspondence, a new versioned audit and eligibility checks remain outstanding.

Validation covered 185 existing tests and 15 new replay tests. The two original DVC failures from a read-only site cache passed with a writable DVC_SITE_CACHE_DIR. Synthetic checks passed for the 24-cell notebook, CLI smoke, source audit across worker counts and blocked CMMD cache replay. No real training or acceptance was performed.

## Full pending queue in section 6C

The optional grouped panel reuses one checked reference projection for up to three comparisons on the same page. Each edge appears once per pass and requires its own explicit choice. The panel checks both file fingerprints and replays the saved score in the original pair order. The reviewer can enlarge each comparison. Saving uses the existing per-pair validation and private decision log. Previously saved votes are preserved on resume. Skips stay pending. Section 6D reports unresolved cases including those outside the visible queue. Neither the similarity threshold nor the experimental Hamming radius clears any records. The existing exact-match, test-access and audit restrictions remain in force.

## Section 6C review without typing a note

After visual confirmation, Distinct and Hold save immediately. Static D and H have the same effect. Skip leaves the pair pending. The existing reason field stores `visual_choice/distinct` or `visual_choice/quarantine`, so prior clients can read new votes and prior written notes remain intact. These codes record only the choice. Image and score checks, restrictions on exact and test pairs, and audit acceptance requirements remain unchanged.

## Section 6C image display

A text-only Colab panel could mark a pair as viewed when the plotting backend produced no visible image. The viewer now sends one in-memory PNG containing both full projections to an image widget or directly to notebook output. Panel decisions require a visibility confirmation. Navigation clears the previous preview and confirmation. Static review uses a single typed choice. Display rechecks the two file hashes and the saved score. The change preserves the existing queue, decisions and source audit requirements. No image files are written by the viewer. Notebook output can contain private pixels and must be cleared before sharing.

The initial 13 focused tests passed, including checks on actual PNG pixels in both halves, disabled actions, a failed reload, pause and test-image refusal. A Jupyter kernel running with the previous review class and a noninteractive plotting backend emitted a 1528 × 1120 inline PNG and a widget view using synthetic projections. The 23-cell notebook smoke, CLI smoke, source audit replay across worker counts and blocked CMMD replay passed on synthetic data. Live Colab visibility still requires confirmation by the private reviewer.

## Private review and source re-audit

Sections 6B–6D use a previous source audit after target verification. All image pairs in each shared difference-hash bucket are enumerated, including multiple owners from the same collection. The scores rank non-exact candidates for visual inspection. Cache replay uses the original manifest fingerprints and target identity. The display rechecks the two hashes and scores. The private decision ID enters the new source audit identity. A source patient remains quarantined for any pending within-source pair or exact match. An unresolved cross-collection pair blocks acceptance. A decision cannot provide CMMD correspondence, change the VinDr split or clear exact file or pixel matches.

The real private audit inventories were checked against the reviewed target. Candidate images were hash-verified before scoring. The numeric cache was reopened from the private output folder and checked against candidate membership. No visual decisions were made. The primary experiment still needs independent CMMD laterality evidence, review of candidate pairs, a new source audit and class-level coverage review. No real training or source acceptance occurred.

All 178 regression tests passed with seven dependency warnings. Verification included the 23-cell synthetic notebook and CLI smoke, a resumed source audit with the same ID across worker counts, a blocked CMMD replay including section 6B, protected test access, positive-control transformations and a new synthetic audit with pinned distinct decisions. The review panel was exercised locally with simulated selections. A live Colab visual review is still pending.

## Release checks in the full source audit

The direct-reader check at `4b4ad3b` missed an integration defect. The audit assigned a human-readable progress label before linking records. Both release-specific rules had tested that label, so they never ran through section 5. The readers now use the configured version. Each source logs the release and linkage results before pixel processing. The integration regression reproduces both failures on the previous code and passes with the fix.

A read-only replay of the linkage portion of `build_source` with the source tables and prior inventories reproduced the expected counts in [the audit guide](stage2.md#rechecking-a-blocked-source-audit-after-a-reader-update). It stopped before reading pixels. Section 6 now counts all matching VinDr development files per source difference hash, including matches beyond the representative stored in the root table. The existing acceptance block remains in force. No new real image audit, CMMD verification or training is claimed.

Verification passed for 172 tests with seven dependency warnings, Ruff, compilation, the 20-cell synthetic notebook, CLI smoke and reviewed synthetic V2 replay with one and three source workers. Missing CMMD evidence still blocked both fresh and cached synthetic audits. The aggregate similarity display was also checked against the previous private reports without opening images.

## External release linkage after blocked source review

The CBIS JPEG reader now checks missing series descriptions against unique MG series metadata, directory contents and the original case evidence. It records excluded derivatives separately. The INbreast reader resolves the release-specific ML filename token only with corroborated MLO labels and records the existing laterality discrepancy. Both paths write private provenance. No accepted target rules, CMMD correspondence requirements or duplicate gates changed.

A read-only linkage replay using source annotations and prior file inventories accounted for all files in both collections. The added CBIS full-image links belong to the source official test partition. The replay did not open images or verify current file contents. A new Colab image audit, independent CMMD correspondence, renewed cross-collection candidate review and class-level coverage review remain outstanding. No real source acceptance or training is claimed.

Section 6 now groups candidate rows by collection and check without displaying image identifiers in that table. The full regression run passed 169 tests with seven dependency warnings. The three notebook checks, including one additional candidate-summary test added during that run, passed separately. Ruff and compilation passed. Synthetic verification covered all 20 notebook code cells, CLI smoke, replay of a reviewed V2 target with one and three source workers, and a blocked audit with missing CMMD correspondence on both the initial and cached runs.

## Colab session consistency

Reproduced the section 4 label review mismatch on synthetic data by loading the target reader from `685094d` in memory, updating the checkout to `9d67398` and selecting the saved scan with an unset acceptance field. The updated reader verified the original synthetic target ID with no edits to the review. The notebook now checks the imported reader, repository path and session commit before starting the target scan. Section 3 reports whether the target ID is configured. After a session restart, rerun sections 1–4 with the original reviewed target ID. Wait for explicit verification before beginning section 5.

The runtime guard changes no source code fingerprints or target policy. All 23 focused runtime and target regression tests passed. Synthetic notebook runs covered accepted replay and rejection of missing CMMD evidence. The live Colab session still requires a restart and verification.

## Source audit progress and recovery

[Section 5](stage2.md#source-progress-and-recovery-in-section-5) overlaps raster discovery, full-image integrity checks and reopening of accepted source inventories. The default is three workers. Reports give per-source discovery counts, file throughput, separate pass estimates and a count of reverified cached images. Source images are processed in batches of up to 64, and the coordinator merges results in input order. Partial JSON files contain metadata and checksums only. A fresh correspondence check and a current byte hash are required before reusing cached pixel evidence.

The compatible target from `685094d` retains its original ID after full review reconstruction. A new source code fingerprint separates source audits from earlier evidence. No changes were made to CMMD correspondence, alias, quarantine or eligibility criteria.

Local notebook checks used a synthetic V2 review from the previous code. Source audit and replay with different worker counts produced the same audit ID. Without CMMD correspondence, the first run and a second run using cached pixel evidence both blocked after scanning all three synthetic sources. No acceptance marker was written in that case. Drive throughput and real external source acceptance remain unverified.

All 148 CPU regression tests passed with seven dependency warnings. Coverage includes interruption and resume, byte changes, invalid correspondence, corrupted batches, path containment and serial versus parallel identity. All 20 synthetic SMOKE cells, CLI re-entry, Ruff, compilation and notebook validation passed. A local simulation using 96 tiny PNG files with 30 ms added per read gave median scan times of 3.62 s with one worker and 1.15 s with three over three runs per setting. This measures simulated latency only.

## Within-partition label decisions in the existing V2 folder

The [label review](stage2.md#within-partition-label-review) supersedes the earlier decision to count distinct-ID duplicates separately. It binds one compact decision file to the existing authenticated V2 scan. The effective identity covers the scan ID, label code, study selection, omitted rows, separate BI-RADS and density masks, class counts and train-only fits. The original scan ID cannot initiate source auditing with changed labels. Earlier image evidence, official test records and all historical outputs remain intact.

A read-only rehearsal used checksum-verified V2 metadata without opening images. Section 4 shows the study and sample totals after reconciliation and the change in each class relative to that class after image screening. Report the BI-RADS and density denominators independently. Inspect any study pair with one alternative exposure. Keep study decisions, class counts and all private evidence outside Git.

**Live Colab verification, target acceptance, external release audits and real training remain pending.**

### Local verification of the label review

- All 140 CPU regression tests passed with seven dependency deprecation warnings. Coverage includes three-view matches, blocking ambiguous links, task-specific masks, duplicate byte changes, train-only fits and rejection of the old scan ID for changed samples.
- The synthetic AUDIT notebook reused one existing V2 directory and verified the new ID before running three generated raster source audits. CLI review and audit re-entry passed. The original scan files remained byte-identical. A separate synthetic check verified zero gradient from masked labels and unchanged paired scores when only masked predictions changed.
- The 20 SMOKE code cells and CLI re-entry passed. Ruff, formatting, compilation, notebook validation and cleared-output checks passed.
- The separate synthetic Stage 1 workflow completed all six backbones and registered two synthetic models in a disposable directory. Historical model selection remains unchanged.

## VinDr target review v2

This entry records the image screening step at `09fd035`. The label review above now follows it before acceptance.

The [v2 procedure](stage2.md#clean-target-review) supersedes the v1 rule that every difference-hash match blocks publication. It retains exact within-partition matches with distinct study or image IDs, reports their multiplicity and blocks repeated ID pairs. It excludes both studies for cross-partition decoded equality or a precautionary second-pass match. The second pass compares every train/validation pair with a shared difference hash. The fixed 0.98 absolute correlation cutoff is a screening heuristic and requires private review. Source audit reuse is restricted to verified target group membership. External collision checks and CMMD linkage requirements remain unchanged.

The earlier blocked scan reported 15,996 verified development projections and 104 cross-partition byte groups. Its initial 35 study exclusions left 3,177 training studies (6,353 breast samples, 12,706 projections) and 788 validation studies (1,575 samples, 3,150 projections). Official test assignments remain unchanged. The 71 exact retained pairs were within a partition, 67 training and four validation. The 257 shared difference-hash buckets imply 1,013 train/validation comparisons across 961 projections. These are aggregate pre-screen observations. No private records or trained weights are included.

### Local verification for v2

- All 133 CPU regression tests passed with seven third-party deprecation warnings. Tests cover whole-study byte and decoded matches, same-partition retention, repeated IDs, missing comparisons, ambiguous and mixed similarity groups, cache compatibility and replay, changed files and official-test access prevention.
- Synthetic AUDIT notebook runs exercised creation, reopening v2 with a screened collision, legacy v1 replay and the three generated raster sources with training disabled. A changed scanner fingerprint correctly blocked replay during development. Both the focused rerun and final regression suite passed with a fixed code version.
- The 20 SMOKE code cells and CLI re-entry used one synthetic run directory with six target summaries, four source exports and no Stage 3 handoff. Compilation, Ruff, notebook validation and cleared-output checks passed.
- The separate Stage 1 synthetic smoke test completed all six backbone fixtures in a disposable directory. It does not revalidate the historical backbone selection on the clean target.

## Faster target review and reuse (v1)

The follow-up to `5a10d6c` keeps the `vindr-clean-v1` schema and accepts a completed, explicitly reviewed snapshot from that scanner. This [reopening procedure](stage2.md#reusing-a-target-review-on-drive) supersedes earlier instructions to rerun the full development scan in every session. No private snapshots, models or scans were committed.

1. Initial review uses three workers by default and writes checksummed partial pixel results in deterministic batches of 128. An unaccepted restart verifies current bytes before reusing prior pixel hashes. Clearing both IDs and setting `FRESH_TARGET_SCAN=True` requests a complete independent scan.
2. An accepted target ID authenticates the saved review and every derived file. Reopening rechecks Stage 1 evidence, assignments, duplicate groups, exclusions, retained file paths and sizes, and the SHA-256 of excluded projections. The saved verification counts refer to the original scan. The reader restores its authenticated intensity window and recomputes age and class parameters.
3. A same-size change to a retained PNG is detected when the image is loaded. Both training and validation verify SHA-256 before decoding the same bytes. The shared PNG loader uses this check for the reviewed Stage 2 target. The original Stage 1 loading path and archived results remain unchanged. External sources retain their separate audit and byte checks.

All 127 CPU tests passed with seven third-party deprecation warnings. Tests covered interrupted scan recovery, worker-count independence, zero retained PNG reads on reviewed reopening, detection of same-size replacements on use and changed files on partial resume. Compile, Ruff lint and formatting, notebook validation, 20 SMOKE code cells and CLI re-entry passed.

A local synthetic notebook run exercised the updated first scan, reopened a saved bundle from the previous scanner under its original target ID, and audited all three generated raster releases with training disabled. No hosted Colab throughput or real-data acceptance has been measured.

## Target integrity remediation

Starting point `239d8ed281e343add34410750be14cb207fc37a5` on `stage2-domain-adaptation`. **Real-data verification and acceptance remain open.** The private Stage 1 manifests and preprocessing files were unavailable to this checkout. No official VinDr test images were accessed. No real target or source models were trained.

The original Colab AUDIT correctly stopped at a cross-partition SHA-256. The independent manifest analysis reported 104 groups over 19,996 references, affecting 208 images, 54 studies and 106 breast samples. The 23 implicated training studies and 12 validation studies imply 3,177 and 788 retained studies if confirmed. Exact retained breast and projection counts require the private run. Keep the 1,000 official test studies intact.

The [target review procedure](stage2.md#clean-target-review) supersedes earlier references to reusing the original split or fitted parameters. The historical reader remains strict. The review path authenticates the original snapshot and checks affected development files against their hashes. It retains official test metadata only for integrity and unchanged assignments. Whole-study exclusion, candidate screening, separate clean fits and immutable review bundles precede any source audit. The reviewed target ID binds the source audit, training identities and comparison matrix. CMMD still requires documented image-level correspondence and retains its duplicate, alias, laterality and label safeguards.

EfficientNetV2-S and ResNet50 remain historical choices. Their selection has not been independently revalidated across all six backbones on the clean development split. Keep historical validation metrics separate. The future FULL benchmark must train a fresh matched ImageNet control for each backbone and seed, using the same clean protocol as both adaptation strategies.

### Checks for this change

- Full CPU regression suite on Python 3.12.14 and PyTorch 2.7.1+cpu passed all 125 tests with seven Matplotlib and MLflow deprecation warnings. Compile, Ruff lint and formatting, notebook schema and cleared-output checks passed.
- The synthetic conflict fixture exercised all three split pairings. Four development studies lost all 16 projections. All 120 development projections were verified with the synthetic test files removed. The test checks for attempted official image opens and verifies that historical file digests are unchanged.
- The CLI produced a private synthetic review. A local Jupyter AUDIT run on generated fixtures stopped before source discovery, regenerated the reviewed target after explicit acceptance, and audited CBIS-DDSM, CMMD and INbreast with training disabled.
- The local SMOKE notebook completed all 20 code cells. The CLI reopened the same run. All six synthetic initializations passed digest checks and independent reload. Each synthetic backbone had one matched protocol across its three arms.
- The separate Stage 1 synthetic smoke script completed all six tiny CPU backbones and local registry checks. Its fixture results have no bearing on the planned backbone ranking.

### Outstanding private run

Run notebook sections 1–4 in CPU AUDIT, reconcile every report with the independent analysis, and accept the exact target ID only after private review. Rerun sections 3–4, then 5–8. Resolve any outstanding source evidence before accepting a separate source audit ID. Keep training disabled for this verification.

## Earlier milestones

| Milestone | Acceptance criteria | State |
|---|---|---|
| 1. Stage 1 contract and reproducibility | Run the previously excluded checksum test, explain the cause, retain historical fingerprint interpretation, load the actual selection, run configuration and original study assignments. Reject mixed snapshots and official-test access. | Implemented and fixture-tested. Private snapshot pending. |
| 2. Sources and audit | Read documented source schemas, distinguish image types and grouping levels, retain raw labels, gate ambiguous records, persist deterministic patient splits and detect duplicates across sources and target. Verify missing/partial labels, DICOM polarity, resizing and corrupt files on fixtures. | Implemented and fixture-tested. Authorized release audits pending. |
| 3. Supervised source experiments | Encode valid views through the Stage 1 factory, route task heads, verify masked losses and frozen buffers, match per-source update budgets, verify both strategies and interrupted-run recovery. | Implemented. Both strategies passed CPU interruption recovery. |
| 4. Controlled target benchmark | Verify target architecture, transforms, losses and reviewed clean split. Transfer only verified backbone weights. Run and compare paired baselines for each seed, test validation-only metrics, selection and handoff reload. | Implemented. Six-arm smoke and portable reload passed. |
| 5. Operations and delivery | Exercise CLI and notebook, separate modes and tracking, validate reports, run all existing and new tests, scan changes for secrets, document real-data acceptance. | Verified locally, including notebook execution, tracking readback and CLI re-entry. Hosted Colab and real-data acceptance remain open. |

## Raster integration and validation

**Private acceptance is pending.** The implementation extends `6a2c951` at branch tip `7d79482`. Only README changes separated those revisions. The checkout had no Colab mount. Drive discovery returned a Stage 1 output folder but did not expose the required full snapshot or external image releases. The original selected backbones, metrics, counts and split remain acceptance assertions until section 4 verifies the private artifacts. No real training, real selection or research handoff has been performed here.

### Checks on public release metadata

The CMMD reader was exercised against TCIA's public revised clinical, NBIA digest and TOMPEI workbooks. It found 1,872 original clinical records, 1,775 distinct patient, study and series groups, 949 counts of two images and 826 of four. The pathology comparison found 30 patients with bilateral disagreement and three clinical sides absent from the TOMPEI breast keys. TOMPEI's second worksheet contained 2,601 diagnoses and 2,450 BI-RADS values. These aggregate checks establish the workbook schemas only. They provide no image correspondence. The public [CMMD usage notes](https://www.cancerimagingarchive.net/collection/cmmd/) report matching pixels with unresolved ownership. Both groups remain quarantined. No alias is inferred.

### Local software checks

| Check | Observed outcome |
|---|---|
| Starting regression suite | 103 passed before changes |
| Stage 1 and Stage 2 tests on the integrated code | 120 passed with seven third-party deprecation warnings, no failures or skips |
| Ruff lint, format and Python compile checks | Passed for src, tests and scripts |
| Notebook schema and execution | 40 cells validated. All 20 code cells executed in a local Jupyter kernel in SMOKE mode |
| CLI and smoke artifacts | CLI reopened the notebook benchmark. Six target summaries, four source exports and no research handoff. All six initial encoders passed independent checksum verification and reload |
| Raster fixtures | Separate synthetic JPEG/PNG run covered both strategies and target arms, shared manifests, CPU re-entry and masking. Failure cases covered absent correspondence, altered file contents, UID ambiguity, conflicting metadata, missing PNGs and decoded collisions across file encodings |
| Official test isolation | The synthetic target audit yielded hashes for all 120 eligible PNGs with every official test file removed |
| CPU toolchain | Python 3.12.14, torch 2.8.0+cpu, torchvision 0.23.0+cpu, pandas 2.2.3, openpyxl 3.1.5, xlrd 2.0.1 |

### Remaining acceptance steps

1. Run the [Colab audit and review checklist](stage2.md#colab-audit-before-training) on the actual shortcut, Stage 1 output tree and VinDr image root. Verify UID relationships, all three inventories, split integrity, exclusions, task coverage and the original historical evidence. Preserve the private reports.
2. A CMMD PNG basename requires a documented image-to-breast match for supervision. Without reviewed correspondence the primary workflow must stop even if patient counts all match. Resolve blockers using original evidence, increment the release version and repeat AUDIT. Never relabel from filenames.
3. Accept the exact review ID only after examining the reports. Run PILOT on the intended GPU, assess memory, throughput, recovery and per-source exposure. The fixed full budget is unchanged. Review any proposed quota change as a separate protocol.
4. Run both FULL strategies, the matched baseline and controlled validation. Verify the pre-target handoff, separate fine-tuned exports and local tracking. No Stage 3 architecture is included.


## Original implementation and historical checks

The Stage 1 notebook is under `notebooks/`. The repository contains six torchvision specifications, a feature-backbone wrapper, paired-view fusion with an optional age branch, train-only fitted preprocessing, a two-phase Trainer and validation-only guarded selection. The runner writes per-run YAML, checkpoint dictionaries, summaries and predictions. The benchmark writes selection, lineage and reproducibility reports. Dataset, split and fitted preprocessing artifacts normally live in the configured private output directory. The Stage 1 preparation path audits the complete image collection. Stage 2 must consume saved artifacts without invoking that path on real target data. Historical run paths may point to another machine.

MLflow uses SQLite and a local artifact store. DVC tracks explicitly staged small files. Keep Stage 2 outputs in a distinct directory and use one writer at a time. Smoke and pilot results do not qualify for research selection.

## Verification log before raster integration

The results below distinguish software verification from the outstanding real-data acceptance run.

### Milestone 1 verification

Original master reproduced the failing checksum assertion. CSV round trips convert empty header errors from None to NaN. Canonicalizing missing cells to the historical disk spelling preserves persisted Stage 1 fingerprints under this pandas version. Rehash previously unreadable entries when reusing the image index. Removed the notebook test exclusion. Historical records stay read-only. The reader verifies the saved split and sample hashes, training-only fits and eligible image bytes. Stage 1 summaries log the selected weight enum even on random-initialization runs, so use fresh matched ImageNet baselines for comparisons.

Ran `pytest -q tests/test_pipeline.py tests/stage2/test_stage1_artifacts.py` with CPU PyTorch. 10 passed. The official-test protection test removed every synthetic test image before reading the snapshot. Private snapshot integration remains pending.

### Milestone 2 verification

Inspected the official TCIA mass and calcification case-description headers and revised CMMD workbook header. CBIS uses two spellings for density. CMMD exposes patient and side without an exam identifier in the clinical workbook. Read exam identity from DICOM and block ambiguous cross-examination matches. INbreast binds CSV file numbers to authorized DICOMs. FM and DM require independently supplied release-specific bindings. These last three bindings still need validation on the owner's distributions. BCDR's official endpoint returned HTTP 403 in this environment.

Ran `pytest -q tests/stage2/test_source_audit.py`. 3 passed. Native-format fixtures exercise primary joins, mixed pathology, non-exhaustive findings, native BI-RADS, duplicate gating, grouped splits, DICOM presentation, high-bit-depth input and cache invalidation.

### Milestone 3 verification

The shared source engine plans fixed warm-up and trainable updates per dataset. The joint schedule shuffles a quota-constrained sequence. Sequential transitions restore their best validation checkpoint and create a new optimizer. Persisted draw offsets, RNG state and named best snapshots support completed-update recovery. Invalid views bypass the encoder and inactive heads receive no gradient. Positive-only finding labels contribute masked BCE and positive recall. They do not enter the validation selection score.

Ran `pytest -q tests/stage2/test_source_training.py`. 3 passed. Both interrupted strategies produced bit-identical final tensors to their respective uninterrupted CPU runs. Backbone factory, strict export and full downstream path still require the integration checks below.

### Milestone 4 component verification

Stage 2 reuses the Stage 1 target model, augmentations, DataLoaders, two-phase Trainer and metric code. The evaluator can optionally include per-class probability columns. Its default output is unchanged. Source and baseline arms initialize target heads with the same seed and load only verified backbone tensors. Predefine per-task guardrails, validate sample alignment and resample whole studies. Export the pre-target artifact from the representative seed closest to its strategy mean.

Ran `pytest -q tests/stage2/test_target.py`. 3 passed. Verified Stage 1 layout import, incompatible historical baseline provenance, factory reload, checksum rejection and paired study resampling. End-to-end target training and selection are checked in the final milestone.


### Milestone 5 verification

The packaged CLI smoke run used the actual torchvision MobileNetV3-Large and DenseNet121 factories at fixture resolution. It completed two synthetic baseline arms and four adaptations across three native-format synthetic sources. Each adapted arm exported and independently reloaded its pre-target feature weights. The six target runs produced probabilities, confusion matrices, paired comparison rows and mode-ineligible decisions. Official VinDr test usage was false.

Ran `pytest -q tests/stage2/test_integration.py`. Three integration tests passed, including full workflow reuse, isolated linear probes, independent selection with ImageNet fallback, handoff loading, SQLite tracking readback and DVC hash-reference backup. The selection-policy fixture uses controlled scores exclusively for testing guards.

The first Stage 1 suite run had 85 passes and one DVC failure. The environment mounted DVC's default /var/tmp cache read-only. Setting DVC_SITE_CACHE_DIR to writable private storage restored the DVC round-trip test. A follow-up run of the then-current Stage 2 suite plus tests/test_mlops.py passed all 14 checks. No tests were excluded from the final preflight.

## Implementation inventory

The isolated `src/sanvia/stage2/` package contains the Stage 1 reader, source adapters, audit, preprocessing, datasets, source model and training engine, controlled target training, comparison, export, tracking, preflight, synthetic fixture generator, orchestration and CLI. `configs/stage2/` holds the default protocol and task registries. The new notebook and tests use those same entry points. Packaging adds a CLI and optional source-format dependencies. Stage 1 changes are limited to restoring the manifest regression check, its null serialization and cache handling, and opt-in probability output in its evaluator.

### Final local acceptance

Implementation revision `a8a03881f280badd4d447483938942d27548e6b7` is on the GitHub feature branch. The branch was created from `050eae2`. Real-data acceptance is outstanding.

| Check actually executed | Result |
|---|---|
| Notebook preflight, `python -m pytest -q tests`, with CPU PyTorch and writable DVC cache | 103 passed, zero failures or skips. Four third-party deprecation warnings. |
| `nbformat.validate` and `NotebookClient.execute` on the complete Stage 2 notebook in a local Jupyter kernel | All 26 code cells executed with zero cell errors. |
| `sanvia-stage2 smoke-test --output <same-private-root>` after notebook execution | Reused the same benchmark identity. All 14 last-checkpoint timestamps were unchanged. |
| Independent `load_export` calls and target-lineage digest checks | All four adapted source backbones reloaded. Six target summaries present. Smoke-mode research handoff absent and official test usage false. |
| Local MLflow `research_candidate` alias lookup | Registered synthetic fixture candidate reloaded by alias metadata and its recorded export digest matched the independent file hash. |
| `python -m compileall -q src tests scripts`, `ruff check src tests scripts`, `ruff format --check src tests scripts` | Passed. |
| Changed-file inventory, YAML parsing, notebook JSON validation, import and credential-pattern checks | Passed for the 33 changed paths. No datasets, checkpoints, prediction records or credentials were included in the branch. |

The final fixture suite checks that accumulated weighted gradients equal a single effective batch under uneven masks. It also checks separate film/digital release bindings, high-bit-depth TIFF input, derivative exclusion, incorrect laterality and missing native columns. The runtime versions used for the local notebook were Python 3.12.14, PyTorch 2.7.1 CPU, torchvision 0.22.1 CPU, pydicom 3.0.2, MLflow 3.18.0 and DVC 3.67.1.
