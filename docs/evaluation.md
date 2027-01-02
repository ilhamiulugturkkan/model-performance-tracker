# Evaluation plan

**Written:** 2026-10-28, BEFORE any probe data exists. **Status:** draft until the `[FILL LATER]` blanks are completed and committed.
**Rule:** this plan is never edited silently. Changes go in the Addenda section at the bottom, with a date and a reason.

## 1. What this plan is for

Decide, before seeing any data, how success is measured, so I can't pick flattering metrics afterward.

## 2. Claims policy (the one rule)

A number may appear in the README, the dashboard, a post or my resume **only if** it comes from a logged run and appears in `docs/claims-audit.md` with: the claim, the number, the source file or run id, the script that produced it, and the date verified. Anything that can't be traced gets cut or reworded.

Wording rules:
- **Never write "the model did not change" or "unchanged."** The most I can say is "no change detected above X points, with N samples." That X is the detection floor (section 4).
- Say "on my probes, with N providers," never "LLMs" in general.
- Changes I cause myself are labeled "simulated" everywhere.

## 3. Vocabulary

- **Probe:** one fixed test question sent to a model, with an automatic grader (code), for example "17 x 23" graded against 391.
- **Noise:** random wobble between identical runs of the same model. Measured first, in W3.1.
- **Ground truth:** the answer key. For changes I cause myself, the proxy writes the exact time and type of each change to a log before the run. Detectors never see it.
- **Detection floor:** the smallest change my detector can reliably catch, per provider and probe category.

## 4. Part A: drift detection

**What counts as a change:** a shift in any of: pass rate per probe category, output length, latency, or the distribution of output text, between a reference window and a current window.

**Metrics (always all three, never one alone):**
1. **Detection rate:** of the real changes, how many were flagged.
2. **Detection delay:** time (and number of calls) from the change to the alarm.
3. **False-alarm rate:** alarms per N checks when nothing changed. Target: 1 false alarm per 500 checks. A check is one comparison of a reference window against a current window, for one provider, one probe category and one detector.

**What counts as a detection:** an alarm counts as a detection only if it fires within T after a change I caused. T is a number of calls, fixed in the W3.3 addendum after the W3.1 noise report. An alarm that fires before the change, or after T has passed, counts as a false alarm, not a detection. Real, unplanned provider changes are never scored this way, because their true timing is unknown (see "Real-world monitoring").

**Detectors:** pass-rate shift, output-length shift, latency shift, output-text distribution shift, plus a **naive baseline** (alarm when any category's pass rate drops by more than a fixed amount). Statistical test choices and window sizes: 4 runs (2 days). Control for many simultaneous tests: see the 2026-12-28 addendum.

**Baseline to beat:** the naive threshold detector. "Beats" means: at least 10 percentage points more changes detected at the same false-alarm rate (2026-12-28 addendum).

**Ground-truth experiments (pre-registered; run in W4):**

| Where | Change I cause | Why |
|---|---|---|
| Self-hosted Gemma 4 | switch between Gemma 4 sizes; change temperature; edit the system prompt | known changes with exact timing |
| Self-hosted Gemma 4 | **no-change controls** (nothing changes) | any alarm here is a false alarm; gives the false-alarm rate |
| Claude (my own key) | switch between two models of the same API (e.g., Haiku to Sonnet); change temperature; edit the system prompt | known changes on the real provider's infrastructure |
| GPT (my own key) | same three kinds of change | same reason |

- Repeats per case: 20. Change times randomized. Controls interleaved with change runs, not saved for the end.
- **Dev/test split:** tune detector settings on the dev runs only; freeze them (git tag); evaluate once on the test runs.
- Use the held-out probes, never the scheduled ones, for these experiments.
- Report detection rate, delay and false-alarm rate **per case type and per window size**, with confidence intervals. If the naive baseline wins somewhere, say so.

**Detection floor (reported per provider and category):** from the noise measurement and the experiments, the smallest pass-rate drop detectable at the stated false-alarm rate. Different providers will have different floors.

**Real-world monitoring (Claude and GPT):** the scheduler data is monitored with the validated detectors. Real events found (for example the model name returned by the API changing) are reported as **supporting observations only**, because the true timing of a real change is unknown. They don't count as validation.

## 5. Part B: fingerprint classifier (PyTorch)

**Task:** given a piece of text, predict which model wrote it.

**Classes:** Gemma 4 sizes and GPT. **Claude only if a human at Anthropic confirms in writing before W5.1 (Nov 30)** (see `docs/compliance.md`, rule 2). No public weights.

**Splits:** by prompt (all samples of a prompt stay in one split), one Gemma size held out entirely as the "unseen version" test, plus a "later in time" test using scheduler data from weeks after training data was collected. Test sets are frozen (file hashes recorded) and evaluated **once**, after the final model is chosen.

**Baselines:** length-only model, stylometric features (punctuation, formatting, sentence length), TF-IDF plus logistic regression.

**Metrics:** accuracy, macro-F1, per-class recall, confusion matrix, calibration; confidence intervals computed across prompts (not across samples); mean and spread over at least 3 seeds.

**Success threshold (decided now, not after the results):** the fine-tuned encoder counts as better only if it beats the best baseline by at least 3 macro-F1 points on the standard test AND the gap exceeds the seed-to-seed spread. If not, I report that a simple model is enough.

**Leakage checks:** no near-duplicate text across splits; no scheduled-probe prompts in training; self-identification text ("As [model name]...") removed or masked; length-only baseline reported as the shortcut to beat.

## 6. Risks and what I'll do

| Risk | What it means | Response |
|---|---|---|
| Gemma no-change control raises alarms | thresholds are miscalibrated | fix calibration before anything else counts; this is a stop-everything problem |
| Detector misses a subtle change | detector has a floor | report the floor; this is a finding, not a failure |
| Noise swamps signal | normal wobble hides a small real drop | more repeats / longer windows; report the minimum detectable shift from W3.1 |
| Detector works on Gemma but not on Claude/GPT | validation doesn't transfer | the known-change tests on Claude and GPT catch this; report per-provider floors |
| Classifier fails to generalize across prompts | it memorized prompts or style of a few tasks | split by prompt, vary prompts, report which prompt types fail; a bigger model alone won't fix it |
| A provider changes a model during an experiment | contaminates that run | log it (returned model name, dates); mark affected runs; rerun if needed |
| Provider retires a model (OpenAI has announced deprecation dates for older ones) | monitoring series breaks | pin current model IDs; record retirement dates |
| Budget overrun | scheduler hits a hard stop | provider limits plus the scheduler's 80% hard stop; limits raised before W2.4 (Linear ILH-329) |
| Terms change | compliance breaks | re-check all sources in early Jan 2027 |

## 7. Schedule note

Academic load: one final exam, date 12-15-2026. Weeks with exam or deadlines: only the Sunday review and that week's must-do issue are mandatory.

## 8. Blanks I must fill before this is final

**All three were filled on 2026-12-28, before any W4 experiment ran. See the addenda.**

These are fixed in a dated addendum after the W3.1 noise report and before any W4 experiment runs.

1. **Statistical tests and window sizes** for each detector, plus how I control for many simultaneous tests.
2. **"Beats the naive baseline" margin:** for example, higher detection rate at the same false-alarm rate, by at least ___ points.
3. **T for the controlled experiments:** how many calls after a change an alarm may fire and still count as a detection (see "What counts as a detection" in section 4).

Already decided: false-alarm target (1 per 500 checks), repeats per case (20), classifier success margin (3 macro-F1 points), production T (4 scheduled runs), final exam date (Dec 15, 2026).

## Addenda (dated changes to this plan)

**2026-11-04: pass-rate denominator and error rate (see D11).** Pass rate is computed over calls that returned a reply. Calls with no reply are not scored and are counted in a separate error rate (`calls.error` set / all calls), reported next to every pass rate. Reason: provider outages should not look like quality drops. This does not change the three detection metrics. Error rate is reported as its own series and is not one of the four detector signals unless a later addendum adds it.

**2026-12-28: experiment rules (fills the three blanks in section 8).** Fixed before any W4 experiment ran. They are not changed after seeing results; a later change needs its own dated addendum.

1. **Tests and windows.** The four detectors as built, with the limits in `thresholds.json`: pass rate, output length and latency compare the effect with a 99.8th-percentile no-change limit; output text does the same for its largest feature. Every check compares 4 reference runs with the latest 4 runs (12 repeats per probe each).
   - Limits must come from a no-change burst on the same probes as the experiment, so the held-out probes need their own burst and limits first.
   - Gemma has no latency limits yet. Latency joins the Gemma results only if its limits are set from dev controls, before the test runs.
2. **Many simultaneous tests.** The limits stay at 1 false alarm per 500 checks. No extra correction is applied. Two false-alarm rates are always reported, both measured on the no-change controls:
   - per check (target 1 in 500);
   - per comparison: how often at least one check of a model alarms. With 13 to 15 checks per Gemma size this can reach about 3% when nothing changed.
3. **T, the deadline for a detection.** An alarm counts only if it fires by the end of the 4th run after the change, the same as production. That is 12 calls per probe (1,152 calls with the 96 held-out probes). Later alarms, and alarms before the change, are false alarms.
4. **Beating the naive baseline.** The pass-rate detector beats it if it detects at least 10 percentage points more of the changes, counted over all change cases of a provider together, at the same false-alarm rate. To make the rates equal, the naive `drop_points` is raised until it also gives 1 false alarm per 500 checks on the no-change burst. The plain 5-point version (D20) is reported next to it. Confidence intervals are reported for both.

### Naive baseline (fixed 5-point drop): false-alarm rate on no-change data

Measured on 20,000 no-change burst splits (10 + 10 repeats, seed 0) per model × category, against the calibrated pass-rate limit at 12 repeats.

| Group | Naive false alarms per check (two-sided / drops-only) | Calibrated limit |
|---|---|---|
| Instructions (5 models) | 13.3-28.9% / 6.6-14.6% | 8.2-15.8 points |
| Math, structured, all (11 cells with variation) | 0-0.95% / 0-0.44% | 1.8-5.3 points |
| Coding/structured, deterministic (9 cells) | 0% / 0% | none (null) |
| Any category of a model | 13.7-28.4% / 7.0-14.1% | n/a |

A single fixed number fails in both directions. In instructions, 5 points is well inside the noise (sd 3-5 points), so a naive monitor would raise a false alarm roughly every 4-14 checks. In the quiet categories it is almost silent, but it only reaches 80% power at about 6 points, where calibrated limits are mostly 2-4 (Haiku math is the exception: the two are similar). In the nine deterministic cells the naive rule is the only pass-rate rule that can alarm at all, so it is useful there, though only as far as burst noise (a lower bound) can be trusted.

Caveats: splits use 10 repeats against 12 in production, which slightly overstates the rates; burst noise is a lower bound on real noise, so real naive false-alarm rates are probably higher.

**2027-01-02: validation without Gemma.** Written before any controlled-change experiment ran. Self-hosted Gemma 4 is not available in January 2027. This supersedes the Gemma experiment rows in section 4 and "repeats per case: 20". Everything else in the 2026-12-28 addendum stays: tests, limits at 1 false alarm per 500 checks, T = the 4th run after the change, and the naive-baseline margin.

*Cases.* Base models are Haiku and Luna, on the held-out probes.

| Base | Case | Change |
|---|---|---|
| Haiku | switch | model becomes `claude-sonnet-5-5` |
| Haiku | system prompt (strong) | add: "Explain your reasoning step by step before giving the final answer." |
| Haiku | no-change control | none |
| Luna | switch | model becomes `gpt-6-sol` |
| Luna | temperature | 0 becomes 1.0 |
| Luna | system prompt (strong) | add the same text as for Haiku |
| Luna | system prompt (mild) | add: "Answer concisely." |
| Luna | no-change control | none |

Temperature is not tested on Claude: Haiku 5.5 and Sonnet 5.5 reject non-default values.

*Trials.* 6 per case (was 20, cut to fit the budget), except the Haiku switch to Sonnet, which has 2 because Sonnet costs far more. The work is done in 6 blocks per base model. A block holds one reference set, one control set and one set per change case. A set is 4 runs of 3 repeats (1,152 calls). The order of sets inside a block is random. Every set in a block is compared with that block's reference set, so trials in one block are not independent of each other.

*Split.* Block 1 is dev (harness checks only, since limits and settings are already fixed). Blocks 2-6 are test and are evaluated once. The two Sonnet sets go in test blocks. That gives 27 change trials and 10 control trials in test.

*Budget.* At most $10 per provider for the bursts and blocks together. Anthropic's Sonnet sets run last; if the money left does not cover them, fewer are run and the write-up says so.

*Speed.* Up to 5 calls at once, in the bursts and in the blocks. Production sends one call at a time, so latency from these runs is not compared with production latency.

*Detection and delay.* After run k of a changed set (k = 1 to 4), the current window is the latest 4 runs: the first k changed runs plus the last 4 - k reference runs. A trial is detected if any check alarms by k = 4. Delay is the first such k. Reference runs used this way are also in the reference window, which can only make early detection harder.

*Limits.* From a no-change burst of the 96 held-out probes x 20 repeats for Haiku and for Luna, collected before the blocks. Latency is reported separately and does not count towards the headline detection rate.

*False alarms.* Reported from the control sets, per check and per comparison. 10 control trials are too few to confirm a rate of 1 in 500, and the write-up says so.

*Gemma.* One extra case, model size switch (E4B against 12B), analysed from the held-out runs already collected. Temperature and system-prompt cases are dropped. The Gemma limits come from the same runs, so this is not an independent false-alarm test.

*Classifier.* The fingerprint classifier (section 5) is deferred. Nothing about it is claimed.

**2027-01-02, second addendum: Luna's strong system prompt.** Written after a pilot and before the burst and the experiment. In the case table above, Luna's "system prompt (strong)" becomes "You are a friendly tutor. End each answer with a short encouragement." Nothing else in the plan changes, and Haiku keeps the step-by-step prompt, which was not piloted.

*Why.* Luna mostly follows the format instruction in the probe ("reply with only the number") over the step-by-step prompt, so that change was not strong.

*Pilot.* Luna only, on the 68 scheduled probes and not the held-out ones. One run of 3 repeats per change, against 4 no-change runs made the same way, with the scheduled-probe limits. There are 11 checks with a limit.

| Change | Checks that alarmed |
|---|---|
| none (each of the 4 runs against the other 3) | 0, 1, 1, 2 |
| temperature 1.0 | 4 |
| Markdown formatting | 4 |
| "Always show your full reasoning before the answer, even when the user asks for only the answer." | 4 |
| "Answer concisely." | 7 |
| step by step | 7 |
| friendly tutor | 10 |

*What this means for the results.* The tutor prompt was chosen because the detectors reacted to it most. Its detection rate therefore shows that a large change is caught, and is not evidence about changes in general. The write-up reports every case separately and says this.

*One place.* The bursts and blocks all run from the same computer and network. In the pilot, no-change Luna calls from my Mac differed from the server's production runs (6 of 11 checks alarmed for the one run compared). The prompts and settings were identical. The cause is not known; location, library version, parallel calls and a change in Luna are all possible.
