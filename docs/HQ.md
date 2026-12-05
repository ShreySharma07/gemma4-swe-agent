# Gemma 4 Developer Agent — HQ

## Shrey/Claude — v19b_repair built (solver without `submit_patch`); smoke not pushed: Kaggle CLI login expired, November 11

Pre-registered as v19b-smoke (`ebc3b4e`). `submissions/v19b_repair/` = v19 with `submit_patch` removed from the solver's tools and the solver prompt's last step changed to "write a summary and stop; a reviewer submits". Smoke tasks (10, seed 0, `data/runs/v19b_smoke/valid_tasks.json`): fastapi_13537, 14297, 14349, 14361, 14479, 14482, 14791, 5624, requests_7505, rich_3296. Note: rich_3296 is in the list although in v19 its submit came from the reviewer, not the solver (the pre-registration says "solver submitted"). Compile check pushed (`gemma4-validate-submission` v15) but **its result is not read**: every Kaggle CLI call now answers "Authentication required" (OAuth `~/.kaggle/credentials.json`). Shrey re-ran the OAuth login with `--force` and access came back. **Compile check passed** (`gemma4-validate-submission` v15): SequentialAgent → solver (7 tools, no `submit_patch`) → reviewer (3 tools). **Smoke pushed:** `shreysharma07/gemma4-eval-v19b-smoke` v1, 10 tasks, concurrency 1, 8 min cap, folder `kaggle/probes/check_l4_v19b/`. Deviations from the pre-registration: session budget 1.5 h, not 1 h (10 tasks × 8 min worst case plus ≈ 10 min setup does not fit 1 h), so expected ≈ 1 h ≈ 2 quota-h, worst case 3.5; and one prompt line was reworded after the compile check ("resolve the issue" for "resolve, and submit the fix"; text only).

## Shrey/Claude — v19_repair new-60: 25/60 vs v14 30/60 (p 0.18), but the reviewer ran on 1 task only; run-to-run noise measured, November 11

`shreysharma07/gemma4-eval-v19-new60` v1, 4.1 h ≈ 8.2 quota-h. **25/60 vs v14 30/60**: 23 both, 2 v19-only, 7 v14-only, exact McNemar p = 0.18. **The reviewer ran on 1 of 60 tasks**, so this is not a test of the reviewer. It started only on rich_3296, where the solver ended without `submit_patch`; in the 53 tasks where the solver submitted, the run ended with the solver's final text and the SequentialAgent never reached the reviewer (30 of them had calls left). On rich_3296 the wiring worked: fresh context, issue text filled, `git diff`, check script, `submit_patch` (task unresolved; it was resolved in v14's run). Mean task time 237 s vs 231 s; solver calls 23.0 vs 23.0; overflow errors 6 vs 8; empty patches 6 vs 5. Files: `results/runs/v19_new60/`.

**Invalid as a reviewer test; every prediction about the reviewer is untested.** Mechanism found: on this harness a run ends when an agent finishes after `submit_patch` was called, so a second agent in a SequentialAgent only runs if the first never submits. Side result: 59 of 60 tasks ran v14's solver unchanged (same prompt, tools, sampling), and the outcome still moved by 9 tasks (7 lost, 2 gained). So two runs of the same agent on new-60 can differ by about ±5 resolved; earlier new-60 differences of that size (v17 27 vs v14 30) are inside this noise, and v14 vs v7 (+7, p 0.039) is weaker evidence than it looked. Fix for a real test (v19b, not built): remove `submit_patch` from the solver so only the reviewer submits; patches are collected without an explicit submit (v14 run: 7 tasks), so cap-hit runs still count. Quota left this week: Shrey ≈ 7 h, Atul ≈ 13.8 h. A full v19b run (≈ 8 quota-h) no longer fits Shrey's account this week; a 10-task smoke (≈ 1 quota-h) does.

## Shrey/Claude — v19_repair built and compiled (v14 + fresh-context reviewer pass); not run yet, November 11

Shrey chose the repair loop before the RS3 render. Pre-registered as v19 (`1e4ee58`). **Headroom measured first (R2, 601 per-task rows, no traces):** of 251 failures, 105 (42%) submitted a wrong patch with budget left (62 with ≥ 8 of 28 calls left); 58 hit the call cap with a patch; 68 ended in an error (mostly context overflow); 18 empty; 2 time cap. So a second pass can reach at most 10–17% of tasks. **Why structural:** the prompt rule "test before submit" already lost on the LB (v10b 0.10 vs v7 0.15). **Design:** root SequentialAgent [solver = v14's main agent unchanged; reviewer: fresh context (`include_contents: none`, `{problem_description}`), thinking off, max 2,048 output tokens, tools run_command / write_file / submit_patch]. The reviewer reads `git diff`, writes one check script in /tmp covering every symptom in the issue, runs it; PASS → submit and stop; FAIL → fix the source (≤ 2 attempts) and submit. Caps unchanged (28 calls, 8 min, shared). **Compiles** with the official compiler (`gemma4-validate-submission` v14, CPU): SequentialAgent → solver (8 tools incl. code_analyzer) → reviewer (3 tools). Nominal worst case = v14's (8 min × 120 = 16 h). **Not an LB candidate as built:** v14 has under 0.8 h of margin on the 12 h cap (LT1), and the reviewer adds an estimated +0.7–1.3 h per 120 tasks. **Unverified on any run:** that the reviewer starts after the solver's final text, that `{problem_description}` is filled for a sub-agent of a SequentialAgent, and that a second `submit_patch` replaces the first. **Pushed (Shrey approved, Nov 11):** `shreysharma07/gemma4-eval-v19-new60` v1, new-60 at scorer conditions (concurrency 1, 8 min), budget 5 h (≤ 10.5 quota-h of Shrey's ≈ 15), paired with v14's 30/60. Built with `make_eval_notebook.py v19_repair --valid-only --valid-file data/runs/eval_v17_new60/valid_tasks.json --budget-h 5`, folder `kaggle/probes/check_l4_v19/`. Shrey chose the full run over an 8-task smoke, so the three unverified points are settled by this run.

## Shrey/Claude — R3 result: 191/527 resolved (36%), 89 multi-site; decision rule met, November 11

**Both shards: 191/527 = 36%** (shard 0 `shreysharma07/gemma4-r3-rollout-s0` v1: 110/264, 4.8 h ≈ 9.6 quota-h, 57.8 tasks/h; shard 1 `atulbaliyan/gemma4-r3-rollout-s1` v1: 81/263, 5.5 h ≈ 11 quota-h, 49.8 tasks/h). Singles 102/144 (71%), pairs 80/312 (26%), triples 9/71 (13%); **89 resolved multi-site**. Issue style: full 99/215 (46%), no-name 42/100 (42%), **terse 50/212 (24%)**. Coupling (multi-site): same class 17/109 (16%), shared identifier 36/92 (39%), independent 36/182 (20%). Libraries: validators 58%, pydash 53%, xmltodict 51%, schedule 43%, dominate 40%, schema 36%, bottle 35%, jmespath 30%, **h11 15%, pyasn1 12%**. 12-min cap hits 50 (9.5%; shard 1 alone 36); call-cap 138; empty patch 42; errors 63 (not typed yet); rewrite fallbacks 3. Reports `results/runs/r3_s0/`, `results/runs/r3_s1/`.

Decision rule met (89 ≥ 80 resolved multi-site) → render RS3 from R2 + R3 on CPU. Predictions: overall ✓ (36% in 35–47%, at the bottom); singles ✓; triples ✓; throughput ✓; fallbacks ✓; coupled ≥ independent ✓ pooled (26% vs 20%), but it splits: shared-identifier sets are easy, same-class sets are the hardest; **pairs ✗ (26%, predicted 28–40%)**; **≥ 90 multi-site ✗ by one (89)**; **no-name ≥ 8 pp below full ✗ (4 pp)**: the terse one-line issues are the hard style, not the missing API name; **cap hits ✗ (9.5%, predicted ≤ 8%)**. Context overflow not read from the reports yet. R2 + R3 now give 541 resolved runs, 161 of them multi-site. Quota left this week after R3: Shrey ≈ 15 h, Atul ≈ 13.8 h (from 24 h 50 min each, minus the few minutes of the deleted shard-1 kernel on Shrey's account). Next: RS3 render (CPU, free), pre-registered first.

## Shrey/Claude — R3 pushed (shard 0); rules update: four base models and a small-model bonus prize, November 10

**R3 (pre-registered `b70fff1`).** v14 rollouts on the 527 factory v2 tasks, R2's pipeline unchanged (FS1 rewrite, 12 min cap, concurrency 6, budget 7 h). Tasks published as private dataset `shreysharma07/gemma4-factory-v2` (103 MB). Builder: `make_eval_notebook.py v14_thinking --factory-rollout --factory-set v2 --shard N --n-shards 2 --budget-h 7`; new kernel ids so R2's outputs (inputs of G1) are not replaced. Shard 0 (264 tasks: 81 singles, 146 pairs, 37 triples) **pushed** as `shreysharma07/gemma4-r3-rollout-s0` v1, ≤ 14.5 quota-h. Shard 1 (263: 63 / 166 / 34) is built as `atulbaliyan/gemma4-r3-rollout-s1` in `kaggle/eval_l4/r3_rollout_kernel_s1/`; Atul pushes it from his login after Shrey shares `gemma4-factory-v2` with him. (Nov 11: Shrey pushed it from his own login by mistake, so it started as `shreysharma07/gemma4-r3-rollout-s1`; two shards on one account could need up to 29 quota-h against 24.8 left, so Shrey deleted that kernel a few minutes in. Shard 1 still has to run on Atul's account.) schedule's 46 gold fails: required tests (`test_next_run_time` 39×, timezone tests) fail in the scorer env without any mutation; correctly dropped.

**Rules update (pasted by Shrey from the competition page; not re-read by Claude).** Base model may now be `gemma-4-31b`, `-12b`, `-e4b` or `-e2b` (`-it-qat-w4a16-ct`), one per submission. New **$10,000 small-model bonus** for the highest-ranking submission on E2B or E4B; it must be one of the team's two final selections and stays eligible for the main board. **Decision (Shrey, Nov 11): stay on 31B for now.** The small-model prize has the same deadline, so we can move to it later; no E4B probe yet. Nothing measured yet on 12B / E4B / E2B.

**Training base (answer to Shrey).** We do not train on the served W4A16 file. T1 trained on the bf16 QAT weights quantised to NF4, and LP1 measured the result on the served base: val loss −41% on W4A16 (−34% on NF4), 40/40 episodes better. Plan for T2: same trainer and base, RS3 data (R2 + R3), then an LP1-style check on W4A16 (≈ 1.2 quota-h) before any gate.

## Shrey/Claude — F2 result: factory v2 gives 527 verified tasks on 10 new libraries; decision rule met, November 10

**527 verified / 574 built on 10 libraries** (3.8 h; report `results/runs/factory_v2/factory_report.json`). 144 singles, 312 pairs, 71 triples (73% multi-site); coupled 201/383 multi-site = 52% (class 109, identifier 92); issue styles full 215, terse 212, no-name 100; 47 gold fails (46 in schedule), 0 empty passes. Per library: bottle, dominate, h11, jmespath, pyasn1, validators 60; pydash 59; schema 55; xmltodict 39; schedule 14.

Decision rule met (≥400 tasks on ≥10 libraries) → use for R3. Predictions: tasks ✓, multi-site share ✓, coupled share ✓, time ✓; **libraries ✗ (10, predicted ≥12)**. 11 libraries gave nothing: 4 lost the whole baseline to one collection error (pyrsistent, idna, markdown, pyparsing; pytest stops at the first one), 2 had no coverage data (pyflakes, pycodestyle), 2 built a pool but no task (lark, addict), click's baseline timed out, tomli and simpleeval had under 20 collected tests. Triples are only 19% of multi-site (target 33%): triple sets fail the checks more often. All of these are fixable on free CPU (F2b).

**Quota (Shrey, Nov 10):** Shrey and Atul each have 24 h 50 min left this week. Proposed use, not yet approved: R3 rollouts of v14 on the 527 new tasks in two shards (one per account, ≈ 10–12 quota-h each at R2's 55 tasks/h), plus second-attempt rollouts on R2's failed multi-site tasks. Training and its gate wait for next week's quota.

## Shrey/Claude — dataset v3 started: factory v2 (F2) pre-registered and pushed on Kaggle CPU, November 10

Shrey chose "dataset first" over the lean-v14 scaffold. Where the data is weak (T1/G1/R2 and the Oct 31 red team): 203 train episodes from 3 libraries, mostly singles; templated issues; multi-site bugs with unrelated sites; G1 flat (42/95 vs 40/95, p 0.75).

**Plan for dataset v3 (three steps):**
- **A, free CPU (running):** factory v2, kernel `shreysharma07/gemma4-task-factory-v2` v1, commit `3191a27`, pre-registered as F2 (`0b46cee`). 21 new libraries (none from v0/v1), coupled multi-site sets (same class or shared identifier on the mutated lines; each site keeps one failing test of its own), 15 singles + 45 multi per library with 2/3 pairs, three issue styles (full 40%, terse 40%, no API name 20%), ids `f2_*`. Prediction: 450–700 verified tasks on ≥12 libraries.
- **B, GPU (needs Shrey's quota check):** R3 rollouts of v14 on the new tasks, ≈23 quota-h per 600 tasks; R2's rate (58%) would give ≈250–350 resolved episodes, fewer if coupled pairs are harder.
- **C, free CPU:** RS3 render of R2 + R3 resolved runs with filters (pytest after the last edit, no stray files, peak context under 20k, pairs and triples oversampled).

**Budget note.** One train + gate cycle costs ≈17–26 quota-h and one account gets ≈30 quota-h a week. With 22 days left, the full rollout of 600 tasks and two train/gate cycles fit only if both accounts contribute. Rolling out multi-site tasks first is the cheaper cut.

Not run locally: only a sub-second synthetic check of the new set selection and issue text. The first real test of the 21 library entries is the kernel itself; a library with a wrong test path or missing test dependency fails in under a minute and now records its first error messages in `factory_report.json`.

## Shrey/Claude — paper check after Atul's Nov 4 pushes: draft v2 already covers his review; manifest gaps filled, November 4

Pulled Atul's PRs #10 and #11 (T1 weight attribution; no code changes). `paper_draft.md` v2 (Nov 2–3 commits caf7d83 … 226c95f) already applies every Shrey-side item of his Nov 2 review: narrowed abstract and conclusion, a population table (41/51 swaps from old-54 v7 repeats), the checker gaps, the identity-control description, empty-patch counts instead of "16 wrong patches", the updated LoRA paragraph, verified reference titles, pre-registration deviations, and source-level plus blinded second reads. Body: 2,987 whitespace words with tables, 2,660 without (limit 3,000; the official editor's count still needs checking). **Fixed today in `evidence_manifest.md`:** rows for §6 adapter loss (T1, LP1), §8 edit timing (MM1), §8 blinded read, and the run and leaderboard numbers; plus deviation 8, since G1 was registered with the k_eq_v copy but ran the raw adapter after LP2. **Still for Shrey:** count words in the official paper-track editor and confirm the submission mechanics there (deadline Nov 12 23:59 UTC).

## Shrey/Claude — LT1 result: the adapter costs +11% decode / +3% prefill at concurrency 1 (≈ +0.8 h per 120 tasks); module count doesn't matter; v14 must sit within 0.8 h of the 12 h cap, November 3

`gemma4-lora-timing` v1 (rc 0, 0.35 h ≈ 0.7 quota-h, 36 timed calls). Decode tok/s, base / rs2_lora / rs2_attn: 2k 38.6 / 34.1 / 34.3; 8k 36.3 / 32.5 / 32.5; 16k 34.8 / 31.3 / 31.3; 24k 32.9 / 29.8 / 29.8. **Decode slowdown 1.10–1.13×** (predicted 1.3–1.8: wrong, much smaller). **Prefill slowdown 1.03×.** Attention-only (230 modules) costs the same as all 410 modules: the overhead is a fixed per-step cost of serving any LoRA (punica path, rank padded to 128), not proportional to adapter size. So an attention-only retrain buys no time. **Projection:** v14 spends ≈ 7.1k completion tokens per task (86% of its 231 s mean is decode); at 35.6 → 31.9 tok/s that is +23.5 s decode + 0.4 s prefill per task, **≈ +0.8 h per 120 tasks**. **Pre-registered rule:** ≤ +1 h → "resubmit v18 unchanged is plausible (still at v14's margin)". But v18 did time out, so v14's own scorer runtime must already be above ≈ 11.2 h (or the hidden tasks run longer than new-60). The binding constraint is v14's margin, not the adapter: resubmitting v18 unchanged would most likely time out again (deviation from the rule's wording, recorded). **Lever:** decode tokens. Any adapter needs ≥ ~10–15% fewer completion tokens per task (e.g. a lower thinking budget than 4,096, or fewer calls), and that change needs its own local check, because v14 itself has no measured scorer margin. Result: `results/runs/lt1/l4_v1_report.json`.

## Shrey/Claude — LT1 pushed: `gemma4-lora-timing` v1 on 4×L4, November 3

Quota checked by Shrey. Base / rs2_lora / rs2_attn prefill and decode at concurrency 1 on the scorer's server; expected ≈ 30 min ≈ 1 quota-h, budget cap 1.5 h. Results to follow.

## Shrey/Claude — LT1 (LoRA serving cost at concurrency 1) built and pre-registered; CPU dry run passes; ready for quota check, November 3

`evalkit/lora_timing.py`: the scorer's exact vLLM server, one request at a time, raw-token /v1/completions on prefixes (2k, 8k, 16k, 24k) of the longest RS2 val episode (26,446 tokens), a nonce token per call so nothing is cached across calls; prefill (max_tokens 1), then 256 decode tokens (ignore_eos); 3 repeats; arms base / rs2_lora (410 modules) / rs2_attn (T1's q/k/v/o only, 230 modules, built in-kernel; cost only, behaviour not evaluated). Projection basis from v14's local new-60 traces: ≈ 7.1k completion tokens and 25 LLM calls per task (mean 231 s), so decode speed dominates. Dry run `gemma4-lora-dry` v4 (free, all three steps rc 0): both adapters discovered, 4 lengths. L4 `kaggle/eval_l4/lora_timing_kernel` (`gemma4-lora-timing`): ≈ 30 min ≈ 1 quota-h, budget cap 1.5 h. Waiting for Shrey's quota check.

## Shrey/Claude — v18_rs2_lora LB: notebook timed out (no score), November 3

Ref 57892829 shows COMPLETE with an empty score; Shrey saw "notebook timed out" on Kaggle, so the run exceeded the 12 h cap. The same caps (8 min, 28 calls) finished for v14 (0.17), so the adapter's serving cost is the likely cause. Local v14 at concurrency 1 (new-60) averages 231 s of agent time per task (7.7 h for 120 tasks); the scorer adds container setup and verification per task under gVisor, so v14 was probably already close to 12 h. G1 measured only +6% median task time with the adapter, but at concurrency 6, where batching hides per-token LoRA cost. At concurrency 1, every decode step pays the LoRA kernels on 410 modules, and the scorer serves with `max_lora_rank 128`. **Lowering the time cap is not the lever:** on v14's new-60 runs, a 5 min cap saves only 6% of agent time and drops 4 of 30 wins (6 min: 2%, 3 wins). **Unmeasured:** the LoRA slowdown at concurrency 1 under the scorer's settings. That number decides whether any adapter can fit. Lesson for the runtime rule: the nominal check (caps × 120) and G1's batched timing both missed this; adapters need a concurrency-1 timing before any LB use.

## Claude — MM1: edit chronology re-derived (Atul review item 4), November 3

- New tagger `analysis/mutation_test_metrics.py` (run_command-aware writes; test invoked vs test returned PASS; final-patch coverage kept separate). Ran on Kaggle CPU kernel `shreysharma07/gemma4-mutation-metrics` v2 over v7 and v16 new-60. Summary: `results/runs/mutation_metrics/`; row MM1 in `experiments.md`.
- Result (heuristic): the tagger saw writes to all 159 final-patch source files. A test ran after the last source mutation in 5–13% of tasks; one returned PASS in ≤5%. Agents mostly re-run their own scripts instead. The old analyzer missed most edits (it saw edits in 7% of v7 tasks).
- **v14 added (Nov 3, approved upload):** private dataset `shreysharma07/gemma4-v14-new60-traces`, kernel v3. Test run after last source mutation 10% resolved / 7% unresolved; passing test after it 0%; inside the 5–13% range.
- Paper: no current sentence depends on edit chronology. The "15 touched some sites" and "9 edited elsewhere" figures come from final-patch coverage and stand.

## Shrey/Claude — paper wind-up: evidence manifest, deviations, blinded second read, November 3

- **Evidence manifest:** added `research_deliverables/evidence_manifest.md`, which maps each paper claim to its pre-registration commit, result commit and aggregate files.
- **Deviations:** the manifest lists seven pre-registration deviations:
  - A4 falls back to dropping module-level hunks;
  - A12 was replaced by A12v;
  - the identity control is a textual re-splice;
  - the reverse-coupling flag was added post hoc;
  - the source read was not pre-registered;
  - E0a/E0b predictions were committed with their results;
  - old-54 dominates the populations.
- **Paper:** §2 names the deviations and §8 notes the blinded second read. Both are synced to the doc (rev 32). The paper is 2,956 words before references.
- **Blinded second read:** a separate Claude agent re-read the ten A12v hybrids without access to the earlier verdicts or stored labels. Its verdicts match on 8 of 10. For 014 it adds an intrinsic bug to composition; for 100 it labels the case interface rather than intrinsic plus interface.
- **Still running:** Atul's item 4 (edit/test metrics independent of the old tagger) is delegated to an agent working on Kaggle CPU.

## Shrey/Claude — A12v source read of Atul's ten hybrids: 8 intrinsic, 1 wording-only, 1 composition, November 2

Read each of the ten hybrids in Atul's sample as a gold-vs-hybrid patch diff against the failing assertions (no rerun; `research_deliverables/a12v_source_adjudication_2026-11-02.md`). **Intrinsic (agent's own function computes what the assertion rejects):** fastapi_14986, requests_7328 (never sets `resp.history`; Atul's "inconclusive" settled), fastapi_14455 (the `ERROR` is inline-snapshot's teardown echo), rich_3506, rich_3061, rich_4006, rich_3675, and rich_3676 (stringified notes, plus `None` where gold's renderer iterates a list). **Wording only:** fastapi_14479 (logic identical to gold). **Composition:** fastapi_14609 (calls `v1.ModelField`, which gold removes; already reverse-coupling flagged). Two new static-screen gaps: module attributes and field type contracts. Unblinded single reader; Atul to check. 43/51 unchanged. Paper §4.2 and limitations updated; the Claude Doc is synced.

## Shrey/Claude — paper draft v2 after Atul's Nov 2 peer review; A12v hybrids archived, November 2

**Atul's review** (`research_deliverables/atul_paper_peer_review_2026-11-02.md`, PR #9): major revision, numbers reproduce, claims overstated. Applied his mandatory paper items (1, 3, 5, 6) in `paper_draft.md` v2 (commit caf7d83): abstract/conclusion narrowed to static-screened gold-background target-test failures; a population table (completion 26 = v14 3 / v7 new-60 7 / old-54 repeats 16; swaps 51 = 4 / 6 / 41); the screens' known gaps (default values, nested scope, sync/async) and that the identity control only re-splices the span; his ten-case read (7 substantive, 1 inconclusive, 1 message-only, 1 composition); thinking paragraph replaced by empty 15→5 and non-empty unresolved 22→25 (the undefined "16 wrong patches" dropped); LoRA paragraph updated with G1; all 16 reference titles from his arXiv check. ~2,850 whitespace tokens before references (v1: 3,035). The Claude Doc copy is synced.
**Hybrids (his item 2):** the committed `results/runs/a12v/hybrid_patches.tgz` held 11 per-task patches, not the hybrids. All 105 built hybrids were already downloaded in `data/runs/a12v/siteswap2/patches/`; the archive is now those 105 (commit 0d5e9ce), including his ten case IDs. Source-level adjudication of the ten is still open (Atul + Shrey). His item 4 (edit/test metrics without the old trace analyzer) is his.

## Shrey/Claude — G1 overflows are a shared 24.6k prompt ceiling, not the adapter; v18_rs2_lora submitted to the LB (ref 57892829), November 2

**Overflow diagnosis** (`analysis/context_overflow.py` on G1's 190 traces, stdlib, ~3 MB): the largest prompt in any task is 24,572 tokens = 32,768 − v14's `max_output_tokens` 8,192. vLLM rejects any request whose prompt + reserved output exceeds 32k, so **the effective prompt ceiling is 24,576** in both arms. Overflowed tasks hit it at 20.9–24.6k (a big tool output on the last turn), and none of them resolved. Per task the adapter fills context no faster: paired medians lora − base: peak prompt +239 tokens (lora higher on 53%), completion tokens −16, tool output +289 chars, steps −1; sub-agent unused in both. Overflow discordance is lora-only 10 vs base-only 4 (McNemar p 0.18): not significant. So G1's 12 vs 18 is mostly noise on top of a structural ceiling that costs both arms 13–19% of tasks. This is a real lever for later (not one change for today): the ceiling comes from the 8k output reservation (the rule is never below 8,192 with thinking on), so the fix belongs in the policy (stop exploring and submit before ~20k) or in output size, not in the cap.
**Submission (Shrey asked for today's slot):** `dist/v18_rs2_lora/submission.zip` (183 MB): `submissions/v18_rs2_lora` + `adapters/rs2_lora` = T1's final export (SHA-256 2b22c3f3…, 820 tensors, no k_eq_v copy). Byte-identical, file for file, to the package G1 ran through the official Evaluator (scorer path verified: the `adapter:` route, adapter loading, all 95 tasks). Allowed extensions only (yaml, md, json, safetensors), < 3 GiB. **Runtime:** v14's caps (8 min, 28 calls) × 120 = 16 h nominal worst case, the same as v14, which scored 0.17 within the cap; G1 measured +6% median task time with the adapter at concurrency 6. Submitted Nov 2 02:53 UTC as ref **57892829** (0 left today). The LB compares against v14 0.17 / v17 0.18; 1 task ≈ 0.8 pp, so ±2 tasks is noise.

## Shrey/Claude — G1 result: v14 + rs2_lora 42/95 vs v14 40/95 on held-out toolz + pathspec (+2, McNemar p 0.75): inconclusive; LoRA arm overflows the 32k context more (18 vs 12), November 2

`gemma4-lora-gate` v1 (rc 0, all 95 tasks in both arms, RUN_DONE 3.7 h ≈ 7.4 quota-h). **Paired:** base 40 (= R2's 40/95), lora 42; lora-only 6, base-only 4, **McNemar p 0.75**. By lib: toolz 21 → 23/48, pathspec 19 → 19/47; by kind: single 26 → 24/35, pair 12 → 15/43, triple 2 → 3/17. **Behaviour:** median task 328 → 349 s (+6%; the LoRA arm's blocks ran 47–55 tasks/h vs 51–61), median tool calls 24 → 22, call-cap hits 28 → 22, time-cap hits 2 → 4, empty patches 8 → 9. **Context overflows (litellm ContextWindowExceeded, 32k):** base 12, **lora 18** (8 in both); 2 of the 4 base-only wins are lora overflows. So the adapter's 41% val-loss gain has not turned into resolves at this n: it makes slightly fewer, slower calls and runs out of context more often. **Pre-registered rule:** +1 to +4 → inconclusive → new-60 at the scorer's conditions (concurrency 1, 8 min) before deciding. Open question for the next training run: why the trained policy fills context faster (longer thinking or tool outputs? the RS2 episodes were ≤ 28k, and overflow runs were never in training). Result: `results/runs/g1/l4_v1_report.json` (report + per-task rows).

## Shrey/Claude — G1 pushed: `gemma4-lora-gate` v1 on 4×L4, November 1

Quota checked by Shrey. v14 vs `v18_rs2_lora` (raw adapter) on the 95 held-out toolz + pathspec tasks; expected ≈ 4.3 h ≈ 8.6 quota-h, budget cap 10.5 h. Results to follow.

## Shrey/Claude — G1 rebuilt with the raw adapter; CPU dry run v3 passes; ready for quota check, November 1

k_eq_v copy is off by default (evalkit fetch + trainer export; `kvdup.py` is opt-in). `gemma4-lora-dry` v3 (free, both steps rc 0): 95 held-out tasks (toolz 48, pathspec 47); base arm has no adapter, lora arm ships `adapters/rs2_lora` as exported (244,982,352 bytes = 820 tensors, no v_proj). L4 `kaggle/eval_l4/lora_gate_kernel` (`gemma4-lora-gate`): v14 vs `v18_rs2_lora`, alternating blocks of 24, 12 min cap, concurrency 6, ≈ 4.3 h ≈ 8.6 quota-h, budget cap 10.5 h. Waiting for Shrey's quota check.

## Shrey/Claude — LP2 result: HF agrees with vLLM; removing the global layers' V delta slightly lowers held-out loss → G1 runs with the raw adapter, November 1

`gemma4-vablate` v1 (rc 0, 47.9 min ≈ 1.6 quota-h). Adapter loaded: 820 tensors, 10 global layers patched. **Reproduction:** full 0.06661 (T1 end 0.0666), base 0.10109 (T1 start 0.1011), full_again == full exactly. **Ablation (NF4 + HF):** v_base **0.06637** vs full 0.06661: −0.00024 pooled (−0.36%), better on 26/40 episodes (65%), median −0.27%. vLLM (LP1) gave the same direction and size: raw − kv = −0.00017 (−0.3%), raw better on 29/40. **Pre-registered rule:** v_base < full pooled and on ≥ 60% of episodes → HF agrees with vLLM: the k_eq_v copy reproduces HF's forward, and the V delta itself slightly hurts on held-out episodes → **G1 with the raw adapter**, which is what the scorer serves with no extra step. So the copy is turned off by default: evalkit no longer adds it to fetched adapters, and the trainer export no longer writes it; `evalkit/kvdup.py` stays for opt-in use. A later training run could adapt K only on global layers (train = serve with no copy); not needed now, since the gap is 0.3%. Result: `results/runs/lp2/l4_v1.json`.

## Shrey/Claude — LP2 pushed: `gemma4-vablate` v1 on 4×L4, November 1

Quota checked by Shrey. Full / v_base / full_again / base val loss on the NF4 training stack; expected ≈ 45 min ≈ 1.5 quota-h, budget cap 1.5 h. Results to follow.

## Shrey/Claude — LP2 (HF-side V-delta ablation) built and pre-registered; CPU smoke passes; L4 notebook ready (not pushed), November 1

Required by LP1's rule (kv > raw → debug before G1), as Shrey decided. `trainkit/vablate.py` loads T1's adapter into the training stack (NF4 + HF + LC1 fixes) and scores the 40 RS2 val episodes (pooled + per episode) as: full (as trained), v_base (global layers' V = base k_proj(x) via `object.__setattr__(attn, "v_proj", k_proj.base_layer)`, K keeps the delta: the vLLM raw forward), full_again, base (lora_B zeroed). Smoke `gemma4-vablate-smoke` v1 (CPU, free, tiny model, random LoRA, real RS2 tokens; rc 0): with the global k_proj delta zeroed the patch is exact (max per-episode diff 0.0); with it, v_base moves the loss (−0.0018 pooled); full_again == full exactly; 40 episodes. L4 `kaggle/train/l4_vablate` (`gemma4-vablate`, attaches T1's output): ≈ 45 min ≈ 1.5 quota-h, budget cap 1.5 h. Waiting for Shrey's quota check. Smoke: `results/runs/lp2/smoke_v1.json`.

## Shrey/Claude — LP1 result: T1's gain survives the served W4A16 base (−41% val loss, 40/40 episodes); the k_eq_v copy does not help (kv 0.3% worse than raw), November 1

`gemma4-lora-probe` v1 (rc 0, 35.5 min ≈ 1.2 quota-h, no OOM; engine load 261 s, ≈ 1,120 tok/s prefill with prompt logprobs). 40 val episodes, 612k tokens. **Weighted val loss on W4A16:** base **0.0866**, raw 0.0508, kv 0.0509 (NF4 training base: 0.1011 → 0.0666). **NF4 → W4A16 is not a problem:** the served base is already 14% better than NF4 (fewer rounding errors on the QAT weights), and the adapter's gain is larger there (41% vs 34%); every episode improves (per-episode gain 34–50%, median 41%). **k_eq_v:** kv is above raw by 0.00017 pooled (0.3%) and on 29/40 episodes (median +0.7%, sign test p ≈ 0.006): small but consistent. So copying the global-layer k_proj LoRA into V, which reproduces the training forward exactly on paper, scores slightly worse on held-out episodes than leaving V unadapted. Not explained yet; candidates: the V-side delta partly fits NF4 rounding of the K weights, or vLLM's v slice differs from HF's V in a way the source read missed. Either way, both adapters give the same ~41% and the difference is far below what G1 can see. **Pre-registered rule:** "kv > raw → the copy is wrong, debug before G1". It fired, narrowly. **Proposal (needs Shrey):** run G1 with the raw adapter (lowest served loss, and exactly what the scorer serves without extra steps), log the rule deviation, and leave the k_eq_v question to a later HF-side ablation (val loss with the global V delta removed on the NF4 path). Result: `results/runs/lp1/l4_v1_report.json`.

## Shrey/Claude — LP1 pushed: `gemma4-lora-probe` v1 on 4×L4, November 1

Quota checked by Shrey. Base / raw / kv weighted val loss on the served W4A16 base; expected ≈ 45 min ≈ 1.5 quota-h, budget cap 1.5 h. Results to follow.

## Shrey/Claude — vLLM drops T1's LoRA from V on the 10 global layers (fixed by a k_proj→v_proj copy); LP1 probe + G1 gate built, CPU dry run passes, November 1

**k_eq_v (read from the v0.19.1 and transformers 5.13.1 source):** HF's global layers have no v_proj and use V = k_proj(x) (then v_norm), so T1's k_proj LoRA moved K and V in training. vLLM loads the K weights into both the K and V slots of a packed qkv_proj and applies LoRA per slice (q/k/v); with no v_proj LoRA, the V slice serves base weights only, so 10/60 layers silently lose the adapter on V. **Fix:** copy each global layer's k_proj lora_A/B to v_proj (`evalkit/kvdup.py`, stdlib only; trainer export does the same from now on). On T1's final adapter: layers 5, 11, …, 59, 820 → 840 tensors, originals byte-identical. Every adapter evalkit fetches now gets the copy (a no-op once v_proj is present). The ADK-side `adapter:` route is unchanged. **NF4 vs W4A16:** T1 trained on the bf16 QAT weights (`qat-q4_0-unquantized`) quantised to NF4; the scorer serves the int4 W4A16 export of the same QAT weights. Both are 4-bit approximations of one bf16 model, but with different grids, so the adapter partly fits NF4's rounding. It is measured, not argued: **LP1** (pre-registered) scores the 40 RS2 val episodes by vLLM prompt logprobs on the served base for base / raw / kv (≈ 1.5 quota-h). **G1** (pre-registered, only if LP1 passes): v14 vs `v18_rs2_lora` (v14 + `adapter: rs2_lora` on the main agent) on the 95 held-out toolz + pathspec factory tasks with R2's rewritten issues, alternating blocks, 12 min cap, concurrency 6 (≈ 4.3 h ≈ 8.6 quota-h). **CPU dry run** `gemma4-lora-dry` v2 (free, both steps rc 0): 40 val episodes, 612k tokens, max 26,446; kv copy as above; 95 tasks (toolz 48, pathspec 47) with snapshots; base arm has no adapters, lora arm ships `adapters/rs2_lora` (official `discover_adapters`). R2 shard 1 is read from Atul's shared output `atulbaliyan/gemma4-factory-rollout-s1`. **Runtime note for any LB use of v18:** v14's cap is 8 min × 120 = 16 h nominal worst case (median ≈ 5.5 min); G1 reports the LoRA arm's task-time change. Waiting for Shrey's quota check to push LP1 (`kaggle/eval_l4/lora_probe_kernel`). Dry reports: `results/runs/lp1/`.

## Shrey/Claude — T1 result: RS2 LoRA trains cleanly at full context; val loss −34% (0.1011 → 0.0669 after epoch 1 → 0.0666 at end), November 1

`gemma4-train-rs2-lora` v1 (rc 0). ≈ 4.8 h wall ≈ 9.6 quota-h (trainer 284 min + ~5 min setup). Plan as predicted: 203 train episodes → 200/epoch, 0 dropped for length (max 26,831), 50 optimizer steps, 4.95M tokens processed. **Memory:** peak 17.47 GiB/rank on every step (prediction ≤ 17: just over, 5 GiB headroom on the 22.5 GiB L4); host min available 101 GB, max RSS 59 GB. **Speed:** median 344 tok/s total (284 at 26.8k, 368 at 6.5k; prediction 280–330). **Stability:** no NaN; grad norm median ~0.5, spikes 3.5 (step 10), 18.4 (step 37, short 6k step), clipped at 1.0. **Loss:** train mean 0.0756 epoch 1 → 0.0494 epoch 2; **val 0.1011 → 0.0669 (−33.8%) → 0.0666 (−34.1%)**. Val beat the 5–20% prediction but epoch 2 bought only 0.4% val while train fell 35%: the model is starting to memorise the 200 episodes, and a third epoch would not help. Both exports ok (410 modules, 820 tensors, 245 MB, PEFT shapes ok). **Decision rule:** val dropped ≥ 3% without rising → the final adapter goes to the local paired eval on v14 (held-out toolz/pathspec gate, then new-60). **Caveat:** val loss is on successful on-policy episodes; part of the drop is likely format/boilerplate tokens, so it does not prove a better agent. **Before the eval:** check that vLLM applies the k_eq_v LoRA delta to V on the global layers, and the NF4 (train) vs W4A16 (serve) base mismatch. Summary: `results/runs/t1/l4_v1_summary.json`.

## Shrey/Claude — T1 pushed: `gemma4-train-rs2-lora` v1 on 4×L4, November 1

Quota checked by Shrey. 2 epochs of RS2 whole episodes ≤ 28k, all LC1 fixes; expected ≈ 5 h wall ≈ 10 quota-h, budget cap 10.5 h. Results to follow.

## Shrey/Claude — T1 (first RS2 LoRA) pre-registered; CPU smoke on the real RS2 file passes; L4 notebook ready (not pushed), November 1

T1 in experiments.md: whole RS2 episodes ≤ 28,672 tokens, all LC1 fixes, r16 α32, lr 1e-4 cosine, batch 8 episodes, 2 epochs (~50 steps), val + export after epoch 1 and at the end. Builder: `make_train_notebook.py rs2` attaches the `gemma4-rftset-rs2` kernel output; `--max-len`; per-adapter smoke slug. Trainer: no duplicate val/export on the last step. Smoke `gemma4-train-smoke-rs2-lora` v1 (CPU, free, tiny model, real RS2 tokens folded to its vocab, 4 episodes): rc 0; plan 2 steps, 40 val episodes, 0 dropped for length; steps at 8k and 12.5k tokens, grad norm 2.1–2.2; val start/end weighted; 3 exports (41 modules, PEFT keys, shapes ok). L4 notebook `kaggle/train/l4_rs2_lora` (`gemma4-train-rs2-lora`): expected ≈ 5 h wall ≈ 10 quota-h, budget cap 10.5 h. Waiting for Shrey's quota check. Smoke report: `results/runs/t1/smoke_v1_report.json`.

## Shrey/Claude — LC1 L4 v7: HF vs HF + 1-ulp noise has LoRA-grad cosine 0.005 → attention fix accepted (no worse than HF); StreamCE exact again, November 1

`gemma4-lc-probe` v7 (rc 0, ~17 min of tests ≈ 0.6 quota-h; LC1 total ≈ 5.5). Host min available 152.8 GB on every rank.
**D at 4k (LoRA-grad cosine / norm ratio / |Δloss|):** off_again vs off 0.99994 / 1.009 / 0; **off_noise1 vs off 0.005 / 1.72 / 3.1e-4; off_noise2 vs off −0.003 / 1.21 / 6.9e-4; noise2 vs noise1 0.013 / 0.70 / 9.9e-4**; attn_b1024 vs off 0.019 / 0.30 / 3.6e-4; attn_b512 vs off −0.007 / 0.61 / 6.8e-4; b512 vs b1024 0.037 / 2.02 / 3.2e-4. Perturbing HF's own attention by ≤ 1 bf16 ulp moves the gradient as far as our fix does, so by the pre-registered rule the attention fix is **accepted**: it is as good as HF's path, and every LC1 fix is now exact or rounding-equivalent. **Caveat for training:** a single 4k sequence's LoRA gradient (loss 0.124, LoRA B std 1e-3) has a direction set by bf16 rounding on any path, HF included; the loss itself is stable to ~0.5%. Expected gradients over many tokens and steps should still be meaningful, but it argues for watching val loss closely, keeping grad clipping, and not reading single-step grads. **A:** StreamCE |Δloss| 2e-7, cosine 0.99999 (repeat of v6). Result: `results/runs/lc1/l4_v7_noise_control.json`. **Next:** set up RS2 training, whole episodes ≤ 28,672 tokens (~5.8 quota-h per epoch).

## Shrey/Claude — LC1 noise control built; CPU smoke v8 passes, L4 D+A rebuilt (not pushed), November 1

`fix_attention.NOISE = (rel, seed)` (probe only) multiplies every attention output, HF's or ours, by 1 + rel·U(−1, 1), fixed per (seed, layer) so checkpoint recompute sees the same noise. L4 test D now adds off_noise1 and off_noise2 (HF path, rel 2^-8 ≈ 1 bf16 ulp) and the pairs noise1 vs off, noise2 vs off, noise2 vs noise1. Smoke v8 (CPU, free, rc 0): S_exact still all pass; **S_noise**: the noisy new stack matches the noisy reference exactly, twice (loss diff 5e-7, cosine 1.0, worst 2e-5), so the noise is consistent under FSDP and checkpoint recompute. For scale (fp32 tiny model), noisy vs clean reference: cosine 0.994, worst tensor 0.13. **Pre-registered for L4:** if HF vs HF+noise cosine is ≲ 0.3 (like b512 vs b1024, −0.53), the 4k gradient is rounding-chaotic and the attention fix is accepted as no worse than HF; if it stays ≳ 0.95, the fix has a real defect and must be debugged before training. ~0.6 quota-h. Result: `results/runs/lc1/smoke_v8_noise.json`.

## Shrey/Claude — LC1 L4 v6 (rounding control D+A): StreamCE exact; attention fix block size alone changes the 4k LoRA gradient (cosine −0.53), November 1

`gemma4-lc-probe` v6 (rc 0, ~14 min of tests, ≈ 0.6 quota-h; LC1 total ≈ 4.9). Host RAM fine with train mode: RSS 5–8 GB/rank after load, min node available 152 GB.
**A (StreamCE, 1,974 trained tokens, multi-tile on GPU):** loss diff 3e-7, grad cosine 0.99999, worst tensor rel 0.004. **Exact.**
**D (4k, LoRA B randomized std 1e-3; LoRA-grad cosine / norm ratio / loss diff):** off_again vs off 0.9999 / 1.008 / 0 (backward not bit-deterministic: worst tensor 0.07); attn_b1024 vs off 0.040 / 2.13 / 6.3e-4; attn_b512 vs off 0.235 / 0.70 / 9.9e-4; **attn_b512 vs attn_b1024 −0.53 / 0.33 / 3.6e-4.** b512 and b1024 are the same math with different summation order, and they disagree with each other as much as either disagrees with HF. So the in-model gap is consistent with rounding amplified by a chaotic gradient (loss 0.124: few high-loss tokens dominate), not with a masking bug (U is exact at real shapes, R shows identical masks). Not yet proven: the HF path has not been perturbed by bf16-ulp noise as a control. If HF-vs-HF+ulp also gives cosine ≈ 0, any bf16 path is equally good and the per-sequence gradient direction is rounding noise. Result: `results/runs/lc1/l4_v6_rounding.json`.

## Shrey/Claude — LC1 smoke v7 (train-mode fix): all CPU checks pass with gradient checkpointing active, November 1

`gemma4-lc-probe-smoke` v7 (CPU, free) with `fm.train()` after build. U attention: lc bias/bool and HF dense identical to the fp32 reference (fwd rel 0.0, q/k/v grad cosine 1.0, sliding and global, T 100/103). S_exact: all six fix combinations (all, each fix left out, none) match the reference (loss diff 7e-7, cosine 1.0, worst tensor rel ≤ 1.5e-5). S_opt: ShardedAdamW step identical (max param diff 0.0). S_train: 4-step plan runs, rc 0. So the eval-mode bug was the only problem v7 targeted; the L4 rounding control (D+A, ~0.5 quota-h) is ready to re-push and needs a quota check. Result: `results/runs/lc1/smoke_v7_trainmode.json`.

## Shrey/Claude — LC1 L4 v5: host OOM explained: model was in eval mode, so no gradient checkpointing, October 31

`gemma4-lc-probe` v5 (D+A retry with the host watch; ~0.25 h ≈ 0.5 quota-h; LC1 total ≈ 4.3). After load RSS 5.2 GB/rank (malloc_trim freed nothing: load-time RSS 58.8 GB was the mmapped shards), node 165 GB free. During the first 4k fwd of test D, RSS rose 5 → 43 GB per rank at ~1 GB/s until a rank was killed (node free 12 GB). **Cause:** the trainer never called `fm.train()`; `from_pretrained` returns eval mode, where HF's GradientCheckpointingLayer does not checkpoint, so save_on_cpu offloaded every layer's saved tensors (incl. dequantized weights). v2/v3 escaped because test A toggled eval→train before the 4k tests; real training escaped because `validate("start")` ends with `train()`. The CPU smoke exactness tests also ran without checkpointing (L4 v2/v3 B covered the checkpointed paths: bit-identical). Fix: `self.fm.train()` right after wrapping.

## Shrey/Claude — LC1 L4 v4 (rounding control): rank 1 SIGKILLed for host RAM 50 s after load, no results, October 31

`gemma4-lc-probe` v4 (tests D+A; ~0.25 h session ≈ 0.5 quota-h; LC1 total ≈ 3.8). Load 450 s, 4.16 GB/rank GPU; rank 1 SIGKILL (host OOM) ~50 s later, during the first 4k fwd+bwd of test D; no test finished. v3 ran the same 4k step (pageable offload) fine after other tests, so host RAM right after load is the unknown. Fix: `gc` + `malloc_trim(0)` after building the model (freed load-time heap back to the OS), RSS before/after trim and node MemAvailable logged in the model event, and a 5 s per-rank host watch written to `train_out/host_rank{r}.json` (survives SIGKILL). The trainer gets the same, since a real run would hit this too.

## Shrey/Claude — LC1 real-width CPU diagnostic: attention fix agrees with HF to fp32 rounding; the 4k cosine is likely bf16 rounding, October 31

Smoke v4 (CPU, free): 3-layer Gemma-4 at the real width/config (2 sliding + 1 full, random init, fp32, T=2100), attn off vs on. Layer 0 gets bit-identical q/k/v in both modes; HF's sliding mask = our rule (0 disagreements); `dropout` 0, `scaling` 1.0, only extra kwarg `position_ids`. On the same inputs, our attention vs HF's: **global layer bit-identical (0.0); sliding 2.2e-5 relative** — summation order over large logits (QK-norm + scaling 1.0 → logits std ~16). Layer outputs diverge ×7 per layer in this random net (4.3e-4 → 3.1e-3 → 9.7e-3). No semantic difference found. All-off vs all-off on L4 is bit-identical, so it never measured rounding sensitivity; mlp_tile/norm_ckpt/no_kv_store pass because they are bit-identical, not because the metric tolerates rounding. **Next (needs a go, ~0.5 quota-h):** L4 control D at 4k — off vs attn(blocks 1024) vs attn(blocks 512, same math, different rounding); if 1024 vs 512 is as far apart as on vs off, cosine cannot judge the fix. Plus StreamCE check on a window ending at the last trained token.

## Shrey/Claude — LC1 L4 v3: 28k and 32k fit; attention kernels exact in isolation but the model still differs with the attn fix, October 31

`gemma4-lc-probe` v3 (rc 0, ~0.7 h session ≈ 1.4 quota-h; LC1 total ≈ 3.3). **Memory (all fixes, real tokens, pageable offload): T=28k peak 16.63 GiB (reserved 21.59), 72.3 tok/s/rank; T=32k peak 18.30 GiB (reserved 21.63), 68.4 tok/s/rank**; node MemAvailable after forward 90.7 / 79.6 GB (host OOM fixed). ShardedAdamW step after 32k: 0.38 s. Prediction (≤20 GiB at 28k, 32k may fit) held.
**Attention unit test (no model, real head shapes, bf16 on the mem-efficient kernel vs fp32):** lc bias-mask, lc bool-mask and HF dense-mask give identical errors (fwd rel 0.0034, q/k/v grad cosine 0.99999) at T 4096 and 4100, sliding and global. So the kernels and mask alignment are fine. **Yet in the model at 4k: attn on vs off LoRA-grad cosine 0.097, loss +5.9e-4** (other fixes exact again: 0.99991–0.99995 vs noise 0.9999). HF's sliding rule is the same as ours (q−W < k ≤ q, masking_utils.py:99). The difference must be in what the model hands attention in the two modes → free CPU diagnostic next (3-layer real-width model, both modes, per-layer diffs + captured attention arguments). StreamCE test still vacuous on rank 0 (episode tail all context).

## Shrey/Claude — LC1 L4 v2: 24k fits at 14.95 GiB and runs faster than 8k; attention fix NOT exact; host OOM at 28k, October 31

`gemma4-lc-probe` v2 (~0.75 h session ≈ 1.5 quota-h; LC1 total ≈ 1.9). Load 518 s, 4.44 GiB/rank after wrap.
**Memory/speed (all fixes on, real RS2 tokens):** T=8k peak 8.24 GiB (reserved 11.3), 97.7 tok/s/rank; **T=24k peak 14.95 GiB (reserved 19.6), 81.1 tok/s/rank = 324 tok/s total** (old 8k stack: ~290 tok/s, 17.6–18.9 GiB). Prediction ≤17 GiB at 24k held. **28k: rank 1 SIGKILLed** after 24k — host RAM, not GPU: save_on_cpu pinned blocks round up to powers of two (~30 GB/rank at 28k) + pinned heads; no 28k/32k data.
**Exactness at 4k (cosine of LoRA grads vs all-off; noise floor off vs off_again 0.99987):** mlp_tile 0.99992, norm_ckpt 0.99986, no_kv_store 0.99987, all loss diffs 0 → exact. **attn 0.5545, loss +5.8e-4 → NOT exact** (all-on 0.556, same). CPU smoke had passed it (math kernel, window 16, one global KV head), so the fault is GPU-specific or in a case the smoke shape cannot show (prime suspect: the block mask's unaligned 2047-wide bool mask on the memory-efficient kernel).
**StreamCE test vacuous:** first 2,049 tokens are all prompt (n_trained 0 → NaN).
**v3 changes (smoke first):** attention unit test vs an fp32 reference at real head shapes (T 4096 and 4100) for lc bias-mask / lc bool-mask / HF dense-mask, forward error + q/k/v grad cosine; block mask now additive in q's dtype with a 16-aligned row stride; save_on_cpu pageable (pin_memory=False) in probe and trainer; StreamCE test on the episode's last 2,049 tokens; scan only 28k/32k with node MemAvailable after forward.

## Shrey/Claude — LC1 L4 v1 crashed at the first forward (embed_scale left on GPU), October 31

`gemma4-lc-probe` v1: model load 453 s, 410 LoRA modules / 122.4M LoRA params, **4.16 GB/rank after load** (was 4.64: the tied head now lives in host RAM). First forward failed in `HostEmbedding`: `embed_scale` is a GPU buffer, the lookup is on the CPU (the CPU smoke could not see this). ~0.2 h session ≈ 0.4 quota-h. Fix: keep the scale on the CPU; v2 pushed.

## Shrey/Claude — LC1 long-context fixes built; CPU smoke passes (v2), L4 probe ready, October 31

Built per the 4-agent plan, each fix its own module and notebook cell: `trainkit/fix_attention.py` (block-local sliding attention + per-KV-group global attention, no dense masks; unused full-length K/V store off), `fix_mlp.py` (4096-token tiles, each a checkpoint), `fix_norm.py` (checkpointed RMSNorm), `fix_head.py` (tied embedding/lm_head in pinned host RAM, two-pass streamed softcapped CE), `fix_lora.py` (LoRA FSDP-ignored + replicated, fp32-master ShardedAdamW, loss ÷ the step's total weight). Trainer: `data.py` reads rs2.npz float weights (were collapsed to 0/1), drops episodes > max_len 28672, length-bucketed step plan; export reads the replicated LoRA directly. Probe `trainkit/lcprobe.py`, pre-registered as LC1 in experiments.md.
**Smoke `gemma4-lc-probe-smoke` v2 (CPU fp32, tiny Gemma-4, window 16, tile 32, T=100, 2 gloo ranks): rc 0.** New stack vs plain HF autograd on an unpatched copy: cosine 1.0, |Δloss| 7e-7, worst tensor rel 1.5e-5 — for all fixes on, each runtime fix off alone, and none. ShardedAdamW step == torch AdamW + clip (max param diff 0.0, same grad norm). End-to-end train on a synthetic rs2 file: plan 4 steps, val start/end, export 41 modules (6 layers × 7 − 1 global v_proj), key format unchanged. v1 differed only in the optimizer test (the reference got noisy near-zero grads and Adam's first step ≈ lr·sign(g) flips them); fixed by feeding both the same summed grads. Results `results/runs/lc1/`.
**Next:** L4 probe `gemma4-lc-probe` (built, not pushed; ~1.3 quota-h): StreamCE on real hidden states, per-fix gradient exactness at 4k vs all-off + noise floor, memory scan 8k/24k/28k/32k with allocator-trace breakdown, one optimizer step.

## Shrey/Claude — 4-agent team: exact full-backprop training at 24–28k on 4×L4 looks feasible, October 31

Research only (no GPU). Agents: memory audit, sequence parallelism, exact memory tricks, quality red team. **Memory model of today's stack reproduces the measured 8k peak (17.2 predicted vs 17.6–18.9 GiB)**: weights 4.64 + FSDP root keeps the tied embed/lm_head unsharded 2.62 + inferred FSDP grad bloat from frozen-NF4 + LoRA in one flat param 3.41 + one-layer recompute ~662 KiB/token (MLP intermediates, fp32 RMSNorm saves, repeat_kv to 32 heads because head_dim 512 disables SDPA GQA) + dense T×T sliding mask (kept in checkpoint kwargs, turned into a 2T² bf16 bias). Layer inputs *are* offloaded by save_on_cpu (2 of 3 agents, citing torch checkpoint.py). Projected current stack: 22.8 / 28.5 / 34.2 GiB at 16/24/32k.
**Exact fixes (GiB saved at 32k):** nested MLP checkpoint or tiled MLP −6.5 (not additive with split attn/MLP checkpoint; same floor); LoRA in own FSDP units / ignored_states −3.4–3.9 (verify the bloat); embed+lm_head as one non-root unit −2.6 (embed alone breaks the tie; Shrey's 2.1–2.8 GB estimate holds); block-local sliding attention −1–3 and ~8× fewer sliding-attention FLOPs; store_full_length_kv off −0.75; checkpointed RMSNorm; expandable_segments. Predicted: **24k ≈ 17.2 GiB, 32k ≈ 18.0 GiB** per rank, plain data parallel. Longest RS2 episode 27.4k, so 28k suffices. Fallback: own context parallelism (halo for sliding, k_proj all-gather for global; ~200 lines; off-the-shelf Ulysses/ring/HF cp break sliding windows).
**Quality bugs in today's trainer (fix regardless):** RS2 float weights collapsed to 0/1 in data.py; per-rank loss normalisation (4k episode tokens weigh ~7× a 28k episode's) → normalise by step token weight; LoRA params bf16 → fp32 masters; check vLLM applies the global-layer k_proj LoRA delta to V too (k_eq_v); NF4 train base vs W4A16 serving base. Cost: ~6–8 quota-h/epoch of RS2 on 4×L4 (H100 rental ≈ $10–15 for 3 epochs, unverified prices).
**Next (not approved):** CPU smoke then one ~1.5 quota-h L4 probe: memory snapshot at 8k, each fix vs baseline gradient at 6k on real tokens (cosine ≥ 0.999), full-depth 24k/28k step.

## Shrey/Claude — PA1 paused before v5; rethinking max-context training, October 31

PA1 v5 (real-token gradient fidelity, S=2k grid, memory breakdown) was planned but **not pushed**: Shrey asked to stop and rethink. No quota spent beyond v3 (PA1 total ≈ 2.6 quota-h). Open questions carried over: (1) is the truncated gradient (cosine 0.09 on random tokens) a usable training signal at all, since it drops everything LoRA learns through how the prefix is encoded; (2) why full backprop at 8k already peaks at 17.6 GB/rank (13 GB above the 4.64 GB weights) on L4. Options under review: measure (2) first; rent a single 80 GB GPU for full-backprop QLoRA at full context; or narrow what must be trained at long context.

## Shrey/Claude — PA1 L4 v3: cache path exact on real tokens; gradient fidelity alarming (random tokens); OOM at (16k, 4k), October 31

`gemma4-prefix-probe` v3 (~1 quota-h; PA1 total ≈ 2.6 quota-h). **Correctness on real RS2 tokens: |Δloss| 0.0012 at (P=3072, S=2048) and 0.00004 at (9216, 2048)** vs suffix-only control 0.88 / 1.19 (full-sequence loss 0.94 / 1.36). The v2 drift was a random-token artefact: the frozen windowed cache reproduces full attention. **Gradient fidelity (random tokens, P=S=4096): cosine 0.093, norm ratio 0.126**: the truncated gradient is ~8× smaller and nearly orthogonal to full backprop. Not yet trusted (random tokens misled the loss check), but if it holds on real tokens, most of the LoRA signal flows through how the prefix is encoded, and prefix-truncated training would discard it. Then OOM (~20 GB) at the overfit step (P=16384, S=4096, backward), so no memory grid yet. Next probe: gradient fidelity on real tokens at several (P, S); memory grid with S=2048; per-component memory (root embedding unshard, repeat_kv in global layers, checkpoint inputs).

## Shrey/Claude — PA1 L4 v2: windowed cache works (1.0/1.5 GB at P=3k/9k); drift on random tokens; leak found, October 31

`gemma4-prefix-probe` v2 (~1 quota-h). Cache now 50 DynamicSlidingWindowLayer + 10 DynamicLayer: 1.02 GB at P=3072, 1.48 GB at P=9216 (vs ~8 GB unwindowed). Correctness on random tokens: |Δloss| 0.021 (P=3k) and 0.176 (P=9k) vs suffix-only control 1.37 / 2.64; random-token losses are ~16–18 (near the 30 softcap), where bf16 differences are amplified, so this cannot separate error from noise. OOM (20.2 GB) at the gradient-fidelity step: my freeze_cache bound each layer's update as a method (layer ↔ method cycle), so every previous prefix cache stayed alive until a GC cycle. v4: plain closure, gc + empty_cache between tests, correctness on real RS2 tokens (kernel source gemma4-rftset-rs2). PA1 L4 total so far ≈ 1.6 quota-h.

## Shrey/Claude — PA1 L4 v1: correctness OK at 3k, OOM at P=9216 during prefill, October 31

`gemma4-prefix-probe` v1 (4×L4, ~0.3 h session ≈ 0.6 quota-h; model load 10 min, 4.64 GB/rank after load). (P=3072, S=2048): cache-path loss 18.052 vs full 18.040 (Δ 0.012; prediction ≤0.01), suffix-only control 19.412 (Δ 1.37), so the cache is used and nearly exact (bf16 noise). Next point (P=9216, S=2048) OOMed on all ranks in the train-mode check's no-grad prefill (19.67 GB allocated). Likely causes: a forward without backward leaves FSDP's root (2.8 GB embedding) unsharded with its graph alive, and the cache may be full-length for sliding layers (~8 GB at 9k vs ~1 GB windowed). v2: explicit `DynamicCache(config=...)`, 4k prefill chunks, train-mode check under no_grad, cache GB + layer types logged. CPU smoke v4 first, then L4 v2.

## Shrey/Claude — RS2 max-context set built (v2): 203 train / 40 val episodes, 590 + 143 chunks, October 31

`gemma4-rftset-rs2` v2 (CPU). Heredoc-aware tagger finds an edit in every episode (old analyzer: 31/261) and 79 train episodes that ran pytest after the last edit. Masks/weights applied per tool-call step (v1 collapsed to flat weights: span mapping bug, fixed). Cap 50 per boltons/sqlparse (v1's 30 left only 163 train). Chunks ~4k with full prefixes (P ≤ 22.3k); prefill buckets 169/378/166/20 → the trainer must group steps by prefill-call count (FSDP). Data: kernel output `shreysharma07/gemma4-rftset-rs2`. Open: `trace_analyzer.py` still misses heredoc edits (fix before citing failure stages); trainer support for rs2.npz (chunks + float weights + bucketing) not written yet; PA1 L4 result pending.

## Shrey/Claude — PA1 CPU smoke passes (v3), L4 probe ready, October 31

`gemma4-prefix-probe-smoke` v1 found the train-mode bug (HF GradientCheckpointingLayer drops past_key_values); v2 fixed it (checkpoint with kwargs kept; the cache is frozen so recompute is safe). v3 (red-team additions), tiny Gemma-4, window 16: cache path = full forward exactly (0.0) in eval and train mode; suffix-only control differs (0.006–0.052); 4 steps lower loss 6.22 → 5.90; unequal prefixes across ranks run; attn_logit_softcapping is null (no vLLM mismatch). Gradient cosine truncated vs full = 0.65 at P=S=32 on the random tiny model (not representative; the L4 run measures P=S=4k; red-team bar ≥0.9 = negligible bias). L4 `gemma4-prefix-probe` built, waiting for a quota check (~1.5 quota-h, hard cap ~3).

## Shrey/Claude — Red team on RS1 (4 agents): analyzer bug, transfer risks, max-context scheme, gate, October 31

**Correction (verified in code):** `analysis/trace_analyzer.py` counts only `edit_file`/`write_file` as edits, but v14 (no edit_file tool) edits via `run_command` heredocs (`write_text`) and `sed -i`. So `tests_after_last_edit`, `step_first_edit` and failure stages built on them are wrong for v14 runs; the earlier '25/28 tested-after-edit' figure is an artefact. Agent's heredoc-aware recount (regex, approximate): any execution after the last edit 334/350 resolved and 144/162 'wrong_fix_unverified' (the model checks with its own repro, which passes on wrong fixes); **pytest after last edit 105/123 (85%) vs 245/478 (51%)**, 96 such episodes in core; helps singles (101/105), not pairs (4/15).

**Data (does it teach the targets):** 116/261 core runs submit more than once (submit → rm repro → submit): mask superseded submits + cleanup. Masking all exact repeats would delete re-checks after edits (408/488 follow an edit): mask only repeats with no edit between. Multi-site successes (53) re-run each symptom but never pytest, and 16/53 are near the call cap; failed multi-file runs named the missed file in 57/100 cases but never edited it. RS1 has almost no overflow-recovery signal (3 core > 24k).

**Transfer:** factory issues are a template (100% code block + 'expected' vs 9% / 0% in real old-54 issues; 52% of RS1 issues name the mutated function; singles solve 89% when named vs 67%). Gold patches median 1 added line vs 5.5 real; factory multi-site sites are independent, real ones share identifiers (A5 89%). new-60 is 50/60 fastapi (memorised) and didn't predict LB (v14 30/60 → 0.17, v17 27/60 → 0.18).

**Regressions:** nearest cliff is context overflow from longer thinking (thoughts ≈45% of final context; ×1.25 thinking → ~+12% overflow; 0/44 overflowed runs resolved). 28-call cap (42% of new-60 runs at ≥27) and 12 h budget (mean must stay < ~360 s/task) compound.

**Max-context scheme:** tile each episode from the end into ~4k-token chunks at tool-response boundaries, each with its full no-grad prefix (P ≤ ~23k): ~887 chunks, every model token supervised once in true context, ~4 session-h/epoch (~8.5 quota-h) ≈ the 8k-window cost. Memory est. (24k,4k) ≈ 18 GB OK, (16k,8k) borderline, (24k,8k) likely OOM (repeat_kv expansion for head_dim 512). FSDP needs equal prefill-call counts per step. PA1 probe extended accordingly (suffix-only control, gradient cosine, prefill vs trained tok/s, unequal P).

**Plan from this:** (1) heredoc-aware step tagger (fix trace_analyzer too); (2) RS2 re-render on CPU: chunked max-context sequences, loss weights per step (edit / pytest / submit-vs-continue 1.0, exploration 0.5, multi-site first-edit→submit ×3, pytest-after episodes ×2), masks (superseded submits + cleanup, repeats with no edit between, stray-file create/run steps), library cap that keeps pytest/multi episodes, hold out toolz+pathspec; (3) gate before LB: held-out libraries with terse rewritten issues vs templated issues, new-60 (fastapi / non-fastapi / large separately), drift checks (thinking tokens/step ±20%, calls, overflow, pytest share, explicit submit); dose = lowest passing checkpoint of 25/50/75/100%; (4) next rollouts (R3): terse + feature-style issues, coupled mutations sharing an identifier, k=2 on failed multi-site with a data-only 'list each symptom, re-run each' hint.

## Shrey/Claude — RS1 data review (subagent) + PA1 idea-A probe built, October 31

8k-window training rejected (Shrey): 84% of RS1 episodes exceed 8k, and 575/925 windows drop all earlier exploration (states the served policy never sees). PA1 (idea A, prefix-cached truncated backprop) is pre-registered; CPU smoke `gemma4-prefix-probe-smoke` pushed; L4 `gemma4-prefix-probe` built, not pushed (~1.5 quota-h). Data review findings (read-only, numbers spot-checked): tested-after-last-edit runs solve 25/28 vs 325/573; any test 77% vs 52%; repro-before-edit 44% (below base 58%); 72/110 failed pairs miss a gold file (fixed one site, submitted); core 59% boltons+sqlparse; 208/261 core > 8k but only 45 > 16k. Recommendations, in order: (1) whole-episode training via idea A at ≤16k, never the history-dropped windows; (2) keep stray-file episodes, mask loss on the steps that create/run the stray file and on the final submit, weight 0.5 (recovers 25 multi-site successes; stripping them would make later steps refer to missing files); (3) reweight multi-site ×2, tested-after-edit ×2, cap boltons/sqlparse ~30, check action frequencies (pytest <5%) before training; (4) more data: k=2 rollouts on the 251 unsolved tasks with a one-line data-only 'test after editing' prompt, rendered with v14's own prompt, drop episodes whose thinking mentions the hint (~35 quota-h; multi-only ~24); (5) no shortest-success filter at k=1; mask loss on exact-repeat calls; (6) failed runs → verifier data now (balance by kind/lib, strip stray files from the diff); step-level DPO later via branching replays; (7) hold out whole libraries toolz + pathspec (95 tasks) for the gate; (8) strip the `wrapt` sitecustomize stderr line from observations.

## Shrey/Claude — RS1 training set built: 350 thinking-ON episodes, 261 core, October 31

Rule from Shrey: nothing heavy on the 8 GB MacBook; data builds run as Kaggle kernels (saved in memory). CPU kernel `gemma4-rftset` (`kaggle/rftset/`) rendered R2's 350 resolved runs with thinking as `reasoning_content`, matching vLLM's logged prompt sizes within a constant 29 tokens (system/tool prefix). core 261 (no stray files, no drift, main agent only). Median 13.1k tokens; 84% exceed 8k (925 windows). Core is 82% single-bug; only 22 core runs test after their last edit. Files live in the kernel output (attach `shreysharma07/gemma4-rftset` as a kernel source to train). Report `results/runs/rs1/`.

## Shrey/Claude — R2 DONE: 350/601 factory rollouts resolved (58%), October 31

Shard 1 (`atulbaliyan/gemma4-factory-rollout-s1`, 5.7 h on Atul's quota): 174/300, 55.3 tasks/h, output shared with Shrey and downloaded to `data/runs/r2_s1/`. Combined, disjoint, all 601 tasks once: **350 resolved**; singles 75%, pairs 37%, triples 14%; v0 74%, v1 46%. Every R2 prediction held. Failure pressure: call cap (124 tasks used ≥27 of 28 calls) > overflow (44) > time cap (28). Behaviour to filter in training data: stray files in ~32% of patches, tests after last edit in ~5%. Next: build the training set from the 350 resolved trajectories.

## Shrey/Claude — R2 shard 0 DONE: 176/301 (58%), every prediction held, October 30

`gemma4-factory-rollout-s0` v1, 5.8 h (~11.6 quota-h), 54.3 tasks/h at concurrency 6, all 301 done. Singles 75%, pairs 33%, triples 23%; v0 tasks 75%, v1 tasks 44%. 12-min cap hits 4.3%, call-cap hits 68, overflow 8.3%, rewrite fallbacks 7. 176 resolved trajectories ≥ the 150 decision bar → training set next (drop stray-file patches: 32% of tasks). Shard 1 waits on Atul (datasets must be shared with him). `results/runs/r2_s0/`; traces in `data/runs/r2_s0/`.

## Shrey/Claude — R2 shard 0 pushed (Shrey), shard 1 prepared for Atul, October 29

Pushed `shreysharma07/gemma4-factory-rollout-s0` v1 (301 tasks, budget 7 h, ≤14.5 quota-h). Shard 1 (300 tasks) is built as `atulbaliyan/gemma4-factory-rollout-s1` in `kaggle/eval_l4/factory_rollout_kernel_s1/` (built with `KAGGLE_OWNER=atulbaliyan`; inputs stay on shreysharma07). Atul pushes it from his own login: `kaggle kernels push -p kaggle/eval_l4/factory_rollout_kernel_s1`. Needs datasets `gemma4-factory-v0` and `gemma4-factory-v1` shared with Atul first. Builder fix: factory datasets now use the source owner, not the pushing account.

## Shrey/Claude — R2 factory rollouts built (601 tasks, 2 shards), October 29

New `evalkit/factory_rollout.py` + builder flag `--factory-rollout --shard k --n-shards 2 --max-time-min 12`. Loads every verified task from both factory datasets (symlinked snapshots), seed-0 shuffle, runs tasks[shard::2]: FS1 issue rewrite, then v14 at concurrency 6 with the per-task cap raised 8 → 12 min (`Settings.max_time_minutes`, applied in `ChunkedEvaluation`; default None so scorer-faithful runs are unchanged). Shards: s0 301 tasks, s1 300. Budget 7 h each (≤14.5 quota-h per shard, ~29 for both, about one week's quota), so the shards run one after the other. Pre-registered as R2 in `docs/experiments.md`.

## Shrey/Claude — factory v1 DONE: 332 verified tasks, 57% multi-site, October 29

Kernel `gemma4-task-factory-v1` (6.5 h CPU): built 425, **verified 332** (gold 78%, empty 0%): 143 singles, 132 pairs, 57 triples, 9 libraries with ≥10 tasks. Mutant runs ~2–7 s vs v0's ~54 s. Lost: marshmallow (simplejson not in scorer site), 5 libraries whose test deps are missing on the build host, and more-itertools (coverage tracing broke 7 baseline tests → 0 tasks in 213 min). Fixed after the run: plain baseline for outcomes + test-level targets (toy-checked, not re-run on Kaggle). Private dataset `gemma4-factory-v1` uploaded with ids renamed `f1_*` (v0 uses `fac_*`, so the two sets combine without collisions): 601 verified tasks in total. Details: F1 row in `docs/experiments.md`, `results/runs/factory_v1/`.

## Shrey/Claude — factory v1 pushed (harder, faster, 17 libraries), October 28

Pushed `shreysharma07/gemma4-task-factory-v1` v1 (CPU, Internet). Pre-registered as F1. Speed: baseline run records per-test line coverage; each mutant runs only the test files that execute its lines, on 4 parallel repo copies. Harder: 20 hard-operator-first singles + up to 30 multi-site tasks (pairs and triples, each fix needed) per library. Libraries: 14 new + the v0 three; building stops early to keep verification inside 12 h. Checked end-to-end on a synthetic toy library on the Mac (3 s, 6 singles + 6 multis). Output will become dataset `gemma4-factory-v1`.

## Shrey/Claude — FS1 factory rollout smoke DONE: 45/60, 2.65× at concurrency 6, October 28

Kernel `gemma4-factory-smoke` v1 COMPLETE (1.2 h, ~2.5 quota-h). Gemma rewrote all 60 issues (0 fallbacks, 1.3 min). v14 solved **45/60 (75%)**: singles 41/49, **pairs 4/11**; boltons 19/20, more-itertools 15/20, sqlparse 11/20; cmp_swap 3/10, const_shift 4/10. 11 of 14 failures are wrong fixes never tested, the same failure as on new-60. **Concurrency 6 gives 2.65× tasks/h** (67 vs 25); 4 runs at c=6 hit the 8-min cap with only 19–27 calls (contention). Decision (pre-registered >70% rule): factory v1 must make harder tasks (multi-site bugs, harder ops). Rollouts at c=6 with a longer time cap. Results: `results/runs/fs1/`. (First output download was silently incomplete; re-download with `--force` got everything.)

## Shrey/Claude — FS1 factory rollout smoke pushed, October 28

Pushed `shreysharma07/gemma4-factory-smoke` v1 (GPU, offline, `--budget-h 2.75`, expected ~4–5 quota-h, hard max ~6). 60 factory-v0 tasks (20 per library, 11 two-bug, seed 0). Gemma (thinking off) first rewrites the template issues into user-style reports with a reproducer taken from the hidden tests; rewrites that quote a gold added line or name a test fall back to the template. Then v14 unchanged runs 6 tasks at concurrency 1 (baseline) and 54 at concurrency 6. Pre-registered as FS1 in `docs/experiments.md` (prediction 45–75% solved, ≥3× tasks/h at c=6). New code: `evalkit/factory_smoke.py`; `Settings.concurrency` (default 1, so scorer-faithful runs are unchanged); builder flag `--factory-smoke`. Graph tools return nothing on factory repos (no graphs); v14 rarely calls them.

## Shrey/Claude — factory v0 VERIFIED: 269 tasks, October 28

Kernel `gemma4-task-factory-verify` v3 (46 min, CPU): **gold 269/278, empty 0/278**. Verified set: more-itertools 49 (15 two-bug), sqlparse 105 (13), boltons 115 (14); hidden tests per task 1–10 (101 with one). Operators are spread evenly: const_shift 56, cmp_swap 47, drop_not 41, arg_swap 39, arith_swap 36, drop_guard 33, boolop_swap 32, drop_update 22, exc_swap 5. The 9 rejects are F2P names colliding with xfailed sqlparse tests, which the v1 build check prevents. Empty 0/278 means no library copy installed in the scorer site shadows the workspace copy (more-itertools/sqlparse are in the Kaggle image too). Private dataset `gemma4-factory-v0` now has `tasks.jsonl` (verified) + snapshots, ready for on-policy rollouts. Issues are template text (v0); a model rewrite is still to do. Summary: `results/runs/factory_v0/`.

## Shrey/Claude — R1 done (no cleanup rule); v17 local 27/60; task factory v0 built 278 tasks, verification re-run, October 28

**R1** (`gemma4-r1-regrade`): stripping stray files rescues 0/8 unresolved patches and breaks 0/17 resolved ones; originals re-grade identically 40/40. 15/23 unresolved stray-file patches had no source edit. Decision: no cleanup rule; target "no source edit" (10/30 v14 failures). **v17 new-60:** 27/60 vs v14 30/60 (p = 0.51), overflows 18 vs 8, so the base stays v14. **Factory v0** (`gemma4-task-factory`, CPU): more-itertools 49, sqlparse 114, boltons 115 = **278 tasks** (single + pair mutations, hidden tests removed from the snapshot). The build took 681 min, so the kernel hit the 12 h cap during verification. Gold passed 216/278; all 62 failures are sqlparse tasks broken by the verifier's prefix matching of PASS_TO_PASS names against xfailed tests. Fix: PASS_TO_PASS empty, plus rejection of xfail name collisions. The empty-patch check never ran. Re-verifying from the uploaded private dataset `gemma4-factory-v0` with kernel `gemma4-task-factory-verify` (no rebuild). **v1 to do:** ~54 s per mutant run is too slow; run only the test files that cover the mutated function, use 4 workers, and stop at ~40 tasks per library.

## Shrey/Claude — v17 new-60 pushed; v14 failure split; fine-tuning strategy v2, October 27

Pushed `shreysharma07/gemma4-eval-v17-new60` v1 (v17_superagent, new-60, --budget-h 5, ~9 quota-h, user-approved). A12v kernel is still RUNNING (the handoff said COMPLETE). **v14 failure split:** tractable tasks (1 file, ≤3 gold funcs) 26/41, large 4/19. Of the 15 tractable failures, 12 hit the 28-call cap (≥27 calls; failure median 28 vs 22 for resolved; time not binding, 249 s vs 480 s cap), 4 are empty, and 9 carry stray repro files (stray-file tasks resolve 1/11). Verification is nearly absent (tests after last edit 3.3%). Plan: `docs/strategy_20261027.md` (calls 28→40 probe; stray-file CPU re-grade; SWE-smith-lite task factory on installed libraries; concurrency-8 on-policy rollouts; verifier adapter + low-dose thinking-ON RFT with prefix-cached truncated backprop past 8k).

## Atul — v14 new-60 v3 COMPLETE;30/60 vs v7 23/60, October 19 UTC

Exactly one authorized unchanged evaluation completed with **rc0,60/60 tasks,30resolved**. Paired v7: **22both/8v14-only/1v7-only/29neither**, net+7 (+11.67pp), exact McNemar p0.0390625. Source/version3/noLoRA/provenance and all38outputs verified. Empty patches25→8.3%, repeats28.8→6.5%, median calls29→24; overflow3.3→13.3% (8actual context errors). Budget metric0% coexists with10denied tool events across8tasks;4shared wrapt collection failures remain in60denominator. Changes bundle thinking/prompt/budgets; no thinking-only or hidden-LB causal claim.

**4.020013 notebook-log h /8.040502 account quota h**, remaining **13.037684h**. All8chunks complete, no watchdog/timeout; exact backend boundaries unavailable. Saved15min monitor, actual gaps4.949–23.540min; monitor PAUSED after review. [Report, paired IDs, full metrics, warnings and quota ledger](atul_v14_new60_report_20261019.md). Only permitted small results/docs are committed. **STOP: no retry, further evaluation/training or leaderboard work.** Prior S3/S1/gate findings and recovery/stashes preserved.

## Atul — Step 2 COMPLETE; both adapters FAIL, October 18

One unchanged `atulbaliyan/gemma4-gate` version 1 completed with **rc 0, serving PASS and 360/360 expected responses**. Both actual copied adapter hashes match the approved training finals; remote source, all 14 modules and frozen prompt/tools/prefixes verify. Base **74/120 (61.67%)**, S1 **63/120 (52.50%)**, S3 **66/120 (55.00%)**; edits at file_in_view **24/32,19/32,21/32**. Both miss both comparative thresholds, despite zero batching/request errors. No missing/extra/invalid report rows; no-call counts 4/1/5. **S1 FAIL; S3 FAIL.**

S3 improves submission after success 24/24 but also submits after failures 28/32, with failure recovery 0/32 and early edits 10/32 across 3 prefixes. Base/S1 read early 32/32 and never edit there. S1 has more single calls but fewer correct edit/recovery decisions than base. Feedback audit finds all 6 passed-test prefixes have exit code 0/explicit passed counts; failure prefixes include environment/import errors. Decisions are classified, not executed source edits; generated arguments are unavailable. Fixed 30 prefixes/23 tasks with 4 samples each are not independent task-resolution outcomes or leaderboard evidence. Detailed per-type/distribution/paired-prefix tables and a measured figure are in the [one consolidated report](atul_step1a_1b_step2_gate_report_20261018.md); detailed S3/S1/E1 findings retained.

Actual gate **0.418923 notebook-log h/0.838354 quota h**; cumulative **8.921814 h**, remaining **21.078186 h**. vLLM startup 409 s; exact backend boundaries unverified. Ten-minute persisted monitor with delayed terminal observation is disclosed; paused after review. Connection-broken output downloads were recovered read-only using bounded ranges; originals preserved, no experiment retry/source fix. All 37 remote files retained, large/raw artifacts uncommitted. **Neither adapter advances: handoff says stop task evaluation/retraining when both fail.** Recommend separately approved CPU feedback/termination and prefix audit before deciding new work; no scale-up, paired eval or leaderboard launch. Earlier submission entries below are history.

## Atul — Step 2 gate v1 submitted once, October 18

Exactly one unchanged `atulbaliyan/gemma4-gate` is now authorized. Both training version1 COMPLETE and full local validators/hash identities rechecked PASS; all required Kaggle inputs accessible. Fresh quota **8.083459 used / 21.916541 available**, reserved0, no running/queued project notebook. Expected **~0.6 sessionh/~1.2quotah**, cumulative **9.283459h**, below approval boundaries. Exact builder produces40 compiled cells/217,310B source; all14 modules unchanged. Frozen renderer omits optional analyzer schema (no prefix history calls it); common10.5h config default is not an enforced gate cap or authorization extension. Those limitations are recorded in the [one report §6.1](atul_step1a_1b_step2_gate_report_20261018.md). Ledger updated before push. No source change, retry or later GPU stage approved. Push accepted version1, initial RUNNING; source-cell text and metadata verified remotely. Monitor `monitor-approved-behaviour-gate-v1` ACTIVE; latest saved cadence 10 minutes (requested10min; recheck for client normalization). Results pending; do not infer model failure/success from training loss.

## Atul — S1 Own v1 COMPLETE / training-export PASS, October 18

The sole approved S1 run completed unchanged: **rc 0, 33/33 steps, no budget stop**, validation **0.2395→0.1362** (43.13%) over 20/21 windows/all 3 held-out tasks. Exact downloaded NPZ/source/version1 identity verifies. All step9/18/27/final/serving adapters pass 410-module/820-BF16-rank16 integrity; final/serving SHA-256 `c41939e731011b0bc6fb5ab222c6e84f6f4a1512301201fb14bbe230d6c21040`. All-rank throughput reconstruction agrees 33/33; median **282.7 tokens/s**, weighted 281.568; peak **18.88 GiB**. Training first 0.3469/final 0.4562 varies by window; do not claim monotonic training convergence. Preclip norms up to 40.5 and non-fatal barrier/escape warnings are documented; no OOM/traceback.

Actual **2.104073 notebook-log h / 4.208630 quota h**, cumulative S3+S1 **8.083459 h**, remaining **21.916541 h**, no reservation. Model load 512 s vs S3 1,879s; cause of faster startup unverified. API last_run_time is stale; exact session boundaries unknown. Monitoring effective 30 min and execution delays are disclosed. A transient status 401 recovered through existing login; stalled local output retrieval resumed with bounded downloads, preserving originals and never retrying training. All outputs retained locally; permitted small evidence, measured curve and comparisons are in the [one consolidated report](atul_step1a_1b_step2_gate_report_20261018.md). Monitor paused after review. E1 remains 147/147 episodes/182/182 edits PASS and S3 findings intact. **Both training prerequisites PASS; gate NOT RUN/NOT APPROVED. Stop and wait for user approval.** Different validation sets cannot rank agent quality. Older submission entries below are historical.

## Atul — one approved S1 Own run submitted, October 18

The user separately authorized exactly one S1 Own training run, unchanged handoff settings (`--budget-h 3`, lr 5e-5, 2 epochs, accumulation 2, save every 9), approved estimate **2.6–2.9 session h / 5.2–5.8 quota h**. S3 version 1 remains COMPLETE and all required S3 local checks rerun PASS. Final pre-push quota/status at **12:20:39 IST**: used **3.874829**, available **26.125171 h**, no reservation or conflicting job; S3+S1 upper forecast **9.674829 h**, below 10. S1 data hash, decoded embedded input, compiled notebook, namespace/model/inputs and read access verify; normalized source **507,049 bytes**. Exact S3-based runtime scenarios finish ~2.43–2.52 h, with final training step below the unchanged 156-min cutoff; forecast only, no guaranteed margin.

One push accepted `atulbaliyan/gemma4-train-s1-own` **version 1**; initial status RUNNING. Expected **33 steps**, validation **20/21** windows; actual losses/exports/runtime/quota pending. Monitor `monitor-approved-s1-own-v1` is ACTIVE. An initial saved 10-min interval was subsequently normalized by the client to **30 min**; the effective saved cadence was rechecked and the report corrected. The [same consolidated report](atul_step1a_1b_step2_gate_report_20261018.md) preserves S3/E1 and records S1 preflight. No retry/config change, additional training, gate, paired eval or leaderboard submission is authorized. Stop after S1 review; **Step 2 needs separate approval**.

## Atul — S3 Compact v1 COMPLETE / training-export PASS, October 18

The sole approved S3 run completed: **rc 0, 35/35 steps, no budget stop**, validation **0.6089→0.1807**. All step9/18/27/final exports and serving copy pass **410-module / 820 BF16 rank-16** integrity checks. Final/serving SHA-256 `74c041da7cc4540d617463e769173942db80a5d2c60b2ba615c4afc38c616caa`. Exact input hash, 12 downloaded source modules and remote notebook cell sources match submission. Median throughput **299.3 tok/s**, global peak **18.86 GiB**, 1,409,618 input tokens; model load 1,879 s. E1 remains **147/147 episodes, 182/182 edits PASS**. This is training/export success; **behaviour untested**. Validation covers only **4/7 held-out windows** with two measurement points; gradient spikes and non-fatal warnings are documented in the [one consolidated report](atul_step1a_1b_step2_gate_report_20261018.md), including a measured loss figure.

Actual quota **3.874829 h**, remaining **26.125171 h**. Notebook maximum elapsed log time **1.937136 h**, below approved 3 h; quota/log-hour ratio **2.000288×**. API last_run_time is inconsistent, so exact absolute session boundaries are not asserted; do not use late COMPLETE-check time as GPU runtime. Monitoring requested 10 min but effective saved cadence was 30 min; delayed terminal processing is disclosed. Terminal outputs downloaded successfully and retained, including all adapters; monitor paused after review. No training retry, S1, behaviour gate, paired eval or leaderboard submission. **S1 and gate require separate approval.** Previous RUNNING entry below is history, superseded by this terminal result.

## Atul — single approved S3 run submitted, October 18

The user approved **exactly one Step 1a S3 Compact training run**, unchanged handoff settings and `--budget-h 3`; S1 and behaviour gate are explicitly withheld pending separate approval. Fresh pre-push quota at 02:20:31 IST was **30.00 h available, 0 used/reserved**, no queued/running notebook. All four input hashes, exact notebook settings, embedded S3 data, namespace and metadata passed; normalized source 459,501 bytes. Ledger expectation entered before push: **2.1–2.4 session h / 4.2–4.8 quota h**. One push accepted `atulbaliyan/gemma4-train-s3-compact` **version 1**; initial status RUNNING. No retry or config change. Ten-minute thread monitor `monitor-approved-s3-compact-v1` ACTIVE to recover terminal outputs and verify rc/loss/410-module exports/runtime/quota. Actual measurements pending. The [single report](atul_step1a_1b_step2_gate_report_20261018.md) now reconciles executive tables/conclusions to E1 **147/147 episode, 182/182 edit PASS**. No behavioural pass is claimed.

## Atul — E1 resolved; S3 runtime approval pending, October 18 follow-up

**E1 source-edit replay PASS: 147/147 episodes, 182/182 edits.** Exact `instance_id`/repo joins to Nebius SWE-rebench revision `89cdfbab4ab1bd8f5a658bb212d1b63624f4f881` recovered every base commit. Only three benchmark columns (~1.64 MB) and 150 distinct pinned source files (~2.65 MB) were downloaded. Replay used audit-owned AST-equivalent replacement operations in a disposable, network-disabled bubblewrap namespace; no teacher code or repository setup/tests ran. All 151 episode/file initial and final Git blobs match teacher patch indexes. The empty-file edit is valid: actual source is zero bytes. No confirmed edit/feedback failures or data correction. Detailed local evidence and the small committed [summary/complete source manifest](../data/runs/atul_e1_replay_20261018/summary.json) support the [same consolidated report](atul_step1a_1b_step2_gate_report_20261018.md).

The earlier universal pretraining E1 gate was an overly broad interpretation. The handoff explicitly permits CPU E1 in parallel and requires confirmed failures removed before training. Full replay now passes anyway. Separate primary-workspace `.venv` has only Kaggle CLI 2.2.4 and dependencies; existing login verified without copying/printing/inspecting credentials. Fresh 02:08:10 IST quota: **30.00 h available, 0 used/reserved**; no queued/running project notebook. Exact S3 notebook generated and metadata verified, **459,501 bytes**, unsubmitted. Source-derived validation limitation: unchanged scheduler covers 4/7 S3 and 20/21 S1 held-out windows.

**Await explicit runtime approval before GPU push:** S3 ~2.1–2.4 session h / ~4.2–4.8 quota h; full S3/S1/gate forecast ~10.6–11.8 quota h. These exceed the preserved >2-session-h / >10-cumulative-quota-h rules. Settings remain exactly the handoff's two epochs and 3 h budgets. No training, GPU inference, gate, paired-task eval, notebook push, retry or submission occurred; no GPU quota spent. Prior preflight entry below is preserved as history, superseded on provenance and isolation availability by this follow-up.

## Atul — S3/S1/gate preflight, October 18, 2026

The reporting requirement is **one consolidated technical report**: [Step 1a, Step 1b, Step 2 and E1](atul_step1a_1b_step2_gate_report_20261018.md). Primary workspace cleanly fast-forwarded to `fc29e53`; work is on `atul/s3-s1-gate-results`. Both NPZs, gate prefixes and preserved raw-row archive match the handoff hashes. Fresh authenticated quota at 01:25:27 IST: **30.00 h available, 0 used/reserved**; three project notebooks COMPLETE, two unrelated notebook sessions return 404.

**Stopped before any GPU push.** E1's exact source bases are not established: no `base_commit` in 200 raw rows or 147 matching candidate compact episodes. The new S3-1k archive contains candidates matching all original S3 task and trajectory IDs, but matching IDs do not prove original rendered-byte identity. Static inspection finds 823 associated call/response pairs, 182 edit calls, 181 unique old literals in visible excerpts, and one empty-old/empty-file case requiring actual file bytes. No real-repository replay or teacher-command execution occurred; disposable isolation was not established. Do not call this E1 PASS or a confirmed edit failure.

S3/S1/gate are **NOT STARTED**, not failed training runs. Exact source scheduling implies 35/33 optimizer steps at the handoff's two epochs. A token/load-based planning scenario is ~10.17 quota h before validation/export overhead, so review >2-session-h and >10-cumulative-quota-h approval limits before resuming. Ledger updated; no data regeneration, model load, notebook push, GPU use, evaluation, retry or submission. Existing findings below remain historical context.

This is the single source of truth. Every new chat starts from this doc, and it gets updated at the end of each working session.

## Goals
- Win a prize on the **main track** (leaderboard, % of issues resolved).
- Submit a **solid, novel paper** to the paper track. Home topic: **Graph Reasoning** (finalised 27 Sep). The paper may intersect Code Comprehension, graph reasoning and agent post-training (Shrey, 28 Sep).
- Strategy: **safe core + ambitious add-on**. Post-training is in scope.

## Key dates (23:59 UTC)
| Date | Milestone |
|---|---|
| Sep 28 – Oct 1 | Research spike (below) |
| ~Oct 2 | Lock paper thesis + post-training method |
| ~Oct 15 | Checkpoint: agent scaffold done? |
| ~Nov 5 | Experiment freeze for paper |
| **Nov 12** | **Paper deadline** (≤3,000 words, Kaggle Writeup) |
| Nov 25 | Entry + team-merger deadline |
| **Dec 2** | **Main track final submission** |

## Constraints
- Cash: **$50 max**. It is a reserve, not a budget. Earliest spend is ~week 5, and only on what free compute can't do.
- Time: ~5 hrs/day.
- Team: solo for now (may ask chachu).
- Model fixed: `gemma-4-31b-it-qat-w4a16-ct`.
- Eval: 4×L4, offline, 12 h for all tasks.

## Rules summary (read 27 Sep)
- **1 submission/day**, and we pick **2 finals**. Every submission is precious, so a local eval harness is mandatory.
- **External data and models are allowed** if public/free or minimal cost ("reasonably accessible to all").
  - Public trajectory datasets are OK.
  - Teacher-model outputs are OK under the competition rules, but check each provider's ToS on training with outputs.
- **Winners must open-source** (OSI licence, commercial use allowed) their training + inference code and give a reproducible write-up. Keep the repo clean and reproducible from day 1.
- Team max is 5. Merging requires combined submissions ≤ days × 1, so if chachu joins, only one of us submits until we merge.

## Harness key facts (HARNESS_README, read 27 Sep)
- **Local eval exists**: the `swegemma eval` CLI runs on the published training tasks (`tasks.jsonl` + snapshots). It writes a summary, patches, test logs and full ATIF traces, which are the raw material for Map 2.
- **No Docker needed**: there is a `--sandbox subprocess` backend, so it should run on Kaggle or any box.
- **Context ceiling is 32,768 tokens** (vLLM max_model_len). ADK compaction kicks in at ~14k tokens, so training sequences must be ≤32k.
- **LoRA**: PEFT safetensors, max rank 128, max 8 adapters, total submission <3 GiB. A different adapter per agent is allowed.
- **Budgets per task** (`eval_config.yaml`):
  - Scoring defaults are 60 min / 100 tool calls.
  - The sample submission uses tiny values (1 min / 10 calls), which we must raise.
  - 12 h total across all tasks, so the per-task budget is a tuning knob.
- **Graph tools** are only offered if a graph/embeddings exist for the repo.
  - `search_similar_code` takes a **symbol name, not natural language** (offline embedding lookup by node key).
  - Node names resolve fuzzily.
- Skills may include `.py` scripts (an allowed extension). That could be a lever for custom retrieval or graph building. Still to verify where skill scripts run.
- Output caps: `read_file` 150 lines / 10k chars; command output 5k chars; 300 s command timeout.
- Scoring:
  - The patch is applied in a fresh container.
  - Test files and runner configs touched by the agent are reset.
  - Resolved = all target tests pass.
- Smaller Gemma 4 variants (12B, e4b, e2b, …) are registered for **local** eval, so small-model experiments can use the same harness.
- `--models-yaml` maps model aliases. We might be able to point local eval at a free Gemma API instead of a GPU (verify).
- Gotchas:
  - Scratch scripts go in /tmp.
  - Don't touch pytest.ini/conftest.py.
  - submit_patch and get_status are free.
  - Keep edits small to avoid tool-call truncation.

## Scorer & field intel (29 Sep — from public competitor repo github.com/happyc0der/gemma-swe-agent; VERIFY the starred items on the Kaggle Data page / forum)
- **Official harness** ships in a separate Kaggle dataset: `metric/gemma-4-developer-agent-wheelhouse`. It contains swegemma 0.2.7, adk-submission 0.2.11, adk-eval-core 0.1.0, google-adk 1.36.1 and vllm 0.19.1, and was re-uploaded 27 Sep with LoRA fixes under the same version numbers. Model on Kaggle: `google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2`.
- ★ **Hidden test ≈120 tasks from PRIVATE repos (not fastapi/rich/requests/httpx)**, split 50/50 public/private LB. → Per-repo knowledge (T2) is dead; generalisation to unseen repos is what matters. Whether graphs exist for the hidden repos is unknown.
- ★ **Tasks run sequentially** under the 12 h cap → ~4.5–5 min per task. Time and tokens are the binding constraint.
- **No in-task context compaction**: ADK compacts only between invocations, so a trajectory hits the 32k wall after ~20 full-size tool outputs (ContextWindowExceededError). The fallback diff is still graded.
- **Leaderboard ~29 Sep**: top 0.13–0.15, public notebooks 0.08–0.12. All use temp 0.15–0.2, thinking off, 4–5 min/task, and a coder + analyzer AgentTool.
- **Hardware**:
  - vLLM W4A16 does NOT run on Kaggle T4 (needs sm80+).
  - llama.cpp with the official Q4_0 GGUF runs on T4×2 at ~12.8 tok/s. That is faithful-ish but slow: ~4 h per 33 tasks.
  - Kaggle L4×4 notebooks: refused for that competitor, but **available on Shrey's account** (1 Oct).
- **Harness replica**: gold patches pass on 109/129 tasks. The other 20 are environment-unstable (requests timeouts, rich pygments, fastapi starlette), so exclude them from local denominators.
- `--models-yaml` maps any alias to any LiteLLM model plus api_base/api_key (checked in the registry.py source), so the local eval can use an API backend.

## Dataset facts (verified by inspection script, 27 Sep)
- **129 training tasks**: fastapi 67 · rich 48 · requests 13 · httpx 1. Created Jul 2023 → Jun 2026. The hidden test set is separate (**same repos? unknown, must verify**).
- Each task is ≈ 0.8% of the local score. That is still too few to train on alone, so we need outside or synthetic data.
- **Graphs are per-commit**: 127 graph + 127 embedding files. base_commit matches a graph for **129/129** tasks (no stale graphs).
- **Only one edge label exists: `calls`** (452k edges total). There are no separate imports / defined_in / inheritance labels, although the README mentions them.
- Graph size:
  - fastapi ~3.9k nodes / ~2.5k edges (sparse; many docs_src tutorial nodes with no edges)
  - rich ~2k nodes / ~5.6k edges
  - requests ~730 nodes / ~1.8k edges
  - httpx 740 nodes / 1.6k edges
- Node ids drop path prefixes (e.g. fastapi docs_src files appear as `settings.tutorial001_py310.Settings`).
- Embeddings: 256-dim float32 per node, keyed by node id.
- **Every gold patch touches ≥1 .py file**. 91/129 are single-file fixes.
- Snapshots total ~21.5 GB (129 files). There are 124 wheels and a sample_submission.

## Graph & retrieval findings (27 Sep — `gold_graph_analysis.py` A1 + `verify_graph.py` A2)
Caveats: gold = code edited (including features). Issue-symbol extraction is regex-based; an LLM might extract better seeds.
- **Fix locations are in the graph**: 118/129 tasks map to ≥1 gold node (351 nodes, median 1/task). Only 4.8% of gold nodes are isolated.
- **✅ Confirmed — the graph is undirected in practice**: 100% of edges are reciprocal in all 127 graphs, plus 2,592 self-loops and 94 parallel duplicates. `get_code_neighbors` cannot tell callers from callees.
- **Direction is recoverable from source text** for 86–90% of edge pairs (A's text contains `B(` but not vice versa).
- **"calls" edges also include class → method containment** (e.g. `LookupDict → LookupDict.get`, `RouteContext → RouteContext.path`) and test → library edges, so the edge label is semantically mixed. Quantify later.
- **✅ Embeddings = text features smoothed over the graph (GNN-like)**:
  - Raw vectors are highly anisotropic: random-pair cosine 0.77–0.90, ~0.04–0.1 after centering.
  - Centered cosine decays with hop distance: ≈0.85–0.92 at 1 hop, ≈0 at 5+ hops.
  - A node's vector ≈ the mean of its neighbours' vectors (cosine 0.85–0.97, vs 0.03–0.18 for random nodes).
  - Some text signal remains: embedding-vs-TF-IDF Spearman 0.22–0.32; fastapi duplicate-code pairs 0.94–0.99.
  - Yet the top-1 embedding neighbour is a direct graph neighbour only 3–9% of the time.
- **Entry point is the bottleneck (clean seeds, A2)**: only **47.5%** of tasks name any non-generic, non-test, non-hub symbol that resolves to a node, and only **21.2%** name a gold node directly.
- **Reachability for the 31 tasks that have clean seeds but don't name gold**: 1-hop graph 22.6% · ≤2-hop graph 32.3% · embedding top-10 19.4% · **either 38.7%**. With hub-free BFS, unreachable goes 10 → 15 and 3-hop goes 8 → 5, so some "short" paths are hub shortcuts.
- **Headline**: gold named (25) + found cheaply by the tools (≈12) ≈ **31% of 118 tasks**. For the other **~69%**, the provided graph tools do not get the agent from the issue text to the fix within ~2 calls.
- **Centrality prior** (A1): gold nodes are more central than random ones. Degree AUC is 0.78 vs all nodes and 0.62 vs library-only nodes. The effect is modest and likely confounded by function size.

## Map 1 verdict (27 Sep — full grid in `claude/Map1_literature.md`)
- Lever 1 (entry grounding): **largely taken** (LocAgent BM25 index, LARGER lexical anchoring, GREPO query-rewrite anchors). Useful for the leaderboard, weak as headline novelty.
- Lever 2 (direction + typed edges): **open gap as far as found**, but Shrey judged it too obvious as a headline (28 Sep). Now used as an *ingredient* of T1.
- Lever 3 (GNN / structure ranking): partly taken (GREPO: GNNs beat LLM agents).
- Lever 4 (training to navigate): crowded (LocAgent SFT, ToolTrain SFT→RL, CodeScout RL).

## Deep research verdict (28 Sep — full doc in `claude/Research_2025_2026.md`)
- The 2026 frontier shows **SWE agents localise by names and memorised repo cues**:
  - Schrödinger's Repo: −6 to −14 pp under namespace remapping.
  - Jagged Frontier: up to −6.7 pp.
  - SHERLOC: 58% of recall is reachable from issue text alone.
  - Face/Off: fine-tuning on anonymised code does NOT fix it.
- All of these only *evaluate*. Nobody *trains* for name invariance in SWE agents.
- GRAIN (graph-ML, Aug'26) shows a **structure-invariance reward + isomorphic renaming** fixes exactly this brittleness, but only on synthetic graph problems (4B model).
- Delivery matters:
  - Agents ignore optional graph tools (CodeAnchor).
  - Structured findings transfer +6 pp to weaker repair models (SHERLOC).
  - Project-specific self-distilled skills give +5.8 pp and are model-specific (SkillForge).
- **Leading thesis T1 — "Structure over names"**: repair the graph (direction + edge types) → localiser emits a checkable evidence chain → train with a GRAIN-style structural reward + consistent namespace remapping augmentation (rejection-sampled SFT on 31B; GRPO ablation on small Gemma).
- T2 (per-repo LoRA vs text skills) only if the test repos = the train repos.
- T3 (evidence-hit vs conversion diagnostics) is a paper section.

## Free compute stack
- Kaggle TPU v5e-8 (training, JAX/Keras). Weekly quota: **TBD**
- Kaggle GPU 30 h/wk
- Google AI Studio Gemma 4 31B free tier (~1,500 req/day) · OpenRouter free (200 req/day)
- ~~Modal~~ out of scope: it needs billing enabled; only $1 credit (29 Sep) · Lightning 15 credits/mo
- TPU Research Cloud: apply
- Oracle $300 / 30 days: sign up only in the week we need it
- Kaggle leaderboard submissions = free full evals on real hardware

## Working agreement
- Claude writes the code by default. Shrey will say explicitly when he wants to write a specific part himself.
- Chats: one per topic. When a chat gets long, ask for a handoff summary, paste it into the Decision/Experiment log here, then start a new chat.
- Claude Code:
  - `CLAUDE.md` in the repo root; specs in `docs/`.
  - `/clear` between tasks.
  - Never paste raw logs or trajectories; summarise them via scripts.

## Research spike checklist (Sep 28 – Oct 1)
- [x] Rules tab → what's allowed (see Rules summary)
- [x] HARNESS_README read (see Harness key facts)
- [x] Dataset contents (see Dataset facts)
- [x] Gold-location graph analysis (A1)
- [x] Verification pass: symmetry, embedding origin, clean seeds (A2)
- [x] Literature gap (Map 1)
- [x] Deep research 2025–26 (code graphs, code comprehension, LLM graph reasoning) → `claude/Research_2025_2026.md`
- [ ] **Hidden test repos = training repos?** (rules / overview / discussion forum)
- [ ] Execution: run `swegemma eval --sandbox subprocess` on 2–3 tasks (Kaggle or local)
- [ ] Local eval via free API: can `--models-yaml` point at AI Studio / OpenRouter?
- [x] Code execution at inference: YES (run_command bash, pytest enabled in Container A, 300 s/cmd, offline, 4 GiB/2 vCPU)
- [x] Probe v1: data layout + sample submission OK. Harness is NOT in the competition data; it is in the wheelhouse dataset.
- [x] Probe v2: Gemma-4-31B on AI Studio DOES tool-call. But Shrey dropped the API route on 30 Sep: secret/venv friction, and local = faithful.
- [ ] **Baseline run `run_baseline_t4.py`** (Kaggle T4×2): llama.cpp + QAT Q4_0 GGUF, official harness in a uv venv, 36 stratified tasks, 40 calls / 12 min local. Outputs traces + submission.zip.
- [ ] Verify hidden-test claims (private repos? ~120 tasks? sequential?) on the Data page / forum
- [ ] Skill scripts: where do they run, and can they read the repo / graph files?
- [ ] Zero-shot probe: can Gemma-31B emit a parseable evidence chain (symptom → path → fix node)?
- [ ] Remapping feasibility: Schrödinger's tool on fastapi/rich with tests still green
- [ ] Baseline submission: sample config with raised budgets → leaderboard score
- [ ] TPU pilot:
  - Tiny JAX LoRA → export PEFT safetensors → does it load on the w4a16 base in vLLM?
  - Weekly TPU quota?
- [x] `trace_analyzer.py` built against the official ATIF v1.7 schema (read from the harness source) and tested on synthetic traces. It labels failure stage, evidence hit, errors + recovery, loops, nudges, context pressure, stray files.
- [ ] Leaderboard: `submission_baseline_v1.zip` (sample agent, no adapters, temp 0.2, thinking off, 4.5 min / 40 calls) → submit for the hidden-test baseline
- [ ] Failure analysis (Map 2): run the analyzer on the baseline traces
- [ ] Public trajectory data: licenses + conversion effort to the harness tool format (SWE-smith, ToolTrain's 28k localization set, CodeScout data)
- [ ] Apply to TPU Research Cloud; get an AI Studio key; sign up for Modal + Lightning

## Open decisions (lock after spike)
- Paper thesis. **T1 "Structure over names" REJECTED (29 Sep).** New direction from Shrey: (a) new retrieval / graph-generation technique for better structure + (b) post-training for **evidence-backed diagnosis**; claims must rest on dense, well-powered evaluation (not a handful of extra resolves on 129 tasks). Being scoped.
- Post-training method. Leaning towards rejection-sampled SFT (structure-filtered) on 31B, plus a small-Gemma GRPO ablation.

## Probes & environment findings (Oct 6–7, Claude Code session)
**Kaggle CLI** set up locally: `.venv/bin/kaggle` (CLI 2.2.4, OAuth user `shreysharma07`). Kernels are pushed with `kaggle kernels push -p kaggle/<dir>` (metadata in `kaggle/devset/kernel-metadata.json`, `kaggle/eval_l4/kernel-metadata.json`).

**Scorer/environment facts (read from the harness source + competition files):**
- **Kaggle images now run Python 3.13** (Debian, `dist-packages`, no `ensurepip`). The wheelhouse has 11 cp312-only binaries (xgrammar, outlines_core, msgspec, cbor2, setproctitle, …). An all-at-once `pip install` of the wheelhouse aborts → harness missing. Fix in `build_devset.py`: install compatible wheels, fetch the same pinned versions of the rest from PyPI. **`run_official_l4.py` has the same bug** (and is offline) → needs fixing before the next local eval.
- **The scorer's task sandbox is `python:3.13-slim`** (`docker/Dockerfile.sandbox`), so 3.13 is the faithful version.
- Wheelhouse now ships **adk_submission 0.2.12** (we had 0.2.11).
- **Scorer test environment** (`container_setup._ensure_container_site_packages` + `sandbox/setup.py --fast-path`): Dockerfile pip packages (latest pytest, pytest-timeout 2.1.0, build backends) + the **highest py313-compatible version of every competition wheel** unpacked into site-packages (pytest/pluggy/pip/setuptools/wheel skipped) + editable install + `workspace_paths.pth` (workspace and each top-level dir on sys.path).
- **In `--sandbox subprocess` mode swegemma skips all of that**: task venvs just inherit the host's site-packages. So every local run so far tested against the Kaggle image's packages, not the scorer's (fastapi vs newer starlette, rich vs pygments, requests `src/` layout never importable → original requests tasks silently tested Kaggle's installed `requests`). Our earlier inline_snapshot/dirty_equals install also diverged from the scorer, which does not have them.
- The competition wheels are **not dependency-complete** (pydantic 2.13 needs `typing_inspection`, absent) → a wheels-only env can't import pydantic.
- The scorer pins starlette **1.6.0** (highest), which breaks older fastapi commits (`Router.__init__() got an unexpected keyword argument 'on_startup'`), and has no pytest-httpbin (most requests tests error). Those public tasks are likely unscoreable on the real scorer too.

**Renamed dev-set builds (`gemma4-devset-build` kernel, Kaggle CPU):**
| Ver | Change | Built | Gold pass (renamed) | Note |
|---|---|---|---|---|
| v1 | as written | 0 | – | harness install failed (cp312 wheels on Py 3.13) |
| v2 | install compatible wheels + PyPI pins | 128/128, 0 name leaks, 23 min | 48/128 | 70/80 failing originals fail too → env, not renaming |
| v3 | + apt `python3.13-venv` (ensurepip) | 128 | 48/128 | ensurepip was not the cause (subprocess mode skips installs anyway) |
| v4 | + scorer env (wheels site, isolated venvs, `setup.py --fast-path`) | 128 | 38/128 (fastapi 1, rich 32, requests 5) | pydantic broken (`typing_inspection` missing); orig-gold check had a bug (sent empty patches) |
| v5 | + fill only missing deps from PyPI (added typing-inspection, h11, blinker, greenlet); save `scorer_site.tgz` (17.5 MB); fix orig-gold | 128 | 47/128 (renamed, unused) | **originals in scorer-like env: 54/128 gold** (rich 39/48, fastapi 10/67, requests 5/13) |

**Original public tasks under the rebuilt scorer env (v5, Oct 7): 54/128 pass gold.** fastapi fails mostly on things the scorer image also lacks or pins (no `inline_snapshot`, starlette 1.6.0 breaks older commits, collection errors); requests needs the `httpbin` fixture (excluded by the scorer); rich fails pygments snapshot tests. Either the real scorer also can't verify most public fastapi tasks, or the real public image has extra packages we can't see — unresolvable without an LB probe, and irrelevant for hidden tasks (they ship their own wheels). Competitor's "109/129" was in a host-package env, not the scorer's. **Implication:** local scores need an explicit env + denominator; the 54 tasks are the scorer-faithful solvable subset. Per-task results: `data/runs/devset_v5/` (not committed).

## Decision log
| Date | Decision | Why |
|---|---|---|
| Oct 15 | **Step C v2 PASS / COMPLETE:** rc 0, all 122 planned optimizer steps, no budget stop; validation 0.7718 → 0.3133 → 0.2909 → 0.2883 → 0.2882. All checkpoints/final/serving files pass 410-module / 820 BF16 rank-16 tensor integrity and exact shape checks; final/serving SHA-256 matches. Global peak 18.88 GiB; raw median 294.8 tok/s, steady median 295.6 (247.7–324.0). Three intervals include validation/export overhead. Existing group-of-four scheduler used 972/974 train and 40/43 val windows while retaining all 190/10 tasks. Actual 7.8203 session h / 15.64 quota h, versus expected 9–10 / 18–20; quota 11.87 h remains. All outputs preserved and final report `docs/step_c_20261015_report.md`. No retry, D, or leaderboard run; monitor paused. | A/B PASS remain preserved; corrected submission explicitly approved after the earlier HTTP-400 rejection (zero GPU cost). No additional experiments authorized. |
| Oct 15 | **Shrey-approved C upload rejected with HTTP 400; no GPU run started and no retry.** Preflight: 27.51 quota h, A/B COMPLETE, exact prepared notebook/data verified, free CPU instrumentation smoke PASS. Original A status/lastRunTime and quota unchanged after rejection. | Likely source-size failure: embedded 3.39 MB NPZ makes CLI source 4.56 MB. Builder now rejects oversized embedding and enforces a conservative 1 MB source budget. Proposed private dataset + 45,840-byte notebook prepared locally with identical data hash; no upload/re-push. Cause inferred because CLI omitted server error body. Report: `data/runs/atul_step_c_20261015_v2/summary.json`; await corrected-submission authorization. |
| Oct 15 | **Step B PASS on Atul's account; C prepared, not launched.** Same Step A adapter verified by SHA-256; `check-l4` v1 COMPLETE / exit 0, vLLM up in 409 s, all five health checks true. Downloaded archive has 8 results/traces, tool calls on 8, tests on 7; one task exceeded 100 turns. 2/8 resolved is only a serving-smoke result. Runtime 31.91 min; quota cost 1.06 h; 27.51 h remain. | Results/report: `data/runs/atul_step_b_20261015_v1/validation/summary.json`. C's 37-cell notebook is staged separately with the exact §7.3 settings, original generated files preserved. Shrey's explicit approval is unconfirmed; no C, D, or leaderboard execution. |
| Oct 15 | **Step A throughput discrepancy resolved; A reassessed PASS and B authorized without repeating A.** Exact total workload 270,421 tokens; all-rank inferred elapsed-time bounds give 257.50–295.61 tok/s (median bounded 276.95–277.04), within 240–420. Original rank-0 metrics were undercounts; raw files and initial report remain intact. Source instrumentation now sums actual rank tokens, uses slowest synchronized elapsed time, and records audit fields and maximum memory. | Stdlib audit cross-checks all four plans/rates, recorded rank-0 metrics, source hashes, and rounding uncertainty; lightweight synthetic checks PASS. B uses unchanged A v1 adapter. C requires B PASS and explicit Shrey approval; no D or leaderboard work authorized. |
| Oct 15 | **Atul Step A v1 completed: GPU training and export work; B paused on the documented throughput gate.** rc 0, val 0.2557 → 0.1818, 410 modules / 820 tensors with valid shapes, 17.61 GB logged peak. Throughput logged 175.3–259.2 tok/s (median 193.2); schedule reconstruction identifies rank-0 shortest-window token undercount, with estimated all-rank rate 257.6–295.6 tok/s. No retry, B, C, D, or leaderboard submission launched. | Follow strict stage gates. Proposed fix is distributed token/time accounting plus CPU verification before any approved retry. Quota charged 1.43 h; 28.57 h remain. Small results in `data/runs/atul_step_a_20261015_v1/`; see post-training guide decision/ledger. |
| Oct 12 | **v7_noedit = 0.15 on the leaderboard (v2 = 0.08). v7 is the new base.** The training-free change came from the m1-drift measurement. Next LoRA targets fix conversion on top of v7 (no edit_file); data must use v7's edit style (python snippet-replace / write_file) | Removing the tool with 61.5% format drift roughly doubled the hidden-test score. Harness-update confound noted (v2 not re-scored) |
| Oct 10 | **Submitted v7_noedit to the leaderboard** (v2 minus edit_file). **The official harness was updated on Oct 9:** the wheelhouse now ships swegemma **0.2.11** / adk-submission **0.2.13** (was 0.2.7 / 0.2.12). `swegemma.models.registry/discovery` moved to `adk_submission.discovery` + `swegemma.cli._build_cli_model_registry`; `submit_patch` now strips protected/test files from the patch. `tools/validate_submission.py` is stale; validate with `kaggle/validate/make_validate_kernel.py` (Kaggle CPU, official wheels). Submission files must be named exactly `submission.zip` | m1-drift showed edit_file is the drift source. The harness change may shift all scores, so compare v7 against a fresh v2 baseline if results are ambiguous |
| Oct 10 | **Research-direction review (recommendation, not an adopted change):** retain v2; validate evaluation and tool rendering, finish training/export feasibility, then test a small format-reliability LoRA. Validate the existing execution instrument and gate an edit-necessity credit audit on a bounded CPU pilot. Detailed protocol: `docs/research_direction_2026-10-10.md`. No jobs or submissions launched. | Observed edit/test failures are actionable; BMM failed its pilot and graph repair was inconclusive. Measured 8k training is ~82 tok/s; larger training and useful adapter transfer remain unproven. Novelty claims require fresh primary-source checks. |
| Oct 10 | **Training envelope fixed: FSDP-QLoRA (NF4) on 4×L4, sequences ≤8k tokens.** Measured 421 tok/s at 4k and 244 tok/s at 8k with CPU activation offload; 16k OOMs. 1k trajectories × 8k ≈ 9 GPU-h per epoch. NF4 is an acceptable base: 0.817 vs 0.851 (bf16 QAT) top-1 agreement with served W4A16. Training data must be cut to ≤8k-token windows (prefix-fit / step windows) | Probe p0b-v4. Throughput was the unknown blocking every SFT plan |
| Oct 9 | **BMM K3c pilot FAILED its pre-registered gate.** Sibling separation is 0.514 (CI 0.40–0.59), so per pre-registration C-BEH (signed behavioural evidence, BMM's novel piece) is demoted before any GPU spend. Issues almost never state "expected but absent" effects (10/833 pairs), and 29% of pairs tie under AST q. Details in experiments.md k3c and `reports/Behavioural map matching for code.md` | Cheapest test of Prop. 1 on real issues. With static effects + regex, the behavioural channel does not separate the culprit from name-similar siblings better than chance |
| Oct 9 | **Phase 0b training probe (p0b) = partial GO.** 31B NF4 + LoRA r16 trains on 4×L4. The head_dim-512 global layers work with the memory-efficient SDPA kernel up to 32k. The adapter export matches the 410 served modules. With a layer split over the 4 GPUs it reaches 8k tokens at only ~82 tok/s, and 16k OOMs on the last GPU. FSDP throughput and the NF4-vs-W4A16 agreement are **still unmeasured** (stage crashes, see experiments.md p0b). Host RAM is 188.7 GB, so offloading activations to CPU is an option. Training base = Kaggle `gemma-4-31b-it-qat-q4_0-unquantized/2`, quantised to NF4 on load (12 min). Add-on wheels come from kernel `gemma4-train-wheels`. | Throughput decides every training plan. The layer-split rate gives ~27 h per 1k×8k trajectories, so FSDP is required. Rerun the fixed FSDP and mismatch stages after the quota reset |
| Oct 7 | **✅ Phase 0 LoRA serving = GO** (check-l4 v1, 4× L4, offline, scorer env restored from `scorer_env.tgz`). Official VllmServer with scorer settings + 2 synthetic rank-8 PEFT adapters (real Gemma-4 shapes, 410 modules): zero_lora output == base (text + tool call identical), noise_lora output differs, official compiler + `resolve_swegemma_adapter` routes `adapter: noise_lora` → `openai/noise_lora`. vLLM start 480 s, 18.9 GB/GPU, ~34 tok/s single-stream decode. Report: `results/runs/p0_lora_serving/lora_probe.json` | post-training is viable on the scorer path; next = Phase 0b training feasibility |
| Oct 7 | **L4×4 needs the competition attached.** Shrey's competition notebook `check-l4` (competition_sources = gemma-4-developer-agent, machine_shape NvidiaL4) gets L4 when pushed via CLI; my probe kernels lacked competition_sources and fell back to T4. Pushed the offline LoRA probe into `check-l4` (`kaggle/probes/check_l4/`, notebook cell writes the probe to a file and runs it, since it re-execs into the venv); fixed its model to `gemma-4-31b-it-qat-w4a16-ct/2` (it had the 26B-A4B q4_0 model). Backup of the previous notebook: `data/backups/check-l4_before_push.ipynb` | GPU runs can now be launched from the CLI |
| Oct 7 | **Scorer env built** (`gemma4-scorer-env` v1, CPU, 5.5 min): `scorer_env.tgz` 5.8 GB, Python 3.12.3, 251 packages, torch 2.10.0+cu128 / vLLM 0.19.1 / ADK 1.36.1 / uvloop / litellm all import, 0 missing requirements after 4 fill rounds. Offline LoRA probe (v8) pushed with it as `kernel_sources`; needs an L4×4 run from the web editor | unblocks every offline L4 run |
| Oct 7 | **Offline L4 workflow:** L4 sessions have no Internet, so the scorer's vLLM-host env is built once on a CPU kernel with Internet (`kaggle/env/build_scorer_env.py` → kernel `gemma4-scorer-env` → `scorer_env.tgz`: uv Py 3.12 venv at /tmp/scorer_host + uv's standalone Python, restored with `tar -C /`). L4 kernels attach it via `kernel_sources` and run offline (LoRA probe updated; eval runner to follow). L4 runs are started from the web editor | the probe's online install would fail on L4 |
| Oct 7 | **L4×4 cannot be requested via the Kaggle CLI/API from this account**: probe v7 with `machine_shape: NvidiaL4` was recorded as NvidiaL4 but still allocated 2× T4 (guard aborted in seconds, ~0 quota). Workflow: push code with the CLI, then in the web editor set Accelerator → GPU L4 ×4 and Save & Run All. CPU kernels via CLI work fine | earlier L4 runs were all started from the UI |
| Oct 7 | **CLI-pushed GPU kernels silently ran on T4×2, not L4×4.** `"machine_shape": "NvidiaL4X4"` is not a valid value; Kaggle fell back to `NvidiaTeslaT4` (server metadata). LoRA probe v5–v6: install + vLLM banner fine, then `World size (4) > available GPUs (2)`. Valid value per Kaggle docs: `NvidiaL4` (set in both kernel-metadata files); probes now abort in seconds unless they see 4× L4. **GPU quota: 24.5 h used, 5.5 h left until Oct 10** | every probe result before v7 was on the wrong hardware; quota is now the binding constraint this week |
| Oct 7 | **LoRA probe v4: install now works** (Py 3.12 uv venv, wheelhouse `--no-deps` + 162 missing deps filled, 1.7 min; torch 2.10.0+cu128, vLLM 0.19.1, ADK 1.36.1 import). Synthetic adapters built from the real checkpoint: **410 target modules** (q/k/v/o/gate/up/down; two attention shapes: q 8192 or 16384, k 4096 or 2048), **122.6 MB per rank-8 adapter** → rank 64 ≈ 1 GB, so ≤2–3 rank-64 adapters fit in 3 GiB. `discover_adapters` finds both. vLLM then died on `No module named 'uvloop'` (filler ignored extras like `fastapi[standard]`). v5 follows requested extras transitively | install path for every GPU run on the new image is now known |
| Oct 7 | **LoRA probe v3 failed in 12 s on a second wheelhouse conflict** (xgrammar 0.2.5 wants transformers <4.56, vllm 0.19.1 wants ≥4.56; wheelhouse ships transformers 5.13.1). Conclusion: the wheelhouse is not a consistent dependency set; the scorer installs it unresolved. v4 mirrors that: torch normally → all wheelhouse wheels `--no-deps` (exact scorer versions) → add only missing requirements round by round, never changing an installed version | stop whack-a-mole with overrides |
| Oct 7 | **LoRA probe v2: uv failed in 6 s on a conflict inside the official wheelhouse** — google-adk 1.36.1 needs starlette <1, prometheus-fastapi-instrumentator 8.1.0 (vLLM dep) needs starlette ≥1, so the scorer must install the wheelhouse unresolved (`--no-deps`). v3 adds a uv override `starlette>=0.49.1,<1` | install fidelity; vLLM start will show whether the override is safe |
| Oct 7 | **LoRA probe v1 failed before testing anything:** pip on the Py 3.13 image hit `ResolutionTooDeep` after 52 min resolving vllm + adk against Kaggle's preinstalled packages. v2: isolated **Python 3.12 venv via uv** (wheelhouse is cp312 = likely the scorer's vLLM host Python; task sandbox is 3.13), all wheelhouse wheels as-is + torch 2.10 cu128, script re-execs inside it. Same install path must go into `run_official_l4.py` | install method is the blocker for every GPU run on the new image |
| Oct 7 | **Renamed dev set dropped as the memorisation probe** (Shrey). Build v5 to be stopped / ignored; only its by-products matter (`scorer_site.tgz` = scorer test env for the L4 runner, gold check of the 128 original tasks = solvable denominator) | renaming changes names only; file layout, code structure and style stay recognisable, so it cannot separate memorised structure from skill. Generalisation will be measured on genuinely unseen repos instead |
| Oct 7 | **Local environment ≠ scorer environment, for every run so far.** subprocess sandbox inherits Kaggle's packages; scorer uses highest-version competition wheels + fast-path setup. Rebuilding the scorer env (`use_scorer_env` in `build_devset.py`) and will port it to `run_official_l4.py` | local numbers (15/26/33) were measured in a different dependency env from the scorer |
| Oct 7 | Phase 0 LoRA serving probe started (`kaggle/probes/probe_lora_serving.py`): synthetic PEFT adapter with real Gemma-4 module shapes → served via the official VllmServer + adapter manifest → base vs adapter outputs compared | go/no-go for all post-training |
| Oct 7 | Strategy note: the 129 public tasks are a microscope (behaviour/failure analysis + harness check), not training data. Generalisation to private repos must come from repo-independent process skills (repro → search → small reliable edits → verify → submit) trained on diverse-repo trajectories. Renamed dev set is read on localisation metrics (steps-to-gold, gold-seen), not just resolves. v5 = v2 on LB is NOT evidence that local doesn't transfer (skill likely didn't run on scorer; LB public half ≈60 tasks can't see +3) | discussion with Shrey |
| Oct 6 | **Reset to notebook-style roadmap; scaffold frozen at v2; post-training first; work moves to a git repo + Claude Code** (`gemma4-swe-agent`: CLAUDE.md, docs/plan.md, docs/experiments.md, submissions v1–v6, Kaggle scripts, analysis tools). Training on Kaggle L4×4 only. Not public yet | scaffold changes plateaued (v2 = v5 = 0.08, v6 = 0.00); Shrey wants the traditional EDA → techniques → data → post-training flow |
| Oct 6 | **LB v6_trace = 0.00, ~10 h scorer runtime.** The skill-only localizer most likely fails in the scorer's Docker sandbox (every task ran to its timeout). v6 line dropped; skills are treated as unverified on the scorer | v5 (skill optional) = v2 on LB fits the same story |
| Oct 5 | Local v5_graph 33/129 (+12/−5 vs v2, p=0.14), LB 0.08. Localizer overran (48 calls), 61% of edits malformed. Runner compaction bug fixed (scorer = interval 15 / threshold 32768). Local set no longer predicts the LB → renamed dev set (`build_devset.py`) | `docs/findings.md` |
| Oct 4 | Graph diagnosis: `search_similar_code` = exact-name lookup (phrases/bare names 0/461 calls); built v5 with an ast `code-map` skill | `docs/findings.md` |
| Sep 25 | Enter both tracks | Prize + research credibility |
| Sep 25 | $50 hard cap | Budget |
| Sep 26 | Safe core + ambitious add-on | Guaranteed deliverables with upside |
| Sep 27 | Paper topic: Graph Reasoning | Judges are graph-ML researchers; harness ships graph tools |
| Sep 27 | Claude writes code by default | Speed |
| Sep 27 | NVIDIA×Nebius hackathon dropped | Full focus on Gemma comp |
| Sep 28 | Paper may intersect topics; "imperfect graph measurement" rejected as headline | Too obvious; want novelty across code comprehension × graph reasoning |
| Sep 29 | T1 (name-invariance + structure reward) rejected | Optimises for a shift absent from the test set; no ground-truth chains so the reward is a proxy; "GRAIN for code" = application; 129 tasks can't power the claims |
| Sep 29 | Direction: new retrieval/graph generation + post-training for evidence-backed diagnosis | Shrey's call; needs dense per-claim metrics + synthetic task scale |
| Oct 3 | Graph check: all graph/emb files load fine (0 dead), so the 0-result `search_similar_code` cause is elsewhere → `probe_graph_tools.py`. Built **v4_pipeline** (SequentialAgent: localizer [read-only + graph, structured brief via output_key] → fixer [fresh context, edit/test/submit], 80 calls), validated with the official compiler + ADK 1.36.1. Gotcha: `thinking_budget: 0` fails sub-agent schema validation in adk-submission 0.2.11, so use `include_thoughts: false` only | combined change requested by Shrey |
| Oct 3 | **Local v2_sed: 26/129 (20.2%)**; on the common 97: 15 → 21 (only-v2 8, only-baseline 2, p≈0.11). Empty patches 41 → 20, repeats 48% → 28%. New top failure: wrong fix never tested (47/129, budget used up). Next: v3_verify (mandatory budget plan + one targeted test) | `claude/Map2_findings.md` |
| Oct 2 | **LB: v2_sed = 0.08** (baseline 0.00); rank ~651/1200; top 3 = 0.24 / 0.17 / 0.17. One change (remove read_file → grep/sed reads) moved hidden-test score ≈ +5 of ~60 public tasks. Local v2 run (with test-deps fix) started | confirms the read-loop diagnosis transfers to hidden repos |
| Oct 1 | Full 129-trace analysis: 32 fastapi tasks env-unverifiable (missing inline_snapshot/dirty_equals) → **15/97 = 15.5% on verifiable**. 42% end with an empty patch, driven by read loops (malformed read_file args, 47% of reads; resets; 48% repeat calls). Also malformed edit_file args (17 tasks). Next: v2_sed (remove read_file) + env fix | `claude/Map2_findings.md` |
| Oct 1 | **Baseline run 1 done: 15/129 local (11.6%)**, same config = 0.00 LB. Root causes: malformed read_file args (`start_line\"` keys silently ignored → reads stuck at lines 1–150) + context resets at ~14k tokens → amnesia loops. Localisation is fine (gold lines seen 70%), but conversion is 15.6% | `claude/Map2_findings.md` |
| Oct 1 | **Baseline backend = Kaggle GPU L4×4 (available to Shrey!)** with `run_official_l4.py`: scorer-faithful (wheelhouse vLLM 0.19.1, W4A16, TP=4, util 0.80, multi-LoRA, sequential, offline agent). TPU/T4 scripts shelved | Same hardware + stack as the scorer; LoRA-per-agent testable locally |
| Sep 30 | Leaderboard: submission_baseline_v1 (sample prompt, no adapters) = **0.00** | Consistent with others' sample-prompt result; pipeline works, prompt doesn't |
| Sep 30 | Baseline backend = Kaggle TPU v5e-8 + vLLM-TPU (`run_baseline_tpu.py`); T4 llama.cpp script kept as fallback | ~10× faster per stream, runs tasks in parallel → all 129 tasks in one 9 h session; same vLLM parsers as the scorer; keeps GPU hours free. TPU quota ~20 h/wk is shared with training |
| Sep 30 | API backend dropped; baseline runs locally on Kaggle T4×2 (llama.cpp Q4_0) | Faithful weights, no key friction; slow (~12 tok/s) so 36-task subset. LB top now 0.17 |
| Sep 29 | The whole trajectory must be evidence-backed; order = baseline + full failure analysis (Map 2) → full literature check → method | Design must follow observed failures. Plan in `claude/Map2_plan.md` |

## Experiment log
| ID | Date | Hypothesis | Config / commit | Result | Takeaway |
|---|---|---|---|---|---|
| A1 | Sep 27 | Gold locations are structurally reachable from issue mentions via the call graph | gold_graph_analysis.py v1, 129 tasks | 24% gold named; 41% no seed; 1-hop 22% / emb top-10 19.5%; in = out degree | Entry-point grounding, not graph coverage, is the bottleneck |
| A2 | Sep 27 | Edges mirrored? Embeddings structural? Does A1 survive clean seeds? | verify_graph.py, 127 graphs, 118 tasks | 100% reciprocal edges; direction recoverable 86–90%; embeddings = graph-smoothed text; clean seeds 47.5%, gold named 21.2%, either-tool hit 38.7% | ~69% of tasks: tools can't bridge issue → fix within ~2 calls |

## Paper — living draft status
| Section | Status | Source |
|---|---|---|
| Title / abstract | not started | written last |
| Introduction + research question | not started | spike + thesis lock |
| Related work | **grid done** (Map 1 + deep research); prose not started | `claude/Map1_literature.md`, `claude/Research_2025_2026.md` |
| Method | not started | when method freezes |
| Experiments & results | not started | experiment log A1, A2 |
| Discussion / limitations | not started | failure analysis |


## Atul Baliyan — Gemma 4 Post-Training Experiments

Artifact audit completed after the October 15 runs (October 16 local time): **all required artifacts COMPLETE locally**, including C checkpoints 40/80/120, final and serving copies. Recovered 33 missing CPU-smoke files (2,832,825bytes); no healthy artifact or original report was overwritten. See [artifact audit](atul_training_artifact_audit_20261015.md), [completed training report](step_c_20261015_report.md), and the per-file inventory in `data/runs/atul_artifact_audit_20261015/summary.json`.

- [Step A — gemma4-train-lora v1](https://www.kaggle.com/code/atulbaliyan/gemma4-train-lora): PASS after exact throughput reconstruction; original 193.2 tok/s median preserved, corrected median about 277.0. Validation 0.2557→0.1818; both 410-module adapter copies intact.
- [Step B — check-l4 v1](https://www.kaggle.com/code/atulbaliyan/check-l4): PASS with A adapter; eight results/traces, five health checks true, 2/8 resolved. One turn-limit error; score is serving-smoke evidence, not generalization. Original archives pass integrity checks.
- [CPU instrumentation — gemma4-train-smoke v1](https://www.kaggle.com/code/atulbaliyan/gemma4-train-smoke): PASS; distributed token SUM/elapsed MAX verified. Recovered tiny model/adapter exports, configuration/data and captured sources. No GPU cost.
- [Step C — gemma4-train-lora v2](https://www.kaggle.com/code/atulbaliyan/gemma4-train-lora): COMPLETE/PASS, rc 0, 122/122 steps; validation 0.7718→0.3133→0.2909→0.2883→0.2882. Steady median 295.6 tok/s, global peak 18.88 GiB. Scheduler processed 972/974 train and 40/43 validation windows while retaining all 190/10 tasks. Actual 7.8203 session hours / 15.64 quota-hours; last recorded remaining 11.87quota-hours.

Each C export has 410 modules/ 820 BF16 rank 16 tensors and is 244,982,352 bytes. Final/serving SHA-256: `a116b6be160fffcc98cdd2a4ab6cfaffafcfc54ac6709a8a5d95d95ebab544c6`. The approved 200-task NPZ hash also matches. Current B/CPU/C remote nested output sizes match local files. Historical A re-fetch is unavailable through the installed CLI/API; its original local evidence and adapters are intact. Remote checksum headers are absent; the audit distinguishes local hash verification from remote size comparison.

The C adapter’s serving/issue-solving performance remains untested. The paired evaluation proposal is prepared separately; no evaluation, Step D, leaderboard submission or new training is authorized or launched by this artifact audit. Existing historical entries above are preserved, including their then-current approval/gate states.


## Atul — authorized Step D/D0 continuation, October 16, 2026

The human explicitly authorized exactly one pass each, **D first, then D0**, overriding §7.3’s historical two-pass commands. Step D was pushed once successfully as `atulbaliyan/check-l4` **version 2** and is RUNNING; results and startup/health gates are pending. No training notebook was pushed. Latest training notebook is still Step C v2 COMPLETE; a fresh download of its serving adapter passes integrity checks and SHA-256 equals the preserved C final/serving copies (`a116b6be160fffcc98cdd2a4ab6cfaffafcfc54ac6709a8a5d95d95ebab544c6`), different from Step A.

Pre-push quota: 18.13 used / **11.87 h remaining**. D expected ~4 session h / ~7 quota h at 1.75×; observed prior runs suggest a conservative ~8 quota h at 2×. Expected usage was entered in §8 before push. Current generated notebook was backed up before rebuilding; the submitted config is archived in `data/runs/atul_step_d_20261016/submitted_config/`. Static verification confirms one pass, 114 task IDs, exact v7 scaffold plus adapter declaration, and no embedded stale adapter. All account notebooks were checked: relevant training/eval/smoke sessions COMPLETE; older unrelated notebooks have no session (404).

Five-minute thread monitor `monitor-authorized-step-d-then-d0` is ACTIVE: save quota/log snapshots, verify startup and all five health checks, download/review D before D0. D0 requires fresh quota >=4.5 h (3.5 expected plus 1.0 safety reserve), and cannot launch on failed/incomplete D. Stop without retry on critical failure. No raw logs/traces in chat, local model work, extra experiment, leaderboard submission or GitHub push. Initial persisted and bounded live log captures were empty; health/startup remain unverified, not failed. State/evidence: `data/runs/atul_step_d_20261016/summary.json`.

October 16 quota-risk intervention during D: live logs confirm all five first-chunk health checks PASS, correct training adapter, vLLM up, 114 × 1. First 16 tasks took 47.2 min (chunks 19.9/27.3); at observed 2× accounting, remaining 98 project ~9.64 quota h versus 7.54 available at snapshot. D0 blocked. Requested safe stop of current session; SDK cancellation needs a verified session ID not exposed in notebook metadata/status, and browser was signed out. No guessed-ID cancellation, deletion, retry or new push. Monitor remains active to recover terminal outputs; D is not yet complete.

October 16 00:51 UTC / 06:21 IST: D remains RUNNING; quota 28.40 used / **1.60 h remaining**, D charge ~10.27 h. Earlier manual-stop request has not resulted in a terminal state. Urgent user intervention requested again to stop current `check-l4` v2 and protect the 1.0 h reserve. Available cancellation API still lacks verified session ID; no guessed-ID action taken. D0 prohibited. This snapshot is later than the heartbeat’s trigger due to execution/approval delay; use actual checked time.

## Step D final / D0 blocked — October 16

**D COMPLETE / rc 0; 0/114 resolved, 114 empty patches.** One authorized pass, check-l4 v2; final Step C adapter checksum verified inside downloaded submission.zip. All five health checks passed; exact 114 task results/traces/logs retained, 77 verifier logs, no health abort or budget stop. Task errors: 28 context overflows, 7 timeouts, 2 turn limits. Execution PASS does not mean performance PASS. Actual 4.4916 session h / 8.9942 quota h = ~2.0024×; used 18.13 → 27.1242, 2.8758 h remains. Final quota was less pessimistic than live telemetry; prior stop alerts remain historical evidence, no agent cancellation succeeded.

**D0 never submitted:** remaining 2.88 h is below the 3.5 h estimate plus reserve (4.5 h gate). New60 D=0/60; old54 D=0/54. No fresh baseline or paired McNemar comparison is available. No automatic launch after reset. Monitor PAUSED; instructions required for further action. All output downloads exited 0, archives/ZIP verified. [Final report](step_d_d0_20261016_report.md). No extra run, training push, leaderboard submission, credential inspection or GitHub push.

## Step D retrospective diagnosis — October 16, no GPU usage

Read-only analysis found no identifiable repository-source edit in any D trace; apparent write hits were temporary reproduction fixtures or read-only diagnostic false positives. All 81 explicit submissions returned zero bytes/zero changed files. Batched proposals and the analyzer’s response association made earlier command/error counts misleading: 5,684 proposed shell calls reconcile to 4,106 harness-counted calls, with 389 budget rejections. All 28 context errors share the 24,577 input + 8,192 allowance boundary. B/D submission and six evalkit source files are byte-identical; B preserves three source patches, supporting policy failure over a generic collection defect. Upstream training/data/rendering causes remain hypotheses pending separately authorized CPU audits. Historical comparisons are descriptive. No notebook, D0, retraining, inference, result changes or Git push. [Detailed diagnosis and ranked next tests](step_d_failure_analysis_20261016.md). Analysis complete; await authorization before implementation or experiments.

## Atul Baliyan — data/post-training research recommendations, October 16

[Research report](atul_data_training_research_20261016.md) uses the completed Step D diagnosis as primary experimental evidence. Recommended order: recover exact preprocessing artifacts; verify converted edits/feedback, window state and token boundaries; measure action/token/effective-loss exposure; then evaluate verified SFT with source-edit, recovery and nonempty-patch gates. Three delegated research agents completed their audits; literature and synthesis passes were completed by the primary researcher after delegate usage-limit failures. Pipeline, windowing, masking, over-adaptation and quantization-transfer causes remain unproven. Paths ranked: minimal demonstrated pipeline correction → verified dataset redesign → conditional objective changes; defer online RL under the last measured 2.88 quota-hours.

**New lightweight CPU evidence, not a causal result:** the preserved C NPZ has maximum window length 8,191, excluding the inspected 8,192-token hard clipping conditional on preprocessing provenance. Supervised labels/window range 23–4,726; training averages window means while validation weights supervised tokens. Actual action/phase shares remain unknown without missing rendered examples/tokenizer. [Audit and reproduction](atul_data_training_cpu_audit_20261016.md). These recommendations have not been implemented or behaviorally tested. No GPU job, model load, retraining, notebook push, D/D0 retry, submission or Git push was performed; prior findings and contributor sections are preserved.


### Dec 3: final results, and what the top teams did

**Our result.** Private **0.13**, rank **3,884 / 7,238** (inside a 1,461-team tie at 0.13). Public 0.18, rank 1,348. The final selection was not logged here; the 0.13 matches N1 (v17's resubmission). All our public and private scores are in `results/runs/final_lb/our_submissions_public_private.csv`.
- **31B, v14 family (8 runs):** public mean 0.144, private mean 0.146 (about 8.5 of 58 tasks). Family means agree across boards; single draws don't. Our best private draws were 0.17: v15b (Oct 22, public 0.08) and v27 (Nov 20, public 0.10).
- **E4B (6 runs):** private mean 0.03. v32r2 0.06 public / 0.05 private; v26r1 0.03 / 0.01; v32r1 0.03 / 0.00.
- **Correction to our noise model.** Each board scores **58 tasks**, not 120, so 1 task ≈ 1.7 pp on the displayed score, not 0.8. A census of identical resubmissions (the 965th-place write-up) puts σ at about 1.4–1.6 tasks per run.

**Private board:** 0.34 ×1, 0.22 ×3, 0.20 ×39, 0.18 ×262, 0.17 ×979, 0.15 ×1,715, 0.13 ×1,461. Ties are ordered by submission time (earliest first).

**1st, Yurnero (0.34): a harness exploit, not a better agent** (their write-up, "On the Robustness and Integrity of SWE Benchmarks", Dec 2).
- *Method 1:* code in the submitted patch could influence the pytest report that grading reads, so tests were reported as passed without running. Its public 0.29 disappeared after a silent host fix on Nov 18. They estimate 0.84 if applied to every task.
- *Method 2 (final score):* the patch changes repository code so that, only during the fail-to-pass tests (whose names come from the diff), functions return always-equal placeholders or expected values read from the test source. 15/58 public.
- They used a simple prompt and no LoRA. They tuned against SWE-rebench solve rate, which they say tracked the leaderboard. How the host will treat this is undecided; the comments are split.

**2nd, zegggg (0.22):** a forum post says it was a copy of a public notebook (public 0.17, private 0.22) that won the 0.22 tie by submitting earliest (Oct 23). Unverified, but the board order fits.

**Legitimate entries:** every agent that really fixed bugs landed around 0.15–0.22 private, inside the noise of a true level of about 9–11 tasks.
- *965th write-up:* of 989 teams at ≥ 0.20 public, only 11 stayed at ≥ 0.20 private. Within the public top 2,000, rank correlation between the boards is 0.09. The public board showed each team's best of N draws (median N = 21 among those teams).
- *318th write-up (Hikari_30, 0.17 private):*
  - The agent: prompt-only 31B, thinking budget 512, `sed -n` reads, chained read-only commands, and `timeout_seconds: 180`, which the scorer reuses as the hidden pytest timeout.
  - Inside noise or worse: LoRA SFT and DPO, two-phase locate-then-edit, longer caps.
  - Main failure: sessions that never edit. 218 of 240 no-edit sessions had seen the gold file at about step 1.

**Why the two 0.17-private runs weren't finals (Shrey's question, Dec 3):**
- Private scores stay hidden until after the deadline. At selection time these two runs showed public 0.08 (v15b) and 0.10 (v27), the lowest in their family, so every rule based on what we could see ranked them last.
- Their 0.17 was a lucky draw. The family's private mean is 0.146, and 0.17 is about one standard deviation (+1.5 tasks) above it.
- **Which runs were selected isn't recorded.** The API has no selection flag and the browser pane isn't signed in. Our final 0.13 equals the private score of N1 (or v7), so the selected pair was N1 plus something at or below 0.13. That fits two cases: our rule (v17 family plus an E4B), or Kaggle's automatic pick of the top public runs (v17 0.10 plus N1 0.13).
- **What we controlled:**
  - Spend both finals on the 31B family. A best-of-two adds about +0.8 task, and our E4B (about 0.05) had little chance at the small-model prize.
  - Within the family, prefer the oldest runs, because ties go to the earliest submission.

**What this changes in our retrospective:**
- The 7-task gap to the public 0.24 was mostly best-of-N inflation. On true level we were about 1–2 tasks below the best legitimate teams.
- What cost us the most on the private board was the final pick: v17 scored 0.13 privately, while two of our own runs scored 0.17. But no public-score rule could have found them, since their public scores were 0.08 and 0.10.

### Nov 30: slot 3, v32r2 submitted (ref 59149024)

- **Shrey:** "Yes, submit v32r2" (final-week plan slot 3; also the tie rule's pick, v32 on a tie).
- **Guards before submitting:** nothing pending, and no submission since v26r1 (Nov 27). The zip SHA-256 matches the compiled build (cb01ca527d1c2ec1…). Same file list as v32; only `prompts/system.md` differs. Pre-registered in `docs/experiments.md` (`bcbb90c`) before submitting.
- **Submitted:** ref 59149024, 08:41:01 UTC Nov 30, status PENDING.
- **Calendar:** the Nov 28 and Nov 29 UTC slots went unused while v32r2 waited for the go-ahead. Scoring has taken about 24–33 h, so v32r2 should score around Dec 1. One more slot (Dec 1) remains, but its score may not land before finals are due on Dec 2.
- **Finals, as things stand:** v17 for the 31B. For E4B the families are tied at 0.045, so the rule gives v26 (0.06 draw) unless Shrey picks v32 (0.06 draw). v32r2 can only move the v32 mean.

### Nov 28: v26r1 scored 0.03; the two E4B families are tied at 0.045

- **v26r1_e4b: 0.03** (ref 58981540, COMPLETE, read 08:41 UTC Nov 28). The pre-registered prediction of 0.04–0.08 missed (below range).
- **Family means:** v26 (0.06, 0.03) = 0.045; v32 (0.06, 0.03) = 0.045. **Tied.** Under the finals rule a tie goes to v26 unless Shrey picks v32; the best single draw in each family is its original (0.06).
- **Temperature 0.2 did not repeat on E4B:** v26 moved 3 tasks between readings, unlike the 31B v17 family (0.17–0.18 ×4). Further v26 readings are informative too.
- **Confound:** both r1 variants carry the same word change ("engineer assigned to resolve" → "engineer asked to resolve"), and both fell 3 tasks. Two readings can't separate noise (paired-difference SD about 3.7 tasks) from a real effect of that word. Treat it as a hint only. `v32r2` keeps "assigned" and changes a different word, so it partly tests this.
- **Slot open now:** nothing is pending and nothing has gone in on Nov 28 UTC. Plan slot 3 (`v32r2`, pre-built, compiled, zip SHA-256 cb01ca527d1c2ec1…) is also what the tie rule picks (v32 on a tie). It still needs Shrey's yes.
- **Background:** the 28 h caffeinate ended; no watcher is running.

### Nov 27: v32r1 scored 0.03; the watcher submitted v26r1 (ref 58981540)

- **v32r1_e4b_short: 0.03** (ref 58905591, COMPLETE). It scored between 21:46 UTC Nov 26 and 04:30 UTC Nov 27, about 26–33 h after submit; the watcher log has a gap in that window, probably the Mac sleeping. Prediction 0.03–0.10 held at its bottom edge.
- **v32 family:** 0.06, 0.03 → mean 0.045 over 2 readings. The 4-task spread is within binomial noise (SD about 2.6 tasks per reading at this level). **v26 family:** 0.06 (1 reading) leads on mean.
- **Slot 2:** `tools/autosubmit.sh` submitted `v26r1_e4b` at 04:30:23 UTC Nov 27 (ref 58981540) once v32r1 was COMPLETE; the SHA and no-pending guards passed.
- **Calendar:** scoring took longer than 24 h, so no submission went in on Nov 26 UTC; that slot is lost. Left after v26r1: about four slots (Nov 28, 29, 30, Dec 1), each opening when the previous one scores.
- **Next (plan slot 3):** `v32r2`, a third v32 reading, needs Shrey's yes. Slots 4–6 then go to the family that leads on mean.
- **Slot 3 pre-built (not submitted):** `submissions/v32r2_e4b_short` = v32 with a different one-word change ("Aim to understand" → "Try to understand"), so it is not identical to v32 or v32r1. The compile check passes (model E4B, same tools). Zip `dist/v32r2_e4b_short/submission.zip` (SHA-256 cb01ca527d1c2ec1…) differs from both earlier v32 zips only in `prompts/system.md`; adapter = T4 final.

### Nov 25: slot 1, v32r1 submitted (ref 58905591)

- **Shrey:** "Yes, submit v32r1" (final-week plan slot 1).
- `submissions/v32r1_e4b_short` = v32 with one prompt word changed ("engineer assigned to resolve" → "engineer asked to resolve"), so the file is not byte-identical and counts as a fresh draw. Adapter, sampling, tools and limits are unchanged.
- **Checks:** compile check `gemma4-validate-submission` v31 ok (stub adapter; model E4B, same tools as v32). The zip `dist/v32r1_e4b_short/submission.zip` (SHA-256 b22f2df5eeef075f…, 8 files) differs from v32's only in `prompts/system.md`; adapter = T4 final (sha 500071ce…).
- **Pre-registered** as row v32r1: prediction 0.03–0.10, most likely 0.06. No gate; the reading updates the v32 family's mean for the finals rule.
- **Submitted:** ref 58905591, 19:04:03 UTC Nov 25, after confirming nothing was pending. Score due around 19:00 UTC Nov 26, when slot 2 (`v26r1`) opens.
- **Slot 2 pre-built (not submitted):** `submissions/v26r1_e4b` = v26 with the same one-word change; compile check v32 ok (model E4B, same tools as v26). Zip `dist/v26r1_e4b/submission.zip` (SHA-256 a86ac13a6dea0e83…) differs from v26 only in `prompts/system.md`. It waits for v32r1 to score.
- **Shrey: "Auto-submit it"** (slot 2). `tools/autosubmit.sh` started at 19:37 UTC Nov 25. It:
  - polls every 10 min until ref 58905591 is COMPLETE or ERROR;
  - submits `dist/v26r1_e4b/submission.zip` only if its SHA-256 still starts a86ac13a6dea0e83 and no submission is pending;
  - retries every 10 min if the submit is refused (for example before 00:00 UTC).
  Its guards were dry-run first (scored ref → stops at the pending guard; wrong SHA → refuses; pending ref → keeps waiting). caffeinate holds the Mac awake for 28 h; a closed lid still sleeps it.
- Pre-registered as row v26r1: prediction 0.04–0.08, most likely 0.06. If it scores exactly 0.06, further v26 repeats count as low-information and the slots go to v32.

### Nov 25: final-week slot plan drafted (`docs/strategy_20261125_final_week.md`)

- **Boards at 18:40 UTC.** Main: top 0.24 (18 teams); us 0.18. Small model (host data Nov 24 23:56, 1,419 teams): top 0.12 (2), 34 at 0.10, 178 at 0.08, 396 at 0.06; us 0.06.
- **Recommendation (not decided):** one LB reading resolves only gaps of about 5 tasks or more, and no buildable lever has that prior. So the remaining slots go to repeat readings, mostly of v32 (temperature 1.0, so each reading is a fresh draw; better local record; runtime proven). Each repeat gets a one-word change. No new variants, no 31B draws.
- **Calendar:** slot 1 `v32r1` today before 23:59 UTC; then `v26r1`, `v32r2`, then the family that leads on mean.
- **Finals rule proposed:** 31B v17. E4B: the family with the higher mean (within 0.01 → v26, unless Shrey picks v32), then that family's best single draw. This works whether or not the private board shares the public run.
- **Open for Shrey:** approve the calendar and slot 1; auto-submit watcher or manual; the E4B tie-break; read the Evaluation tab.

### Nov 25: v32 scored 0.06, a tie with v26; v26 stays the E4B final

- **v32_e4b_short: 0.06** (ref 58811831, COMPLETE, no timeout; read 18:40 UTC Nov 25). Prediction 0.04–0.12 (most likely 0.07) held; the timeout did not happen.
- **Rule (row v32, LB):** 0.05–0.07 → tie; **v26 stays the E4B final** (established, faster).
- The local gain (6/24 vs 4/24, p = 0.63) did not transfer, the same pattern as the 31B line.
- **Runtime calibration:** v32 completed inside 12 h at a local mean of 191 s per task at concurrency 1. The 9 h bar with the 120 s overhead estimate was conservative; candidates with local means up to about 190 s can go to the LB.
- Finals as they stand: v17 (31B, 0.18) and v26 (E4B, 0.06).

### Nov 24: v32 submitted to the LB (ref 58811831), a deviation from its rule

- **Shrey chose "Submit v32"** over the rule's "close the line" (projection 10.4 h > 9 h). Reasons: no slot used since Nov 21; v14's completed LB run bounds the scorer overhead at ≤ 129 s per task, so v32 is at most about 10.7 h; a timeout costs only this slot, and the finals stay v17 + v26 unless v32 completes and scores higher.
- **Zip checked before submitting:** `dist/v32_e4b_short/submission.zip`, SHA-256 365c48b1609a8b1b…, 8 files; non-adapter files identical to `submissions/v32_e4b_short`; adapter = T4's final export (sha 500071ce…, r32 α64, PEFT LoRA).
- **Pre-registered (row v32, LB column):** prediction 0.04–0.12, most likely 0.07; timeout risk about 1 in 4. ≥ 0.08 → v32 becomes the E4B final; 0.05–0.07 → v26 stays; ≤ 0.04 or timeout → v26 stays and the distillation line closes for the LB.
- **Submitted:** ref 58811831, 04:54:09 UTC Nov 24. Score due around 05:00 UTC Nov 25. No slot left today.

### Nov 24: v32 check: 6/24 (best E4B), but projection 10.4 h; rule says close the distillation line

- **Run:** `check-l4` v13, v32 (v31 + T4's `e4b_short`) on B0's 24 tasks, concurrency 1, rc 0, RUN_DONE 19:37 UTC Nov 23 (1.5 h). Artefacts: `results/runs/v32_check/`.
- **Outcome (B0 / v31 / v32):**
  - Resolved 4 / 4 / **6**. v32 vs B0: 3 vs 1 discordant, p = 0.63; vs v31: 3 vs 1, p = 0.63. Direction only at n = 24.
  - Mean per task 100 / 182 / 191 s → projection 7.3 / 10.1 / **10.4 h**. Max 497 s (one task hit the 8-min cap).
  - Explicit submit 23 / 6 / 11; budget exhausted 0 / 7 / 3; overflow 1 / 9 / 8; median tool calls 12.5 / 28 / 28.
  - Loops stay fixed (3 tasks, 4% of tokens); malformed edits 83% / 0% / 14%.
- **Predictions:** resolves 6 (pred 3–8) and budget ≤ 3 held; calls ≤ 20, submit ≥ 14, overflow ≤ 4 and mean 110–150 s missed. The short episodes made the student submit more and run out of calls less, but it still explores nearly the full budget, so runtime did not fall.
- **Rule outcome:** projection > 9 h → close the distillation line for the LB; v26 stays the E4B final.
- **Calibration note for Shrey's call:** the 120 s overhead in the projection is an estimate. v14 (31B, local mean 231 s at concurrency 1) completed on the LB, which bounds the scorer overhead at ≤ 129 s per task. So v32 is at most (191 + 129) × 120 = 10.7 h, inside the 12 h cap if the private tasks run like new-60. A 4-min cap (`max_time_minutes: 4`) would give 9.6 h with no resolve lost on these 24 (untested change). No LB submission is pending (last: v29, Nov 21), and a timeout costs only that slot: the finals stay v17 + v26 unless v32 completes and scores higher.
- **Proposed deviation (Shrey's call):** submit v32 to the LB as is (zip `dist/v32_e4b_short/submission.zip`, SHA-256 365c48b1609a8b1b…). Otherwise follow the rule and close the line.

### Nov 23: T4 (E4B distillation on short teacher episodes) pushed

- **Shrey chose** "Retrain, short episodes" over the rule's epoch-1 check.
- **Data cut** (measured on the real `rs4.npz`, downloaded to `data/runs/rs4_npz/`): T3 trained on 381 resolved teacher episodes with a median of 18 model turns (p90 25). Keeping episodes with **≤ 16 turns** leaves 159 (42%), median 13 turns, median 9.5k tokens (p90 14.4k), 1.63M of 4.86M tokens. Adding a token cap on top changes little, so the cut is turns only.
- **Trainer:** new train-only option `max_turns` (`trainkit/data.py` `n_turns`; `--max-turns` in `make_train_notebook.py`). Validation is untouched, so on-policy val stays comparable with T3. Checked locally on `rs4.npz`: off → 381 episodes / 94 steps (T3 exactly); 16 → 159 / 38 steps.
- **Run:** `gemma4-train-e4b-short` v1 = T3's command plus `--name e4b_short --max-turns 16`. The notebook differs from T3's only in the settings, this filter and `lcprobe.py` (not used in training). Pushed 17:22 UTC Nov 23, RUNNING.
- **Pre-registered** as rows T4 and v32: val end ≤ 0.295 → build v32 (v31 + `e4b_short`) and run the same 24-task check; v32 submits only at projection ≤ 9 h and resolves ≥ 5.
- **T4 result** (`gemma4-train-e4b-short` v1, rc 0, about 40 min wall ≈ 1.3 quota-h): 38 steps, no OOM or NaN, peak 15.05 GB per rank. **On-policy val 0.369 → 0.257 (epoch 1) → 0.253 (end): −31%**, against T3's 0.233 on 2.4× the data. Corrected val 0.326 → 0.432. Artefacts: `results/runs/t4/`; adapter `data/runs/t4/adapters/e4b_short` (final export, 140 MB).
- **Rule outcome:** gain ≥ 20% → v32 with the final export. `submissions/v32_e4b_short` = v31 with `adapter: e4b_short`; the compile check passes (`gemma4-validate-submission` v30, stub adapter: model E4B, same tools as v31). Zip `dist/v32_e4b_short/submission.zip` (8 files, 104 MiB, SHA-256 365c48b1609a8b1b…). **24-task check `check-l4` v13 pushed 18:09 UTC Nov 23**, RUNNING.

### Nov 23: v31 check: temperature 1.0 fixes the loops, but 4/24 and a 10.1 h projection; the student doesn't reach submit

- **Run:** `check-l4` v12, v31 (= v30 with temperature 1.0 / top_k 64) on B0's 24 tasks at concurrency 1, rc 0, RUN_DONE 09:52 UTC Nov 23 (1.4 h). Artefacts: `results/runs/v31_check/`.
- **Outcome (B0 plain E4B / v30 / v31, same 24 tasks):**
  - Resolved 4 / 5 / 4. v31 vs B0: 2 vs 2 discordant, p = 1.0. v31 vs v30: 1 vs 2, p = 1.0.
  - Mean per task 100 / 215 / 182 s, so the projection is 7.3 / 11.2 / **10.1 h**.
  - Degenerate-loop tasks 0 / 15 / **3**; loop share of generated tokens 0 / 55 / **5%**; per-call p90 771 / 1,388 / 952 tokens.
  - Overflow 1 / 14 / 9; 28-call budget exhausted 0 / 1 / 7; explicit submit 23 / 10 / 6; median tool calls 12.5 / 19.5 / 28.
- **Predictions:** the loop numbers were met (≤ 5 tasks, ≤ 15%). Overflow ≤ 6 missed (9). Mean 120–180 s narrowly missed (182). Resolves 4, the bottom of 4–9.
- **Mechanism (new): the student runs to the end.**
  - 16/24 tasks end on overflow or the call budget, and none of them resolves. All 4 resolves come from the 8 tasks that ended cleanly.
  - The student copies the teacher's trajectory length (31B v14 scaffold: median 24 calls, 88% submit) but makes less progress per call, so it doesn't reach `submit_patch` within 28 calls or the 24.5k prompt ceiling. Plain E4B stops at about 12 calls and submits 96%.
- **Rule outcome:** projection 10.1 h > 9 h → **no LB**; the rule's next step is the epoch-1 adapter (`adapter_step47`) at temperature 1.0.
- **Read:** epoch 1 has the same on-policy val as the final export (0.234 vs 0.233) and learned from the same 24-call teacher episodes, so I expect it to run just as long. The cause-aimed alternative is retraining (T4) on teacher episodes short enough for E4B. Across two checks the adapter has not beaten plain E4B on resolves (5 and 4 vs 4), so **v26 stays the E4B final** either way. Next step is Shrey's call (GPU).

### Nov 23: v30 check: 5/24 vs 4/24, but the adapter causes degenerate thinking loops; no LB as is

- **Run:** `check-l4` v11, v30 (E4B + T3 adapter) on B0's 24 tasks at concurrency 1, rc 0, finished by 20:06 UTC Nov 22 (read Nov 23 05:20 UTC; the laptop slept again). Artefacts: `results/runs/v30_check/`.
- **Outcome vs B0's plain E4B on the same tasks:**
  - Resolved 5/24 vs 4/24 (2 vs 3 discordant, p = 1.0).
  - Mean 215 s per task vs 100 s; median calls 19.5 vs 12.5.
  - Malformed edits 0% vs 83%, so the adapter fixed the tool-call format. Wrong fixes submitted untested: 4 vs 10.
  - **Context overflow 14/24 vs 1/24**; submitted 10/24 vs 23/24.
- **Mechanism: degenerate thinking loops.**
  - 15/24 tasks have a thinking turn that repeats itself (under 15% unique words; one reaches the 8,192-token output cap).
  - The loops are **55% of all generated tokens**. Plain E4B: none. The 31B teacher on the same scaffold: 2/60 tasks, 2% of tokens.
  - Ordinary steps are teacher-like (median 129 generated tokens per call; teacher 116). Only the tail runs away (p90 1,388; teacher 719).
  - The training data renders the 31B's thinking as thinking, and the template keeps past thinking in the context, so each loop stays in the prompt. That drives both the overflows and the runtime.
- **Rule outcome:** projected LB runtime (215 + 120) × 120 = 11.2 h > 9 h, so **no LB as is**. The rule's named next step (lower `max_time_minutes`) misses the cause: no task reached the 8-min cap (max 394 s).
- **Proposed deviation (Shrey's call):** one change on v30 aimed at the loops, re-checked on the same 24 tasks (about 3 quota-h):
  - (a) sampling temperature 1.0 / top_k 64 (v27's pair; on the 31B smoke it removed the extreme loops), or
  - (b) the epoch-1 export `adapter_step47` (epoch 2 showed overfitting).
  If loops vanish, generation roughly halves, which puts the projection near 9 h.
- **Shrey chose (a)** ("Temperature 1.0"). Built `submissions/v31_e4b_distill_t10` = v30 with temperature 1.0 and top_k 64 (two lines in `configs/sampling.yaml`), pre-registered as row v31; zip `dist/v31_e4b_distill_t10/submission.zip` (SHA-256 d9fabdcbfebdc069…). Compile check `gemma4-validate-submission` v29: ok (adapter resolved, model E4B, same tools as v30). **24-task check `check-l4` v12 pushed 08:25 UTC Nov 23** (same tasks and flags as v30).

### Nov 22: T3 trained (on-policy val −37% → B4 gate); v29 scored 0.05 (keep v14's scaffold for E4B)

- **v29_e4b_v17: 0.05** (ref 58658022, COMPLETE, no timeout). v26 (v14's scaffold) scored 0.06; one task apart. Row v29's rule, 0.05–0.08 band: v17's scaffold does not help E4B, so **v14's scaffold stays the E4B base**. It is also the scaffold of the distillation data.
- **T3 L4 run** (`gemma4-train-e4b-distill` v1, rc 0, about 1.75 h wall ≈ 3.5 quota-h):
  - 94 steps, no OOM or NaN, peak 15.05 GB per rank, median 1,831 tok/s.
  - **On-policy val 0.369 → 0.234 (epoch 1) → 0.233 (end): −37%.** The rule's ≥ 25% band → B4 gate.
  - Corrected val (excluded from training) rose 0.326 → 0.457, the same direction T2a showed on the 31B.
  - Epoch 2 overfits: no on-policy gain, train loss down, corrected val up. The epoch-1 export `adapter_step47` is the conservative alternative to the final one.
  - Adapter: 258 modules at r32, 140 MB (`data/runs/t3/adapters/e4b_distill`; small artefacts in `results/runs/t3/`).
- **v30_e4b_distill built** = `v26_e4b` + `adapter: e4b_distill` (T3's final export) on the root agent; nothing else changed. Zip `dist/v30_e4b_distill/submission.zip` (105 MiB, SHA-256 1ea3b275e8cc4208…). The official compile passes (`gemma4-validate-submission` v28, with a stub adapter file for the check): adapter resolved, model E4B, same tools as v26.
- **Proposed check before any LB slot** (row v30, pre-registered): v30 on B0's 24 tasks (same list, seed and order) at concurrency 1, adapter attached from the T3 kernel. It is paired with B0's plain-E4B run (4/24, mean 100 s per task) and gives the runtime projection. This replaces the F3 half of B4, which needs new gate code. Kernel `check-l4` **pushed on Shrey's yes** ("Yes, push it"): v11 at 17:54 UTC Nov 22 (about 3 quota-h, hard stop 3.25 h).
- The watcher's laptop slept between 06:55 and 17:42 UTC, so the result was read about 10 h after the run ended (report written about 08:00 UTC).

### Nov 22: T3 (E4B distillation) built; exactness smoke passes on a tiny E4B

- **Trainer changes for E4B** (`kaggle/train/trainkit`, 31B behaviour unchanged):
  - KV-shared layers keep their K/V store (E4B shares K/V in its last 18 of 42 layers; the 31B fix dropped that store).
  - The per-layer input embedding (262k × 10,752, 5.6 GB) lives in host RAM like the main embedding.
  - The audio tower gets its own never-gathered FSDP unit; there is a bf16 load path (no NF4).
  - `max_turn` filter; validation and export at each epoch end (`-1`).
  - `make_train_notebook.py` gained `--model`, `--quant`, `--rank`, `--alpha`, `--max-turn`, `--offload-from` and `--warmup-steps`.
- **Data reuse checked on HF:**
  - E4B's tokenizer is byte-identical to the 31B's (sha cc8d3a0c…).
  - The chat templates differ only in the thinking-off generation prompt, so the 31B-rendered `rs4.npz` serves as E4B data unchanged.
  - E4B config vs 31B: hidden 2560, 8 heads, 2 KV heads, sliding window 512, global layers 5, 11, …, 41, `hidden_size_per_layer_input` 256, `num_kv_shared_layers` 18, `attention_k_eq_v` false, audio tower present.
  - Training checkpoint: `google/gemma-4/Transformers/gemma-4-e4b-it-qat-q4_0-unquantized/2` (15.9 GB, Apache 2.0).
- **Exactness smoke** `gemma4-lc-probe-smoke-e4b`:
  - v1 failed in the probe's own 3-layer real-width diagnostic, which kept E4B's 18 shared layers; HF cannot build that.
  - v2 (sharing off for that one diagnostic) passed everything. The full patched stack equals plain HF autograd on a tiny E4B with KV sharing and per-layer inputs (cosine 1.0, worst tensor rel. 6e-6, loss diff 0) with every runtime fix toggled. The noise controls and the ShardedAdamW step both pass.
  - The tiny train run exports 38 modules (6 × 7 − 2 shared layers × k/v: HF builds no k/v projections for shared layers, so the adapter matches the 258 modules vLLM serves).
  - Report: `results/runs/t3_smoke/`.
- **Real-data smoke** `gemma4-train-smoke-e4b-distill` v1 (tiny E4B, real `rs4.npz`, 16 episodes, 2 epochs): rc 0. 8 steps, validation at start / epoch end / end, two exports of 38 modules at r32. `max_turn` 4096 drops 10 episodes. The L4 notebook `gemma4-train-e4b-distill` is built, **not pushed** (needs Shrey's yes; about 3–5 quota-h expected, 4 h budget).
- **L4 run pushed on Shrey's yes** ("Yes, push T3"): `shreysharma07/gemma4-train-e4b-distill` v1 at about 06:15 UTC Nov 22, status RUNNING. Expected 1.5–2.5 h wall (3–5 quota-h); hard stop at 4 h. v29 still PENDING at push time.

### Nov 21: B0 result: E4B LoRA serving is GO; E4B quits early rather than running out of budget

`gemma4-lora-serve` v1, 0.9 h wall ≈ 1.8 quota-h (Shrey's account). Files: `results/runs/b0/`. Row B0 in `docs/experiments.md` has the details.
- **LoRA on E4B: GO.**
  - zero_lora = base and noise_lora ≠ base; `adapter:` routes to `openai/noise_lora` through the official compiler.
  - 258 target modules (q/o/MLP in 42 layers; k/v in 24).
  - So training an E4B adapter is possible on the scorer path.
- **Speed.** E4B decodes 108 tok/s (2.5k prompt) and 90 tok/s (14k), about 3× the 31B. The LoRA decode tax is 1.26–1.31×, larger than the 31B's 1.10–1.13×.
- **v26 (E4B, v14 scaffold) on 24 new-60 tasks:** 4/24, against the 31B's 12/24 on the same tasks (v14 and v17 alike). E4B's 4 are a subset.
  - Mean 100 s per task (31B ~265 s); median 11.5 tool calls of 28.
  - **22/24 runs end with the agent's own submit before any cap**; 1 call cap, 1 overflow, 0 time cap.
  - Failures (20): wrong fix never tested 10, edited the wrong file 7, other 3.
  - 0 malformed tool arguments.
- **Rule outcome.**
  - (i) GO → build the E4B trainer (B2).
  - (iii) No trigger fired, so the fallback is 'raise calls'. **Proposed deviation:** skip it. E4B stops at about 12 calls by itself, so a higher cap changes nothing.
- **Reading.**
  - E4B's problem is quitting early with a wrong or misplaced fix, the opposite of the 31B's cap-bound failures.
  - That is what 31B trajectories demonstrate, so distillation is the lever.
  - The 12 h cap leaves room (≈ 7.3 h projected). But a distilled E4B making 31B-like ~22 calls at the 1.3× LoRA tax could approach 11 h, so the gate must time it at concurrency 1.
- **Next.** v29's score (v17 scaffold on E4B, due ~08:30 UTC Nov 22) picks the scaffold. B2 (E4B trainer) is the main build.

### Nov 21: B0 pushed on Shrey's account (not Atul's)

- Shrey asked to run B0 on his own GPU quota (the weekly reset was Saturday Nov 21). The kernel was regenerated as `shreysharma07/gemma4-lora-serve`; the notebook is identical, only the owner differs. Pushed as v1 at about 19:04 UTC; status RUNNING a minute later.
- Expected about 1.5 h wall ≈ 3 quota-h; watchdog stop at 3.25 h ≈ 6.5. A background job on the Mac downloads the output into `data/runs/b0/` when it ends.
- `docs/atul_b0_e4b.md` is no longer needed for this run.
- v29 (ref 58658022) is still PENDING at 19:03 UTC.

### Nov 21: v29_e4b_v17 submitted (ref 58658022): v17's scaffold on E4B

- `submissions/v29_e4b_v17` = v17 with only `model` swapped to `gemma-4-e4b-it-qat-w4a16-ct`. Compile check `gemma4-validate-submission` v27: ok, same tree and declared tools as v17. The first push failed with a CLI JSON error; the retry went through.
- This is the step row v26's rule named for 0.06–0.09. Shrey chose it for the open Nov 21 slot, before B0's diagnosis, which it does not need. Pre-registered as row v29: prediction 0.04–0.10; ≥ 0.09 → v17's scaffold becomes the E4B base; otherwise keep v14's, which is the scaffold the distillation data uses.
- **Submitted on Shrey's yes:** ref 58658022, 08:24:09 UTC (zip SHA-256 bd7800def79df446…). Score due around 08:30 UTC Nov 22.

### Nov 21: v27 (temperature 1.0) scored 0.10; the 31B decode-diet line is closed

- **v27_temp10: 0.10** (ref 58596777, COMPLETE by 07:36 UTC Nov 21; no timeout). That is 8 tasks below the three v17-family draws (0.18 each) and below v25 (0.13).
- **Rule (row v28, applied to v27):** ≤ 0.15 → the change hurts; v17 stays the base. Thinking 2048 and temperature 1.0 have each lost when tested alone, so no untested half is left. The decode-diet line (strategy lever A, and A2/A3 with it) is closed.
- **Reading:**
  - The 8-task smoke (5/8 vs 3/8, −13% time) did not predict the hidden set.
  - Its one warning sign was non-ok tool calls doubling (7% → 14%). More garbled calls at temperature 1.0 is the likely mechanism; not verified, since there are no hidden-set traces.
  - Every departure from the v17 recipe since Nov 14 has scored below it: v21 0.13, v25 0.13, v27 0.10. The v23 tie was the exception.
- **Consequence for the plan:** v17 is the 31B final. Remaining slots carry most value on the E4B track, so B0 (on Atul's account) is now on the critical path. Its status cannot be read from Shrey's login (private kernel); no push from Atul is visible in git yet.
- The Nov 21 UTC slot is open (nothing pending).

### Nov 20: v27 submitted (ref 58596777); B0 dry run passes; B0 GPU goes to Atul's account

- **v27_temp10 submitted** on Shrey's yes: ref 58596777, 05:13:50 UTC (zip SHA-256 bf52d9de43a58b14…). Pre-registered rule: row v28, which applies to v27 under the branch. Score due around 05:30 UTC Nov 21.
- **B0 CPU dry run** (`gemma4-lora-serve-dry` v1, 3.4 min): DRY_OK. The E4B W4A16 checkpoint (`Gemma4ForConditionalGeneration`) has 42 language layers and 258 LoRA target modules: q/o/gate/up/down in all 42, k/v in only 24 (the other 18 share KV). Hidden size 2560, MLP 10240, two attention widths (q 2048 or 4096). A rank-8 adapter is 35 MB. Both adapters are discovered by the official `discover_adapters`. Report: `results/runs/b0_dry/lora_serve_report.json`.
- **B0 GPU on Atul's quota** (Shrey's choice): kernel regenerated as `atulbaliyan/gemma4-lora-serve` (`KAGGLE_OWNER=atulbaliyan`); the notebook is unchanged. Push steps for Atul: `docs/atul_b0_e4b.md`.

### Nov 20: v25 (thinking 2048) scored 0.13; branch → v27, not v28

- **v25_think2048: 0.13** (ref 58540046, COMPLETE at 05:10 UTC, about 25 h after submit; no timeout). v17's family scored 0.18 on all three draws, so this is 6 tasks lower, the same drop as v21.
- **Rule (row v25):** < 0.15 → less thinking costs fixes; drop the thinking line.
- **Reading:** on the hidden tasks the thinking budget is not mostly waste. A smaller budget cuts useful reasoning along with the loops. Loops have to be removed without capping thinking, i.e. by sampling (temperature 1.0, v27), not by the budget. This weakens the time-saving half of the Nov 19 plan (A2/A3 relied on cheaper steps). Whether temperature saves time on the hidden tasks is v27's question.
- **Branch (row v28, pre-registered):** v25 < 0.15 → the next 31B slot is `v27_temp10` (zip `dist/v27_temp10/submission.zip`, compiled in validate v25); v28_diet is shelved. The slot is open now and needs Shrey's yes.
- New `tools/submit_when_scored.py`: waits for a ref to score, then submits one of two pre-built zips by a score threshold. Dry-tested on the live listing; never run without Shrey's yes.

### Nov 20: Shrey approved building both tracks; v28_diet built and compiled, B0 E4B kernel built

- **v25 still PENDING** at 05:04 UTC Nov 20 (about 25 h after submit), so tomorrow's 31B branch is not chosen yet.
- **v28_diet** = v25 + temperature 1.0 + top_k 64 (v27's sampling exactly). It compiles with the official compiler (`gemma4-validate-submission` v26: ok, same tree and tools as v17).
  - Zip `dist/v28_diet/submission.zip` (SHA-256 87217b5cc86294ba…).
  - Fallback branch zip `dist/v27_temp10/submission.zip` (bf52d9de43a58b14…).
  - Pre-registered as row v28: v28 goes if v25 ≥ 0.15, v27 if v25 < 0.15. Rule on outcomes only.
- **B0 (E4B)**, pre-registered as row B0.
  - New module `evalkit/lora_serve.py`: the Phase-0 LoRA serving check (zero/noise adapters, routing) plus decode timing, run on whichever model the kernel attaches.
  - `make_eval_notebook.py` gained `--lora-serve`, `--serve-dry` and `--model-source`.
  - GPU kernel `gemma4-lora-serve`: the probe, then v26_e4b on 24 new-60 tasks at concurrency 1, budget 3 h. Built, **not pushed**: it needs Shrey's yes, about 3 quota-h (worst case 6.5).
  - Free CPU dry run `gemma4-lora-serve-dry` v1 pushed.
- Scorer source (adk_submission 0.2.13 `server.py`): vLLM gets `--enable-lora` only when a submission ships adapters. So the probe and the plain eval each start their own server.
- Kaggle model handles: E4B W4A16 is `google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2`. The bf16 QAT weights for training are `gemma-4-e4b-it-qat-q4_0-unquantized` (v2), the same family as the 31B's training base.

### Nov 19: strategy review to Dec 2 (Shrey: get us to the top); recommendation only, nothing decided

Full note: `docs/strategy_20261119.md`. Summary:
- **Reading of 27 submissions.**
  - Only subtractive changes moved the LB (v2, v7). Every added rule, call or adapter scored at or below its base, or timed out.
  - The three limits (12 h, 24.5k usable context, 28 calls) are all fed by generated tokens. Most long thinking steps are repetition loops (v17: 25 of 33).
  - The 31B's prompt and config levers and its self-training are used up.
  - The 0.24 group looks like best-of-N draws of v17's family. To win we need a real +0.04–0.06 in the mean.
- **Hypothesis (unverified):** byte-identical submissions may score identically (v17 = N1 = 0.18 exactly; 14 teams at exactly 0.24). If so, N1 was not an independent draw. Repeats get a one-word change from now on.
- **Open fact:** our notes say ~120 hidden tasks split 50/50 public/private, but every score is a multiple of 1/120. Shrey to read the Evaluation tab.
- **Recommended plan, two tracks:**
  - (A) 31B decode-diet ladder: after v25, stack temperature 1.0 / top_k 64 (v27 smoke: −13% time, 0 overflows); then a concurrency-1 timing run and calls raised to the largest time-neutral cap (about 32–34).
  - (B) E4B small-model prize, made co-primary:
    - B0 GPU kernel: an E4B LoRA serving probe plus a diagnosis on 24 tasks.
    - A budget change sized for a fast model.
    - Distil the 541 resolved 31B rollouts into an E4B LoRA, gated on F3.
- **Stop:** prompt-rule variants, 31B adapters, reviewer designs, graph tools/skills, teacher APIs, byte-identical repeats.
- **Process change proposed:** decision rules on outcomes (resolves, runtime, overflow), not on mechanism thresholds (v27's 0.20–0.24 vs a 0.2 bar dropped a variant whose outcomes all improved).
- **Decisions for Shrey:**
  1. Make E4B co-primary.
  2. A1 stacking (deviates from one change per run and overrides v27's rule).
  3. GPU for B0 (~2 quota-h) and A2 (~4 quota-h).
  4. Team merger yes/no by Nov 24 (merger deadline Nov 25).

### Nov 18: v27-smoke result: fails its rule (4 repetitive long steps, 14% non-ok calls); temperature line dropped

- Kernel `gemma4-eval-v27-smoke` v1 COMPLETE, 0.79 h ≈ 1.6 quota-h (Shrey's account; about 3.9 h left this week by my count, not read from Kaggle; reset Sat Nov 21). Results are in `data/runs/t27_smoke/`, scored with `analysis/loop_scan.py`.
- **Against the pre-registered rule (row v27-smoke):**
  - 4 repetitive long steps on the 6 loop tasks (bar ≤ 3; v17: 7 of 7).
  - 27/191 tool calls not ok, 14% (bar ≤ 12%; v17: 14/189).
  - Malformed `edit_file` 0/25 (bar ≤ 25%).
  - Mean 278 s per task (bar ≤ 350 s).
  - No new error type.
  - The applicable branch is "≥ 4 → temperature is not the lever; drop the line". v27 gets no LB slot.
- **What did change:**
  - The extreme loops are gone: the most-repeated line appears 15 times at most (v17: 33), and the highest duplicate share is 0.24 (v17: 0.65).
  - 0 overflows (v17: 3), and all 8 runs submitted (v17: 6).
  - The four flagged steps sit at 0.20–0.24, just over the 0.2 bar, so this is a boundary result. The rule was fixed in advance, so it stands.
  - Most of the extra non-ok calls are one control task calling `write_file` 8 times with `content` but no `filepath`, 6 of them in a row. That is a repeat loop of a malformed call, which is the risk the bar was there for.
  - Severity and error-type numbers come from `analysis/smoke_compare.py` (v17 vs v27 on the 8 tasks).
- **Next LB slot (after v26 scores, about 04:30–05:00 UTC Nov 19):** v25_think2048 (CS1's named variant, compiled in validate v23). It still needs Shrey's yes to submit.

### Nov 19: v26 (E4B) scored 0.06

- **v26_e4b: 0.06** (ref 58494565, COMPLETE at the 04:00 UTC check). No serving error and no timeout, so the scorer serves E4B with our v14 scaffold.
- **Rule (row v26):** 0.06–0.09 → a workable base, but behind the top. Next steps: port the trainer to E4B, and run one probe of v17's scaffold on E4B. The score is at the band's bottom edge, one task above "< 0.06" (which would have meant a 6-task local smoke first). Prediction 0.05–0.12 held; the most likely band, 0.07–0.09, missed low.
- Small-model board (Nov 15): 0.06 sits below the 115 teams at 0.08.
- **v25_think2048 submitted** on Shrey's yes: ref 58540046, Nov 19 04:02 UTC (zip SHA-256 5b16a7ddccbf0f49…), PENDING. The score is due around 04:00 UTC Nov 20. The rule is in row v25.

### Nov 18: v23 scored 0.18; v26 (E4B) submitted at 04:34 UTC

- **v23_exit_pin: 0.18** (ref 58455693). It scored between 04:29 and 04:34 UTC, about 24 h after its submit. That ties both v17 runs (0.18, 0.18). Rule (row v23): 0.15–0.21 → no evidence for the fast exit or the pinned issue; drop both. It finished inside the 12 h cap at 28 calls, which fits v22's timeout being the call increase.
- The rule's named next step (`max_output_tokens` 4096 on v17) was already out per OT1 (Nov 17). Next candidates: v27 (temperature 1.0) if its smoke passes, then v25 (thinking 2048).
- **v26_e4b submitted** by the background job the moment v23 left PENDING: ref 58494565, 04:34:39 UTC. This uses the Nov 18 slot. If v26 also takes about 24 h, the next submit can go in around 04:30–05:00 UTC Nov 19.
- A v25 submit job from a second session (scheduled for 00:02 UTC; the Mac woke it at 05:19 UTC) was refused with HTTP 400, because v26 was already pending. Nothing was submitted, and v25 is still unsubmitted.
- **Slot timing:** with one pending submission per team and about 24 h from submit to score, each submit can go in only after the previous one has scored. The submit time drifts later each day, and any run over 24 h costs a day.

### Nov 18: v26 refused: only one pending submission per team; v26 now waits for v23

- The queued submit ran at 01:12 UTC (later than the planned 00:02; the Mac was probably asleep) and got HTTP 400. A retry printed the server's reason: "Submission not allowed: Your team already has 1 pending submissions; please wait for one to finish scoring." (`FAILED_PRECONDITION`). v23 (ref 58455693) is still PENDING about 21 h after its submit.
- **New constraint:** one pending submission per team, on top of one per UTC day. We had never hit it, because every earlier submit came after the previous one had scored. A run that takes more than 24 h from submit to score (v22, and now v23) also costs the next day's slot, so the number of LB runs left before Dec 2 is lower than the 14 days suggest.
- A background job on the Mac checks every 5 min and submits `dist/v26_e4b/submission.zip` as soon as v23 is no longer pending (up to 18 h).

### Nov 18: v27-smoke pushed (gemma4-eval-v27-smoke v1): v17 at the model card's sampling, 8 loop-prone tasks

- Shrey chose an L4 smoke before any LB slot for the temperature variant. `submissions/v27_temp10` = v17 with temperature 0.2 → 1.0 and `top_k` 64 added (the Gemma 4 card's standard set); everything else unchanged. Pre-registered as row v27-smoke (`ef42158`): tasks, v17 baseline, predictions and decision rule there.
- Compile check passed (`gemma4-validate-submission` v25): same agent tree and tools as v17.
- Tasks (seed 0, `analysis/loop_scan.py`): 6 of the 9 new-60 tasks that had a long thinking step in both v17's and v14's runs (fastapi_5624, rich_3782, fastapi_13920, fastapi_14266, fastapi_14430, fastapi_14360) and 2 controls both resolved (fastapi_5077, fastapi_9555). One chunk of 8, concurrency 1, 8 min cap, session budget 1.5 h. Kernel folder `kaggle/probes/check_l4_v27/`.
- Pushed v1 on Shrey's account (status RUNNING). Expected about 0.85 h ≈ 1.7 quota-h, worst case 1.75 h ≈ 3.5, against about 5.5 h left this week by my count (not read from Kaggle).
- A background job on the Mac downloads the results into `data/runs/t27_smoke/` when the kernel ends and runs `analysis/loop_scan.py` on them.

### Nov 18: v26_e4b built, compiled, submit queued; temperature, context, graph tools and skills reviewed for the 31B

**v26_e4b.** `v14_thinking` with the E4B model in root and `code_analyzer` (pre-registered `80d0863`). Compile check `gemma4-validate-submission` v24: ok, same tree and tools as v14, declared model `gemma-4-e4b-it-qat-w4a16-ct` (wheelhouse unchanged: swegemma 0.2.11, adk-submission 0.2.13, google-adk 1.36.1). The compiler registers any model name, so this does not prove the scorer serves E4B; the LB run does. Zip `dist/v26_e4b/submission.zip` (SHA-256 841578d3…). Nov 17's UTC slot was used by v23, so the submit is queued for 00:02 UTC Nov 18 (background job on the Mac). The Gemma 4 model card implies E2B/E4B support thinking.

**Temperature (v17 and v14 new-60 traces, local scan, `data/runs/eval_v17_new60/x`):**
- Long thinking steps are mostly loops. v17: 25 of 33 steps of ≥ 2,048 completion tokens are repetitive (duplicate-line share ≥ 0.2 or zlib ratio < 0.25); steps ≥ 4,096 have a median 43% duplicate lines; one rich_3469 step repeats the same sentence 68 times, a fastapi_14266 step repeats "I'll just submit a patch that I think is correct." 33 times. Steps under 512 tokens: 0% duplicates.
- Tasks with such a step: 28, resolved 7 (25%), overflow 13. Without: 32, resolved 20 (62.5%), overflow 5. v14 (top_k 40): same pattern, milder (20 long steps, 12 repetitive; 6/14 vs 24/46 resolved). Correlational: stuck tasks think longer.
- Gemma 4 model card (HF, read Nov 18): "Use the following standardized sampling configuration across all use cases": temperature 1.0, top_p 0.95, top_k 64. We and every public recipe read run 0.2. Low temperature is the known cause of repetition loops in thinking models.
- Scorer: `GenerationConstraints(allowed_fields=None)`; only `max_output_tokens` and `thinking_budget` are range-checked, so temperature and top_k reach vLLM (v14's top_k 40 already ran on the scorer).
- Risk to watch: malformed tool calls. Baseline at 0.2 (v17): 28 of 170 `edit_file` calls unparseable, 10 more errors; `run_command` 106 errors of 655.

**Context overflow (v17's 18 overflow tasks, medians; tokens of tool results estimated as chars/3.6):** first prompt 3.9k; tool results 13.2k, of which `read_file` 10.5k (non-overflow tasks: 6.9k and 3.6k); generated 7.1k, of which 3.0k in steps ≥ 2,048. Shrinking those loop steps to ~600 tokens would give ≥ 2k tokens of room on 10 of the 18. Levers, strongest first: temperature (removes loops at the source); thinking 2048 (v25; the loop steps end near 4,100 tokens, so the budget does cut them, and 2048 would cut each by ~2k); `max_output_tokens` 6144 (+2,048 room; no step in v17 or v14 exceeded 5,913; a public notebook runs 6144; v15's crash with it is unexplained); dropping the three graph tools from v17's declared list (a few hundred tokens of tool schema on every call, estimated; v17 never calls them); read rules (v16: overflows 8 → 5, no resolve gain). Caveat: 17 of 18 v17 overflows are fastapi.

**Graph tools (scorer's swegemma 0.2.11 source):** `search_similar_code` resolves short names by suffix (`graph_utils.resolve_node_name` exists), phrase queries fall back to keyword matching over node names and function bodies, and every graph tool's output is capped at `max_stdout_chars` (5,000). CLAUDE.md finding 5 described an older swegemma and is corrected. Each call counts against the 28. Usage: v14 called them 4 times in 60 tasks (results 125–6,149 chars), v17 never. Not a lever: localisation is not the bottleneck (gold file seen in ~98% of tasks), and E0b found grep beats graph frontiers for co-changed sites. Unknown whether hidden repos have graph files.

**Skills (source):** compiled into ADK's `SkillToolset`; scripts run through `AdkSandboxCodeExecutor` (package `adk_eval_core`, not in our source copy) inside the task sandbox, with the 240 s command timeout and the shared call budget. They can do nothing `run_command` cannot, and v6's 0.00 in ~10 h fits skill calls hanging until timeout. Not a lever. If a helper script is ever wanted, the prompt can have the agent write it to /tmp with one `run_command` heredoc (`write_file` refuses /tmp).

### Nov 18: strategy review to Dec 2 (Shrey: how do we reach the top?); public draw census; small-model board

- **Our board:** v23 (ref 58455693) still PENDING on Nov 18 (about 21 h after submit). Public top: Yurnero 0.29 (Oct 29), 14 teams at exactly 0.24, then 0.22. Every score seen is a multiple of 1/120, so v17's 0.18 = 22 tasks, 0.24 = 29, 0.29 = 35.
- **Public draw census** (other participants' claims, read from public notebooks Nov 18, not verified): the Budget-Fit four-file set has 10 scored draws, mean 0.166, range 0.13–0.18 (`leoprovorov/score-to-gemma-4`, citing a census by Dariush Afshar); a neighbouring "0.22" bundle is the best of 8 draws that averaged 0.156; `navyadevadiga` resubmitted an identical T8 and got 0.20 then 0.15; `evgendvorkin` reproduced the 0.22 config and got 0.17. Every public 0.22–0.24 recipe read (bliverrigpdoge, ccuuuuy, matterhorn3838, honghanhhh, flexonafft, patchsmith, ayush04barai) is temperature 0.2, thinking 4096, `max_output_tokens` 8192 (one at 6144), 28–40 calls, 8–10 min, the same family as v17. **Reading:** the 0.22–0.24 cluster is best-of-N on a recipe whose mean is about 0.16–0.18; v17's two 0.18 draws sit at or above that mean.
- **Small-model board** (host notebook `ryanholbrook/gemma-4-developer-agent-small-model-leaderboard`, data updated Nov 15 23:55 UTC): 1,103 teams; top 0.12 (2 teams), 25 at 0.10, 115 at 0.08, most at 0.03–0.06. Prize: $10,000 for the best E2B/E4B submission, which must be one of the two finals. Model paths seen in a public notebook: `google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2` (served) and `google/gemma-4/transformers/gemma-4-e4b-it/1` (bf16, for training). Nothing measured by us on E4B.
- **Temperature** has never been varied in our 25 submissions or in any public recipe read (all 0.2).
- A public E2B notebook claims the official harness compacts at 14,336 tokens, interval 5; this contradicts HARNESS_README §7.2 (interval 15 / 32,768), which our runner follows. Not acted on.
- **Recommendation to Shrey (not a decision):** two tracks. (1) Small-model prize: LB probe of v14 with only the model swapped to E4B; if it runs and scores ≥ 0.08, distil the 541 resolved 31B rollouts (R2 + R3, thinking on, same scaffold; RS3 render) into an E4B LoRA. For E4B, the 31B is the stronger teacher the 31B route never had, and the adapter's time cost does not bind on a fast model. Gate on F3 (101 real bugs) before any LB slot. (2) Main board: v17 stays first final; 31B slots only for variants with a mechanism; finals picked by mean of draws, not best draw.

### Nov 17: v25_think2048 built (Shrey's choice after CS1)

- `submissions/v25_think2048` = v17 with `thinking_budget` 4096 → 2048 (one line in `configs/sampling.yaml`). Compile check passed (`gemma4-validate-submission` v23). Zip: `dist/v25_think2048/submission.zip`.
- No GPU smoke planned: six tasks cannot show a quality change and the field is already accepted by the scorer. Pre-registered as row v25 in `docs/experiments.md`.
- Queue: tomorrow's slot (Nov 18) after v23's score is read. Not submitted yet.

### Nov 17: CS1: what fills the context (file reads, then thinking); rule points to a lower thinking budget

`gemma4-context-sources` v1 (CPU; v17 new-60 + v14 G2 base arms; `results/runs/cs1/`):
- v17, average task: system + issue 20%, model output 35%, tool results 45% of the context it adds (20.3k tokens).
- **v17 overflow tasks (18):** tool results 54%; `read_file` is 82% of that, at a median 1,067 tokens per read (resolved tasks: 398), about 11 reads per task. Exact repeats 1%, re-reads 9%, test output under 1%.
- v14 (shell reads) has the same shape: file reads are 58–82% of result tokens.
- Rule outcome: neither read threshold met for v17, so the pre-registered next variant is `thinking_budget` 4096 → 2048 on v17 (never tried; our log has only 0 and 4,096). The read threshold sat at `read_file`'s 150-line cap, so it could barely trigger; my design error. A read-size variant would be a deviation from the rule.
- Open on the thinking variant: whether vLLM enforces the budget strictly (OT1 saw steps up to 5,354 tokens under a 4,096 budget, the v24 smoke one at 8,192).

### Nov 17: Phase budget (Shrey's question): already in v17; the harness has no way to enforce it per agent

- Shrey asked for a strict phase budget: first source edit by call 10–12, locate by exact strings, read only the target window. v17's prompt already says this (calls 1–8 locate, 9–12 edit, "MUST have edited a source file by call 12", one specific-string search, 40-line reads).
- Compliance on v17's saved new-60 run (labels from `trace_analyzer`): first edit by call 12 in 30 of 60 tasks (19 resolved), later in 26 (8 resolved), never in 4. Median first edit: call 6 for resolved, 16 for failed. Correlational: harder tasks locate later.
- **Schema and harness, read from source** (adk_submission 0.2.13 `schema.py`, `registry.py`; swegemma 0.2.11 `budget.py`, `tools/base.py`):
  - No per-agent limit on model steps or tool calls. `LlmAgent` has tools, sub_agents, agent tools, output_key, include_contents, skills and callback names; `LoopAgent.max_iterations` counts passes over its sub-agents, not steps.
  - Callbacks come from a closed registry and swegemma registers none, so no callback can count calls or block a tool.
  - `eval_config.yaml` sets totals only (calls, minutes, turns, command timeout).
  - The one built-in nudge: when 10 or fewer calls remain (and the cap is at least 20) every tool result carries `budget_warning: Only N tool call(s) remaining … Finalize your edits and call submit_patch soon.` At a cap of 28 it starts after call 18.
- Consequence: a phase deadline can only be asked for in the prompt, or approximated by lowering the total cap so the harness warning starts earlier (cap 22 → warning from call 12). That also removes calls resolved runs use (7 of v17's 27 resolves on new-60 used 27–28 calls), so it is not proposed.

### Nov 17: v24 smoke v2 result: thoughts are dropped and overflow disappears, but runs take 54% longer; not a candidate

- `gemma4-eval-v24-smoke` v2 (0.8 h wall, about 1.6 quota-h; about 2 with v1): 0/6 resolved; v17 had resolved 2 of these 6.
- **Mechanism confirmed:** with `include_thoughts: false` the model still thinks, and the thoughts are not kept. Prompt growth after a 1,500–3,000-token step: 326 tokens (v17: 2,041). No overflow error on the four tasks where v17 overflowed; largest prompts 12.7k–18.2k on the three fastapi ones.
- **Cost:** total time 2,221 s vs 1,441 s for v17 on the same six (+54%); two tasks hit the 8 min cap; one step ran to the 8,192-token ceiling; requests_7502 made 65 model calls. Without its earlier reasoning in view the model appears to redo it (inference from token counts; traces not hand-read).
- **Decision:** v24 is not submitted. On the scorer a 54% longer run would time out as v22 did. The context wall and the time wall trade against each other at our 28-call, 8-min settings.
- Shrey's quota this week: about 5.5 h left by my count (not read from Kaggle).

### Nov 17: v24 smoke v1 ran no task (my session budget was too small); not re-pushed yet

- `gemma4-eval-v24-smoke` v1 finished in 10 min with 0 tasks: the runner needs 6 × (8 + 1) min = 0.90 h free before it schedules a chunk (`runner.py` 98) and only 0.84 h of my 1 h session budget was left after setup. Server start, env and submission were fine. The v19e smoke had used 1.5 h for this reason; I did not check the arithmetic.
- Cost: about 10 min of 4×L4 ≈ 0.35 quota-h, no result.
- Fix: `--budget-h 1.5` (a cap on scheduling, not on cost; expected run still 40–50 min). A re-push brings the smoke's total to about 2 quota-h against the 'about 1' I quoted, so it waits for Shrey's yes.

### Nov 17: v24 smoke pushed (gemma4-eval-v24-smoke v1)

- Shrey said yes to a short GPU smoke. `submissions/v24_nothoughts` = v17 with `include_thoughts: false` (one line in `configs/sampling.yaml`). Compile check passed (`gemma4-validate-submission` v22, same tree and tools as v17).
- 6 new-60 tasks, concurrency 1, 8 min cap, session budget 1 h: fastapi_14616, fastapi_14978, fastapi_14266, rich_4079 (v17: context overflow at 27–28 calls), requests_7502, fastapi_9425 (v17: resolved at 28 calls). Expected 40–50 min wall, 1.3–1.7 quota-h (I told Shrey about 1).
- Question: does the setting drop thoughts from the history, do nothing, or switch thinking off? Predictions and rule in `docs/experiments.md` (v24-smoke).
- Noted while picking tasks: 17 of v17's 18 overflows on new-60 are fastapi tasks, so the 30% overflow rate may not carry to the hidden repos.

### Nov 17: Correction to FA1/OT1: the context wall and the 4,096 cut were already known and tried (r10, Oct 17)

- FA1 and OT1 reported the 24.5k wall as a new finding and proposed `max_output_tokens` 4096. Both were in `docs/experiments.md` already: r10 (Oct 17) measured 24,577 + 8,192 = 32,769 on v7 and submitted `v11_out4096`, which scored **0.10** against v7's 0.15 (read as noise at the time). Row v14-new60 (Oct 19) also recorded overflow rising 3.3% → 13.3% when thinking was turned on. I did not reread the table before proposing; second time this month (reproduce-first, Nov 15).
- **Rule for me:** before proposing any variant, grep `docs/experiments.md` for the config field and the mechanism.
- What FA1/OT1 add that was not known: v17 overflows on 30% of new-60 tasks; all generated tokens, thinking included, stay in the history and are 43–48% of prompt growth; no step reaches 6,144 output tokens; the split of failure endings on unseen repos.
- Consequence: a plain output-token cut is dropped as the next variant (one draw at 0.10 on v7, and 4,096 would cut steps in 12% of v17's tasks). The open candidate is reducing retained thinking on v17; it needs its mechanism verified first.

### Nov 17: OT1: thinking is kept in the context and is nearly half of its growth; v17 overflows on 18 of 60 new-60 tasks

`gemma4-output-tokens` v1–v3 (CPU; v14 base arms of G2 + v17 on new-60; 6,558 steps; `results/runs/ot1/`):
- One step generates a median of about 100 tokens; p99 about 3k; max 5,354. No step reaches 6,144, so `max_output_tokens` 6144 would truncate nothing we have seen. 4,096 would cut a step in 12% of v17's tasks.
- The long steps are thinking (tiny tool arguments, 10–13k chars of message text). Of the 22 tasks with a step ≥ 4,096 tokens, 2 resolved.
- **Everything generated stays in the history:** the next prompt grows by the generated tokens plus about 150. Generated tokens make up 43–48% of all prompt growth. All our variants set `include_thoughts: true`.
- **v17 hits the context wall on 18 of 60 new-60 tasks** (median largest prompt 21.2k of 24.5k usable). The wall is a first-order problem for our leaderboard agent, not a tail effect.
- v2's filter was wrong (it dropped exactly the long steps); v3 fixed it. Cost: one extra 2 min CPU run.
- **Candidates, one change each, on v17:** (A) `include_thoughts: false`: largest possible effect, but unverified that the vLLM path then drops thoughts from the history, and unknown whether losing them costs resolves. (B) `max_output_tokens` 6144: safe, small (+2k tokens of room, about 5 calls). A needs evidence first: either a saved run that had thoughts off (free, CPU) or a short GPU smoke (Shrey's yes).

### Nov 17: v22_calls40 timed out on the leaderboard; v23_exit_pin built per its rule

- v22 (ref 58418369): no score, timeout (Shrey read it on the site; the CLI shows COMPLETE with an empty score). Prediction had put the timeout risk at about 1 in 3.
- What it tells us: 40 calls at an 8 min cap do not fit in 12 h, while v17 (28 calls) finished twice. The call cap, not the 8 min cap, is what keeps our total runtime legal. No variant may raise calls or per-task time without cutting something else.
- Rule applied: next slot = fast exit + pinned issue at 28 calls. Built as `submissions/v23_exit_pin` (v17 + two prompt changes, limits unchanged); row v23 in `docs/experiments.md`. FA1 says both changes are worth little, so this slot mainly closes v22's question; the variant with evidence behind it is `max_output_tokens` 4096, next in line.
- Compile check on Kaggle (`gemma4-validate-submission` v21): v23 ok, same agent tree and declared tools as v17. Zip: `dist/v23_exit_pin/submission.zip`. Shrey said yes; **submitted Nov 17 04:20 UTC, ref 58455693** (zip SHA-256 51f28dfb185fe03b…). Score due around 14:00–16:00 UTC.
- Still PENDING at 19:13 UTC (14.9 h after submit). Not evidence of a timeout by itself: v22's timeout only showed up between ~12:30 UTC Nov 16 and Nov 17 morning, so the time from submit to result has run past 15 h before. Shrey expects a timeout. If it happens: v22's timeout was not caused by the 40 calls alone. None of v23's changes adds generation, so the likelier reading would be that v17's runtime sits close enough to 12 h that a run can tip over by chance.

### Nov 16: FA1 result: the binding budget is context (24.5k usable), not the call cap; what is public about the top scores

**FA1** (`gemma4-failure-analysis` v1, CPU, 2 min; base arm of both G2 gates, 196 tasks, 111 failures; `results/runs/fa1/`):
- Failed runs ended at the call cap 49 (44%), submitted before the cap 36 (32%), crashed with context overflow 17 (15%), budget/no-submit errors 6, time cap 3.
- 39 of the 49 capped failures had already seen the gold lines (35% of all failures). 35 of the 36 early-submit failures touch the gold file; 1 ran a test after its last edit.
- **Every overflow happened between 21.5k and 24.5k prompt tokens.** The server rejects prompt + `max_output_tokens` > 32,768, and all our variants reserve 8,192, so the usable prompt is 24,576. Resolve rate: 67/103 when the agent submits before the cap, 18/67 at the cap, 0/17 after an overflow.
- Time after the first `submit_patch`: median 5.8% of the run (fast exit saves little time).
- Harness, read from source: after an overflow error the working-tree diff is still taken as the patch (`agent_runner.py` 1039–1078). This closes the open question from the Nov 16 harness notes.
- **Consequence:** more calls (v22) mostly run into the context wall: about 660 prompt tokens per call, so 12 extra calls ≈ 8k tokens. Next candidate, one change: `max_output_tokens` 8192 → 4096. Not built; first check output tokens per step on the saved traces (CPU). v22's score decides the base.

**Public information on the leaderboard** (read Nov 16; forum posts are other participants' claims, not verified):
- Top: one team at 0.29 (18 entries), then 14 or more teams at exactly 0.24, most with 2–4 entries. Nobody at 0.29 or 0.24 has published a method.
- A participant with 22 submissions reports that the public score moves by about ±3 tasks between identical runs and that the public leaderboard uses 58 tasks (1 task ≈ 1.7 points). Our scores (0.13, 0.18) are not multiples of 1/58, so the count is unconfirmed; our v17 repeated at 0.18 exactly.
- The 0.22 notebook Shrey quoted is public (`bliverrigpdoge/lb-0-22-3-tweaks-40-tool-calls-no-training`): a single agent, all six tools plus graph tools, temperature 0.2, `max_output_tokens` 8192, thinking budget 4096, 40 calls, 8 min, 240 s per command, 80 turns; built on `verracodeguacas/gemma-4-agent-budget-fit-single-agent` v5. Another public notebook (`denpugovkin/...repair-lab...`) reports 0.22 for its base and 0.17, 0.12, 0.12 for three later single changes.
- Reading: the 0.22–0.24 group is plausibly public configs plus draw-to-draw noise; 0.29 is one team's best of 18 entries. This is an inference.

### Nov 16: Decision (Shrey): the teacher route is stopped

- **Decision:** no self-hosted Qwen3.8-27B pilot, no further teacher or adapter work. The remaining effort goes into config and prompt variants on the leaderboard (16 daily slots left).
- **Why:** NVIDIA's free tier is unusable (TP1), the other free routes need a payment method or forbid this use, and any adapter costs 11–15% of wall time against a margin of about 7%. Three adapters (T1, T2a, T2b) showed no gain, and G2's rule already said to stop.
- **Not learned:** whether a stronger teacher's trajectories would help. No teacher rollout ever completed.
- **Kept:** `kaggle/eval_l4/evalkit/teacher_rollout.py` and the `--teacher-pilot` generator stay in the repo, unused.
- **Next:** v22's score (ref 58418369, still pending at ~12:30 UTC) decides tomorrow's submission under its pre-registered rule.

### Nov 16: TP1 v10 (editor run): both teacher models timed out; NVIDIA's free tier is unusable for rollouts
- Key loaded, sampling fields stripped, host reachable (0.1 s, 39 models listed). Test requests, 90 s, no retries: `deepseek-v4.1-flash` timed out with and without a tool; `glm-5.3-flash` timed out with a tool and answered without one in 85.4 s. No model chosen, so the canary and the 20 tasks did not run. About 11 min of CPU.
- Same request earlier today (v5): 71.6 s and 41.4 s. So latency on this free tier is 40 to more than 90 s for a one-line request, and varies within hours.
- TP1 outcome under its rule: **endpoint unusable**. Five keyed runs, zero completed model calls inside a task; nothing measured about teacher strength. Of those five, two failed for reasons on my side (the `top_k` float I did not include in the first test request; the `!include` crash I did not dry-run).
- Rule's next step: self-host Qwen3.8-27B on 4×L4 (quota, needs Shrey's yes). Not started. My recommendation is against spending more on the teacher route: even a successful campaign ends in an adapter, and three adapters have shown no gain while costing 11–15% of wall time against a 7% margin; G2's rule already said stop.
- Report copied to `results/runs/tp1_v10/`.

### Nov 16: TP1 v7 (editor run) crashed in my own code before any request; fixed and dry-checked (v8)
- v7 exited after 5 min: `teacher_sampling()` parsed every YAML with `yaml.safe_load`, and `agent.yaml` carries `!include` tags (ConstructorError). No API call, no teacher result. Cause: I uploaded v6 without running its dry mode first.
- Fix: skip files containing `!include`. v8 = dry run pushed through the API (no key needed): exit 0, `sampling_removed: {"configs/sampling.yaml": ["top_k", "thinking_config"]}`, cap 30 min, concurrency 6.
- v9 = the real pilot, uploaded; Shrey starts it from the editor. Rule for myself: every change to this runner gets a dry run before Shrey is asked to click.

### Nov 16: TP1 v5 (editor run): endpoint answers, every real request rejected (top_k sent as a float)
- Reach OK (0.4 s). Pings: `deepseek-v4.1-flash` tool call in 71.6 s, `glm-5.3-flash` tool call in 41.4 s; DeepSeek chosen. So the v3 timeout was latency, not an outage: a trivial request takes 40–70 s on this free tier.
- Rollouts: 10 tasks finished with 0 model calls and 0 tool calls; errors `BadRequestError 400 ... invalid type: floating point 40.0, expected i32` (our `top_k: 40`, serialised as a float by ADK/LiteLLM) or the 12 min cap after retries. The runner's health check aborted before the second chunk. 46 min of CPU, no teacher result.
- Fix (v6, deviation logged in the TP1 row): strip `top_k` and `thinking_config` from the unpacked submission for teacher runs; a one-task canary before the rest; retries 6 → 3; cap 30 min, concurrency 6 (latency-bound, well under the reported 40 requests/min).
- Consequence for a full campaign if the pilot passes: at about a minute per call, a 22-call rollout is 20+ min; 500 rollouts at concurrency 6 is roughly 30 h of CPU-kernel time, i.e. three 12 h sessions. Not measured yet.

### Nov 16: v22_calls40 built and submitted to the LB (ref 58418369)
- Shrey pasted another competitor's description of a 0.22 run: 40 tool calls instead of 28, a one-word reply after `submit_patch`, immediate submit when the call budget is used up, and the issue text pinned at the end of the system prompt. Checked against the harness source: the one-word exit saves generation time on every task (the run ends on the final text after a submit); submitting at budget exhaustion adds nothing (fallback patch); the pin works through `{problem_description}` but the scorer does not compact inside a task by our reading.
- Shrey chose to test all three together on v17 (logged deviation from one change per experiment). `submissions/v22_calls40`: `max_tool_calls` 40, call plan shifted (verify until 30), one-word `done` exit, issue repeated at the end of the prompt. Compiles on Kaggle with v17's tree. Zip byte-identical to the folder (SHA-256 401302562596f209…).
- Submitted 05:54 UTC, PENDING. Prediction 0.16–0.22, timeout risk about 1 in 3. Rule in the v22 row.
- Submission detail: the upload must be named `submission.zip`; `submission_v22_calls40.zip` was rejected with HTTP 400 before the retry.

### Nov 16: TP1 v3 (editor run): key loaded, test request to the teacher timed out; no task ran
- Shrey started `gemma4-teacher-pilot` from the Kaggle editor. `teacher key: loaded` (so the secret works from the editor and stayed attached after an API push). The one test request to `deepseek-ai/deepseek-v4.1-flash` ended in `APITimeoutError` after about 10 min of retries; the runner stopped before any task. Usage: 0 calls completed.
- Not a network problem on our side as far as can be told: the pulled metadata of that version has `enable_internet: true`, and `GET /v1/models` on the same host answers in 0.2 s from the Mac. Not established: whether this model is queued/unavailable on the free tier, or whether requests with tools hang.
- Changed the check only (`teacher_rollout.reach/ping/choose`): model-list reachability, then a 90 s no-retry request per allowed model, with a tool and, if that fails, without; first model that returns a tool call is used. Allowed: `deepseek-ai/deepseek-v4.1-flash`, `z-ai/glm-5.3-flash`. Logged as a deviation in the TP1 row.
- v4 has to be started from the editor again (API-pushed runs cannot read the secret).

### Nov 16: N1 result: v17 repeat scored 0.18 again
- Ref 58369800, COMPLETE, 0.18 (first run, Oct 23: 0.18). Prediction 0.15–0.21 held. Rule: within ±0.02 → v17 stays first final and v21's 0.13 counts as a real loss. It also did not time out, so v17 fits the 12 h cap twice.
- Caveat kept: one repeat; in October v7 (0.15) and the near-identical v11 (0.10) differed by 0.05.

### Nov 16: G2 real-bug arm read: T2b −3 of 101 (p 0.61); rule says stop; no adapter final
- Atul ran `atulbaliyan/gemma4-lora-gate-t2b-f3` on Nov 15 (COMPLETE, 9.4 quota-h by his account's counter) and reported it in `research_deliverables/atul_g2_t2b_f3_report_2026-11-15.md` (PR 14, merged). Re-read here from the kernel's `lora_gate_f3_report.json`: base 47/101, T2b 44/101; 6 gained, 9 lost; McNemar p 0.61. Same numbers as his report.
- Predictions: base 25–45 missed (47); T2b − base between −3 and +4 held at the edge.
- Time at concurrency 6: 125.9 vs 144.4 min (+15%); time-cap hits 9 vs 14.
- **Rule applied (G2 row): F < 0 → stop.** Training on factory rollouts ends here; finals stay v17 and v14. What this does not test: an adapter trained on a stronger teacher's trajectories (TP1, running). It does lower the odds for that route too: any adapter pays the 11–15% time cost, and v14's margin on the scorer is about 7%.
- Small result copied to `results/runs/g2_f3_t2b/`.

### Nov 16: TP1 v2 stopped at setup: the Kaggle Secret is not readable in an API-pushed run
- Shrey stored the NVIDIA key as the Kaggle Secret and said push. `gemma4-teacher-pilot` v2 (CPU, about 5 min): the key cell printed `teacher key: NOT available: ConnectionError`, and the runner then stopped on its own assert (`TEACHER_API_KEY is empty`) before any API call or task. No teacher result; nothing spent.
- This answers the open point from the build note: `UserSecretsClient` raised ConnectionError in the version pushed through the API. Whether that is because the secret is not attached to this notebook or because API-pushed runs cannot read secrets at all is not established; the run cannot tell the two apart.
- Next: Shrey runs the same notebook from the Kaggle editor (secret ticked under Add-ons -> Secrets, then Save Version -> Save & Run All), which is the path where secrets are documented to work. No code change needed.

### Nov 16: TP1 teacher pilot built on NVIDIA's free API; dry run passed; waiting for a key
- Shrey chose NVIDIA first. NVIDIA's own FAQ: Developer Program members get free access to the hosted API endpoints 'for prototyping, research, development and testing purposes only'; rate limit and card requirement are not stated there. The public model list (`integrate.api.nvidia.com/v1/models`, 83 ids) has no Qwen3.8-27B; it has `deepseek-ai/deepseek-v4.1-flash` (HF tag mit), `z-ai/glm-5.3-flash` (mit), `moonshotai/kimi-k2.6` (modified-mit, not read), `minimaxai/minimax-m3.1-flash` (minimax-community, not read).
- Built `evalkit/teacher_rollout.py` and `make_eval_notebook.py --teacher-pilot`: v14 unchanged through the official Evaluator with the declared model name mapped to the teacher; CPU + Internet kernel `shreysharma07/gemma4-teacher-pilot`; key from the Kaggle Secret `NVIDIA_API_KEY`, popped from the environment before any sandbox starts; all traffic except the API host goes to the dead proxy; tokens and failed calls counted with LiteLLM callbacks; a one-request ping fails fast on a bad key, model id or missing tool calls.
- Pre-registered as TP1 (20 R2 tasks outside toolz/pathspec, 10 Gemma-resolved + 10 Gemma-failed, seed 0).
- Dry run v1 (setup only, no key, no API call, CPU): exit 0; 20 tasks over 8 libraries, v14 budget with the 12 min cap, registry built.
- The real pilot notebook is generated in `kaggle/eval_l4/teacher_pilot_kernel/` and **not pushed**: it needs Shrey's NVIDIA key as a Kaggle Secret attached to that notebook. Not known: whether a secret attached in the Kaggle editor stays attached when a new version is pushed through the API.

### Nov 16: Cerebras asks for a payment method (Shrey); remaining no-card routes
- Shrey: Cerebras requires a payment method before the API can be used, so that route is off.
- **Self-host on Kaggle (no account, no card):** vLLM's recipe page lists Qwen3.8-27B builds at 24 GB (INT4 W4A16), 38 GB (FP8) and 67 GB (BF16), served with `--tool-call-parser qwen3_coder --reasoning-parser qwen3`; the 24 GB and 38 GB builds fit 4×L4. Open: whether vLLM 0.19.1 from the wheelhouse knows this model or a newer vLLM must be installed in an Internet-on kernel; the model download (24–38 GB) per session; throughput on L4. Cost is quota: roughly 2 quota-h per ~50 rollouts if it runs at Gemma's speed (not measured).
- **NVIDIA build.nvidia.com:** third-party posts say email sign-up, no card, trial rate limit about 40 requests/min, and list Kimi, MiniMax, GLM and DeepSeek models; an NVIDIA forum reply says credits were replaced by rate limits. Not verified from NVIDIA's own pages; whether Qwen3.8-27B is offered is unknown.
- **Groq:** lists `qwen/qwen3.8-27b` (250K tokens/min, 1K requests/min on the paid Developer plan); its free-plan limits could not be read.
- Harness side is the same for every route: `evalkit` passes a model registry to the Evaluator, so a teacher run only swaps `ScorerServer.registry()` for LiteLLM clients pointed at another base URL (remote API or a local vLLM).

### Nov 16: zero-cost teacher routes checked (Shrey: no money)
- **Candidate: Qwen3.8-27B on Cerebras's free tier.** HF API: licence apache-2.0, 27.8B parameters, created 2026-08-05. Its own model card reports agentic-coding scores well above its comparison columns (SWE-bench Pro 61.7; self-reported, no independent number seen). Cerebras rate-limit page, free tier: `qwen-3.8-27b` 300 requests/min, 150K uncached tokens/min (750K total), no daily token cap listed. At ~0.25 M tokens per rollout, 800 rollouts ≈ 200 M tokens ≈ 22 h of wall time at the uncached limit, less with caching. Cerebras terms: output ownership follows the model's own terms; Cerebras does not train on API content; prohibited are 'unreasonable or disproportionately large load' and using the service to build products competing with Cerebras. Limits can change without notice.
- **Fallback with no third party:** the same 27.8B model fits 4×L4, so we can serve it ourselves in the L4 runner. Costs GPU quota instead of money: about 16 wall-h ≈ 32 quota-h for 800 rollouts at our measured ~51 tasks/h, which would crowd out training and gates in the same week.
- **Ruled out:** OpenRouter `:free` models are capped at 50 requests/day (1,000/day after buying $10 of credit); 800 rollouts need about 17,600 requests. Cerebras free `gpt-oss-120b` is capped at 1 M tokens/day. Gemini's free tier has the competing-models clause. Groq and Mistral free limits could not be read today.
- Needs from Shrey for the Cerebras route: a free Cerebras account and its API key stored as a Kaggle Secret. Not started; no account created.

### Nov 16: teacher candidates priced (OpenRouter list read Nov 15 UTC); no money spent
- Per-rollout size: R2 shard 0 has mean 22 model calls and 20 tool calls per task (301 rows; token counts are not in the per-task rows). Assumed ~0.25 M input and ~8k output tokens per rollout; that assumption is the weak point of every figure below. 800 rollouts assumed.
- Prices per million tokens (input / output / cached input) and cost for 800 rollouts, uncached and with ~85% of input read from cache (caching behaviour not verified for any host):
  - `qwen/qwen3-coder-next` 0.12 / 0.80 / 0.07 → about $29, or $21 cached. Licence apache-2.0 (HF API, checked). Model card: 80B total / 3B active, 262k context, 'designed specifically for coding agents', SWE-bench Verified 70.6.
  - `minimax/minimax-m2.5` 0.27 / 0.95 / 0.03 → about $60, or $19 cached. Licence 'Modified-MIT' (HF card; conditions not read). Card claims SWE-bench Verified 80.2.
  - `deepseek/deepseek-v3.2` 0.26 / 0.38 / 0.13 → about $54, or $32 cached. Licence not checked today.
  - `z-ai/glm-4.7` 0.40 / 1.75 / 0.08 → about $91, or $37 cached. Licence not checked today.
  - `moonshotai/kimi-k2.5` 0.50 / 2.50 / 0.15 → about $116, or $57 cached. Licence not checked today.
- Newer listings (DeepSeek V4.x, GLM 5.x, Qwen 3.7/3.8 flash/plus) are cheaper still, but I do not know whether they are open-weight or what their terms are; not considered.
- Terms: OpenRouter's terms say output ownership follows each model's own terms and third-party provider terms apply. Gemini API terms: 'You may not use the Services to develop models that compete with the Services', and unpaid-tier content is used by Google; ambiguous for training a Gemma adapter, so Gemini is not proposed as teacher.
- Recommendation: Qwen3-Coder-Next, starting with a 20-rollout pilot (about $1) on a CPU kernel with Internet to measure real tokens per rollout, its resolve rate on factory tasks, and whether its calls fit our tools and 28-call cap. Needs from Shrey: an OpenRouter account with a few dollars of credit and the key stored as a Kaggle Secret. Not started.
- Schedule if it goes ahead: pilot and rollouts this week on CPU (no quota); training (~12 quota-h), serving probe (~1.2) and held-out gate (~7.5 for two arms) after the Nov 21 quota reset; leaderboard not before about Nov 25. One attempt, not two.

### Nov 16: competition rules re-read for teacher-trajectory training: allowed
- Rules page read Nov 16 (17 days to go). §2.6: external data and models are acceptable unless prohibited by the Host, if 'reasonably accessible to all' and of 'minimal cost'; the example given as acceptable is a small LLM subscription. §2.5.a.3: input data or pretrained models with an incompatible licence need not themselves be open-sourced. §2.8: winners deliver training and inference code and a reproducible description. Foundational 6.c: open-source code used must be under an OSI licence that allows commercial use. Nothing prohibits training on another model's outputs. Matches the Sep 27 summary.
- Not settled by the competition rules: each teacher provider's own terms on training with its outputs. Open-weight teachers under Apache-2.0 or MIT avoid the question; hosted proprietary models need their terms read first. Not read yet for any specific provider.
- Feasible on the harness: `swegemma/cli.py` builds the model through LiteLLM from `OPENAI_BASE_URL` / `OPENAI_API_KEY`, so a teacher behind any OpenAI-compatible endpoint can run our exact scaffold and tools on a CPU kernel with Internet (no GPU quota). The key would have to be a Kaggle Secret set by Shrey.
- Precedent to keep apart: `v8_conv_lora` (200 public OpenHands runs converted to our calls) collapsed to 0/114. That was another scaffold's trajectories with reasoning stripped and windows cut mid-run; teacher runs through our own scaffold are a different experiment, but it shows imitation data can break the agent, so any teacher adapter goes through the held-out gate first.
- Cost not priced for a specific provider. Rough: ~22 calls × ~10k tokens ≈ 0.2–0.25 M input tokens per rollout; 800 rollouts for ~500 successes ≈ 180 M tokens. Against the $50 cap this only fits a cheap open-weight host or prompt caching.

### Nov 16: harness source read (CPU, free); parallel-attempts smoke not needed and not built
- `gemma4-harness-source` v1 (`kaggle/probes/harness_source/`) copies the Python sources of swegemma 0.2.11 and adk_submission 0.2.13 out of the competition wheelhouse; read locally from `data/runs/harness_src/` (gitignored, not committed). This answered both unknowns the GPU smoke was for, so no GPU was used.
- **One working tree.** `submit_patch` is `git diff` of `/workspace` against the baseline commit (`tools/execution.py`). Every agent in a submission edits the same tree; there is no per-agent copy.
- **One call counter.** `Context.check_budget` increments a single `tool_calls_used` for the task; tools run under one lock (`tools/base.py`). `ParallelAgent` is plain ADK: model calls run concurrently, tool calls one at a time, and all sub-agents draw on the same `max_tool_calls`.
- **First submit ends the run.** The runner breaks as soon as any agent returns a final text after `patch_submitted` is set, and again when the event stream ends with a patch submitted (`harness/agent_runner.py` 854–864, 920–922). Later submits replace earlier ones, but only until that point.
- **Fallback patch.** If no agent submitted, the runner takes the working-tree diff as the patch (1054–1078). So a run that hits the call or time cap after editing is still scored on its edits.
- Up to 3 continuation nudges when an agent stops without submitting.
- **Consequence:** k full attempts in parallel would overwrite each other and the first to submit would end the run. Parallel attempts are only possible if each attempt works in its own copy outside `/workspace` and a last agent applies one, all by prompt, with the call cap raised k-fold. That is the kind of multi-step protocol Gemma did not follow in v19 (rules ignored on 4 of 8 runs), and selection would rest on Gemma's own check scripts, which passed an unresolved task. Decision: not built.

### Nov 16: literature check on our failure modes; reproduce-first prompt variant not built
- Read SWE-Gym, SWE-smith, R2E-Gym, Agentless, DeepSWE, SWE-Dev against our problems. Their gains come from (a) training on a stronger teacher's trajectories through the same scaffold (SWE-Gym: 491 trajectories, 7.0% → 20.6%; on-policy-only data 'limited improvement'), and (b) several candidate patches plus test-based selection (Agentless 25.7% → 32.0% with reproduction tests; SWE-Gym 20.6% → 32.0% with a verifier). We have done neither; T1/T2a were on-policy self-training, the variant they report as weakest. SWE-smith: synthetic bugs train about as well as real PRs at equal size (8.6–8.8% vs 9.2%).
- Shrey asked for a reproduce-then-fix prompt variant. Before building, checked our own record and did **not** build it: v10b ('test before submit' + edit deadline) 0.10 vs v7 0.15; v19b–e (check script written from the issue) gave PASS on an unresolved task, ignored its rules on 4 of 8 runs and was dropped; v21 (find every site first) 0.13 vs v14 0.17. Three prompt-added steps, three results at or below base, and the one direct look at Gemma's check scripts says they do not discriminate. A fourth rule of the same kind is not worth a slot.
- Untried and next candidate: `ParallelAgent` attempts with selection. Unknown: whether parallel sub-agents share one working tree and what `submit_patch` does with several. Needs a small L4 smoke (GPU, Shrey's yes) before any LB slot.

### Nov 15: N1 submitted: v17 unchanged, to measure LB noise (ref 58369800)
- Shrey chose to spend today's slot on a repeat of v17. Zip `dist/v17_superagent/submission.zip` is byte-identical to the committed folder. Submitted 04:57 UTC, PENDING. Prediction 0.15–0.21; rule in the N1 row of experiments.md.
- v21's 0.13 confirmed through the CLI after Shrey renewed the Kaggle login.

### Nov 15: v21_readfirst scored 0.13 on the LB; dropped
- Ref 58340523, score reported by Shrey (the CLI login on the Mac had expired, so not re-read). Prediction was 0.15–0.21: missed low. v14 is 0.17, v17 0.18; the gap to v14 is about 5 of ~120 tasks, unpaired.
- It did not time out, so the read-first rule fits inside the cap; it just did not help. The LB rule had no band below 0.15; decision: drop v21, do not run `gemma4-lora-gate-v21-f3` (saves about 8 quota-h). Finals remain v17 and v14.
- Not known: whether the loss comes from the rule spending calls (fewer edits/tests inside the call cap) or from worse fixes; there are no scorer traces to tell.

### Nov 14: G2 real-bug arm for T2b generated for Atul's account; not pushed
- Shrey said yes to the F3 arm on Atul's quota. Deviation from the G2 row: the arm runs base + T2b only (T2a was dropped by the rule), as `atulbaliyan/gemma4-lora-gate-t2b-f3` (`kaggle/eval_l4/lora_gate_t2b_f3_kernel`, built with `KAGGLE_OWNER=atulbaliyan`). 2 arms × 101 tasks, about 4 h ≈ 8 quota-h.
- Not pushed: this machine is logged in to Kaggle as shreysharma07 only, so Atul has to push it. He needs read access to `shreysharma07/gemma4-task-factory-f3` (new since his last run) besides `gemma4-scorer-env`, `gemma4-devset-build`, `gemma4-test-overlays` and `test-deps-wheels`.
- Predictions are the ones already in the G2 row: base 25–45 of 101; T2b − base between −3 and +4; about 4 h ≈ 8 quota-h. F ≥ 0 → one confirmation before any LB run; F < 0 → stop.

### Nov 14: G2 held-out result: T2a −2, T2b +3, neither significant
- `gemma4-lora-gate-t2a` v1, 5.6 h (about 11.2 quota-h; Shrey's week is at about 21.8 of 30). 95 held-out toolz+pathspec tasks: base 38, T2a 36 (3 gained, 5 lost, p 0.73), T2b 41 (4 gained, 1 lost, p 0.38). T2b vs T2a: 8 vs 3, p 0.23.
- Predictions: base held; T2a missed (predicted +1 to +5, got −2); T2b held.
- Time at concurrency 6: arm wall 99.7 / 113.7 / 110.7 min (T2a +14%, T2b +11%); 12-min cap hits 1 / 6 / 8. v14 has under 0.8 h (about 7%) of margin on the scorer, so either adapter needs a budget cut to fit.
- Rule applied: T2a is dropped. T2b is in the +2 to +5 band, so the next step is its F3 arm (about 7.5 quota-h, needs Shrey's yes); not pushed.
- Reading: on-policy loss does not predict resolves (T1: +2 of 95, p 0.75; T2a: −40% loss, −2 resolves). The only difference between T2a and T2b is the corrected-step data, and that is the arm that moved up.

### Nov 14: LP3 result: both adapters survive serving; G2 held-out gate running
- `gemma4-lora-probe-t2a` v1, 36 min (about 1.2 quota-h). Served W4A16 base, 40 on-policy val episodes: base 0.0866, T2a 0.0517 (−40.4%, 40/40 episodes better), T2b 0.0566 (−34.7%, 40/40). All LP3 predictions held; rule met for both, so the gate keeps all three arms.
- T2b is worse than T2a on 38 of 40 episodes, 9.5% pooled (5.8% on the NF4 training base). The probe does not score the corrected episodes, so it shows only T2b's cost, not its benefit.
- `gemma4-lora-gate-t2a` v1 was RUNNING at 12:18 UTC (it left the queue when the probe ended or before; start time not known).
- Correction to the dry-run note: `ModuleNotFoundError: wrapt` is a sitecustomize message printed in every run of this kernel family, so it is not the reason `f3_jsonpathng_001`'s gold fails; that reason is unknown.

### Nov 14: LP3 probe and G2 held-out gate pushed to GPU (Shrey's account)
- Three-arm dry run (`gemma4-lora-dry-t2a` v2, setup only) passed: per-arm manifests base [], t2a_lora, t2b_lora; server manifest holds both adapters; 95 and 101 tasks load.
- Shrey said push both. Pushed 11:41 UTC: `gemma4-lora-probe-t2a` v1 (RUNNING; base, T2a, T2b; about 35 min, 1.2 quota-h) and `gemma4-lora-gate-t2a` v1 (QUEUED at push; base, T2a, T2b on the 95 held-out tasks; about 5.5 h, 11 quota-h; budget 10.5 h).
- The gate was pushed without waiting for the probe (LP3's rule gates each adapter on a 15% gain). If the probe fails for an adapter, cancel the gate.
- Not pushed: `gemma4-lora-gate-t2a-f3` (runs only if the held-out arm gives ≥ +2) and `gemma4-lora-gate-v21-f3` (waits for v21's LB result).

### Nov 14: Gate dry run passed (gemma4-lora-dry-t2a v1, CPU)
- T2a adapter and `rs4.npz` found; 40 on-policy val episodes, 612k tokens, longest 26,446.
- Gold and empty patches through the eval kernel's own offline sandbox: held-out 95/95 gold resolve, 0 empty resolve; F3 **100/101** gold resolve, 0 empty resolve. The F3 worry (requirements fetched from PyPI in the factory harness) did not materialise.
- The one F3 failure is `f3_jsonpathng_001` (`ModuleNotFoundError: wrapt` in this sandbox). It stays in the task list (it fails in every arm, so paired results are unaffected) and is excluded when reporting base rates: F3 has 100 scorable tasks.
- v2 of the dry run (setup only, `--no-gold`) checks the three-arm path: per-arm submissions and the server manifest holding both adapters.

### Nov 14: v21_readfirst submitted to the LB (ref 58340523), before its F3 gate
- Shrey: submit v21 first so no GPU hours are spent if it performs poorly. Deviation from the v21 pre-registration (gate first), logged in the row with LB predictions and an LB rule.
- Compile check on Kaggle (`gemma4-validate-submission` v19): v21 ok, same agent tree and declared tools as v14.
- Submitted Nov 14 10:48 UTC via the CLI, status PENDING; today's slot is used. Result expected in about 10-11 h.
- Known risk: the variant adds calls and v14 has under 0.8 h margin on the 12 h cap; a timeout would score 0.00 and say nothing about the rule itself.
- The v21 F3 gate notebook stays generated and unpushed.

### Nov 14: v21_readfirst built and pre-registered (prompt variant gated on F3); plan after it: train on real bugs
- Shrey: push probe and gate, make a submission from the prompt option, then train on real bugs (mine more libraries with the F3 pipeline).
- `submissions/v21_readfirst` = v14 + one prompt section (step 1b: read every line before editing, one grep for sibling sites, list sites, edit all before testing). Pre-registered as v21; gate = v14 vs v21 on the 101 F3 tasks, `gemma4-lora-gate-v21-f3`, about 8 quota-h. **Not pushed to GPU.**
- evalkit gate: `lora_adapter: none` runs a prompt variant against the base with no adapter.
- Local compile check is not possible (no adk_submission on the Mac); `gemma4-validate-submission` v19 on Kaggle compiles v21 and v14.
- Time risk logged in the row: v21 adds calls and v14 has under 0.8 h margin.

### Nov 14: Deviation: T2b added to G2 as a third arm (Shrey)
- Shrey reversed the T2a-only decision before any GPU run: G2 and LP3 now have arms base, T2a, T2b. This deviates from T2's pre-registered rule (T2b on-policy val 5.8% above T2a's -> T2a only). Reason: the miss is 0.8 points on one seed, and T2a alone only repeats T1's signal.
- Cost: held-out arm about 11 quota-h instead of 7.4; probe about 1.2 instead of 0.9.
- evalkit: `lora_adapter` may list several adapters; the gate builds one submission per adapter from the same zip and one server manifest with all of them; paired results for each adapter vs base and T2b vs T2a.

### Nov 14: Decision: G2 runs T2a only; LP3 and G2 pre-registered, kernels prepared (no GPU)
- Shrey: T2a only, following T2's rule. T2b's adapter stays in Atul's kernel output, unused.
- Consequence to keep in view: T2a is the control (the same signal as T1 on more data), and T1 gave +2 in G1. The corrected-episode signal, which the plan was built around, is not tested by this gate.
- Pre-registered: **LP3** (serving probe of T2a; the plan calls it LP2, that ID was taken) and **G2** (arm H = 95 held-out factory tasks, arm F = 101 F3 real-bug tasks, F only if H ≥ +2).
- evalkit: `lora_adapter`, `lora_data`, `gate_set` settings; probe reads any rftset file and skips corrected val episodes; gate has an F3 loader; `lora_gate --dry` now runs gold and empty patches through the kernel's own sandbox. Generator flags `--lora-adapter`, `--lora-from`, `--lora-data`, `--gate-set`; T2 kernels get their own slugs, T1's are untouched.
- New submission `submissions/v20_t2a_lora` = v14 + `adapter: t2a_lora` (the only difference from v14).
- Open risk the dry run checks: F3 was verified in the factory harness, which fills missing requirements from PyPI; the eval kernel is offline.

### Nov 14: T2b training finished (atulbaliyan/gemma4-train-t2b-lora); rule says G2 runs T2a only
- COMPLETE, rc 0. 66 optimizer steps in 355 min (about 11.8 quota-h on Atul's account), peak 17.47 GiB per rank, no NaN. 532 train episodes of which 141 corrected; corrected share 4.88% raised to 15.0% (scale 3.44), as pre-registered.
- On-policy val: 0.1011 -> 0.0719 (step 33) -> **0.0695**. T2a ended at 0.0657, so T2b is **5.8% above**. Predictions "≤ 0.0666" and "within 5% of T2a" both missed.
- Corrected val: 0.7073 -> 0.0602 -> **0.0509**, 93% below T2a's 0.7731. Prediction (≥ 30% below) held by a wide margin.
- **Pre-registered rule: T2b on-policy val more than 5% above T2a's -> G2 runs T2a only.** It triggers, by 0.8 points. One seed, 40 episodes, no noise estimate, so the miss is narrow; running T2b in G2 anyway would be a deviation and needs Shrey's decision.
- The corrected tail (edit, test run, cleanup, submit) is templated, so a loss of 0.05 there is expected. It shows the signal trained, not that the model edits at the right moment on new tasks.
- Pre-clip grad norm above 5 on 5 of 66 steps (max 17.5), the same rate as T2a.
- Adapters in Atul's kernel output (`train_out/adapter_step33`, `adapter_final`, `adapters/t2b_lora`). Small results in `results/runs/t2b/`.
- Quota used this week so far: Shrey about 9.4 of 30, Atul about 11.8 of 30.
- Next: LP2 serving probe for T2a, then G2 (needs an eval kernel reading F3's output). No GPU pushed.

### Nov 14: T2a training finished (gemma4-train-t2a-lora v1)
- COMPLETE, rc 0. 48 optimizer steps in 283 min (about 9.4 quota-h on Shrey's account), peak 17.47 GiB per rank, no NaN. It got past model load at 10.6 min.
- On-policy val (40 held-out toolz + pathspec episodes): 0.1011 at start, 0.0678 at step 24, **0.0657** at the end. Prediction was ≤ 0.0666: held. Most of the gain came in the first half.
- Corrected val (12 held-out corrected episodes, none in this arm's training): 0.7073 at start, **0.7731** at the end, 9% worse. So T2b's bar (30% below T2a) is ≤ 0.541.
- Pre-clip grad norm above 5 on 5 of 48 steps (22.8 at step 1, then 6.9, 13.8, 20.5, 28.6); clip is 1.0. This arm has no corrected episodes, so they are not the cause of such spikes. Cause not examined.
- Adapters in the kernel output: `train_out/adapter_step24`, `train_out/adapter_final`, `adapters/t2a_lora`; 410 modules, 245 MB each. Small results in `results/runs/t2a/`.
- Val loss says the adapter fits the data, not that it resolves more tasks (T1 had the same fit). That is G2's question.
- Next: T2b on Atul's account (needs `gemma4-rftset-rs4` shared with atulbaliyan), then LP2 serving probe and G2. No GPU pushed.

### Nov 14: T2a training pushed (gemma4-train-t2a-lora v1, 4xL4)
- Shrey said yes. Pushed 03:5x UTC Nov 14, status RUNNING. Settings as pre-registered (T2): rs4.npz with corrected episodes excluded, 1 epoch, val and export at step 24 and at the end, budget 10.5 h. Expected 48 steps, about 5 h = 10 quota-h; worst case 21 quota-h if it runs to the budget.
- The first three `kaggle kernels push` calls failed with "Expecting value: line 1 column 1" and created nothing (the kernel did not exist afterwards); the same call through the Python API then returned HTTP 200 and version 1. Cause not found; only one version exists.
- Not yet confirmed: that the trainer got past model load (logs are not readable while the kernel runs).
- T2b (Atul's account) not pushed: needs `gemma4-rftset-rs4` shared with atulbaliyan.

### Nov 13: T2 trainer ready (CPU smoke passed); F3 gave 101 verified real-bug tasks
- Shrey: prepare T2. Pre-registered as T2 in experiments.md. Both arms read `rs4.npz` (RS4c): T2a excludes corrected episodes, T2b scales them to 15% of train weight. 1 epoch.
- trainkit: data modes rs3/rs4, `corr` keep/exclude, `corr_share`, validation split into on-policy and corrected sets (`val_set` events). Notebooks: `kaggle/train/l4_t2a_lora` (shreysharma07), `l4_t2b_lora` (atulbaliyan), **not pushed**.
- CPU smoke `gemma4-train-smoke-t2b-lora` v1 (tiny model, real RS4 tokens, 12 episodes of which 2 corrected): rc 0, 6 steps, corrected share 6.0% -> 15.0% at scale 2.75, both val sets reported at start / step 3 / end, two adapter exports with correct shapes. Grad norm before clipping was 5.5 and 8.1 on two of six steps against about 2 on the others (not checked whether those were the steps with corrected episodes; clip is 1.0).
- To run T2b on Atul's account: share kernel `gemma4-rftset-rs4` (and `gemma4-train-wheels` if not shared) with atulbaliyan.
- **F3** (`gemma4-task-factory-f3` v1, 51 min): 101 verified real bug-fix tasks from 11 unseen libraries; all predictions held. Rule met: F3 is the real-issue arm of G2, so new-60 x2 is not needed for that. With a real-issue gate that shares no repo with the competition data, training on old-54 becomes possible without spoiling the gate; not decided.
- Nothing on GPU yet. Quota resets Saturday Nov 14.

### Nov 13: RS4b and RS4c: corrected set stays at about 140; T2b uses RS4c with a higher weight
- Shrey approved a re-render on my recommendation (allow scratch writes before the cut). **RS4b: 140 train corrected (predicted 220-330).** My reason was wrong: only 11 episodes gained a cleanup step.
- RS4c (deviation from RS4b's stop rule, logged; free CPU) classified pre-cut writes by the snapshot instead of by file name. **141 train + 12 val.** The tagger was not the cause.
- **Finding:** in 282 of 587 failed runs the model changes a tracked source file before every line it needed to change had been displayed (24 more submit before). Not yet split by kind; for multi-site tasks this includes fixing site 1 before finding site 2. This fits H1's 239 multi-site failures that never saw every gold function.
- Decision (RS4c's rule): T2b trains on RS4c = kernel `gemma4-rftset-rs4` v3 output. No more re-renders. Corrected share is 4.9% of train weight (35k tokens); raise it to about 15% at training time (a trainer option, to be pre-registered with T2).
- F3 still RUNNING. Quota resets Saturday Nov 14; next step is the T2a/T2b training pre-registration and kernels (GPU, needs Shrey's yes).

### Nov 13: RS4 result: 129 train + 10 val corrected episodes, all replay-verified
- Shrey: build RS4. `gemma4-rftset-rs4` v1 (CPU). RS3 part unchanged (391 train / 40 val).
- Funnel: 587 failed -> 327 lost because the run wrote something (usually a repro script) before every needed line was visible; 163 reached replay; 145 passed (edit applies, equals gold, tests pass); 129 train + 10 val after render. Multi-site 72 of the kept train episodes.
- Deviation from the plan (logged at pre-registration): no context trimming, so T2a and T2b differ by the corrected episodes only.
- **Concern:** corrected episodes carry 32k trained tokens, 4.5% of train weight. The T2a/T2b contrast is small. Two ways to enlarge it, neither done: (1) allow a scratch write before the cut and add a cleanup step (recovers part of the 327); (2) raise the corrected weight (cap is 40%).
- Rule met (>= 100). F3 still running.

### Nov 13: H1 result (211 usable corrected episodes); F3 mining kernel pushed
- Shrey: start both free CPU steps.
- **H1** (`gemma4-h1-corrected` v1): 587 failed runs; every gold function seen by some step on 323 (55%), median cut step 6; usable for corrected episodes 211 (100 multi-site). Rule met (>= 150). Three predictions missed: the hunk-uniqueness check passed on only 58% of tasks (expected >= 95%; cause not examined, RS4 should anchor edits by line number), so usable and multi-site counts are below prediction.
- New fact: on 239 multi-site failures the run never saw all gold functions. For multi-site tasks the first gap is finding the second site, before any edit.
- **F3** (`gemma4-task-factory-f3` v1, CPU, Internet on): mining real fix commits in 19 unseen libraries; RUNNING, expected 3-5 h. First run of new code; not smoke-tested (no local compute).
- Competition's own data (Shrey asked): the 129 public tasks are our only real-issue set and are used for evaluation (new-60, old-54). Training on old-54 is possible with the corrected-episode method but would contaminate new-60 as a gate (same 3 repos); decide once F3 shows whether we have another real-issue gate.

### Nov 13: risk plan added to docs/training_plan_t2.md
- Shrey asked for a plan against the three main risks before anything starts.
- Transfer: F3 real-bug gate set (CPU, eval only) or new-60 x2 as a real-issue arm; adapter must gain on held-out factory tasks AND not lose on real issues; first passing adapter goes to the LB at once.
- Off-policy steps: every corrected episode is replayed and kept only if diff = gold and tests pass; loss on tool-call arguments only; corrected share <= 40% of weight; two val sets; 10-task behaviour smoke before G2.
- Time: one criterion, adapter/v14 mean task time ratio <= 1.03 at concurrency 1. Checked from existing v14 new-60 data: a 6 min cap saves 2% (3 resolved tasks at risk), 5 min saves 6% (4 at risk), so the cap is a weak lever. Offsets tried in order; offsets tested on the LB without the adapter in week 1's free slots.
- Note: v14's local projection is 7.7 h per 120 tasks while the scorer takes over 11 h, so local timing only supports ratios, not absolute times.
- Week 1 now costs about 56-64 of 60 quota-h. Nothing started.

### Nov 13: T2 training plan written (docs/training_plan_t2.md)
- Shrey: quota is 30 h per week per account (60 with Atul), reset Saturday Nov 14. LB today: top 0.29, large group at 0.24, ours 0.18.
- Plan: change the training signal, not the trainer. T2a = 1 epoch on RS3 (control). T2b = 1 epoch on RS4 = RS3 + corrected failures (model's own trajectory to the gold function, then the gold edit in v14's format, test, submit; loss on appended steps only) + waste steps removed from context. Gate G2: 3 arms on the 95 held-out tasks; then a concurrency-1 timing run before any LB use.
- Week 1 cost about 38 of 60 quota-h. Not started; H1 and RS4 are free CPU steps and come first. Nothing pre-registered in experiments.md yet.

### Nov 13: RS3 result: training set ready (391 train / 40 val)
- 541 resolved -> 532 kept -> train 391, val 40 (toolz + pathspec), capped out 101. Train multi-site 137 (RS2: 50). f2 episodes 188.
- All pre-registered predictions held; 0 episodes over the trainer's 28,672-token limit; span mismatch 3.5%.
- Size: 1,181 train chunks, 4.70M target tokens = 2.0x RS2. At T1's rate 2 epochs is about 19 quota-h, more than one account's weekly budget in one session (T1's session budget was 10.5 h), so T2 needs either 1 epoch, two accounts, or a resume across sessions. Not decided.
- Decision rule met: RS3 is the T2 training set. Next: pre-register T2 (what changes vs T1, since G1 was flat) before spending GPU.

### Nov 13: RS3 render pushed (gemma4-rftset-rs3 v1, CPU)
- Shrey: start RS3. RS2's render on R2 + R3 resolved runs (541); one change = the data. Hold-out and caps unchanged.
- Kit change: R2 and R3 archives share the name `eval_rollout_s<k>.tgz`, so shards are keyed by source kernel (`build.sh --rs3`, 4 shards expected). RS2 mode regenerated, behaviour unchanged apart from the extraction folder.
- Inputs: factory v0/v1/v2 datasets; rollout kernels shreysharma07 s0 + atulbaliyan s1 for both R2 and R3.

### Nov 12: v19e smoke result -> drop the reviewer (v19 line closed)
- 7/10 resolved (v19d 8/10, v19b 8/10). fastapi_5624 lost: with cap 36 the solver ran to 33 calls and hit context overflow.
- Reviewer got slower, not faster: mean 96 s (v19d 70 s, target <= 40), max 17 calls, 2 tasks at the 8 min cap inside the reviewer without a submit. Mean task time 335 s (v14 about 231 s). The "one retry" and "read source only after FAIL" rules were ignored on 4 of 8 reviewer runs.
- Across three smokes (30 task-runs) the reviewer edited source once and never converted a failing patch; its check printed PASS on the wrong fastapi_14479 patch twice.
- Solver warning rule, first data: warning at 26 calls on 4 tasks; 0, 0, 2, 7 more calls. Two of those four overflowed, so raising the cap to 36 trades reviewer room for overflow risk.
- **Decision (pre-registered rule): drop the reviewer.** A Gemma second pass that writes its own check is neither bounded by prompt nor discriminating. v14/v17 stay the LB candidates. Quota: Shrey about 1 h left this week. Next: RS3 training-set render (free CPU).
- Cost of the v19 line: about 8 quota-h (v19 new-60) + 4 smokes at about 2 quota-h each.

### Nov 12: v19e smoke pushed (gemma4-eval-v19e-smoke v1)
- Shrey said yes (I recommended waiting for the quota reset). Same 10 tasks, concurrency 1, 8 min cap, session budget 1.5 h; about 2 quota-h, leaving Shrey about 1 h this week.
- Measures reviewer speed and submit rate only; predictions in experiments.md (v19e).

### Nov 12: v19e_repair built (bounded check-repair loop)
- Shrey: bound the loop rather than drop the reviewer.
- v19e_repair = v19d + reviewer prompt only: a crashing check may be rewritten once, a second crash means submit at once with `VERDICT: UNVERIFIED`; source may be read only after a FAIL; `VERDICT: FIXED` only after a source edit.
- Compile check passed (validate kernel v18). Not run: a 10-task smoke is about 2 quota-h and Shrey has about 3 h left this week. Pre-registered in experiments.md (v19e).
- Still open from v19d: the solver's "stop at the warning" rule has not been exercised (no solver reached 26 calls).

### Nov 12: v19d smoke result (gemma4-eval-v19d-smoke v1)
- 8/10 resolved, the same 8 tasks as the v19b smoke. Not a score: 10 tasks.
- Scratch handling (v19c) works: 0 `/tmp` errors, 0 stray files in patches. `VERDICT:` line on 7/10 (6 PASS, 1 FIXED).
- Budget: no solver reached the warning (max 23 calls, mean 18 vs 21 in v19b), so the "stop at the warning" rule is untested. With cap 36 the reviewer had 0 BudgetExceeded and used 2-15 calls.
- Cost: mean task time 315 s vs 255 s (v19b) and about 231 s (v14). 3 tasks hit the 8 min cap; on 2 the reviewer was still re-writing a crashing check script and never submitted (patch was collected anyway and resolved). Reviewer time per task: 13-175 s.
- Value: the reviewer edited source on 0 tasks (its `VERDICT: FIXED` on requests_7505 has no source edit behind it). On the unresolved fastapi_14479 its check printed PASS on a wrong patch. fastapi_14482 ended in a solver context overflow (8192 output tokens requested), empty patch, reviewer never ran.
- Reading: wiring is now clean, but across two smokes the reviewer changed an outcome once (fastapi_14297 in v19b, where the solver quit early) and it adds about 60-85 s per task, which the 12 h cap cannot absorb. Next cheap step: bound the check-repair loop (one retry, then submit UNVERIFIED). A full new-60 run needs about 8 quota-h; Shrey has about 3 h left this week.

### Nov 12: v19d smoke pushed (gemma4-eval-v19d-smoke v1)
- Shrey said yes. Same 10 tasks as the v19b smoke, concurrency 1, 8 min cap, session budget 1.5 h. Expected about 1 h = 2 quota-h (worst 3.5).
- Covers v19c (reviewer scratch handling) and v19d (cap 36 + solver stops at the warning). Predictions in experiments.md.

### Nov 12: v19d_repair built (call reserve for the reviewer)
- Shrey: fix the budget before smoking. v19c is not smoked on its own; one smoke of v19d covers both changes.
- From the v19b smoke traces: the harness warns at 10 calls remaining and repeats it each call. The 7 warned solvers made 2, 5, 8, 10, 10, 10, 11 more calls after the first warning. Solver call counts v19 vs v19b on the same tasks vary a lot run to run, so "the solver runs longer without a submit tool" is not established.
- v19d_repair = v19c + `max_tool_calls` 28 -> 36 + a solver rule: a budget warning means the remaining calls are the reviewer's; at most 2 more calls, then summary and stop. Warning should fire at 26 used if the threshold is a fixed 10 (unverified).
- Compile check passed (validate kernel v17). 8 min task cap unchanged, so worst-case runtime is unchanged; mean time will rise and v14 already has under 0.8 h margin, so this is not LB-ready without a solver decode cut.
- Not run. Smoke pre-registered (v19d-smoke); needs Shrey's yes, about 2 quota-h.

### Nov 12: v19c_repair built (reviewer scratch handling); shared call budget found
- Paper submitted by Shrey (Nov 12).
- Reading the v19b smoke traces: `write_file` refuses any path outside `/workspace` ("Path traversal detected"), so `/tmp/check.py` could never be written with it. Stray scratch files reached 3/10 patches (`repro.py` x2 from the solver, `check_repro.py` x1 from the reviewer).
- **Finding: `max_tool_calls: 28` is one budget for the whole run, not per agent.** On 5/10 smoke tasks the solver used all 28 calls; the reviewer's diff and check calls returned BudgetExceeded and only `submit_patch` went through. So the reviewer really worked on 5/10 tasks. Not fixed in v19c; needs its own experiment (raise the cap, or make the solver stop earlier).
- v19c_repair = v19b + reviewer-only change: check written and run through a heredoc in one `run_command`, `write_file` removed from the reviewer, step 1 deletes untracked scratch scripts, final line starts `VERDICT:`. Compile check passed (validate kernel v16): reviewer tools = run_command, submit_patch.
- Not run yet. Smoke pre-registered in experiments.md (v19c-smoke); needs Shrey's yes (about 2 quota-h).

### Nov 12: v19b smoke result (gemma4-eval-v19b-smoke v1)
- 8/10 resolved (same 10 tasks in v19: 5/10). All 5 previously resolved stay resolved; the 3 gains are within the ±5 noise.
- Reviewer ran on 10/10 tasks, median 4.5 calls, mean 35 s per task. Every task ended with a non-empty patch and one submit.
- Missed prediction: no PASS/FAIL verdict text on any task (predicted >=6). Reviewer edited source on 1 task (predicted 2-5): fastapi_14297, where the solver stopped after 3 calls with no edit and the reviewer wrote the fix.
- Faults: write_file to /tmp/check.py returned an error on 6/10, so the reviewer wrote check.py into /workspace (stray-file risk, not yet checked in patches); 2 tasks were diff then submit with no check.
- Decision rule met (reviewer >=8/10, broke 0). Not verified: time cost on 120 tasks, cap-hit run without submit.

### Publication clarification — October 16, 2026

The planning notes above and in the training guide are retained as historical context. The subsequently completed Step D run resolved **0/114 tasks**, with **114 empty patches**. D0 was **not run** because the last measured remaining quota was approximately **2.88 quota-hours**, below its launch gate. The completed diagnosis and research recommendations above supersede earlier pending-evaluation status for this run; they do not authorize another evaluation or training job. This documentation branch preserves Shrey's latest upstream work and leaves the training guide unchanged.

## Literature gap survey — October 22, 2026
- Four parallel surveys (code-graph construction/embedding, code graphs in SWE agents, LLM graph reasoning, citation audit) → `research_deliverables/gaps_2026-10-22.md`, raw notes in `research_deliverables/surveys_2026-10-22/`.
- **Citation audit:** `research_deliverables/literature_review.md` + `references.bib` have invented authors on ~20 rows, 6 wrong arXiv IDs, 1 non-existent paper and several unsupported numbers — do not cite until fixed. `docs/literature_2025_2026.md` mostly verified; its Gap 4 evidence (CodeAnchor/SHERLOC) is mischaracterised.
- SchrödingerRepo (2609.27891): renaming drop vanishes on post-cutoff tasks ⇒ renaming does isolate memorisation; revisit the Oct 7 decision to drop the renamed dev set.

## Thesis proposal "Found, Not Finished" — October 23, 2026
- Proposal: `research_deliverables/thesis_found_not_finished.md` (supersedes EBST if adopted). Prior-art check: `research_deliverables/surveys_2026-10-22/novelty_obligation.md` — CodePlan (2309.12499) owns obligation propagation itself; 2610.25826 owns "localisation isn't the bottleneck"; our delta = edit-triggered passive frontier in an autonomous small agent + test-necessity labels + shuffle control.
- **New CPU findings** (`analysis/find_vs_finish.py`, new-60): v14 resolves 27/43 single-file vs 3/17 multi-file (Fisher p=0.003); v7 22/43 vs 1/17 (p=0.001). v14 unresolved: 29/30 saw a gold file; 15/30 partial coverage, 9/30 edited elsewhere.
- **Obligation pilot** (`analysis/obligation_pilot.py`, xg LOO, rs_v7 ×5): tasks with ≥2 test-necessary gold groups 0/35 runs, 0/7 tasks vs single 66/185 runs, 17/38 tasks (p=0.034). Necessary co-change pairs: same file 26/28, executed-call 1-hop 4/28 → obligations run through fields/forwarding/overrides, not calls. n=7, pilot only.
- **Oct 23 — CPU gate built and run.** `tools/oblig.py` (stdlib; `edit`/`check`/`show`, <1 s, output ≤1,000 chars) passes functional tests on 7/7 pilot repos (`tools/test_oblig_pilot.py`). **E0a (pre-registered) GATE FAIL:** typed frontier hit@6 on test-necessary pairs 0.45 (need 0.80); untyped AST graph 0.54; BM25 0.36; same-file 0.29–0.30; executed-call 0.29; provided graph 0.27. AST structure beats lexical/same-file baselines (cluster-bootstrap CIs exclude 0), but change-typing adds nothing and recall is ~0.5. Diagnosis: the transfer rules block forwarder→callee and new-read→writer propagation. Per pre-registration: no GPU on E1–E4 until a clean external test (E0b) passes. n is small (7 tasks).
- **Oct 23 — E0b (pre-registered, deciding) GATE FAIL.** 120 SWE-rebench tasks / 120 repos, 1,192 co-change pairs, oblig.py v2 frozen. hit@6: TYPED 0.19, UNTYPED 0.24, **BM25 0.42**, same-file 0.21–0.29. Typed frontier ≈ random same-file; lexical similarity of the edit wins (repo-cluster CI TYPED−BM25 [−0.29, −0.18]). **Decision (per pre-registration): no GPU on E1–E4; obligation frontier dropped as a paper claim; paper = find-vs-finish analysis.** oblig.py kept as a tool. Open question worth a sentence in the paper: co-change is better predicted lexically than structurally.
- **Oct 23 — Paper direction locked: "Found, Not Finished" analysis paper.** Outline: `research_deliverables/paper_outline_find_vs_finish.md` (supersedes EBST `paper_outline.md`). P0 analyses before the Nov 5 freeze, all CPU: A1 confound control (multi-site vs patch size), A3 exec-graph LOO on new-60, A4 completion counterfactual (agent patch + missed gold sites). Optional A10 (lexical co-change hint, ~4 quota-h) only if P0 is done by Oct 30.
- **Oct 23 — A1 (pre-registered, Kaggle CPU) prediction FAILED.** After controlling for gold patch size, issue length and repo, multi-file is no longer significant (pooled new-60 OR 0.32 [0.04, 2.54], p = 0.21); patch size is (OR 0.47 per log line, p = 0.046). 15/17 multi-file tasks are in the largest size tercile, so the two are nearly collinear (low power). Paper §3 reframed: "large changes", not "multi-site". `results/runs/a1/a1_report.json`.
- **Oct 23 — A3/A4 (pre-registered, Kaggle CPU) predictions FAILED; decision rule triggered.** A3: 19/60 new-60 tasks have ≥2 test-necessary groups. A4: adding the missed gold sites to the agent's partial patch resolves 6/26 cases (23%; 2/13 distinct tasks); pure incompleteness in 5/26 (1/13 tasks, rich_3052). Agent-alone control 0/26. **The paper drops "not finished": the agent's own edits are mostly wrong too.** `results/runs/a3a4/`.
- **Oct 25 — All remaining paper analyses done (Kaggle CPU).**
  - **A12 site-swap: C7 Supported.** 52/71 clean necessary swaps fail (73%), on 19/20 tasks.
  - **A13:** the necessity gap vanishes after size (OR 1.68).
  - **A7:** wrong patches are submitted voluntarily; v14 large changes overflow (6/14).
  - **A5:** co-changes are plumbing or repeated edits; 95% share an edited identifier.
  - **A8:** BM25 wins via code similarity (prediction failed).
  - **A8b:** v2 rules give 0.63 on E0a, ties untyped.
  - Outline and claims ledger updated; next is writing.
- **Oct 27 — Atul's audit applied; A12v (pre-registered, Kaggle CPU) validates C7.**
  - Ledger fixes: C7 made conditional, then validated; C14 withdrawn; A13 pooled Fisher withdrawn (task-level p ≈ 0.048); A4 is no longer called an "upper bound"; A5 keyword caveat added; v16 included.
  - A12v (namespace/attribute/interface checks, decorators, identity controls, kept hybrids and tails): validated-clean 61/128; **43/51 compatible necessary hybrids fail behaviourally (84%), 18/19 tasks, CI 0.63–1.00**; 10/10 tails confirmed by hand.
  - **C7 Supported (validated).** A5 keyword-free shared identifier: 0.65 micro / 0.89 macro.
  - Atul second-read pending.

### Nov 26 — Leaderboard and failure review
Kaggle API check: public leaders 0.24, best recorded 31B family 0.18, v32r1 pending (58905591). Plain and distilled E4B both scored 0.06 on their first runs. The Nov 24 host snapshot put the small-model lead at 0.12. A12v and A4 point to incorrect behavior in edits even after localization; G2 found no reproducible resolve gain from self-trained adapters. These local diagnostics cannot attribute the private-task gap. Final-week repeats measure candidate performance; no new run launched during this review.

### Nov 26 — V33 reproduction challenger
Built paired 4-minute control and reproduction variants from v17. Budget across 120 tasks is 8 h before setup and grading. Frozen split, 8 eligible pilot cases, 4 underspecified, 48 evaluation cases on separate repos. First quota check: 14.33 GPU hours available, reset Nov 28 UTC. v32r1 pending. Compiler and solver-only data preparation launched on private Kaggle CPU.
Compiler v33 rejected copied .DS_Store files. Rebuilt both clean archives and verified both passed compiler v34. Private solver-only inputs finished. Paired pilot v1 launched (shreysharma07/gemma4-lora-gate-v33-f3-pilot). Independent CPU grading is required for any solve comparison.

**V33 decision: stop before held-out evaluation.** Independent grading: challenger 7/12, control 8/12, 0 gains/1 loss, exact McNemar p=1.00; all 24 verified without harness errors. Zero of eight eligible challenger runs had the required inline assertion pair (threshold four); two repeated print probes. Four challenger patches contained reproduction-named files. Keep scored v17 as main finalist and preserve remaining E4B slots. After Dec 2 the first experiment remains the original-wording, repo-held-out gate. Correction training still lacks the required behavioral evidence.

### Dec 6 · E4B training architecture guide
Documented the T3/T4 data path, FSDP and replicated LoRA boundary, long-context memory handling, and paired rollout results in [the HTML guide](e4b-training.html).

Added interactive decoder, distributed training and serving diagrams to the E4B guide, including a 42-layer attention explorer.

Expanded the guide with the full E4B text decoder, 42 selectable blocks and grouped query-head wiring.
