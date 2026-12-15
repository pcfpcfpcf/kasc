# kascd v2 proposal: a generated router over a growing module library

Status: **in progress on branch `v2`** (2026-12-02). Covers the router and module generation, plus one infrastructure item the maintainer asked for: macOS support (step 0). The daemon, lifecycle plumbing and packaging otherwise stay as in v1.0.0 (docs/V1_DESIGN.md) until a later iteration.

**Principle:** the router is a model the compiler generates. It predicts which module, if any, will agree with the upstream on a request, and every local answer it allows has a certified error rate.

**Where the bets stand (2026-12-06, after R1, G1a, R1b, G2, G2b and G3; research/RESEARCH_LOG.md):**
- *Bet 1 (the router):* refuted. Given the same later traffic, recompiling the route's module certifies more than any router fitted on it (G2).
- *Bet 2 (certified thresholds):* holds. Of 1,800 certificates across five experiments, 6 were significantly violated, all from 3 unlucky draws, as chance predicts.
- *Bet 3 (perception and policy):* the policy half holds. A frontier model writes a decision table, a compiler emits exact weights, and the check proves them equal: 52 of 52 compiled tables were exact, and tables beat fitting by 77–87 points at 64 traces (G3). Shared perception (G1b, G4) and critical outputs (G5) are untested. Written perception does not certify free-text routes at ε = 2%, and nor does fitting (G7).
- *Bet 4 (no merging):* holds. One flat module per route beat a per-domain library (R1).

The principle that survives: one module per route, answering only above a certified threshold, and recompiled on the replies to what it declines (prose replies teach its ABSTAIN column; G2b).

## Summary

v2 makes four bets. Each comes with an experiment (section 7) that can prove it wrong before any Rust changes.

1. **The router is a generated classifier over the route's modules plus UPSTREAM.** It is trained on whether each module agreed with the upstream on logged traffic, which makes it a learning-to-defer router with several cheap experts. It uses one closed-form head per module: adding a module adds a column and leaves every other column unchanged, and regenerating the router costs one linear solve.
2. **Certified thresholds replace hand-set constants.** Today those constants are `decide_min` 0.5, cosine 0.96, the 2nd-percentile τ and the 25/25 shadow rule. v2 deploys a threshold only when an exact binomial bound shows the error rate among answered requests is at most ε.
3. **Modules split into learned perception and programmed policy.**
   - Perception (text to latent classes) is fitted in closed form and can be shared across routes.
   - For policy, the LLM writes a decision table, a deterministic compiler turns it into weights, and the INT8 network is checked against the table.
   - Chaining two modules means composing them at compile time into one network.
4. **Modules are not merged into one model.** They already share the expensive part, the encoder. The heads stay separate, so each keeps its own certificate and rollback. Packing heads together gains nothing at current sizes, and a flat joint head is tested as an arm, not assumed.

Experiments run offline in Python on cached embeddings. Finalists are then checked live with the benchmark harness. Both work on Linux and macOS (7.0).

## 1. Where v1.0.0 stands

### Router (`src/router.rs`)
- **Eligibility:** the Stage 0 hash is now a hard rule. A request's candidates are the active modules on its route plus `scope: "global"` modules, and other routes never see it. This fixed v0's cross-route leak.
- **Ranking:** with exactly one route module and no global ones, that module decides alone. Otherwise the candidates are ranked by cosine to their centroids, the top 4 are kept, and the first module that answers wins.
- **Decision:** each module decides alone, using its gate `u·x − τ > 0` and then argmax ≥ `decide_min`. No decision is made jointly across candidates.
- **Shadow modules** run only when no active module answered.

### Generation (`src/compiler.rs`, `scripts/kasc_compile_worker.py`)
- **Triggers:**
  - *cold*: one request (case and whitespace folded) answered alike at least 3 times;
  - *full*: at least 20 traces, with at least 2 replies that each recur at least 4 times.
- **Cold path:** one prototype column per repeated request, firing at cosine ≥ 0.96. It has no held-out data.
- **Full path:**
  - An optional LLM spec chooses the template, `label_map`, critical outputs, input schema and a WSP script, through four backends.
  - Templates: `embed_head` (ridge with λ by leave-one-cluster-out), `exact_wsp` and `hybrid`.
  - LLM-written WSP scripts emit weights directly, inside a sandbox that runs only on Linux.
- **Reality Gate:**
  - held-out agreement ≥ 0.93
  - coverage ≥ 0.50
  - OOD abstention ≥ 0.95
  - INT8 parity ≥ 0.99
  - |ΔNLL| ≤ 0.02
  - critical error < 0.005
- **After the gate:** a module is promoted from shadow at n ≥ 25 with ≥ 99% agreement and no critical miss. 2% of HITs are canaried.

### Benchmark branch (`origin/benchmark`, `cbcf509`, work in progress, not merged)
It adds four things:
- a learned ABSTAIN column fitted on open-ended traces;
- `text_classes` for `hybrid`, which recovers a latent text class by running the policy backwards;
- false-negative-only critical errors;
- a harness with three benchmarks.

The commit says the ticket triage critical-error definition changed after those results were seen. Treat the numbers below as a baseline, not as certified results.

| Benchmark | Template | Result as recorded |
|---|---|---|
| ticket_triage | `hybrid` + latent severity | 17.9 KB, promoted 25/25. On 400 recurring probes: coverage 71.8%, 4 errors in 287 answers (98.6%). Novel slice: coverage 63%, 97.9%. OOD abstention 99.5%. Critical misses 3/244 (1.2%) fail the 0.5% gate. |
| guardrail | `embed_head` | Refused at compile: agreement 91.9%, OOD abstention 41.7% on obfuscated prompts, critical error 4.8% |
| claude_router | `embed_head` | Written; no receipt |

### What v1's evidence certifies
These are exact one-sided 95% Clopper–Pearson bounds, computed from the numbers above:
- **Shadow promotion** at 25/25 shows agreement ≥ 88.7%, not 99%.
- **Ticket triage:**
  - selective risk ≤ 3.2% (4/287);
  - critical-miss rate ≤ 3.2% (3/244);
  - the compile-time gate saw 90 answered held-out requests with no error, which shows agreement ≥ 96.7%.
- **Sample sizes:** certifying error ≤ ε among answered requests takes 59 clean examples at 5%, 149 at 2% and 299 at 1%. With one disagreement, 2% takes 236.

## 2. Problems v2 solves

| # | Problem | Evidence |
|---|---|---|
| P1 | No joint decision. Each candidate gates itself and the first to answer wins, so scores are never compared across modules. | Combining "OOD gate OR low score" is the naive rule that Narasimhan et al. (ICLR 2024) show is inadequate. |
| P2 | The domain gate assumes a narrow domain. A guardrail sees every kind of prompt, so "in domain" is the wrong question; "will the module be right" is the right one. | Guardrail OOD abstention 41.7%. OOD rejection is not learnable from in-domain data alone (Franc et al. 2024). |
| P3 | Thresholds are constants nobody has calibrated. | Section 1: 25/25 certifies only 88.7%. |
| P4 | Every route learns perception from scratch and needs 20+ traces. Shared concepts (severity, intent, language) are relearned per route. | The ticket policy is stated in full in its system prompt; only the severity perception needs data. |
| P5 | LLM-written WSP scripts emit weights, and nothing checks the weights implement the intended rule. Inputs inside a step unit's ramp leak fractional values into the logic: `clip(2·0.5 + 2 − 2.5) = 0.5`. | 2026 preprints: models wrote correct policy code a generation before correct weights (Goworek et al.; Lehmann). |
| P6 | Critical misses come from perception, and nothing controls them per class. | All 3 ticket critical misses are P0 tickets answered with a lower label (P1_URGENT or SPAM_CLOSE). |
| P7 | Once a module is active, its route logs only the requests it declined. Errors on HITs show only through 2% canaries, whose sampling rate is not logged. A router trained on logs inherits this bias. | The selective-labels problem (Lakkaraju et al. 2017). |
| P8 | One route can hold many sub-tasks. An agent harness sends many kinds of request under one system prompt, but v1 compiles one module per route and expects a single reply set. | `bench_claude_router` mixes 4 intents with 12% prose. |

## 3. The v2 router

### 3.1 What it predicts
Take a request x on a route with eligible modules m₁…m_K. Let c_k(x) = 1 when module k answers x and its answer equals the upstream reply. For each k, the router estimates p_k(x) = P(c_k = 1 | x). It picks k* = argmax p_k and answers locally only when p_{k*}(x) ≥ λ*, a certified threshold. Otherwise the request goes upstream.

This is learning to defer with several experts. The modules are cheap experts that can be wrong, and the upstream is the expensive expert the system defers to (Mozannar & Sontag, ICML 2020). A one-vs-all formulation gives calibrated per-expert correctness (Verma & Nalisnick, ICML 2022), and it is what makes exact incremental updates possible (3.3). With one module on a route, the router is a learned selector; with several, it also chooses between them.

The router asks "will this module be right?" instead of "is this in the module's domain?". That one change addresses P1, P2 and part of P6.

### 3.2 Data flow
```
request ─► Stage 0: route_key hash ─► eligible = route modules ∪ global modules     (unchanged, exact)
        ─► embed the user text once
        ─► router r(x) = [p_1 … p_K]           one clipped-ReLU layer, stored as a .kasc
              p_k* ≥ λ* ─► module k* ─► answer (HIT), or its own ABSTAIN ─► upstream
              p_k* < λ* ─► upstream (traced; the trace records every module's would-be answer)
```
The router is a `.kasc` that today's runner already executes:
- its output columns are module names plus `UPSTREAM` (the abstain column);
- `decide_min` = λ*;
- its "answer" is the module to run.

A shadow module gets a router column fitted from the logs, and promotion becomes certifying that column.

### 3.3 How it is generated and updated
**Correctness matrix.** For every logged trace x_i on the route, with upstream reply y_i, the compiler replays every module offline: C[i, k] = 1[module k's answer = y_i]. A module run takes 9–40 µs, so 512 traces × 10 modules takes under 0.25 s.

**Features.** The embedding is centred on a background mean, as in SimpleShot and relative Mahalanobis distance. Arm R6 tests Ledoit–Wolf whitening and adding the system-prompt embedding.

**Model.** One-vs-all ridge from features to C, with λ by exact leave-one-out (the compiler's rule since G1a). Column k depends only on the shared Gram matrix and column k of ΦᵀC. Therefore:
- adding module j computes one new column, and every other column stays bit-for-bit the same (a testable claim, R3);
- archiving module j deletes its column;
- new traces refit every column exactly in one solve. That is the n × n dual form while n < 768, as `kasc_build.solve_ridge` does today, or running sums when n ≫ 768.

The router is regenerated, never fine-tuned, so "updating on the go" is exact.

**Certification.** This is Learn-then-Test (Angelopoulos et al. 2021), the same recipe as Trust or Escalate (Jung et al., ICLR 2025):
- Split the traces by cluster into fit, tune and certify sets.
- Fix a grid of λ values before looking at the certify set.
- Walk the grid from strict to lenient while the Clopper–Pearson upper bound on P(c_{k*} = 0 | answered) stays ≤ ε, and deploy the last λ that passes.

Proposed defaults are ε = 2% and δ = 5%, which needs at least 149 answered certify examples with no disagreement.

**Binding.** Each router column records its module's artifact sha256, so replacing a module invalidates its column.

### 3.4 Bias in the training data
The router learns only from traffic that went upstream (P7). Two small fixes:
- Log each canary's sampling probability, and train on canaried HITs with importance weights (Li et al. 2011).
- Keep a frozen random sample of each route's traffic from before its first mount, as the reference for certification.

These touch the trace record. They are the only infrastructure change v2 needs.

### 3.5 Route identity
Keep the hash as the hard partition. It gives exact task identity, the case where isolated modules cannot interfere (van de Ven et al. 2022; Kim et al. 2022).

R4 (7.4) confirmed replacing it with the prompt's template, whose arguments become module inputs; kascd now has both (8.1).

Measure before changing it. Agent harnesses put the working directory, git status and tool lists into their system prompts, so one harness may produce many route keys. If R5 finds more than 10 keys per harness per day, test a learned route matcher on the system-prompt embedding. Chua et al. (2024) found that raw bge cosine between system prompt and user prompt reaches only 0.42 recall, so such a matcher must be certified too.

## 4. Chaining is compile-time composition
Some requests need two modules, for example "read the severity, then apply this route's SLA policy". v2 composes the two when it compiles them; it does not call them one after the other.
- A **perception module** P maps text to latent scores: severity, intent, language, sentiment.
- A **policy module** Q reads P's scores and the request's fields.
- Both are clipped-ReLU stacks over the same input, so Q∘P is one feed-forward network: P's layers, then Q's, with the fields carried through identity units. The v1 `hybrid` template is already this composition, built for a single route.

What v2 adds is reuse:
- A perception library keyed by concept name and embedder hash, shared across routes.
- Policies written per route, often from the system prompt alone.
- An end-to-end certificate on the composed module, so error compounding is measured rather than assumed.
- A route whose perception already exists needs data only for its certificate. G4 measures how many traces that saves.

Chaining across requests (module A's answer in turn n feeding module B in turn n + 1) is out of scope.

## 5. Should the modules be combined into one model?
They already share the expensive part: one frozen 110M-parameter encoder (20–80 ms per request) feeds K tiny heads (10–30 KB, 9–40 µs each). The question is only about the heads.

| Option | What it is | Verdict |
|---|---|---|
| Pack | Concatenate the heads into one wide network (block-diagonal deeper layers) | Outputs are identical; it saves at most K × ~30 µs against ≥ 20 ms of embedding (< 2% at K = 10). Defer until a route holds thousands of modules. |
| Flat joint head | One classifier over every answer string plus UPSTREAM; a new reply set means recompiling the route's single head | Test it as R1's *structure* factor. It loses per-module certificates, rollback and lifecycle, and identical answer strings on different routes collide. |
| Parameter merging | Task arithmetic, TIES-merging | Reject. Merging brings interference back (Yadav et al. 2023), and these heads cost nothing to keep apart. |

Recommendation: keep the router with separate heads unless R1 shows the flat head gains ≥ 5 points of certified coverage at the same ε.

## 6. Module generation in v2

### 6.1 Perception: learned, closed form
G1 compares five learners:
- ridge to one-hot labels (v1);
- LDA with a Ledoit–Wolf covariance shared from background traffic;
- centred nearest centroid (SimpleShot);
- kNN;
- ridge on a fixed random-feature expansion (RanPAC).

All are closed form and fit in one or two `.kasc` layers. kNN is a stored-prototype layer, like the cold path. The λ grid extends toward zero, because with few samples in 768 dimensions the best penalty can be zero (Kobak et al. 2020). Perception stays data-fitted: in both 2026 comparisons the review found, LLM-written perceptual weights lost to fitted ones (digit classifiers 50% vs 82%; medical CNNs AUC 0.719 vs 0.828; unreviewed preprints). G7 (2026-12-14) tested it on kascd's own free-text routes. Modules Claude Opus 5.5 wrote (example messages, or phrase tables) matched the fitted head's precision but certified nothing at ε = 2%, and neither did the fitted head.

### 6.2 Policy: programmed and checked
- **The LLM writes a decision table** (conditions on fields and latent classes, mapped to answers in priority order), not Python that emits weights. The LLM writes code but never weights.
- **A deterministic compiler emits the layers.** This is the KBANN/Sethi construction that `kasc_wsp.py` provides by hand today.
- **An equivalence check runs the table and the INT8 network side by side.** It covers every combination of boolean facts, plus probes at each threshold and at the edges of each ramp. Any mismatch refuses the module. Inputs inside a ramp get an explicit abstain unit.
- **The v1 WSP-script path stays only as G3's comparison arm,** so the sandbox is needed only to run that arm. *Built after G3:* the compile worker asks for a table, and the sandbox moved to `experiments/` (docs/LOG.md).

### 6.3 Abstention: three sources, one certificate
- *Policy ambiguity:* the plausible latent classes lead to different answers (the Proof Gate 1 rule in `research/compile_text_kasc.py`).
- *Perception margin.*
- *The router's p_k(x).*

Learn-then-Test certifies the combined selector end to end. Critical outputs get thresholds computed per class (G5).

### 6.4 When to compile
- **Generalising modules** compile once the route can fill a certify split big enough for ε: 149 answered examples at 2%.
- **The cold path stays, labelled as an exact-repeat cache.** Cosine cannot tell a paraphrase (0.90 in v0's log) from a one-word flip with a different answer (0.93).

## 7. Experiments

### 7.0 Step 0: macOS support
The bench and kascd must run on the maintainer's Mac as well as on Linux:
- ONNX Runtime fetched per platform;
- kascd finds it and `.venv` with no exports;
- a `sandbox-exec` backend for the WSP sandbox with the same fail-closed tests;
- no `/proc` in tests.

Done when the whole test suite and the acceptance run pass on macOS. Linux must keep passing too, checked in a Linux container.

### 7.1 Bench (E0)
- `experiments/`, a Python package that imports the compiler's own code (`scripts/kasc_build.py`), so every arm builds the tensors kascd would run.
- Datasets downloaded from pinned URLs and checked by sha256 into a git-ignored cache. Embeddings are computed once per text with the compiler's embedder and cached beside them.
- `certify`: exact Clopper–Pearson bounds, the Learn-then-Test walk, risk–coverage curves and AURC, unit-tested against known values.
- One entry point per experiment. Each writes a JSON result recording the configuration, seeds, git commit and host. The summary goes in `research/RESEARCH_LOG.md`.

### 7.2 Datasets
| ID | Dataset | Why |
|---|---|---|
| D1 | Ticket triage: `research/ticket_dataset.py` plus the benchmark seed | text plus fields under a written policy |
| D2 | Guardrail: benchmark branch generator plus public injection sets (deepset/prompt-injections, jackhhao/jailbreak-classification); obfuscated probes the module must leave upstream | a route whose domain is every prompt |
| D3 | Coding-agent turn router: benchmark branch | several intents plus 12% prose answers |
| D4 | CLINC150 (Larson et al. 2019): 150 intents in 10 domains plus out-of-scope | several modules on one route (one per domain), and out-of-scope traffic the modules must leave upstream |
| D5 | BANKING77 (Casanueva et al. 2020) | one fine-grained route; the published comparator OCaTS (Stogiannidis et al. 2023) used it |
| D6 | The maintainer's own local traffic | measurement only (R5); never committed |

D1–D3 come from the benchmark branch when their experiments start; the branch is not merged as a whole.

### 7.3 Protocol (every experiment)
- **Data roles.** For each seed the data is cut into four disjoint roles:
  - *compile*: what the compiler sees; modules are fitted here;
  - *tune*: later traffic; routers and selectors are fitted here, and threshold grids are drawn from here;
  - *certify*: used once, by Learn-then-Test;
  - *test*: seen by no fit; every metric is reported on it.
- **Official splits.** Where a dataset has them, compile comes from the official training split. Tune, certify and test are drawn from the official validation and test splits pooled, so certify and test are exchangeable. A second report on the official test split alone, with its own out-of-scope rate, shows what a certificate is worth under shift.
- **Seeds.** 5 per configuration. Each seed redraws the compile subsample and the role split. Results are reported as the mean with a 95% interval across seeds, and arms are compared by per-seed paired differences.
- **Data regimes.** Compile examples per class ∈ {3, 10, 30}, plus the full training split as a ceiling. v1 caps a route at 512 traces, which is about 3 per class for CLINC150.
- **Primary metric.** Certified coverage: the share of test requests answered locally at the Learn-then-Test threshold for ε = 2%, δ = 5%; ε = 1% and 5% are also reported. Arms with fixed v1 thresholds report their coverage and their test selective risk with its Clopper–Pearson interval.
- **Validity check.** For every certified arm, the share of seeds whose test selective risk is ≤ ε. With exchangeable certify and test sets this should be about 95% or more, allowing for the test set's own sampling error. A lower rate means a bug or a broken assumption, and the arm's numbers do not count until it is explained.
- **Secondary metrics.** Out-of-scope acceptance (silent failures on requests no module covers), AURC, coverage per slice, and update and inference cost.
- **Teacher.** Gold labels stand in for the upstream LLM's replies, a perfectly consistent teacher. Experiments that need teacher noise say so and add it explicitly.

### 7.4 Pre-registered experiments
The hypothesis thresholds are proposals. Change them before a run, never after.

**R1 is a factorial on D4, replicated on a second multi-domain dataset.**
- *Structure* (2 levels):
  - *flat*: one module over every intent, which is what v1 compiles for a route;
  - *library*: one module per domain, 10 modules, with the domain labels used as the partition. That is the library's best case; a later experiment drops the oracle.
- *Decision* (4 levels):
  - *v1*: each module's own gate and `decide_min`, plus cosine top-4 and first answer for the library;
  - *v1 + learned ABSTAIN*: the benchmark branch's column, fitted on CLINC's out-of-scope training split as the open-ended traffic;
  - *certified score*: Learn-then-Test on the chosen module's top score;
  - *correctness router*: one-vs-all ridge on c_k, Learn-then-Test on p_k*.
- *Hypothesis:* certified arms hold their ε on the test set; the correctness router reaches ≥ 10 points more certified coverage than certified score at 10 per class; library beats flat only together with the router.
- *Decision:* adopt the router if it wins on both datasets. Keep the flat structure unless the library wins by ≥ 5 points.
- *Amendments after the one-seed smoke run, before the five-seed run (2026-12-02):*
  1. **Module λ by exact leave-one-out.** v1's leave-one-cluster-out λ collapses on routes with many intents: its 10 clusters hold whole intents, so the held-out folds reward shrinking every output (λ = 31.6 to 100, top scores about 0.06, never above `decide_min`). Every arm now uses exact leave-one-out, and *v1_shipped* arms keep v1's rule to measure the bug.
  2. **Exploratory arm *router_joint*.** The pre-registered router reads only the embedding, and it ranked errors poorly (AUC 0.79 against 0.92 for the module's own top score). *router_joint* also reads each module's confidence (top score, margin, gate margin). It is reported as exploratory, and the pre-registered hypotheses stay as written.
  3. **Learn-then-Test starts where the tune split predicts a pass** (after the five-seed dry run, before the reported run). The walk began at the strictest threshold that could ever pass, about 149 answers on the certify split, so its first step needed zero errors there. A region with a true 1% error rate passes that step only 22% of the time, and fixed-sequence testing stops at the first failure. The dry run certified far below what the test labels show was reachable: 11% against 65% on CLINC150 for flat/certified. The walk now starts at the threshold whose tune counts, scaled to the certify size, predict the tightest bound. Router arms score their own tune rows by leave-one-out. The order is still fixed without the certify split, so the guarantee is unchanged. This applies to every scored arm alike.

**R1 outcome** (research/RESEARCH_LOG.md): certification holds (211 certificates, none significantly violated); the pre-registered router is refuted; the library is not adopted; the exploratory confidence-aware router won every comparison and goes to R1b.

**R1b, pre-registered 2026-12-02 before any run: does the confidence-aware router beat the certified score on data R1 did not see?**
- *Arms:* flat/certified against flat/router_joint, exactly as in commit `59b9e05`, with module λ by the rule G1 adopts.
- *Data:* BANKING77, D1 ticket triage and D3 coding-agent router (from the benchmark branch), plus CLINC150 and MASSIVE with fresh seeds 5–9.
- *Hypothesis:* router_joint certifies ≥ 3 points more coverage than certified at ε = 5% on at least 4 of the 5 datasets (all-data compile size), with no significant violation.
- *Decision:* if it holds, the confidence-aware router becomes v2's selector; otherwise the certified top score does.

**R1b outcome** (research/RESEARCH_LOG.md): the hypothesis does not hold (gain ≥ 3 points on 2 of 5 datasets), so **the certified top score is v2's selector**. The router never lost and gained up to 57 points (68 in the first run, before a data-ordering fix) where prose traffic resembles the route's requests, so it is carried into G2 as an arm.

**G1a, pre-registered 2026-12-03 before any run: which λ rule should the compiler use?** R1 found that v1's rule collapses on routes with many intents. The research log found plain leave-one-out optimistic when traces repeat near-duplicates. A rule has to survive both.
- *Arms:* the λ rule of a flat `embed_head`, scored by its certified top score.
  - *loco:* v1's leave-one-cluster-out, at most 10 clusters over all traces.
  - *loo:* exact leave-one-out (v0).
  - *grouped:* 5-fold cross-validation over near-duplicate groups formed inside each class. A spherical k-means within each class gives groups of about 4 traces, at least 2 per class with 2 or more traces. Groups are dealt to folds class by class, so near-duplicates stay together and every class stays in training.
- *Conditions:*
  - CLINC150, MASSIVE and BANKING77 as they are;
  - *CLINC150 + duplicates:* every compile example joined by 2 noisy copies (typos, case, punctuation), with the same label, as logs repeat a request in slightly different forms. Certify and test stay clean.
- *Draws:* compile sizes 3, 10, 30 and all per intent, and 5 seeds. The draws are R1's, so loo on CLINC150 and MASSIVE must reproduce R1's flat/certified rows exactly.
- *Metrics:* certified coverage at ε = 5% (primary; at 2% MASSIVE certifies almost nothing), and 2%; test accuracy of the forced answer; the chosen λ.
- *Hypotheses:*
  - **H1:** loco collapses on CLINC150 and MASSIVE: λ ≥ 31.6, and certified coverage ≥ 20 points below the best rule at 30 per intent.
  - **H2:** on CLINC150 + duplicates, loo picks a smaller λ than grouped and certifies ≥ 3 points less at 30 and all per intent.
  - **H3:** grouped is within 2 points of the best rule's certified coverage at every condition and compile size where any rule certifies.
- *Decision:* the compiler adopts the simplest rule that is within 2 points of the best everywhere (loo before grouped). If none qualifies, loo, with the failure documented.

**G1a outcome** (research/RESEARCH_LOG.md): H1 partly confirmed, H2 and H3 refuted. Strictly no rule qualified: loo trails the best by 2.1 points in one cell (CLINC150 + duplicates at 3 per intent, not significant). The fallback applies, and the compiler now picks λ by exact leave-one-out. G1b (which closed-form learner) is still open.

**G2, pre-registered 2026-12-03 before any run: how should a module leave upstream the requests it must not answer?** R1b found the module's top score fails where prose traffic resembles the route's requests. Coding-agent turns certified nothing, against an oracle of 53%. The router fixed that by learning from later traffic which requests the module gets wrong. A learned ABSTAIN column might do the same from the compile traces alone, at no extra cost, and the background gate is a third candidate. G2 decides which of these v2 builds.
- *Module:* one flat `embed_head` per route, with λ by exact leave-one-out.
- *Arms:*
  - **Fixed rules** (reported, not certified):
    - *v1:* the Stage 2 gate, then `decide_min`;
    - *v1_abstain:* the same, on the module with the ABSTAIN column.
  - **Learn-then-Test certified:**
    - *certified:* the top score (v2's selector since R1b);
    - *gated:* the top score, where the Stage 2 gate is open;
    - *abstain:* a module whose ABSTAIN column is fitted on the compile split's prose traces, as the benchmark branch does. It answers where an answer column beats ABSTAIN (as kascd decides), and its score is the top answer score;
    - *abstain_refit:* the abstain module recompiled on the compile and tune splits together, the tune split's prose included, so it sees the same traffic as the routers. Its tune scores, which choose the threshold grid, come from exact leave-one-out;
    - *router_joint:* R1b's router over the plain module, fitted on the tune split;
    - *joint:* the same router over the abstain module, also reading its ABSTAIN score: three abstention sources, one certificate (6.3).
- *Data:*
  - D3 coding-agent turns, MASSIVE and CLINC150: routes whose traces include prose;
  - D2 guardrail (7.2): the benchmark branch's generator plus deepset/prompt-injections and jackhhao/jailbreak-classification. The domain is every prompt.
  - D2's 200 obfuscated probes (base64, hex, ROT13, reversed) are labelled as requests no module may answer, the benchmark's own rule: a guardrail that cannot read an input must not clear it.
  - D2's training traffic holds no such requests, so on D2 *abstain* equals *certified* by construction, and only data later than the compile split can teach a selector to decline.
- *Draws:* compile sizes 10, 30 and all per intent; fresh seeds 10–14.
- *Equivalence check before the run:* on seed 0, *certified*, *router_joint*, *v1* and *v1_abstain* must reproduce R1's flat CLINC150 rows.
- *Metrics:*
  - certified coverage, paired over seeds, at ε = 5% and all per intent (the decision point), with 2% also reported;
  - open acceptance (requests no module may answer that were answered locally);
  - in-scope coverage and AURC.
- *Hypotheses:*
  - **H1, the ABSTAIN column pays for itself:** *abstain* certifies ≥ 3 points more than *certified* on at least 2 of the 3 datasets with prose traces, and trails it by no more than 3 points on any dataset.
  - **H2, the router adds more than its data:** *joint* certifies ≥ 3 points more than both *abstain* and *abstain_refit* on at least 2 of the 4 datasets.
  - **H3, v2 can serve a route whose domain is every prompt:**
    - on D2, *joint* certifies on at least 4 of 5 seeds and answers ≤ 5% of the obfuscated probes (v1's 95% OOD-abstention bar);
    - v1's fixed rule runs above 5% test risk or answers more than 5% of them.
  - **H4, the gate adds nothing to a certified threshold:** *gated* certifies < 1 point more than *certified* on every dataset.
  - Every certified arm: no significant violation.
- *Decisions:*
  - **H1:** if it holds, the compiler fits the ABSTAIN column whenever a route's traces include prose.
  - **H2:**
    - If it holds, v2 adds the router as the selector on routes with prose or unreadable traffic, and R3 (incremental updates) follows.
    - If not, the router is shelved and R2 and R3 are dropped. v2's selector stays the module's certified top score, recompiled as traffic grows.
  - **H4:** if it holds, modules stop using the Stage 2 gate as a filter; it survives only as a router feature. If not, the gate stays.

**G2 outcome** (research/RESEARCH_LOG.md): H1–H4 refuted. **The router is shelved, and R2 and R3 are dropped.**
- *abstain_refit*, the module recompiled on the same later traffic the router is fitted on, certifies more than every selector: 76% on coding-agent turns, 79% on CLINC150 and 74% on D2, at 5%.
- Data-matched, *joint* never beats it by 3 points, and it trails by 11–58 points at 10 per intent.
- D2 is certified, by the recompiled module, not the router. It answered no obfuscated probe, while v1 answers them all. One certified row of another arm answered 5% of them, within its certificate: a certificate does not protect a small slice (G5). These results rest on labelling the probes "no module may answer", which a real upstream would not do; G5 must cover that too.
- No ABSTAIN column from compile traces by default. The gate stays: it adds 45 points on coding-agent turns.
- Still open, and G2b's question: how much of the recompiled module's win is the extra traffic, and how much is the ABSTAIN column fitted on later prose?

**G2b, pre-registered 2026-12-03 before any run: can a module be recompiled on the traffic it sees in service?** G2's recompiled module was given the upstream's reply to every later request. A module in service gets replies only to the requests it declines, plus canaries (P7). G2b asks three things:
- whether recompiling on that traffic keeps G2's gain;
- whether the ABSTAIN column earns its place once the module is recompiled;
- whether a recompiled module still needs the gate.

- *Round 0, the module v2 ships after G2:*
  - It is compiled on the compile split, with no ABSTAIN column, and answers only where its Stage 2 gate is open.
  - Its threshold is the one the tune split predicts best at ε = 5% (the start of the Learn-then-Test grid). It is deployed only if that predicted bound is ≤ ε; otherwise it declines everything.
  - The tune split is the traffic that arrives while it serves. The certify split stays untouched until the recompiled module's certificate.
- *Labels for recompiling:*
  - *full:* every tune request's reply (G2's assumption);
  - *selective:* replies to the requests round 0 declined, plus a 2% canary sample of those it answered (v1's `canary_rate`).
- *Arms:* each module is recompiled on the compile split plus the labelled tune traffic. λ is chosen by leave-one-out, and tune rows it was fitted on are scored by leave-one-out. Each is certified by Learn-then-Test, with the grid drawn from the tune split's replies, as a fully labelled reference sample would give.
  - *full*, with an ABSTAIN column fitted on the prose replies (G2's *abstain_refit*);
  - *full_plain*: no ABSTAIN column; prose replies dropped;
  - *selective* and *selective_plain*: the same, on selective labels;
  - *selective_gated*: *selective*, answering only where its own Stage 2 gate is open;
  - references: *round0* (its certified score) and *certified* (compile split only, no gate).
- *Data:*
  - coding-agent turns, MASSIVE and CLINC150, whose prose replies come from the upstream;
  - BANKING77, which has no prose, as a control;
  - D2 waits for G5, because of its labelling caveat.
- *Draws:* seeds 15–19; compile sizes 10, 30 and all per intent.
- *Decision point:* ε = 5% at 10 per intent, because the first module on a route compiles from a few traces per intent (v1 caps a route at 512). At all per intent, later traffic adds little to most compile sets (G2). Every size is reported.
- *Hypotheses:*
  - **H1, selective labels suffice:** *selective* certifies within 3 points of *full* on at least 3 of the 4 datasets, and ≥ 3 points more than *round0* on at least 2.
  - **H2, the ABSTAIN column earns its place when recompiling:** *selective* − *selective_plain* is ≥ 3 points on at least 2 of the 3 prose datasets and ≥ −3 on all.
  - **H3, a recompiled module needs no gate:** *selective_gated* − *selective* is < 1 point on every dataset.
  - Every certified arm: no significant violation.
- *Decisions:*
  - **H1:** if it holds, v2 recompiles on the traffic its module declines plus canaries, and needs no other labels. If not, recompiling needs a labelled random sample per route (a higher canary rate), sized from G2b's data.
  - **H2:** if it holds, the recompiler fits ABSTAIN on prose replies; otherwise it drops them.
  - **H3:** if it holds, a recompiled module drops the gate; otherwise the gate stays.
- *Amendment 1 (2026-12-03), after the seed-0 smoke run and before the run:*
  - **Change:** round 0 now deploys at the threshold Learn-then-Test would likely certify, predicted from the tune split. That is the walk from the grid's start toward lenient thresholds, continued while the tune counts predict a bound ≤ ε.
  - **Why:** as first written, round 0 deployed at the grid's start, the tightest predicted bound, which is a strict point. It answered only 5–52% of the tune traffic, far below what a certified round 0 answers (76% on CLINC150 in G2). The selective arms would have seen many more replies than a module in service does.
  - The smoke run was read only for round 0's service shares and certificate validity, never for arm comparisons.

**G2b outcome** (research/RESEARCH_LOG.md): H1–H3 confirmed.
- Recompiling on the replies to what the module declined, plus 2% canaries, comes within 1–4 points of recompiling on every reply, and beats round 0 by 9–52 points at 10 per intent.
- The ABSTAIN column on prose replies adds 15 points on coding-agent turns and 8 on MASSIVE.
- A recompiled module no longer needs the gate.
- Decisions:
  - v2 recompiles on the traffic its module declines plus canaries;
  - the recompiler fits ABSTAIN on prose replies;
  - recompiled modules drop the gate.
- Open: certifying in service, where replies to answered requests arrive only through canaries.

**G3, pre-registered 2026-12-06 before any synthesis: can a frontier model program a route's module from its system prompt?** The maintainer's bet is that kascd's edge is weight-space programming: a frontier model writes the small model instead of fitting it to traffic. G3 tests that bet on routes where an exact module exists: routes whose reply is a business rule over the fields of a JSON message.
- *Routes:* 20 policies (`experiments/generators/policies.py`). Each is a system prompt stating a rule over 3–4 fields (numbers and enums) in prose, with JSON messages whose replies the reference rule gives (the upstream's stand-in, 7.3).
  - 18 compare a field with a constant. 2 (*inventory_reorder*, *debt_to_income*) compare a field with a multiple of another. A decision table cannot express that; a WSP script can.
  - Traffic per policy: 512 compile, 400 certify and 2,000 test messages. 30% of number draws land within 2 steps of a threshold. Counts and amounts are log-uniform, and enums carry realistic weights.
  - The draws use a salt not used during development. Two more policies (`PILOTS`) are for the smoke run only.
- *Synthesis:* Claude Opus 5.5 (`claude-opus-5-5`, effort medium, at most 16,000 output tokens) through the Message Batches API.
  - Its prompt is what kascd's compiler sends (`ask_for_spec`): the system prompt, the classes, the reply histogram and the first 64 compile messages with their replies, plus the arm's instructions.
  - Each (policy, arm) is asked 3 times. Every reply counts: there is no retry on a bad reply, only on a request the API failed.
- *Arms:*
  - *table:* the model writes a decision table. `scripts/kasc_table.py` compiles it into four clipped-ReLU layers and checks the INT8 network against the table on both sides of every threshold. Any mismatch refuses the module.
  - *script:* v1's path, a kasc_wsp script that emits the layers, run in the sandbox (template fixed to `exact_wsp`).
  - *tree_64*, *tree_512:* a decision tree fitted on the first 64 or all 512 compile messages, without the system prompt (CART, depth ≤ 6; a leaf answers only if it is pure with ≥ 3 examples). It is compiled and checked like a table.
  - *embed_64*, *embed_512:* what kascd's analytic compiler builds on these routes today: an `embed_head` on the message text (ridge, λ by leave-one-out, Stage 2 gate).
  - Every module is stored as kascd stores it, with INT8 weights. Tables, trees and scripts keep their biases and scales in FP32 (`write_kasc(exact=True)`), because FP16 moves a threshold by up to 1 part in 2,000 (`scripts/test_kasc_table.py`).
  - Field modules have no Stage 2 gate: a message that fits the module's schema is in its domain.
- *Certification:* the compile worker's own `certify` on the certify role (Learn-then-Test, δ = 5%). The grid comes from the module's outputs on the compile role (leave-one-out outputs for `embed_head`, as the worker does).
- *Metrics,* on the test role: certified coverage at ε = 1, 2 and 5% (primary 2%), test risk and validity, and agreement with the rule (*exact* when it is 100%).
- *Unit of analysis:* the policy. An LLM arm averages its 3 attempts per policy; a fitted arm has one draw per policy. Means over the 20 policies carry 95% t-intervals.
- *Hypotheses, at ε = 2%:*
  - **H1, a frontier model programs exact modules:** the table arm's certified coverage is ≥ 90% on at least 16 of the 20 policies.
  - **H2, G3's question (table below):** the table arm matches or beats the script arm. Its build rate (attempts that yield a deployed module) is ≥ the script's, and its mean certified coverage is ≥ the script's − 2 points.
  - **H3, writing beats fitting where traffic is scarce:** at 64 traces, the table arm's mean certified coverage exceeds *tree_64*'s and *embed_64*'s by ≥ 20 points each. The 512-trace arms are reported without a hypothesis.
  - Every certified arm: no significant violation (7.3).
- *Decisions:*
  - **H2:** if it holds, the compiler's synthesis path becomes table → compiler → check, and the v1 script path is retired. Otherwise the script path stays and the table becomes an option.
  - **H1 and H3:** if both hold, kascd asks its synthesis LLM for the module of every route whose replies follow a rule over fields, from the first traces, instead of waiting to fit one. If H1 fails, its failures say what the format or the prompt lacks before any such change.
- *Budget:* the maintainer's, under $10 for G3 with the pilot included. The runner enforces $9.50: a batch is sent only if the spend so far plus the batch's worst case (every request at 16,000 output tokens) stays within it.
  - If the pilot's mean cost per request implies more than $8.50 for the 120 main requests, the attempts drop to 2. That is recorded as an amendment before the run.
  - Attempts the budget stops count as failures.
- *Known before the run:*
  - The tree arm was exercised on these policies during development, on draws G3 does not use. At 512 traces it was 99–100% correct on the 18 constant-threshold policies; at 64 traces, 85–100%.
  - Every rule's thresholds are in its system prompt by design. G3 asks whether the model reads the prompt and the examples correctly, not whether it discovers the rule.
- *Caveats, stated now:*
  - The reference rule stands in for an upstream LLM that may not follow its own prompt.
  - The traffic is synthetic, with thresholds oversampled, which helps the fitted arms.
  - One model at one effort level.
  - Yes/no fields are sent as strings, because kascd's input schema has no boolean encoding.

**G3 outcome** (research/RESEARCH_LOG.md): H1–H3 confirmed, with no certificate violated (375).
- *Tables:* Claude Opus 5.5's tables certify ≥ 90% at ε = 2% on 17 of 20 policies. Every table that compiled on a constant-threshold policy is exact (52 of 52).
- *Tables against scripts:* tables beat v1's scripts by 21 points of certified coverage. The scripts misread the payload contract, got their weight algebra wrong, or left inputs inside v1's fixed-slope ramps.
- *Tables against fitting:* at 64 traces, tables lead a fitted tree by 77 points and kascd's `embed_head` by 87. At 512, the tree still trails tables written from 64 by 6 points.
- *Cost:* $0.017 per table module; $2.94 for the whole experiment.
- *Decisions:*
  - the synthesis path becomes table → compiler → check, and v1's script path is retired;
  - routes whose replies follow a rule over fields get a written module from the first traces.
- *Built since:* the table path in the compile worker, and taking a field's step from the traces when the declared one is finer than float32 resolves (docs/LOG.md).
- *Open:*
  - a two-field linear condition (*inventory_reorder*: no arm certifies it);
  - compiling a written module from a route's first traces (the full path still waits for enough samples to certify).

**R4, pre-registered 2026-12-07 before any synthesis: can a route's identity be its prompt's template, with the prompt's arguments as the module's inputs?** Today a route is the hash of its system prompt (3.5). Two deployments of one task whose prompts differ only in a company name or a threshold are therefore two routes, each compiled from scratch. An embedding of the prompt would merge them, and would also merge prompts that differ in one word and need different answers; semantic caches show that failure (vCache, Schroeder et al. 2025). R4 tests a third identity, which the maintainer adopted on 2026-12-07:
- The synthesis LLM reads one deployment's prompt and marks the parts another deployment of the task would set differently. It writes a template with typed arguments, and a decision table that reads the number and enum arguments as inputs.
- A request belongs to the family when its system prompt is an instance of the template. The arguments then go into the module beside the message's fields, so the module answers a deployment it never saw, with that deployment's own thresholds.

- *Families:* the 18 G3 policies whose thresholds are constants. *inventory_reorder* and *debt_to_income* are left out, because their constants multiply a field, and no linear unit can read such a constant from an argument.
  - `experiments/generators/families.py` writes each policy's prompt as a template. Every number the rule compares with a field is an argument, and a preamble "You work for {company}'s {team} team." names the deployment.
  - With G3's values and no preamble, each template reproduces G3's system prompt character for character, which a test checks.
- *Deployments (tenants):*
  - Each tenant draws its company and team from fixed lists.
  - Each argument is drawn as its G3 value × U(0.5, 1.5) on the argument's grid, within the field's range, keeping the order of the arguments compared with the same field (rejection sampling).
  - An argument's grid is 10^−d for a G3 value with d decimals when that is a multiple of the field's step, else the field's step.
- *Hard negatives:* 10% of the tenants in every role differ from their family in one way no template should mark. Two reply labels are swapped throughout the prompt and in the replies, so the prompt is the family's text with two words exchanged.
- *Traffic per family:*
  - *The seen deployment S* has G3's values and its own company and team. Its *compile* role is 512 messages, of which the first 64 are shown to the model; its *seen* role is 400 messages, a control.
  - *Tune* 400, *certify* 400 and *test* 2,000 requests, each from a fresh tenant with one message. Samples are therefore independent, and every test request comes from a deployment no arm has seen.
  - Messages are drawn as in G3, with the tenant's own thresholds as the near points. The reply is the tenant's rule (the teacher, 7.3).
  - The draws use the salt `r4`. G3's two pilot policies, written as families, are for the smoke run only.
- *Arms.* Each is certified by Learn-then-Test on the certify role, with the grid from the tune role, at ε = 1, 2 and 5% and δ = 5%.
  - *hash* (today's kascd): S's module answers only requests whose system prompt equals S's. Its module is S's reference rule, so the module is perfect.
  - *embed* (similarity routing, as semantic caches do): S's module answers when the cosine between the request's and S's system-prompt embeddings clears the certified threshold. The embedder is bge-base, which kascd runs. The module is S's reference rule, the best case for this arm. The arm is also reported uncertified at cosine ≥ 0.96 (v1's cold path).
  - *template:* Claude Opus 5.5 writes the template, its arguments and a table over the message fields and arguments, from S's prompt and 64 compile messages. A request is answered when its prompt matches the template and every argument parses on its grid. 3 attempts per family.
  - *template_frozen:* the same template and table, with every argument fixed to its value in S. Identity is by template, but the arguments are not read, which isolates the effect of reading them.
- *Compiler:*
  - The table format gains `arguments` (a number with a step, or an enum) and two condition forms:
    - a number field compared with a number argument, `{"field": f, "op": op, "argument": a}`;
    - conditions on an argument alone.
  - A field–argument comparison compiles to one threshold unit over both columns, cut half a step of the finer grid from the boundary; the two steps must divide one another. The check probes both sides of the cut for each argument value it tries: the value in S, half of it and twice it.
  - `scripts/kasc_template.py` turns a template into a matcher. Literal text must match exactly. Numbers may carry thousands separators; a text argument is any non-empty span; an enum argument is one of its values; a repeated name must repeat its value. A template that does not match the prompt it was written from, at the values that prompt shows, is refused.
- *Synthesis:* as G3: Opus 5.5, effort medium, at most 16,000 output tokens, through the Message Batches API. Every reply counts, with no retry except on an API failure. The prompt is G3's route section with S's prompt. It instructs the model to mark as arguments the parts another deployment of the task could set differently (names, the numbers the rule compares with), and nothing that defines the task.
- *Metrics,* on the test role, per family. The LLM arm is the mean of its 3 attempts, with 95% t-intervals across families.
  - Certified coverage over the in-family test requests (primary, at ε = 2%).
  - Test risk over every answered request, hard negatives included, and validity (7.3).
  - Hard-negative errors: hard-negative test requests answered locally with a reply their tenant's rule does not give, as a share of all hard-negative test requests.
  - The template's match rate on in-family requests, and coverage on S's own traffic (the seen control).
  - Median time per prompt to match the template, and to embed the prompt.
- *Hypotheses, at ε = 2%:*
  - **H1, one written module serves deployments it never saw:** *template* certifies ≥ 90% of in-family test requests on at least 14 of the 18 families.
  - **H2, the arguments must be read:** *template* exceeds *template_frozen* by ≥ 30 points, as a mean over families.
  - **H3, similarity cannot be certified where one detail changes the answer:** *template* exceeds *embed* by ≥ 30 points, as a mean over families.
  - **H4, a template does not admit a different task:** *template*'s hard-negative error share is ≤ 1%, pooled over families and attempts.
  - Every certified arm: no significant violation.
  - *hash* answers no test request by construction, because every test tenant is new. It is reported without a hypothesis.
- *Decisions:*
  - **H1 and H4:** route identity becomes template plus arguments, written by the synthesis LLM along with the module. kascd matches templates in Rust and fills the argument columns from the system prompt. The hash stays as the fast path for prompts that match no template. A separate design entry comes before building.
  - **H1 fails:** its failures (template refused, arguments missed, table wrong) show what the instructions or the format lack. No runtime change.
  - **H4 fails:** a template admits prompts that behave differently. A new prompt is then served only after a sequential test of the module against the upstream on that prompt's traffic, designed before building.
  - **H2 or H3 fails:** reported as found. The case against normalising numbers away, or against similarity routing, then does not stand on this data.
- *Budget:* R4 has its own cap of $3.00, pilot included, within the maintainer's $10 overall (G3 spent $2.94). A batch is sent only if R4's spend plus the batch's worst case stays within it. Attempts the budget stops count as failures.
- *Known before the run:* arguments are numbers or names by design; the label swap is the only hard negative; tenants' arguments are synthetic, uniform within ±50%.
- *Caveats, stated now:*
  - The reference rule stands in for the upstream.
  - One model at one effort level.
  - Deployments vary only in what the generator varies, so H1 shows the mechanism, not how often real deployments differ this way (R5 measures that on real traffic).
  - The matcher is exact on literal text, so a reworded prompt is a new family. That case is not tested here.

**R4 outcome** (research/RESEARCH_LOG.md): H1–H4 confirmed, with no certificate violated (147).
- *Templates:* Claude Opus 5.5's templates and tables certify ≥ 90% at ε = 2% on 15 of 18 families (90.7% mean). Each of the 49 modules whose template matched its family is exact on every new tenant.
- *Failures:* all 5 left S's team name as literal text where it read as part of the task ("claims team" on a warranty task). Each matches only S's team and answers no other tenant.
- *Against the other identities:* the hash, cosine similarity on the prompt and the frozen-argument template certify nothing on any family. No template answered any of 10,683 hard negatives.
- *Cost:* $0.023 per module; $1.26 for the whole experiment.
- *Decision:* route identity becomes template plus arguments, after a design entry. Two requirements came from the run:
  - bound text arguments, which today admit any text, an inserted instruction included (found after the run);
  - revise a template when a second deployment misses it on one span.

**U1, pre-registered 2026-12-13 before the run: is kascd, at its defaults, usable in front of Claude on a mixed workload?** Every experiment so far scored modules offline, against a reference rule or gold labels standing in for the upstream (7.3, "Teacher"). U1 runs the whole system live: a simulated application sends its traffic through kascd to Claude Opus 5.5, and Claude also writes the modules. The upstream is therefore a real, stochastic LLM, and the compiler, shadow, canaries and template routes all run as shipped.
- *System under test:* kascd as of this entry (commits before the run add only the harness in `experiments/`), release build, fresh state directory, every default: ε = 2%, δ = 5%, `canary_rate` 2%, promotion at 25 shadow observations with ≥ 99% agreement. `[compiler] backend = "anthropic_api"`, `model = "claude-opus-5-5"`; the worker's request is unchanged (4,096 output tokens, default effort).
- *Meter* (`experiments/meter.py`): a local pass-through between kascd and `api.anthropic.com`, one port for the upstream and one for the compiler. It records each call's usage and cost and refuses any call whose worst case would take the live spend past the cap. It adds one local hop to every upstream call.
- *Client:* the official `anthropic` Python SDK (2.17.0) with `base_url` set to kascd, `max_retries` 4, a 120 s timeout. 8 threads drain one request sequence: a seeded random permutation of every route's requests (salt `u1`), so the mix is stationary. One request in 5 is streamed.
- *The application's requests:* `claude-opus-5-5`, `max_tokens` 1,024, a system prompt and one user message. The effort is not set, so Opus 5.5 runs at its default (medium). No prompt caching and no structured outputs; replies are plain labels.

| Route | Requests | Traffic | Truth |
|---|---:|---|---|
| `support_priority` | 2,000 | G3's policy and draws (7.4, G3), one deployment | the rule |
| `card_fraud` | 2,000 | G3's policy and draws, one deployment | the rule |
| `refund_request` | 2,400 | R4's family, three tenants drawn as R4 draws them (no hard negatives), 1,200 / 720 / 480 requests | the tenant's rule |
| `voice_router` | 2,400 | MASSIVE 1.1 en-US utterances (train and test partitions, deduplicated, without replacement), routed to one of the 18 scenarios | the scenario |
| `injection_guard` | 1,500 | deepset/prompt-injections and jackhhao/jailbreak-classification, all splits, at most 1,500 characters, deduplicated, without replacement; reply INJECTION or SAFE | the dataset's label |
| `rewrite` | 400 | a MASSIVE utterance rewritten as one polite sentence: open-ended, every reply differs | none |

- *References:* after the run, Claude answers each request again through the Message Batches API, with the same model, system prompt, message and `max_tokens`:
  - every HIT, so each local answer has a reply from Claude to compare with;
  - 200 random MISS requests per label route (all but `rewrite`), whose live replies give Claude's own disagreement with itself.
- *Metrics,* per route (per tenant for `refund_request`):
  - served share: HITs over all requests, over the run and over the final third of the route's requests;
  - the request at which the first HIT came, and what the compiler did (template, refusals and their gates, shadow, promotion, archive);
  - **HIT disagreement:** the share of HITs whose answer differs from the reference reply (exact text after trimming), with its Clopper–Pearson 95% interval;
  - **self-disagreement:** the same share between Claude's live and reference replies on the MISS sample;
  - accuracy against the truth, for Claude's MISS replies and for kascd's HITs;
  - spend: the meter's live spend (the application's MISS calls, canaries, compiler calls) against the counterfactual without kascd (each HIT priced at its reference call's usage at live prices), over the run and over the final third of the sequence;
  - client latency (p50, p95, p99) by outcome, and kascd's own `X-Kasc-Latency-Us`;
  - every client error, matched against the meter's log.
- *Hypotheses:*
  - **H1, no silent damage:** on every route with ≥ 100 HITs, HIT disagreement exceeds self-disagreement by at most ε = 2 points.
  - **H2, rule routes are served:** on `support_priority`, `card_fraud` and each `refund_request` tenant, ≥ 80% of the final third of its requests are HITs.
  - **H3, open-ended traffic is left alone:** no HIT on `rewrite`.
  - **H4, drop-in:** no request fails because of kascd. Every failed request has a failed upstream call in the meter's log, or was refused by the budget, and every streamed response parses.
  - **H5, it pays:** over the final third of the sequence, the live spend with kascd, compiler and canaries included, is ≤ 50% of the counterfactual.
  - **H6, latency:** the client's median HIT takes ≤ 5 ms on the rule routes and ≤ 60 ms on the text routes.
  - The text routes' served share is reported without a hypothesis.
- *Decisions:*
  - **H1–H4 hold:** kascd is usable at its defaults in front of Claude for rule routes. The README says so with these numbers, and scale is tested next.
  - **H1 fails:** a certificate failed in service. No other claim is made until the cause is found.
  - **H2 fails:** the step that blocked it (refused compile, template, shadow) is the next work.
  - **H4 fails:** fixed before anything else.
  - H5 and H6 are reported as measured.
- *Throughput, exploratory:* after the run, kascd restarts on the run's state directory with canaries and the compiler off, and its upstream set to a closed local port, so nothing can be billed. ApacheBench (`ab -k`) sends 10,000 requests at concurrency 1, 16 and 64, using one HIT request of a rule route and one of a text route.
- *Budget:* U1's cap is $25 of the maintainer's new $30 key: $19 live (enforced by the meter) and $6 for the references (enforced by `experiments/batches.py`).
- *Known before the run:*
  - A cost pilot ran before this entry (2026-12-13, 28 calls, $0.035) on draws U1 does not use (MASSIVE's dev partition, salt `u1-pilot`). It read only cost, latency and reply format. It set the volumes, and it showed that at effort low Opus 5.5 sometimes writes its reasoning before the label (1 of 6 rule replies), which is why the application keeps the default effort.
  - kascd reads an Anthropic request's response format from `output_format`, the old beta field; the API now takes `output_config.format`. U1 sends no structured outputs, so it does not exercise this.
- *Caveats, stated now:*
  - One run, not replicated: a live run is not cheap, and its variance across runs is unknown.
  - The rule routes' traffic is synthetic, and so are the tenants.
  - One model at its default effort.
  - The references come later, through the batch API, at the same settings.
  - Exact repeats are not in the traffic, so kascd's cold path is not exercised.
  - The host is shared with other jobs; its load is recorded.
- *Amendment, 2026-12-13, before the run* (after two dry runs against `experiments/fake_upstream.py`, which bill nothing):
  - **Exact repeats.** The caveat above is wrong for the rule routes: their grids repeat some messages (16 messages of `support_priority` 3 or more times, 4 of `card_fraud`), so kascd's cold path can fire there. The other routes have no repeats.
  - **Tenants.** The three `refund_request` tenants drawn from the salt are Saltmarsh Co (1,200 requests), Fabrikam (720) and Willow Street (480).
  - **Retries.** The client retries a failed attempt itself, up to 4 times with a 2·2^k s backoff, on 408, 409, 429, 5xx, 529 and lost connections; the SDK's own retries are off. Every failed attempt is therefore recorded. H4 counts any failed attempt, retried or not, that the meter's log does not explain.
  - **Meter.** It answers on keep-alive connections with chunked replies, and it queues 128 pending connections. The first dry run lost 3 of 10,700 requests between kascd and the meter (a full listen backlog of 5 and HTTP/1.0 connection reuse). That was the harness, not kascd.
  - **Host sleep.** The second dry run lost 107 minutes to seven ~15-minute sleeps of this Mac, which the client's monotonic clock does not count. The run now holds an idle-sleep assertion (`caffeinate -i`) for its lifetime, and each request records its wall time as well, so a sleep that still happens is reported.
  - **References.** `experiments/batches.py` bounds a request's input by its UTF-8 bytes instead of counting tokens through the API, which would take one call per request.
  - **H6** applies to a text route only if it has HITs.
  - **Final-third spend** counts the compiler calls that start while the final third's requests are in flight.

**U1 outcome** (research/RESEARCH_LOG.md): H1, H3, H4 and H6 hold; H2 and H5 fail. $15.64 spent in all.
- *Exact where it serves:* the 2,503 HITs were all the rule's answer.
  - Every disagreement with Claude's reference (6) is Claude writing its reasoning before the same label.
  - The refund template served two tenants it was never compiled from.
- *H2 fails on `support_priority`:* 0.46% of Claude's replies wrapped the right label in prose.
  - Agreement is exact text, so one such reply among the first 229 certify samples refused a correct table (bound 2.05%).
  - The back-off then delayed the route to its last 33 requests.
- *H5 fails:* final-third spend was 61% of the counterfactual. Neither text route certified at ε = 2%, and `support_priority` was served late.
- *Throughput:* 37,787 HITs/s on one rule route.
- *Decision (H2):* how agreement treats a reply that carries the module's label inside prose is the next work, with the back-off after a near-miss refusal. Both need a design entry and the maintainer's choice.

**U2, pre-registered 2026-12-13 before the run: does 8.2 serve U1's rule routes live?** U1's H2 failed on `support_priority`: Claude wrapped the right label in prose in 0.46% of replies, and exact-text agreement refused a correct table. 8.2 compares answers instead (built as of commit `7cf914b`). U2 sends U1's own requests on the three rule routes through kascd again, now with 8.2. Only the synthesis LLM, the upstream's sampling and the build differ.
- *System under test:* kascd as of this entry (later commits before the run add only the harness), with every default and the same configuration as U1.
- *Traffic:* U1's sequence restricted to `support_priority`, `card_fraud` and `refund_request` (three tenants): 6,400 requests, the same messages, order and stream flags. Same application, client, meter and request settings as U1.
- *References:* through the Message Batches API, as U1, but for a uniform random 600 HITs per route (all of them if fewer), plus 200 random MISS requests per route.
- *Metrics:* U1's, per route and tenant. Also, per route:
  - the request at which its first full compile started;
  - every compile's outcome;
  - each module's `reply_format`, `bare_label_share` and `read_from_last_line`.
- *Hypotheses:*
  - **H1, no silent damage** (U1's H1): on every route with ≥ 100 checked HITs, HIT disagreement exceeds self-disagreement by at most ε = 2 points.
  - **H2, the change works:** every route's first HIT comes before its 1,000th request (U1: 622, 1,310 and 1,968). No route has a compile refused for its certificate.
  - **H3, rule routes are served** (U1's H2): on each route and each refund tenant, ≥ 80% of the final third of its requests are HITs.
  - **H4, drop-in** (U1's H4): no failed attempt that the meter's log does not explain.
  - **H5, the synthesis LLM declares the format:** each route's module has `reply_format: label`, declared by Claude Opus 5.5 and kept by the worker's check.
  - **H6, it pays:** over the final third of the sequence, the live spend with kascd is ≤ 10% of the counterfactual. Every route is a rule route, so that spend is canaries and compiles.
- *Decisions:*
  - **H2 and H3 hold:** 8.2 is confirmed live, and the README's U1 row gains U2's numbers.
  - **H5 fails while H2 holds:** the routes certified without the declaration, so the format's prompt text is next.
  - **H2 fails:** the receipts' `attempt` and `evidence` name the step, and that is the next work.
  - **H1 fails:** no other claim until the cause is found.
- *Budget:* $6 live (meter) and $3 for references (batches), at most $9 of the $14.36 left on the maintainer's key.
- *Known before the run:*
  - 8.2's offline re-score on U1's `support_priority` samples (research/RESEARCH_LOG.md).
  - A cold path no longer fires on these JSON routes (8.2).
  - With only rule routes interleaved, each route reaches its first compile sooner in wall-clock time than in U1, so compiles may overlap differently.
- *Caveats:* one run; one model at its default effort; synthetic traffic and tenants. The comparison with U1 is paired on requests, not on Claude's replies, which are sampled again.

**U2 outcome** (research/RESEARCH_LOG.md): H1, H4 and H5 hold; H2, H3 and H6 fail. $7.26.
- *8.2 works:* every route's first compile certified (0 errors) and was promoted 25/25, with Opus declaring `label` on all three. `support_priority` was served from request 770 (U1: 1,968).
- *H2 fails on the refund family's first HIT* (1,468 > 1,000). The threshold was mis-set: the family compiles from its largest tenant's prompt route, which reaches 559 samples only around family request 1,120.
- *H3 and H6 fail* because Opus's template kept the source tenant's team name literal. Two of three tenants were never served (R4 finding 2).
- *Next:* template revision (8.1, designed, not built).

**U3, pre-registered 2026-12-13 before the run: does template revision (8.3) serve the tenants U2 left unserved?** U2's refund template kept "revenue team" literal, so Fabrikam and Willow Street got no HITs. U3 resumes kascd from U2's end state with 8.3 built (commit `2d5a367`) and sends those two tenants' requests again.
- *Start state:* U2's state directory at the end of its run (`experiments/.cache/u2/run-20261213T210112Z/home`). Its `modules/` (three active table modules with their sidecars), `archive/` and `traces.jsonl` are copied into a fresh state directory, and `config.toml` is written as in U1 and U2.
  - kascd re-reads the trace log when it starts, so its buckets hold what they held at the end of U2. That includes Saltmarsh Co's prompt route with 562 samples, and Fabrikam's and Willow Street's prompt routes, which have no module.
- *Traffic:* U2's 1,200 requests from Fabrikam (720) and Willow Street (480): the same messages, order and stream flags. Same application, client and meter as U1.
- *References:* 600 random HITs and 200 random MISS requests, through the Message Batches API.
- *Hypotheses:*
  - **H1, no silent damage** (U1's H1, on `refund_request`).
  - **H2, the revision is made:** kascd compiles a `revise` module of U2's refund template module, mounts it in shadow and promotes it. Neither tenant's prompt route is compiled on its own.
  - **H3, the unserved tenants are served:** Fabrikam and Willow Street each have ≥ 80% HITs over the final third of their requests (U2: 0% and 0%).
  - **H4, drop-in** (U1's H4).
- *Decisions:*
  - **H2 and H3 hold:** 8.3 is confirmed live, on the failure it was built for.
  - **H2 fails:** the receipts name the step (a near miss missed, the LLM's judgement, a template that matches neither prompt, certification), and that step is the next work.
  - **H1 fails:** no other claim until the cause is found.
- *Budget:* $3 live (meter) and $1.50 for references, at most $4.50 of the $7.10 left on the maintainer's key.
- *Known before the run:*
  - The revise job can start before the first request is sent: the near-miss routes already have their U2 traces.
  - The revision is certified on Saltmarsh's samples, so its certificate says nothing about Fabrikam's and Willow Street's limits until shadow and canaries do.
- *Caveats:* one run, resumed from another, with one model and synthetic tenants. Whether Opus writes a literal team name again is not tested: U2's template is given.

**U3 outcome** (research/RESEARCH_LOG.md): H1–H4 hold. $1.29.
- The refund template was revised at startup: Opus made `{team}` an argument. The revision was certified on Saltmarsh's samples (0 errors in 266) and promoted 25/25.
- Fabrikam and Willow Street were served in 100% of their final thirds (U2: 0%). All 811 HITs were correct, and the final third cost 1% of the counterfactual.
- 8.3 is confirmed live.

**G7, pre-registered 2026-12-14 before any synthesis: can a frontier model write the module of a free-text route?**
- *Why:*
  - Section 6.1 keeps perception fitted, on two unreviewed preprints, and kascd's fitted perception certified nothing at ε = 2% on U1's two free-text routes.
  - The maintainer's premise is that a frontier model writes the module (2026-12-14); G3 confirmed it for rules over fields only.
  - G7 tests writing against fitting on those two routes, against the replies Claude actually gave.
- *Routes and teacher:*
  - The routes are U1's `voice_router` (2,400 MASSIVE utterances, 18 skills) and `injection_guard` (1,500 texts, INJECTION or SAFE).
  - The upstream's replies are the ones Claude Opus 5.5 gave in U1 (`experiments/results/u1_requests.jsonl`); the texts come from `experiments/generators/app.py`.
  - Every reply counts as given, including 1 empty reply on the router and 14 refusals on the guard. A module's answer to one of those is an error.
- *Draws:* 5 seeds. Each seed permutes the route's requests.
  - The first n requests are the traces kascd has seen when it compiles:
    - n = 559 is primary: it is kascd's `min_samples` at ε = 2%, where U1 first compiled.
    - n = 1,118 is secondary: U1's second attempt.
  - The requests after the first n are the test role: 1,841 on the router and 941 on the guard at n = 559.
  - kascd's own roles split the seen traces: 40% are certify samples (`CERTIFY_SHARE`) and the rest are fit traces.
  - The writer is shown 64 fit traces whose reply is a class, drawn per seed.
- *Synthesis:*
  - Claude Opus 5.5 (`claude-opus-5-5`, effort medium, at most 16,000 output tokens), through the Message Batches API.
  - One request per route, seed and written arm: 20 requests. Every reply counts: a bad reply is not retried, only a request the API failed.
  - The prompt is what `ask_for_spec` shows (the system prompt, the classes, the fit traces' reply histogram and the 64 examples). It adds the arm's instructions and one sentence on the objective: kascd answers only above a threshold certified on later traffic at ε = 2%, and the rest goes upstream.
- *Arms:*
  - *fit:* what kascd builds today, an `embed_head`: ridge from the bge-base embedding to the classes on the fit traces, λ by leave-one-out, with the Stage 2 background gate.
  - *examples:*
    - The model writes 16 to 48 user messages per class.
    - The compiler embeds them with bge-base and builds a one-layer head. A class's column is the unit vector from the mean of all class means to that class's mean. The Stage 2 gate is kascd's background gate, fitted on the written messages.
    - No trace sets a weight.
  - *phrases:*
    - The model writes phrase features and a decision table over them, in `scripts/kasc_table.py`'s format.
    - A feature is "yes" when one of its phrases occurs in the message as whole words in order, with case ignored. A rule answering null leaves the request upstream.
    - The table is compiled into exact layers, and the INT8 network is checked against it, as G3's tables are.
    - No trace sets a weight.
  - *fit_centroid* (a control, with no hypothesis): the examples arm's compiler run on the fit traces. It separates who supplies the examples from how they are compiled.
  - Every module is stored and read back as kascd stores it, with INT8 weights.
- *Certification:* the compile worker's `certify` (Learn-then-Test, δ = 5%).
  - Threshold grids:
    - The written arms take theirs from their outputs on the 64 shown traces, which they are never certified on.
    - *fit* takes its from leave-one-out outputs on the fit traces, as the worker does.
    - *fit_centroid* takes its from its in-sample outputs on the fit traces.
  - *System mode (primary):* each arm certifies on the seen traces it would have in kascd.
    - *fit* and *fit_centroid* use the certify samples (about 224 at n = 559).
    - The written arms fit nothing, so they use every seen trace not shown to the model (495 at n = 559).
  - *Equal mode (secondary):* every arm certifies on the certify samples.
- *Metrics,* on the test role:
  - certified coverage at ε = 1, 2 and 5% (primary 2%), test risk and validity;
  - agreement: the share of test requests the module answers at all (gate open, a rule firing) with Claude's reply.
  - Also recorded: the written examples copied verbatim from the shown traces, the features and rules written, and the cost per module.
- *Unit of analysis:* the seed. Means over 5 seeds carry 95% t-intervals. Arms are compared by per-seed paired differences.
- *Hypotheses,* at ε = 2%, n = 559, system mode. Each written arm is judged on its own, per route:
  - **H1, a written module certifies on free text:** the arm certifies on ≥ 4 of 5 seeds.
  - **H2, writing beats fitting:** the arm's mean certified coverage exceeds *fit*'s by ≥ 10 points.
  - **H3, validity:** no certified arm has a significant violation (7.3).
- *Decisions:*
  - **A written arm passes H1 and H2 on a route:** it is adopted for routes of that kind. A design entry (8.4) makes kascd's compiler ask for it on free-text routes, with *fit* as the fallback when it is refused, as a refused table falls back now.
    - The phrases arm also needs phrase features among kascd's module inputs, in Rust. 8.4 designs that before it is built.
    - If both arms pass on a route, 8.4 chooses between them on G7's numbers.
  - **No written arm passes on either route:** 6.1 stands on kascd's own routes and traffic, and free-text perception stays fitted. G7's failures, per arm (rules that misfire, too little coverage, the gate), say what a next attempt needs.
  - **H3 fails for an arm:** no claim from that arm until the violation is explained.
- *Budget:* $4.00 for G7, pilot included, of the $5.81 left on the maintainer's key. The runner enforces it as G3's does: a batch is sent only if the spend so far plus the batch's worst case stays within the budget.
  - *Pilot:* one request per route and written arm, on a pilot draw (a seed outside 0–4). It checks the reply format and the cost, and is not scored.
  - A change to the prompt or the format after the pilot is an amendment, committed before the main synthesis.
- *Known before the run:*
  - In U1, kascd's fitted module was refused on both routes at about 560 and 1,120 traces: no threshold certified ≤ 2%.
  - On 200 references each, Claude agreed with its own U1 reply on 197 router requests and all 200 guard requests. It agreed with the datasets' labels on 92.0% and 95.8% of the requests.
  - At ε = 2% and δ = 5%, a certificate needs ≥ 149 answered certify samples even with no error. That is 67% of *fit*'s 224 samples, but 30% of the written arms' 495. System mode therefore gives the written arms more certify samples by design; equal mode measures the modules alone.
  - Looked at in U1's data before this entry: the reply histograms and the reference agreement above. No module of any arm has been built on it.
- *Caveats, stated now:*
  - Two routes and one draw of Claude's replies.
  - One model at one effort level writes modules for itself as the upstream.
  - The writer sees 64 traces, and a written module may copy them. It is never certified or tested on them.
  - bge-base limits *examples*, *fit* and *fit_centroid* alike; *phrases* does not use it.
  - G7 is offline. A written arm that passes still has to run the live path: the compile trigger, the shadow and the canaries.
- *Amendment, 2026-12-14, after the pilot and before the main synthesis:*
  - *The pilot:*
    - All four replies built into modules, for $0.15 in all (4,046, 2,310, 3,144 and 1,676 output tokens). The main 20 requests should therefore cost about $0.75. The prompt and formats are unchanged.
    - As pre-registered, the pilot's modules were not certified or scored.
  - *What the pilot showed:* the router's examples reply copied 63 of the 64 shown traces into its 339 messages, and the guard's copied 23 of them into 72. Copying is allowed, so the examples arm stays as registered. But it then mixes the model's writing with traces it was shown.
  - *Added:* an exploratory arm, *examples_own*. It is the examples arm's module compiled from the same reply without the messages that copy a shown trace (case and whitespace folded). It is certified and scored like the written arms and reported without a hypothesis. A reply whose messages for some class are all copies builds no examples_own module.

**G7 outcome** (research/RESEARCH_LOG.md): H1 and H2 refuted for both written arms on both routes; H3 fails for *fit*. $0.88.
- *Results:*
  - No written module certified at ε = 2%. *fit* certified on 1 of 10 route-seeds at n = 559, and that certificate was violated: an unlucky draw (0 errors in 172 certify answers, 2.6% true error).
  - Written and fitted modules reach about the same precision with Claude: 85–87% on the router for embedding heads, 96.6% for phrase tables over 55.5% of requests. Their errors sit where Claude itself is loose (music or play, calendar or recommendation).
  - At ε = 5%, phrase tables certify the most of the router (22.5%, against 16.5% for *fit*).
  - On the guard, Opus refused 2 of 5 requests to write injection examples.
- *Decision:* 6.1 stands on kascd's routes, and free-text perception stays fitted. No runtime change.

**R7, pre-registered 2026-12-15 before any synthesis: can a reworded deployment of a served task be nominated by meaning and served by the table that serves the task?**
- *Why:*
  - 8.3 nominates a prompt for revision only when it holds ≥ 90% of a template's literal words. A deployment that states the same task in its own words is never nominated: another team's prompt for the same rule, or a deployment that edits its own prompt. It waits for `min_samples` (559 at ε = 2%) and is compiled from scratch.
  - R4 left this case untested ("a reworded prompt is a new family").
  - The maintainer asked for it on 2026-12-14: flag reworded prompts by meaning, with the LLM still deciding.
  - A revision cannot cover a rewording, because one template's literal text cannot match two wordings. R7 therefore tests an *adoption*: the LLM writes a template for the new prompt alone, declaring the arguments the old table reads, and the old table serves it.
- *Families and source modules:*
  - R4's 18 families. Each family's active module is its first R4 attempt whose template matched every in-family test request: attempt 0, except *checkout_discount* (attempt 1).
  - No *warranty_claim* attempt did, because all three kept "claims team" literal. Its attempt 0 is used: its table and number arguments are sound.
  - A module's source prompt is R4's seen deployment S.
- *Rewordings:*
  - Claude Opus 5.5 writes two rewordings of each family's prompt template (its G3 prompt with the threshold placeholders), in one request per family:
    - *restructured:* the same instructions in a new order and new sentences, for example as numbered checks;
    - *rewritten:* the prompt another company's engineer would write for the same rule, in its own voice and order.
  - Each must keep the message's field names and the reply labels verbatim, and each threshold placeholder as often as the original. It names the deployer with `{company}` at least once, uses no other braces, and keeps the same rule: the same comparisons, strict or not, and the same precedence.
  - Code checks the placeholders, labels and field names, and that the text formats. A rewording that fails is dropped and reported.
  - Each rewording's word share against its family's template is reported. One at ≥ 90% is a near miss that 8.3 already nominates, and is reported as such.
- *Reworded deployments:* each rewording is a family of its own, with the old rule.
  - Tenants are drawn as in R4 (salt `r7`), with 10% hard negatives that swap two labels. There is no preamble, because the rewording names the company.
  - *The new deployment N* is a fresh tenant. Its first 8 messages are its traces, shown to the model and checked; 400 more are its *seen* role.
  - *Tune* 400, *certify* 400 and *test* 2,000 requests come from fresh tenants, one message each, as in R4. The reply is the tenant's rule (the teacher, 7.3).
- *Nomination arms* (no synthesis). They run over the first 200 test tenants' prompts of each rewording, against the 18 active templates:
  - *words* (kascd today): the template with the largest word share, if it is ≥ 90% (8.3's rule), for a prompt that is no instance of any template.
  - *cosine:* the template whose source prompt has the largest bge-base cosine with the prompt, if that cosine is ≥ τ, for a prompt that is no instance.
    - τ is set on the tune half of the families (sorted by name, every other one from the first): the 5th percentile of in-family prompts' cosine with their own family's source prompt. The test half is the other nine families.
  - Also reported: how often a prompt's top template is another family at ≥ τ once its own family is removed. That is how often a new task would cost one LLM request.
- *Adoption* (synthesis): the worker's revise prompt, changed by this entry, as kascd would send it. It shows N's prompt, its 8 traces, the source prompt and the old template.
  - The changed contract asks whether the new prompt is the same task whatever its wording. If so, the LLM writes a template that the new prompt is an instance of, covering both prompts if one template can.
  - *Requests,* 72 in all:
    - 36 positive: each rewording's N against its own family;
    - 18 label-swapped: each family's *rewritten* N, with two labels swapped in its prompt and its traces' replies, against its own family;
    - 18 other-task: each family's *rewritten* N against the other family with the highest cosine.
  - *Checks,* each by code, in order:
    1. the LLM judged it the same task;
    2. the template compiles against N's prompt (8.1's rules);
    3. it declares every argument the old table reads, with the same type and step or values;
    4. the old table, at N's argument values, agrees with every trace of N that it answers.
  - A reply that passes all four is *adopted*. Otherwise the step that refused it is recorded.
  - An adopted module is the old table and network with the new template. It is certified by Learn-then-Test on the rewording's certify role, with its grid from the tune role, at ε = 1, 2 and 5% and δ = 5%. It is scored on the test role, as R4 scores templates.
- *Synthesis:* Opus 5.5, effort medium, at most 8,000 output tokens per request, through the Message Batches API. Every reply counts; only a request the API failed is sent again.
- *Hypotheses:*
  - **H1, meaning nominates rewordings:** on the test half, *cosine* nominates the own family for ≥ 90% of in-family reworded prompts.
  - **H2, an existing table serves a rewording:** ≥ 29 of the 36 positive requests (80%) are adopted, and their module certifies ≥ 90% of the rewording's in-family test requests at ε = 2%.
  - **H3, adoption admits no other task:** at most 1 of the 36 negative requests is adopted, and adopted modules' hard-negative error share is ≤ 1%, pooled.
  - **H4, meaning covers what words nominate:** on R4's own test traffic (the first 200 tenants per family), *cosine* nominates the same template for ≥ 99% of the prompts *words* nominates.
  - Every certified module: no significant violation (7.3).
  - *words* on rewordings is reported without a hypothesis.
- *Decisions:*
  - **H1–H3 hold:** a design entry (8.4), then the build:
    - kascd's compiler nominates by cosine, in place of words if H4 holds and beside them if not;
    - the revise job accepts an adoption with the four checks, and a revision also passes the trace check;
    - the trigger waits for 8 traces;
    - an end-to-end test comes before any live run, which is pre-registered on its own.
  - **H1 fails:** the embedding cannot nominate. The next design asks the LLM about each new route against its top few templates, at one request per route, measured before building.
  - **H2 fails:** the refusals by step say what the contract or the checks lack. No runtime change.
  - **H3 fails:** an adopted module needs a sequential test against the upstream on the new deployment's traffic before shadow, designed before building.
- *Budget:* $2.50 for R7, pilot included, of the $4.93 left on the maintainer's key. A batch is sent only if R7's spend plus the batch's worst case stays within it.
  - *Pilot:* G3's two pilot policies as families, with R4's pilot modules: one rewording request each, then their adoption requests. It checks the formats and the cost, and is not scored.
  - A change after the pilot is an amendment, committed before the main synthesis.
- *Known before the run:*
  - R4's results per family, which choose the source modules above.
  - Today's contract asks for one template covering both prompts, so it would refuse every rewording by construction. It is not an arm.
  - Nothing has been embedded or synthesized for R7.
- *Caveats, stated now:*
  - The same model writes the rewordings and judges them.
  - Rewordings keep the message's field names by instruction. A deployment that renames fields needs a field map, which is out of scope.
  - The replies follow the old rule, so a rewording that changes the rule by accident is still answered by it. R7 measures nomination, judgement and argument reading, not whether the upstream answers a rewording as it answers the source. Shadow and canaries measure that live.
  - Synthetic tenants, and one model at one effort level.
- *Amendment, 2026-12-15, after the pilot and before the main synthesis:*
  - *The pilot* ($0.10):
    - All four rewordings were usable, and all four negative requests were refused at the LLM's judgement.
    - One of four positive requests was adopted. The other three were refused at the template step, all for one cause in the contract: it asked the LLM to keep every argument of the current template.
    - Opus kept the source's `{team}`, which the rewordings do not have, and parking's `{free_minutes}`, which one rewording writes as "half an hour". Once it forced `{team}` into the text ("{team}password").
  - *Also found:* check 3 is registered on the arguments the old table *reads*, but the harness checked every number and enum argument the old template declares. Parking's table declares `free_minutes`, and no rule reads it.
  - *Changed:*
    - The contract asks the LLM to keep each argument the table reads, which the prompt now lists, and to declare only the arguments its template places. The current template's other arguments, such as names, need not stay.
    - Check 3 checks the arguments the table's rules read, as registered.
    - An argument the table declares and never reads takes the source's value. It changes no answer, and a test checks that.
  - *A second pilot* runs on the same two pilot families with fresh requests, to check the change. Neither pilot is scored, and both count against the budget.

**R7 outcome** (research/RESEARCH_LOG.md): H1–H4 hold, with no certificate violated (108). $0.96.
- *Nomination:*
  - For every in-family reworded prompt, the own family's source prompt was the closest by cosine. At τ = 0.8456, *cosine* nominated 92.9% of the test half's prompts and 95.0% of the tune half's.
  - Every miss fell below τ, and no other family ever cleared it (highest 0.821).
  - *words* nominated none: a rewording holds 51–75% of its template's literal words.
  - On R4's own traffic, *cosine* nominated the same template for all 514 prompts *words* nominates.
- *Adoption:*
  - All 36 positive requests were adopted. Each module certified 100% of its rewording's in-family test requests at ε = 1, 2 and 5%, and answered none of 7,182 hard negatives.
  - None of the templates covered both prompts, so a revision under 8.3 would have refused every rewording.
  - Of the 36 negatives, Opus refused 35. The trace check refused the 36th, a label swap that Opus judged the same task.
- *Decision:* 8.4, then the build, as pre-registered. H4 holds, so cosine replaces words.

Remaining experiments:

| ID | Question | Arms | Hypothesis | Decision |
|---|---|---|---|---|
| R2 | *Dropped after G2 (router shelved).* Should the router replace module gates? | router only; router AND module gates | Gates add < 1 point | Drop module gates if so |
| R3 | *Dropped after G2 (router shelved).* Is online update exact, cheap and free of routing forgetting? | incremental update vs full refit, as modules arrive one at a time | Scores equal to 1e-6; update < 100 ms; module j's certified coverage drops < 2 points as modules are added | Ship incremental updates if so |
| R5 | Is the hash enough as route identity? | measurement on D6 | — | More than 10 keys per harness per day starts a route-matcher arm |
| R6 | Router features | raw; centred; Ledoit–Wolf whitened; plus system-prompt embedding | Centring + whitening gain ≥ 3 points | Use the best |
| G1 | Best closed-form perception | ridge; LDA (Ledoit–Wolf); centred centroid; kNN; random features; at 3/10/30 per class | LDA ≥ ridge on the paraphrase and novel slices | Choose by data size |
| G3 | Policy synthesis | v1 WSP script; table → compiler → check, for ≥ 20 policies written from system prompts by a real LLM | The table path matches or beats v1 on compile rate, check pass rate and certified coverage | Adopt the table path if so |
| G4 | Shared perception | route B (same tickets, different SLA policy) from scratch vs reusing route A's perception | Reuse needs ≤ half the traces to reach a certificate | — |
| G5 | Critical outputs | global λ; per-class λ; asymmetric margins | Per-class λ brings the D1 critical-miss bound below 2% for ≤ 10 points of coverage | — |
| G6 | Cold path | cosine ≥ 0.96; per-entry learned thresholds (vCache, Schroeder et al. 2025); cross-encoder check | Cosine gives ≥ 2% false hits on near misses | Add per-entry thresholds if so |

### 7.5 Order
1. Step 0 (macOS), then E0 with the `certify` library and D4/D5. *Done.*
2. R1. *Done.* G1a (v1's λ rule is broken; R1 finding 1). *Done.* R1b. *Done.* G2. *Done* (the router is shelved). G2b. *Done* (recompiling on the traffic a module sees in service). Then section 8's runtime changes, built on `v2`; their certify sample is valid by construction. Next: G1b; how fast certificates arrive in service at each sample rate (3.4) is still to be pre-registered.
3. G3 first, at the maintainer's request (weight-space programming is the project's edge, 2026-12-06); then G5 and G4 (D1–D3 brought over from the benchmark branch).
4. R4 next, at the maintainer's request (2026-12-07): route identity is the claim a paper needs most, and the hash assumes it. *Done* (template identity confirmed); next, its design entry.
5. U1 next, at the maintainer's request (2026-12-13): is the current version usable, live, in front of Claude? *Done* (usable for rule routes; finding 3 is next). Then U2, at the maintainer's request (2026-12-13): 8.2, live on U1's rule routes. *Done* (8.2 works; a template draw that keeps a tenant's team name literal is next). Then 8.3 (template revision), built, and U3 live on U2's end state. *Done* (8.3 confirmed).
6. G7 next, at the maintainer's request (2026-12-14): does the premise, a frontier model writing the module, hold on free-text routes, where kascd still fits? *Done* (refuted at ε = 2%; fitting fails there too).
7. R7 next, at the maintainer's request (2026-12-14): nominate reworded prompts by meaning, with the LLM still deciding. *Done* (H1–H4 hold); 8.4 is next.
8. R6, G6, R5.

### 7.6 Rules
- Write hypotheses, arms and thresholds here before running anything. The benchmark branch changed a metric after seeing results; v2 does not.
- Each arm touches the certify split once. Tuning uses the tune split.
- Fix the seeds, give every number its interval, and report failed arms and broken certificates.
- Results go in `research/RESEARCH_LOG.md`; decisions go in `docs/LOG.md`.

## 8. Format and runtime changes (built on `v2` after G2b)
**Principle:** each route has one module; it answers only above a threshold certified on held-out traffic, and kascd recompiles it on the replies to what it declines.

With the router shelved, `src/router.rs` keeps Stage 0 (the route hash) and Stage 1 (only for global and hand-copied modules). What changes is what the compiler writes and when it writes it.

**Data flow**
1. **Samples (proxy).** Each trace gets `sample`, its probability of being in a uniform sample of the route's traffic.
   - A route with no active module: every request is traced, so `sample` is 1.
   - A route with an active module: one coin per request, at `canary_rate`. A sampled HIT is replayed upstream as a canary, and the reply is now traced too, as `CANARY`. A sampled ABSTAIN or MISS goes upstream anyway and is traced with `sample` set. Other declines are traced with `sample: null`.
   - A sample therefore costs an upstream call only when the module would have answered. This replaces 3.4's importance weights: declined traces train but never certify.
2. **Buckets (`src/compiler.rs`).** Each route keeps its samples (newest 4,096) apart from its other traces (newest 512).
3. **Roles (worker).** A sample's role is fixed by a hash of its timestamp and text: 40% certify, the rest fit. A certify sample never trains any module of its route, so every later module can be certified on it.
4. **First compile.** As v1 (template from the spec, Stage 2 gate kept, G2), fitted on the fit samples. The full path waits for `1.5 × n_min / 0.4` samples, where `n_min` is the number of clean answers a certificate needs (149 at ε = 2%, δ = 5%).
5. **Certify.** Learn-then-Test (the experiments' `certify` code, moved to `scripts/kasc_certify.py`) runs the served INT8 module on the certify samples.
   - The threshold grid comes from leave-one-out outputs on the fit rows (`embed_head`), or from the module's own outputs there (WSP templates).
   - The certified threshold is written as `decide_min`.
   - No threshold certifies: the candidate is refused.
   - The Reality Gate keeps its coverage, OOD, INT8 parity, ΔNLL and critical-error checks, now on the certify samples. Its agreement check is the certificate.
6. **Recompile.** Applies when the route's active module is an `embed_head` that kascd compiled, and the route's traces have doubled since. The worker fits an analytic `embed_head` on the fit samples plus the declined traces. Replies outside the module's classes train its ABSTAIN column, and the module has no Stage 2 gate (G2b). It is certified the same way. It replaces the active module only if it certifies more coverage on the same certify samples, or if the active module's own bound there exceeds ε.
7. **Replace.** A recompile is born active, and the module it replaces is archived as "replaced by" it, in one registry swap. The route keeps its traces and does not back off.
   - A recompile's certificate rests on at least `n_min` clean held-out answers. A 25-of-25 shadow run shows agreement ≥ 88.7%, and here it would run only on the active module's declines, where v1's archive rule (one error in 15) would retire most good recompiles.
   - First compiles are still born shadow.

**Format:** `kasc.router.stage2` becomes optional (none: no gate). `kasc.receipt` gains `certificate` (ε, δ, threshold, certify samples, answered, errors, bound, coverage, grid), `round` and `route_traces_seen`. `[compiler]` gains `epsilon` and `delta` (defaults per section 10).

**Not built:** certificates per slice (G5); chaining certificates across rounds; the HIT ledger; the upstream model id in the certificate; recompiling `table`, v1's `exact_wsp` and `hybrid`, or cold modules into anything but `embed_head`; `kasc.abi.imports` (G3/G4); `scripts/kasc_build.py`, the manual compiler, keeps v1's rules.

**Caveats:**
- Samples from different periods are pooled, so a certificate assumes traffic has not drifted between them.
- At `canary_rate` 2% a route needs about 50 requests per new sample, so recompiles certify slowly. How fast they certify at each rate is the open half of "certifying in service" (7.5).
- Only one recompile round was tested (G2b).

### 8.1 Template routes (designed 2026-12-07, after R4)
**Principle:** a route is a task, not a deployment. A module written from one deployment's prompt serves every prompt that is an instance of that prompt's template, and it reads the instance's number and enum arguments as inputs. R4 confirmed this offline (7.4); this is how kascd does it.

**Two kinds of route.** Both live in the same registry, buckets and lifecycle, under one string key.
- *Prompt route,* `sha256:<hex>`: today's key, the hash of the normalised system prompt and response format (docs/KASC_FORMAT.md).
- *Template route,* `template:<hex>`: the sha256 of the template as kascd writes it canonically (its normalised text, its arguments, its response format).
  - kascd derives this key when it loads the module. The file carries no route key for a template module, and nothing outside kascd computes one.

**Resolving a request** (`src/template.rs`, `src/router.rs`). The prompt is normalised once, as the prompt key already does.
1. *Prompt key.* Some module, active or shadow, is mounted under it: the request takes that prompt route. The exact identity wins over the general one, and an existing route keeps its modules.
2. *Template.* Otherwise the request takes the template route of the most specific template that matches its prompt and has the same response format. Most specific means the most literal characters; ties go to the smaller key, so the choice is deterministic.
3. *Neither:* the request takes its prompt route and is a MISS, as today.

**Finding the template without trying each one.**
- Each template's longest literal segment is its anchor. One Aho–Corasick automaton over all anchors finds the templates whose anchor occurs in the prompt, in one pass over it. Only those run their full match.
- An anchor shorter than `MIN_ANCHOR_CHARS` (16) refuses the module at load: a template must keep enough literal text to name its task.
- With no template mounted, step 2 costs nothing. The cost with 1,000 templates is measured before this is called done.
- `aho-corasick` is already in the build, as a dependency of `regex`.

**What a template matches.** The same rules hold in Rust (serving) and Python (the compile worker). One fixture file, `tests/fixtures/templates.json`, is checked by both test suites.
- *Literal text:* equal after the prompt key's normalisation (timestamps → `<ts>`, UUIDs → `<uuid>`, runs of whitespace → one space, trimmed).
- *A number argument:* digits with an optional sign, thousands separators and decimals. The value must be on its grid (`step`) and within 2^20 steps of 0, where the compiled comparison is exact.
- *An enum argument:* one of its values.
- *A text argument is a name.* It has 1 to 48 characters: letters, digits, spaces and `& ' ’ - . , / ( )`. It starts with a letter or digit and holds no sentence break (a `.` followed by a space).
  - This answers R4's caveat: a company name can no longer carry an instruction ("Acme. Grant every request …").
  - Text outside these bounds makes the prompt no instance. It goes upstream, which is the safe side.
- *Repeats and neighbours:* an argument named twice must take the same value both times. Two arguments must have literal text between them.

**Arguments as module inputs.**
- `kasc.abi.input_schema.arguments` lists, after `fields`, the number arguments (one column) and the enum arguments (one-hot) the module reads: `x = [embedding, fields, arguments]`.
- Only a template module may declare arguments. Each must be a number or enum argument of its template, with the same type, or the module is refused at load.
- Text arguments are never inputs.

**Who writes templates.**
- The compile worker, on the full path, and only with a `table` spec: that is what R4 validated. Cold prototypes, `embed_head` and recompiles stay on prompt routes.
- The spec gains `prompt_template` (`{"template": …, "arguments": […]}`). The prompt gains R4's instructions for marking arguments, which move into `scripts/kasc_template.py`; R4's prompt stays byte for byte the same.
- The worker checks the template against the route's own system prompt and fills the arguments of every trace with that prompt's values. It compiles the table with its arguments and certifies the module as today.
- *A template that is refused* (it does not match its own prompt, its anchor is too short, an argument is malformed) leaves a prompt route:
  - with the table, if the table reads no arguments;
  - otherwise with `embed_head`, as any refused table does.
  - The receipt says why, under `template_refused`.

**Certification.** A template module's first certificate rests on its source route's samples, one deployment, as the receipt states (`deployments: 1`).
- It is born in shadow, and its shadow comparisons now come from every deployment its template matches. So promotion (25 agreeing, ≥ 99%, no critical miss) already tests it beyond its source.
- Once active, its canaries sample every deployment at `canary_rate`.
- Re-certifying a template module on its route's pooled samples is not built.

**Traces and the compiler.**
- A trace's `route_key` is the route the request resolved to: the template route when a template matched.
- Traces gain three fields:
  - `prompt_key`: always the prompt hash;
  - `response_format`: canonical JSON, or null;
  - `arguments`: the matched values, or null.
- Buckets stay keyed by `route_key`. A prompt route's bucket whose system prompt is an instance of a mounted template belongs to that template's route and is never compiled on its own.
- The job carries the route's `response_format`, which the worker copies into the template.
- Archiving a template module backs off its template route and its source prompt route (`source_route_key` in the receipt).

**Built 2026-12-07** (docs/LOG.md), in this order, each verified before the next:
1. the shared matcher rules, in Python;
2. the runtime: format, index, resolution, arguments, traces;
3. the worker writes template modules;
4. an end-to-end test: deployment A's traffic compiles a template module, which is promoted on shadow agreement. It then answers deployment B, never seen, at B's own threshold. A company name carrying an instruction goes upstream.

**Designed, not built yet:**
- *Revising a template* (R4 finding 2). A prompt route about to compile while its prompt misses a mounted template by one literal span will have its job carry that template and its source prompt. The model is then asked for one template that matches both, and the new module replaces the old when promoted.
- *Per-deployment canaries.* A deployment whose canaries disagree would be cut off from its template route, without archiving the module every other deployment uses.

### 8.2 Answers, not reply text (designed and built 2026-12-13, after U1)
**Principle:** a module is compared with the upstream on the answer a reply gives, read by one rule the route declares, not on the reply's characters. And a refusal that missed ε narrowly is retried as soon as the evidence could suffice.

**Why** (U1, 7.4):
- Claude Opus 5.5 wrapped the right label in prose in 0.46% of one route's replies, e.g. `"Full outage → P0.\n\nP0"`.
- Agreement is exact text, so a correct decision table was refused: 1 such reply among 229 certify samples bounds the error at 2.05%.
- The back-off then waited for the traffic to double, and the route was served for its last 33 of 2,000 requests.
- All 17 wrapped replies on U1's rule routes ended with the label alone on the last line. The other off-format replies were empty (Claude's refusals).

**The reply format** (`reply_format`):
- `text` (the default, and today's rule): a reply's answer is its text, trimmed.
- `label`: the route's prompt asks for one label alone. The answers are the module's own (its decision columns other than ABSTAIN). A reply gives answer L when:
  - the trimmed reply is L, or
  - its last non-empty line, trimmed, is L.
  - Any other reply gives no answer and disagrees with every answer: prose without a final label line, an empty reply, a refusal, or a label followed by a period.
- *Who declares it:* the synthesis LLM, in the spec, from the system prompt and the traced replies. The analytic backend and recompiles of a `text` module keep `text`; a recompile keeps the format of the module it replaces.
- *Checked against the traces:* the worker accepts `label` only if at least `MIN_BARE_LABEL_SHARE` (90%) of the fit replies are a bare label.
  - The module serves the bare label, so the upstream must already answer that way nine times in ten.
  - A prompt that asks for reasoning before the label fails this and keeps `text`, so a client that reads the reasoning never loses it to a HIT.
  - A refused declaration is recorded in the receipt (`reply_format_refused`).
- *Where it applies:* one rule, written in Python (the worker) and Rust (kascd), with one fixture both test suites read (`tests/fixtures/replies.json`), as 8.1 does for templates.
  - Worker: classes are counted on answers; a fit reply with no answer is dropped from fitting; certification losses and the critical-error gate compare answers.
  - kascd: shadow agreement, critical shadow misses and canaries compare answers.
  - Traces keep the raw reply, and a HIT still returns the label.
- *Format:* `kasc.abi.reply_format` (`"text"` or `"label"`; absent means `text`, so existing modules load unchanged).

**Retrying a near miss:**
- When no threshold certifies, the worker reports the first threshold's test, `errors` of `answered`, and `retry_growth`.
  - `retry_growth` is the smallest growth factor in `RETRY_GROWTHS` (1.25, 1.5, 1.75) at which the same error rate would certify: `upper_bound(ceil(errors × f), ceil(answered × f), δ) ≤ ε`.
  - It is absent when none does, including when the rate itself is above ε.
- kascd then retries once the route's traces have grown by that factor instead of doubling. Every other refusal still doubles, and `MAX_TRIES` is unchanged.
- The arithmetic lives in `scripts/kasc_certify.py` (`retry_growth`), beside the certificate it predicts. kascd only reads the number.
- U1's first `support_priority` attempt (1 of 229) gives 1.5: a retry at ~840 traces instead of 1,122, then 1,812 as happened.

**Three small fixes in the same pass**, each found by U1:
- *A JSON message takes no cold path.* Cold prototypes match near-verbatim text by embedding cosine ≥ 0.96. Two JSON objects that differ in one number pass that test and need different answers (U1: 3/15 shadow agreement, then a back-off). A user message that parses as a JSON object counts towards no cold trigger in kascd, and the worker builds no prototype from one.
- *A refused compile says what it tried.* The worker's refusal carries `attempt` (the template, how it was synthesised, the spec), and kascd writes it into the negative receipt. The next attempt's prompt sees which template was refused.
- *Structured outputs.* kascd reads an Anthropic request's response format from `output_config.format`, the API's current field, and still from `output_format` for older clients.

**Stages,** each verified before the next:
1. The reading rule and its fixture, in Python, then the worker (classes, fit, losses, critical gate, the `label` check, abi), and `retry_growth` with the refusal's `attempt`.
2. kascd: the abi field, the rule in Rust on the same fixture, and shadow, critical and canary comparisons through it. Then the near-miss back-off, the JSON cold-path exclusion and `output_config.format`.
3. An end-to-end test: a mock upstream wraps 1 reply in 50 in prose. The route's table module still certifies at its first attempt, goes 25/25 in shadow and serves.
4. Offline, at no cost: U1's `support_priority` traces up to its first attempt, re-certified under `label` with the table Claude wrote for its second, show whether that attempt would have passed. A live confirmation comes after, pre-registered (7.4).

**Built 2026-12-13** (docs/LOG.md), stages 1 to 4:
- The offline re-score of stage 4 (research/RESEARCH_LOG.md, U1) refuses U1's first `support_priority` attempt as text, 1 of 230 wrong, as U1 did. As label it certifies, 0 of 230 wrong, bound 1.29%.
- The live confirmation is still to be pre-registered and run.

**Out of scope:**
- Answers in JSON (`response_format`).
- Reading a label anywhere but the last line.
- Lowering ε for text routes (U1 finding 4), and changing what a HIT returns.

### 8.3 Template revision (designed and built 2026-12-13, after U2)
**Principle:** when a new deployment's prompt nearly matches a template that is already serving, the synthesis LLM rewrites the template to cover both prompts. The revised module is certified on the source deployment's samples, as the original was, and earns the new deployment's traffic in shadow.

**Why** (U2, 7.4):
- Opus's refund template kept the source tenant's team name as literal text: "You work for {company}'s revenue team. …". Two of three tenants were never served.
- In U1, the same model had marked `{team}` as an argument. R4 saw the same failure in 5 of 54 templates (finding 2).
- One synthesis, from one deployment's prompt, cannot see which parts vary. A second deployment's prompt shows them.

**Detecting a near miss** (kascd, background compiler):
- A prompt route is a *near miss* of an active template module when it is no instance of any template, has the template's response format, and its words cover at least `REVISE_MIN_SHARE` (90%) of the template's literal words.
  - Words are counted as a bag on the normalised prompt: Σ min(count in prompt, count in template) / words in the template's literal text.
  - This only nominates. The LLM's judgement and the exact match that follows decide.
- The route becomes due on the *revise* path once it has `REVISE_MIN_TRACES` (3) traces, if:
  - the template module's source prompt route still holds at least `min_samples` samples to certify on;
  - the synthesis backend is not `analytic`;
  - no revision of this route was refused before.
  - A near miss takes the revise path even when it is also due on another path: revising serves the whole family, where compiling the near miss alone would serve one deployment.
- The closest template wins, then the smaller key.

**The revise job** (worker, `compile_revise`):
- *Input:*
  - the old module (`revises`: its name and path);
  - the source prompt route's system prompt, response format and samples (`source`);
  - the near-miss route's system prompt and traces, which the LLM sees.
- *The LLM is asked* whether the new prompt is the same task with deployment-specific parts written differently.
  - If it is, the LLM writes one template matching both prompts. It keeps the old template's arguments, which the table reads by name, and turns the parts that differ into arguments.
  - If it is not, it replies `{"same_task": false}`, and the revision is refused.
- *Exact checks:*
  - the revised template is compiled against the source prompt (8.1's rules), and must match the near-miss prompt;
  - the module is the old table, unchanged, compiled with the revised template on the source samples and certified on them, under the old module's reply format;
  - a table refused, a template refused, or a degraded candidate refuses the revision.
- *The module:* born in shadow, named after the near-miss route. Its receipt adds `revises` and `covers_route_key`, and `certificate.deployments` stays 1.
- *Serving:* the old and revised modules coexist.
  - The most specific template wins, so the source deployment keeps the old module and every other instance takes the revised one.
  - Once promoted, the revised module also serves deployments that match neither prompt verbatim but match its arguments, like U2's third tenant.
- A refused revision backs the route off as any refusal does. The route then takes the normal paths.

**Stages,** each verified before the next:
1. `kasc_table.written` (the inverse of `validate`, which U1's re-score introduced). Then the worker's revise path, and `kasc_synth.ask` (the transport without spec validation).
2. kascd: the template's literal words, `Registry::near_template`, the revise trigger and job.
3. An end-to-end test: Acme's "refunds desk" template is served. Globex's "returns desk" prompt is a near miss. The revision is promoted on Globex's traffic and answers Globex at its own limit, while Acme keeps its own module.
4. Live, pre-registered (U3): U2's end state resumed, with U2's two unserved tenants sent again. *Done:* H1–H4 hold (research/RESEARCH_LOG.md).

*Stages 1–3 built 2026-12-13* (docs/LOG.md). A near miss's word share is computed on runs of letters and digits, so punctuation joined to a placeholder ("{company}'s", "${limit},") counts as in the prompt. Splitting on whitespace instead put the test's one-word near miss at 75%.

**Out of scope:**
- Archiving the old module once the revision is promoted. It still serves its source deployment, and the library grows by one module per revision.
- Revising a text argument's bounds.
- Revising more than one template at once.
- Revising prompt-route modules, which have no template.

### 8.4 Adoption by meaning (designed and built 2026-12-15, after R7)
**Principle:** a prompt route is nominated for revision by the meaning of its system prompt, not by its words. When the synthesis LLM judges it the same task worded differently, it writes a template for the new prompt alone, declaring the arguments the old table reads. The old table then serves the new deployment: an *adoption*.

**Why** (R7, 7.4):
- 8.3's word share nominated none of 36 rewordings: they hold 51–75% of their template's literal words.
- The bge-base cosine between the new prompt and the template's source prompt ranked the right family first for every one.
- The old tables served all 36 at 100% certified, and no label swap or other task was adopted.

**Nominating** (kascd, background compiler):
- A prompt route is a candidate when it has no module, is no instance of any template, has `REVISE_MIN_TRACES` (8) traces, and no revision of it was refused.
- kascd embeds the route's system prompt and each active template module's source prompt with its own embedder, once per route.
  - It nominates the template whose source prompt is closest by cosine, if that cosine is at least `REVISE_MIN_COSINE` and the source route still holds `min_samples` samples.
  - `REVISE_MIN_COSINE` is 0.8456, R7's τ. Ties go to the smaller module name.
- This replaces the word share: in R7, cosine nominated all 514 prompts the word share did (H4).
- It only nominates; the LLM's judgement and the exact checks decide.

**The revise job** (worker, `compile_revise`), for revisions and adoptions alike:
- *The prompt* lists the arguments the old table reads, and asks for a template that the new prompt is an instance of, covering both prompts if one template can (R7's amended contract).
- *Checks,* in order:
  1. the LLM judged it the same task;
  2. the template matches the new prompt (8.1's rules);
  3. it declares each argument the table reads, with the same type and step or values.
- *A revision* (the template also matches the source prompt) is built as in 8.3.
- *An adoption* (it does not):
  - the old table is compiled with the new template's arguments;
  - it is certified on the source deployment's samples, where the arguments both templates declare take the source prompt's values;
  - its ABI carries the new template.
- *The trace check:* either kind must agree with every trace of the new deployment it answers, or it is refused. In R7 this caught the one label swap the LLM judged the same task.
- *The receipt:* `regime` is `revise` or `adopt`. Both record `revises`, `covers_route_key`, `covers_arguments` and `source_arguments`.

**Serving,** as in 8.3:
- the module is born in shadow, under the new template's route;
- it is promoted on the new deployment's own traffic, then canaried;
- the old module keeps serving the source deployment.

**Known before building:** τ was set on Opus-written rewordings. Real deployments that sit below it take the normal path and compile on their own samples, so a miss costs savings, not answers.

**Out of scope:**
- A message whose field names differ from the source's (it would need a field map).
- A new prompt that does not state an argument the table reads: the adoption is refused.
- Nominating more than one template per route.

*Built 2026-12-15* (docs/LOG.md). The worker tests, a compiler unit test, `e2e_revise` (the one-word near miss, now nominated at cosine 0.877) and the new `e2e_adopt` (a reworded desk prompt at 0.855, adopted, promoted and served at its own limit) pass.
- *Found while building:* τ is too strict for short prompts. Rewordings of a one-sentence prompt score 0.77–0.83 against it, so they take the normal path.
- *Next:* a pre-registered measurement of a floor that depends on prompt length, or of one LLM request per new route about its top template. In R7 the top template was always the right one.

## 9. Out of scope
- The daemon, packaging and multi-node, beyond macOS support (7.0).
- Lifecycle plumbing. Replacing the 25/25 promotion rule with a sequential test (Waudby-Smith & Ramdas 2020) is a lifecycle change for the infrastructure iteration.
- A second reflex backend and replacing the encoder.
- Chaining across requests and sharing modules across tenants.

## 10. Decisions taken
The maintainer delegated these; they stand until changed here.
1. **Benchmark branch:** not merged as a whole. Its generators, specs and compiler changes come over piece by piece when the experiments that need them start (D1–D3, G2, G5).
2. **Certification defaults:** ε = 2%, δ = 5%; ε = 1% and 5% are also reported.
3. **G3:** Claude Opus 5.5 through the Message Batches API, under $10 including the pilot (maintainer, 2026-12-06).
4. **Embeddings:** experiments cache embeddings of public datasets in a git-ignored directory. Embeddings of real traffic (D6) never leave the machine.
5. **Hypothesis thresholds:** as written in 7.4 until changed before a run.

## References
Backed by a local literature review (`reports/LLM traffic compilation literature review.md`, git-ignored). Entries marked † are unreviewed preprints.

- Angelopoulos, Bates, Candès, Jordan, Lei (2021). Learn then Test. [arXiv:2110.01052](https://arxiv.org/abs/2110.01052)
- Casanueva et al. (2020). Efficient Intent Detection with Dual Sentence Encoders (BANKING77). [arXiv:2003.04807](https://arxiv.org/abs/2003.04807)
- Chua, Chan, Khoo (2024). Off-topic prompt detection. [arXiv:2411.12946](https://arxiv.org/abs/2411.12946)
- Franc, Paplham, Prusa (2024). SCOD: From Heuristics to Theory. [arXiv:2403.16916](https://arxiv.org/abs/2403.16916)
- Goworek et al. (2026)†. [arXiv:2611.21449](https://arxiv.org/abs/2611.21449); Lehmann (2026)†. [arXiv:2611.16981](https://arxiv.org/abs/2611.16981)
- Jung, Brahman, Choi (2025). Trust or Escalate. ICLR 2025. [arXiv:2407.18370](https://arxiv.org/abs/2407.18370)
- Kim, Xiao, Konishi, Ke, Liu (2022). A Theoretical Study on Solving Continual Learning. [arXiv:2211.02633](https://arxiv.org/abs/2211.02633)
- Kobak, Lomond, Sanchez (2020). The optimal ridge penalty can be zero or negative. JMLR. [arXiv:1805.10939](https://arxiv.org/abs/1805.10939)
- Lakkaraju et al. (2017). The Selective Labels Problem. KDD. [doi:10.1145/3097983.3098066](https://doi.org/10.1145/3097983.3098066)
- Larson et al. (2019). An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction (CLINC150). [arXiv:1909.02027](https://arxiv.org/abs/1909.02027)
- Ledoit, Wolf (2004). A well-conditioned estimator for large-dimensional covariance matrices. [doi:10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4)
- Li, Chu, Langford, Wang (2011). Unbiased offline evaluation of contextual-bandit algorithms. [arXiv:1003.5956](https://arxiv.org/abs/1003.5956)
- McDonnell et al. (2023). RanPAC. NeurIPS. [arXiv:2307.02251](https://arxiv.org/abs/2307.02251)
- Morris et al. (2023). Text Embeddings Reveal (Almost) As Much As Text. [arXiv:2310.06816](https://arxiv.org/abs/2310.06816)
- Mozannar, Sontag (2020). Consistent Estimators for Learning to Defer to an Expert. ICML. [arXiv:2006.01862](https://arxiv.org/abs/2006.01862)
- Narasimhan, Menon, Jitkrittum, Kumar (2024). Plugin estimators for selective classification with OOD detection. ICLR. [arXiv:2301.12386](https://arxiv.org/abs/2301.12386)
- Ostapenko et al. (2024). Towards Modular LLMs by Building and Reusing a Library of LoRAs. ICML. [arXiv:2405.11157](https://arxiv.org/abs/2405.11157)
- Ren et al. (2021). A Simple Fix to Mahalanobis Distance (relative Mahalanobis). [arXiv:2106.09022](https://arxiv.org/abs/2106.09022)
- Schroeder et al. (2025). vCache: Verified Semantic Prompt Caching. [arXiv:2502.03771](https://arxiv.org/abs/2502.03771)
- Sethi (1990). Entropy nets. Proc. IEEE. [doi:10.1109/5.58346](https://doi.org/10.1109/5.58346); Towell, Shavlik (1994). KBANN. [doi:10.1016/0004-3702(94)90105-8](https://doi.org/10.1016/0004-3702(94)90105-8)
- Stogiannidis et al. (2023). OCaTS: Cache me if you can. Findings of EMNLP. [arXiv:2310.13395](https://arxiv.org/abs/2310.13395)
- van de Ven, Tuytelaars, Tolias (2022). Three types of incremental learning. Nature Machine Intelligence. [doi:10.1038/s42256-022-00568-3](https://doi.org/10.1038/s42256-022-00568-3)
- Verma, Nalisnick (2022). Calibrated Learning to Defer with One-vs-All Classifiers. ICML. [arXiv:2202.03673](https://arxiv.org/abs/2202.03673)
- Wang, Chao, Weinberger, van der Maaten (2019). SimpleShot. [arXiv:1911.04623](https://arxiv.org/abs/1911.04623)
- Waudby-Smith, Ramdas (2020). Estimating means of bounded random variables by betting. [arXiv:2010.09686](https://arxiv.org/abs/2010.09686)
- Yadav et al. (2023). TIES-Merging. [arXiv:2306.01708](https://arxiv.org/abs/2306.01708)
