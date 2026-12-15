# Experiments

Offline experiments for kascd v2: which router and which module generation earn their place before any of it reaches the Rust runtime. The design and the pre-registered hypotheses are in [docs/V2_PROPOSAL.md](../docs/V2_PROPOSAL.md) (section 7); results and their interpretation go in [research/RESEARCH_LOG.md](../research/RESEARCH_LOG.md).

Every arm builds its modules with the compiler's own code (`scripts/kasc_build.py`, `scripts/kasc_compile_worker.py`) and scores the INT8 tensors kascd would load. The tests pin the experiment code to the compiler where they overlap.

## Run

After `scripts/setup.sh` (it creates `.venv` and caches the embedder):

```sh
.venv/bin/python -m unittest discover -s experiments/tests -t .   # the bench's own tests
.venv/bin/python -m experiments.r1_router                          # R1; writes experiments/results/r1_router.json
.venv/bin/python -m experiments.r1_router --markdown               # R1's tables for the research log, from that file
.venv/bin/python -m experiments.g1_lambda                          # G1a; writes experiments/results/g1_lambda.json (--markdown as above)
.venv/bin/python -m experiments.r1b_confirm                        # R1b; writes experiments/results/r1b_confirm.json (--markdown as above)
.venv/bin/python -m experiments.g2_abstention                      # G2; writes experiments/results/g2_abstention.json (--markdown as above)
.venv/bin/python -m experiments.g2b_recompile                      # G2b; writes experiments/results/g2b_recompile.json (--markdown as above)
.venv/bin/python -m experiments.g3_policy --synthesize         # G3: asks Claude Opus 5.5 for each module (spends, capped; needs ANTHROPIC_API_KEY)
.venv/bin/python -m experiments.g3_policy                      # G3; builds and scores from the saved replies, writes experiments/results/g3_policy.json
.venv/bin/python -m experiments.r4_identity --synthesize       # R4: asks Claude Opus 5.5 for each family's template and table (spends, capped at $3)
.venv/bin/python -m experiments.r4_identity                    # R4; builds and scores from the saved replies, writes experiments/results/r4_identity.json
.venv/bin/python -m experiments.u1_live --run --dry            # U1's harness end to end against a fake upstream; bills nothing
.venv/bin/python -m experiments.u1_live --run                  # U1: kascd live in front of Claude Opus 5.5 (spends; the meter caps it at $19)
.venv/bin/python -m experiments.u1_live --reference            # U1: Claude's reference replies through Message Batches (capped at $6)
.venv/bin/python -m experiments.u1_live --throughput           # U1: HIT throughput with ApacheBench on the run's modules; bills nothing
.venv/bin/python -m experiments.u1_live                        # U1; scores, writes experiments/results/u1_live.json (--markdown as above)
.venv/bin/python -m experiments.u1_rescore                     # U1 re-scored offline under 8.2 (support_priority's first compile); bills nothing
.venv/bin/python -m experiments.u1_live --experiment u2 --run  # U2: U1's rule routes again, after 8.2 (spends; capped at $6 live, $3 references)
.venv/bin/python -m experiments.u1_live --experiment u3 --run  # U3: U2's end state resumed, its unserved tenants sent again, after 8.3 (capped at $3 live, $1.50 references)
.venv/bin/python -m experiments.g7_written --synthesize       # G7: asks Claude Opus 5.5 to write each free-text module (spends, capped at $4 with the pilot)
.venv/bin/python -m experiments.g7_written                    # G7; builds and scores from the saved replies, writes experiments/results/g7_written.json
.venv/bin/python -m experiments.r7_reworded --synthesize      # R7: asks Claude Opus 5.5 for rewordings, then for their adoptions (spends, capped at $2.50 with the pilot)
.venv/bin/python -m experiments.r7_reworded                   # R7; nominates, adopts and scores from the saved replies, writes experiments/results/r7_reworded.json
```

The first run downloads the pinned datasets into `experiments/.cache/` and embeds them once, which takes a few minutes per dataset. Later runs read the cache.

## Layout

| Path | Responsibility |
|---|---|
| `paths.py` | Repository paths; the one place the compiler's scripts become importable |
| `datasets.py` | Pinned public datasets (URL + sha256) and the generated ones, as one `Dataset` shape: text, upstream reply, domain, split |
| `generators/` | Generated datasets ported from the benchmark branch: D1 tickets (`tickets.py`), D2 guardrail around two public injection sets (`guardrail.py`) and D3 coding-agent turns (`agent_turns.py`); G3's policy routes (`policies.py`) and R4's families of them, deployed by tenants with their own names and thresholds (`families.py`); U1's application, six routes in one stream (`app.py`) |
| `embeddings.py` | The compiler's embedder with an on-disk cache keyed by model snapshot and texts |
| `splits.py` | Seeded, stratified compile subsamples and tune / certify / test roles |
| `ridge.py` | Closed-form ridge solved in the primal, pinned to the compiler's solver and lambda rules; the grouped lambda rule G1a tests |
| `modules.py` | `embed_head` modules as kascd builds and serves them, optionally with a learned ABSTAIN column and leave-one-out training outputs, compiled from dataset rows; v1's library routing |
| `routers.py` | The v2 correctness router (one-vs-all ridge on "would this module agree with the upstream") and the confidence features it can read |
| `certify.py` | Clopper–Pearson bounds and Learn-then-Test thresholds (the compiler's own `scripts/kasc_certify.py`, re-exported), risk–coverage curves |
| `protocol.py` | The section 7.3 protocol every experiment shares: draws, data roles, fixed and certified scoring, summaries across seeds, certificate validity, the shared markdown tables |
| `report.py` | Run records: environment, intervals across seeds, result files |
| `r1_router.py` | R1: router and structure factorial |
| `g1_lambda.py` | G1a: which lambda rule the compiler's ridge heads should use |
| `r1b_confirm.py` | R1b: the confidence-aware router against the certified top score, on data R1 did not see |
| `g2_abstention.py` | G2: how a module should leave upstream the requests it must not answer (gate, ABSTAIN column, router, joint) |
| `g2b_recompile.py` | G2b: recompiling a module on the traffic it sees in service (full or selective replies, ABSTAIN column, gate) |
| `g3_policy.py` | G3: a frontier model writes the module of a rule-over-fields route (decision table or v1 WSP script), against fitted trees and `embed_head` |
| `batches.py` | Asking Claude through the Message Batches API under a spending cap, every reply kept on disk (G3, R4, U1) |
| `r4_identity.py` | R4: a route's identity as its prompt's template, the arguments read by the module, against the hash, similarity routing and frozen arguments |
| `u1_live.py` | U1, U2 and U3: kascd at its defaults, live between an application and Claude Opus 5.5, which also writes the modules; the run, Claude's references, the scores, throughput (`--experiment` picks one) |
| `u1_rescore.py` | U1's `support_priority` first compile, re-certified offline as text and as label (docs/V2_PROPOSAL.md 8.2) |
| `written.py` | Modules a model writes for a free-text route, with no weight set by a trace: written example messages compiled into a centred class-mean head, and phrase features with a decision table over them (G7) |
| `g7_written.py` | G7: a frontier model writes the module of U1's free-text routes (examples or phrases), against kascd's fitted `embed_head`, on Claude's U1 replies |
| `r7_reworded.py` | R7: a deployment that rewords a served task, nominated for its template by the prompt's embedding or by shared words, and adopted by the old table under a template the LLM writes for it |
| `meter.py` | U1's spending meter: a pass-through to the Anthropic API that records every call's cost and refuses calls past a cap |
| `fake_upstream.py` | A stand-in for the Messages API for U1's dry run and tests: answers from a table, bills nothing |
| `tree.py` | G3's fitted baseline: a decision tree on traced JSON messages, turned into a decision table |
| `v1_script.py` | G3's script arm: v1's synthesis spec, its validation and the WSP layer check, frozen as G3 ran them (kascd now asks for a decision table) |
| `kasc_sandbox.py`, `kasc_wsp.py` | v1's WSP sandbox (Linux: `unshare` and Landlock; macOS: `sandbox-exec`; fails closed) and the helper the scripts build layers with. kascd's compile worker ran them until it switched to decision tables; G3's script arm still does. `tests/test_kasc_sandbox.py` checks that a rogue script is blocked and rejected |
| `perturb.py` | Deterministic noisy copies of a request (typos, case, punctuation), as logs repeat requests |
| `tests/` | Unit tests for all of the above |
| `results/` | One JSON per run, committed as the evidence behind the research log |

## Rules

- Hypotheses, arms and thresholds are written in the proposal before a run. Changes made after any run are dated and labelled there, and the arms they add are reported as exploratory.
- A result file records the git commit and whether the tree was dirty. Numbers quoted in the research log come from a clean tree.
- The certify split is used once per arm; tuning uses the tune split; every metric comes from the test split.
- Datasets are downloaded from pinned sources and never committed: CLINC150 (CC BY 3.0), BANKING77 (CC BY 4.0), MASSIVE (CC BY 4.0), deepset/prompt-injections and jackhhao/jailbreak-classification (Apache-2.0).
- Every dataset has a fixed code (`datasets.CODES`) that seeds its draws, so experiments sharing a dataset and seed share its compile sets and roles.
