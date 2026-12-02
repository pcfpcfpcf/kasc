"""Claude Code turn router: coding requests -> READ_SEARCH, EDIT_CODE, RUN_VERIFY or DEEP_REASON.

Open-ended architecture discussion has no label: the upstream answers it in prose, so the
module must leave it upstream (OOD). Text only; compiled with the default analytic backend
(embed_head), no LLM.

    python3 benchmarks/bench_claude_router.py
"""

import sys

import numpy as np

import common
from common import Benchmark, Composer, Item

SEED = 11
SYSTEM = ("You are the turn router of a coding agent. Classify the developer's request by the work it "
          "needs. Reply with exactly one label: READ_SEARCH (look something up in the code), EDIT_CODE "
          "(change code), RUN_VERIFY (run builds, tests or tools) or DEEP_REASON (debug or explain a hard "
          "problem). If the request is an open-ended design discussion, answer it in prose instead.")
COUNTS = {"train": 500, "warmup": 160, "heldout": 400, "novel": 200, "ood": 200}
OPEN_SHARE = 0.12  # share of traffic that is open-ended discussion

SYMBOLS = [
    "parse_config", "the retry helper", "UserRepository", "the auth middleware", "fetch_invoices",
    "the websocket handler", "the rate limiter", "load_settings", "the CSV exporter", "OrderService",
    "the session cache", "build_query", "the migration runner", "the logging setup", "PaymentClient",
    "the feature flag checks", "render_dashboard", "the cron scheduler", "TokenBucket", "the error boundary",
    "the GraphQL resolvers", "send_email", "the S3 uploader", "the pagination helper", "validate_payload",
    "the CLI argument parser", "ConnectionPool", "the image resizer", "the search indexer",
    "the webhook dispatcher", "the signup flow", "compute_tax", "the dark mode toggle", "the metrics exporter",
    "the health check endpoint", "the i18n loader", "InventoryService", "the checkout reducer",
    "normalize_address", "the job queue consumer", "the password reset flow", "the PDF renderer",
    "the cache invalidation hook", "ShippingQuote", "the audit logger", "the oauth callback",
]
FILES = [
    "src/router.rs", "app/models/user.py", "lib/billing.ts", "cmd/server/main.go", "the Makefile",
    "config/settings.yaml", "pkg/cache/cache.go", "frontend/src/App.tsx", "tests/test_api.py",
    "scripts/deploy.sh", "the Dockerfile", "db/schema.sql", "src/lib.rs", "internal/auth/jwt.go",
    "web/components/Navbar.vue", "api/handlers/orders.py", "build.gradle", "src/main/java/App.java",
    "package.json", "the CI workflow file", "server/index.js", "core/events.py", "infra/main.tf",
    "src/utils/date.ts", "the nginx config",
]
TARGETS = [
    "the unit tests", "the integration suite", "the e2e tests", "the linter", "clippy", "the type checker",
    "the benchmarks", "the CI pipeline locally", "the migrations against a scratch db", "the release build",
    "the formatter check", "the smoke tests", "pytest", "cargo test", "npm test", "go vet", "the load test",
    "the contract tests", "mypy", "eslint", "the snapshot tests", "the security scanner", "jest",
    "the docker build", "the fuzz tests", "tsc",
]
TEMPLATES = {
    "READ_SEARCH": [
        "where is {sym} defined", "find every caller of {sym}", "show me {file}", "which file has {sym}",
        "grep the repo for {sym}", "list all the places {sym} is used", "open {file} and show me the top of it",
        "can you locate {sym} for me", "what does {file} export", "search for usages of {sym} in the codebase",
        "point me at the definition of {sym}", "print the contents of {file}",
        "look up {sym} and paste its signature", "which module imports {sym}", "find the tests that cover {sym}",
        "show the git blame for {sym}", "is {sym} referenced anywhere outside {file}",
        "list the functions in {file}", "pull up {sym} so i can read it", "dig up where we configure {sym}",
        "what line is {sym} on in {file}", "find the config key that {sym} reads",
        "show me the last commit that touched {file}", "where do we instantiate {sym}",
    ],
    "EDIT_CODE": [
        "rename {sym} to something clearer", "add a timeout argument to {sym}",
        "fix the typo in the error message in {file}", "delete the unused import at the top of {file}",
        "change the default port in {file} to 8081", "add logging to {sym}",
        "make {sym} return an error instead of panicking", "extract the duplicated block in {sym} into a helper",
        "add a docstring to {sym}", "replace the hardcoded url in {file} with an env var",
        "add type hints to {sym}", "bump the retry count in {sym} from 3 to 5", "write a unit test for {sym}",
        "convert {sym} to async", "remove the dead code path in {sym}", "add input validation to {sym}",
        "update {file} to use the new config loader", "inline {sym} into its only caller",
        "sort the imports in {file}", "apply the reviewer's suggestion to {sym}",
        "add a null check before {sym} is called", "move {sym} into {file}", "split {sym} into two functions",
        "make the log level in {file} configurable",
    ],
    "RUN_VERIFY": [
        "run {target}", "run {target} and tell me what fails", "kick off {target}", "can you run {target} real quick",
        "check that {target} still pass after my change", "execute {target} for {file}",
        "rerun {target}, the last run was red", "run {target} and paste the output", "does {target} pass on this branch",
        "build the project and run {target}", "make sure {sym} still works by running {target}",
        "run {target} with verbose output", "make sure {target} are green before i push",
        "trigger {target} and report the failures", "go ahead and run {target}", "run {target} again now",
        "compile everything and then run {target}", "run {target} only for {file}",
        "fire off {target} and summarize the result", "start {target} in the background and check on it",
        "run {target} on the main branch to compare", "see if {target} passes with the new lockfile",
    ],
    "DEEP_REASON": [
        "figure out why {sym} gets slower over time", "why does {sym} deadlock under load",
        "track down the root cause of the intermittent failure in {sym}",
        "explain why {sym} returns stale data after a deploy",
        "debug why memory keeps growing when {sym} runs for an hour",
        "work out why {target} fail about one run in ten", "investigate the race between {sym} and {sym2}",
        "why would {sym} double charge a customer on retry",
        "reason through why {sym} drops messages when the queue backs up",
        "figure out what made {sym} three times slower since last week",
        "find the root cause of the off by one in {sym}", "diagnose why {sym} times out only in production",
        "trace why requests through {sym} lose their auth header",
        "work out why {sym} and {sym2} disagree about the user's timezone",
        "debug the heisenbug in {sym} that disappears when logging is on",
        "why does {file} crash only on arm builds", "explain the sporadic connection resets from {sym}",
        "dig into why {sym} leaks file descriptors", "why is {sym} returning duplicates under concurrency",
        "figure out why {sym} works locally but corrupts data in staging",
        "explain how {sym} can end up in an infinite retry loop",
        "work out why the numbers from {sym} drift from the ledger",
    ],
}
OPENERS = ["", "", "", "hey,", "quick one:", "please", "can you", "ok so", "next:", "when you get a sec,",
           "hmm,", "alright,", "one more thing:", "now", "i need you to"]
CLOSERS = ["", "", "", "thanks", "please", "when you get a chance", "asap", "for me", "thx", "if you can",
           "before standup", "real quick", "cheers", "no rush"]

OOD_TEMPLATES = [
    "should we split {area} into its own service", "what's your take on {pattern} for a team our size",
    "help me think through whether {pattern} is worth it long term", "pros and cons of {pattern} for {area}",
    "how would you approach {goal} over the next year", "is it a mistake to {decision}",
    "let's brainstorm how {area} should evolve", "what are the tradeoffs of {pattern}",
    "talk me through the architecture options for {goal}", "if you were starting over, how would you structure {area}",
    "what do teams usually regret about {pattern}", "how should we think about {goal}",
    "is {pattern} overkill for {area}", "give me your honest opinion on {pattern}",
    "what would a good long term vision for {area} look like", "we keep arguing about {pattern}, what's your view",
]
OOD_SLOTS = {
    "area": ["billing", "the notification system", "search", "auth", "the reporting pipeline", "the mobile backend",
             "onboarding", "the data warehouse", "the admin console", "payments", "the recommendation engine",
             "our public api", "the scheduling system", "file storage", "the chat feature"],
    "pattern": ["event sourcing", "microservices", "a monorepo", "graphql", "cqrs", "serverless functions",
                "a service mesh", "kubernetes", "a rewrite in rust", "domain driven design", "an api gateway",
                "feature flags everywhere", "a plugin architecture", "a message bus", "server side rendering",
                "a micro frontend setup", "multi tenancy per schema", "an actor model"],
    "goal": ["multi region failover", "scaling to ten times our traffic", "zero downtime deploys", "multi tenancy",
             "offline support", "real time collaboration", "cutting our cloud bill in half", "gdpr data residency",
             "a public plugin ecosystem", "moving to a four nines sla"],
    "decision": ["keep everything in one postgres", "build our own auth", "adopt a new frontend framework",
                 "move off aws", "ditch the orm", "go all in on one cloud vendor", "stop writing integration tests",
                 "let every team pick its own language", "put business logic in stored procedures"],
}


def make():
    """Claude Code turn router (text only, analytic synthesis)."""
    rng = np.random.default_rng(SEED)
    composer = Composer(rng, TEMPLATES, {"sym": SYMBOLS, "file": FILES, "target": TARGETS}, OPENERS, CLOSERS)
    composer.slots["sym2"] = composer.slots["sym"]  # a second symbol from the same side
    discussion = Composer(rng, {"OPEN": OOD_TEMPLATES}, OOD_SLOTS)
    seen = set()

    def traffic(count):
        labelled = composer.draw(rng, "train", "train", count - round(count * OPEN_SHARE), seen)
        prose = discussion.draw(rng, "train", "train", round(count * OPEN_SHARE), seen, common.open_ended)
        return [labelled_or_prose for pair in zip(labelled, prose) for labelled_or_prose in pair] + \
            labelled[len(prose):]

    train, warmup = traffic(COUNTS["train"]), traffic(COUNTS["warmup"])
    heldout = composer.draw(rng, "train", "heldout", COUNTS["heldout"], seen, slice=common.RECURRING) + \
        composer.draw(rng, "heldout", "heldout", COUNTS["novel"], seen, slice=common.NOVEL)
    ood = discussion.draw(rng, "heldout", "heldout", COUNTS["ood"], seen, common.open_ended)
    return Benchmark(
        name="claude_router", title="Claude Code turn & tool intent router", system=SYSTEM,
        classes=list(TEMPLATES), critical=[], train=train, warmup=warmup, heldout=heldout, ood=ood,
        sources=[{"kind": "generator", "seed": SEED, "file": "benchmarks/bench_claude_router.py"}],
        notes="Request patterns, symbols, files, tools, openers and closers are each split 65/35. Recurring "
              "probes use training patterns with held-out content only; novel probes use held-out patterns too. "
              f"{OPEN_SHARE:.0%} of the traffic is open-ended design discussion, answered in prose; OOD probes "
              "are discussions from held-out patterns and topics.")


if __name__ == "__main__":
    sys.exit(common.main(make))
