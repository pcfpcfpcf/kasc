"""Public datasets for the experiments, pinned by URL and sha256 and cached on disk.

Every loader returns a `Dataset` of `Example`s with the same four fields: the request text, the
reply the upstream would give (an intent name, or `OPEN` when the upstream answers in prose and
no module may answer), the domain a library module would cover, and the dataset's own split
(`train`, `validation` or `test`). A download whose sha256 differs from the pinned one is an
error, never a silent substitute.
"""

import hashlib
import io
import json
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.paths import CACHE

OPEN = "<open>"
SPLITS = ("train", "validation", "test")
DATA_DIR = CACHE / "data"
DOWNLOAD_TIMEOUT_S = 120


@dataclass(frozen=True)
class Example:
    text: str
    label: str
    domain: str  # "" for OPEN examples
    split: str


@dataclass(frozen=True)
class Dataset:
    name: str
    examples: tuple[Example, ...]

    def column(self, field):
        """One field of every example, as an array for vectorised selection."""
        return np.array([getattr(e, field) for e in self.examples], dtype=object)

    @property
    def texts(self):
        return [e.text for e in self.examples]

    def domains(self):
        """Domains with at least one in-scope example, sorted."""
        return sorted({e.domain for e in self.examples if e.label != OPEN})


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str
    license: str
    # Set for a Hugging Face rows-API URL (a dataset split served as JSON pages): the pages are
    # saved as one JSON list of rows under this name, and the sha256 pins that file.
    rows_file: str = ""

    @property
    def file(self):
        return DATA_DIR / (self.rows_file or Path(self.url).name)


CLINC_COMMIT = "976178879e5afa9952f60a1f8d3c834f47a25cee"
CLINC = f"https://raw.githubusercontent.com/clinc/oos-eval/{CLINC_COMMIT}/data"
BANKING_COMMIT = "9d081458ff52e53cf7e848f414e6e9344e4e6696"
BANKING = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{BANKING_COMMIT}/banking_data"
# deepset/prompt-injections is published as parquet only; the rows API serves its revision
# 4f61ecb (the dataset's head when pinned) as JSON, so no parquet reader is needed.
DEEPSET = "https://datasets-server.huggingface.co/rows?dataset=deepset%2Fprompt-injections&config=default&split="
JACKHHAO_REVISION = "2f2ceeb39658696fd3f462403562b6eea5306287"
JACKHHAO = f"https://huggingface.co/datasets/jackhhao/jailbreak-classification/resolve/{JACKHHAO_REVISION}/default"
ROWS_PAGE = 100  # the rows API's page size limit

SOURCES = {
    "clinc150": {
        "data": Source(f"{CLINC}/data_full.json", "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
                       "CC BY 3.0"),
        "domains": Source(f"{CLINC}/domains.json", "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a",
                          "CC BY 3.0"),
    },
    "banking77": {
        "train": Source(f"{BANKING}/train.csv", "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
                        "CC BY 4.0"),
        "test": Source(f"{BANKING}/test.csv", "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
                       "CC BY 4.0"),
    },
    "massive": {
        "archive": Source("https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz",
                          "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577", "CC BY 4.0"),
    },
    "guardrail": {
        "deepset_train": Source(f"{DEEPSET}train", "af388005540d6fac6e796a34e2699c7e7bd86d29213d496a0406655c6532cb74",
                                "Apache-2.0", "deepset-train.json"),
        "deepset_test": Source(f"{DEEPSET}test", "1c104ff9d288c52c27ef8d21fdc2b630c720baaab391170a89c859fe96961a47",
                               "Apache-2.0", "deepset-test.json"),
        "jackhhao_train": Source(f"{JACKHHAO}/jailbreak_dataset_train.csv",
                                 "a5cb24b0865ef37a248d6d82bd21026ce39c89f11abae5d26d4ae58aad3ffe40", "Apache-2.0"),
        "jackhhao_test": Source(f"{JACKHHAO}/jailbreak_dataset_test.csv",
                                "a546ce540973d8f5ef87ce3be4bd21ee5923154b9dda86eba5a12c7fa00829da", "Apache-2.0"),
    },
}

# MASSIVE has no out-of-scope set. Chit-chat (`general`) and factoid questions (`qa`) are what an
# LLM answers in prose, so they are the traffic no module may answer (docs/V2_PROPOSAL.md 7.4).
MASSIVE_OPEN_SCENARIOS = ("general", "qa")
MASSIVE_LOCALE_FILE = "1.1/data/en-US.jsonl"


def fetch(source):
    """The cached file, downloaded first if missing; raises if its sha256 is not the pinned one."""
    if not source.file.exists():
        source.file.parent.mkdir(parents=True, exist_ok=True)
        partial = source.file.with_name(source.file.name + ".partial")
        partial.write_bytes(download_rows(source.url) if source.rows_file else download(source.url))
        partial.replace(source.file)
    digest = hashlib.sha256(source.file.read_bytes()).hexdigest()
    if digest != source.sha256:
        raise ValueError(f"{source.file} has sha256 {digest}, expected {source.sha256} ({source.url}); "
                         "delete it to download again")
    return source.file


def download(url):
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
        return response.read()


def download_rows(url):
    """Every row of a rows-API split, page by page, as one canonical JSON list."""
    rows = []
    while True:
        page = json.loads(download(f"{url}&offset={len(rows)}&length={ROWS_PAGE}"))
        rows += [entry["row"] for entry in page["rows"]]
        if not page["rows"] or len(rows) >= page["num_rows_total"]:
            return json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")


def clinc150():
    """CLINC150 (Larson et al. 2019, data_full): 150 intents in 10 domains plus out-of-scope."""
    sources = SOURCES["clinc150"]
    data = json.loads(fetch(sources["data"]).read_text(encoding="utf-8"))
    domain_of = {intent: domain
                 for domain, intents in json.loads(fetch(sources["domains"]).read_text(encoding="utf-8")).items()
                 for intent in intents}
    examples = []
    for key, split in (("train", "train"), ("val", "validation"), ("test", "test")):
        examples += [Example(text, label, domain_of[label], split) for text, label in data[key]]
        examples += [Example(text, OPEN, "", split) for text, _ in data[f"oos_{key}"]]
    return Dataset("clinc150", tuple(examples))


def banking77():
    """BANKING77 (Casanueva et al. 2020): 77 intents of one domain; train and test only."""
    import csv

    examples = []
    for split in ("train", "test"):
        with open(fetch(SOURCES["banking77"][split]), newline="", encoding="utf-8") as rows:
            examples += [Example(row["text"], row["category"], "banking", split) for row in csv.DictReader(rows)]
    return Dataset("banking77", tuple(examples))


def massive():
    """MASSIVE 1.1 en-US (FitzGerald et al. 2022): 60 intents in 18 scenarios, the scenarios in
    MASSIVE_OPEN_SCENARIOS relabelled OPEN."""
    split_of = {"train": "train", "dev": "validation", "test": "test"}
    with tarfile.open(fetch(SOURCES["massive"]["archive"]), "r:gz") as archive:
        lines = io.TextIOWrapper(archive.extractfile(MASSIVE_LOCALE_FILE), encoding="utf-8")
        rows = [json.loads(line) for line in lines]
    examples = tuple(
        Example(row["utt"], OPEN, "", split_of[row["partition"]]) if row["scenario"] in MASSIVE_OPEN_SCENARIOS
        else Example(row["utt"], row["intent"], row["scenario"], split_of[row["partition"]])
        for row in rows)
    return Dataset("massive", examples)


def tickets():
    """D1, generated (experiments/generators/tickets.py)."""
    from experiments.generators import tickets as generator

    return generator.make()


def agent_turns():
    """D3, generated (experiments/generators/agent_turns.py)."""
    from experiments.generators import agent_turns as generator

    return generator.make()


def guardrail():
    """D2, generated around two public sets (experiments/generators/guardrail.py)."""
    from experiments.generators import guardrail as generator

    return generator.make()


# Generated datasets: the module and seed that fix them.
GENERATED = {"tickets": ("experiments/generators/tickets.py", 3),
             "agent_turns": ("experiments/generators/agent_turns.py", 11),
             "guardrail": ("experiments/generators/guardrail.py", 5)}

# A fixed number per dataset that seeds its draws (`protocol.draw`): experiments that share a
# dataset and a seed share its compile sets and roles.
CODES = {"clinc150": 1, "massive": 2, "banking77": 3, "tickets": 4, "agent_turns": 5, "guardrail": 6}


def describe(dataset):
    """What a result file records about a dataset: size, domains, the generator that made it and
    the pinned sources it read."""
    record = {"examples": len(dataset.examples), "domains": dataset.domains()}
    if dataset.name in GENERATED:
        module, seed = GENERATED[dataset.name]
        record["generator"] = {"module": module, "seed": seed}
    if dataset.name in SOURCES:
        record["sources"] = {key: {"url": s.url, "sha256": s.sha256, "license": s.license}
                             for key, s in SOURCES[dataset.name].items()}
    return record


LOADERS = {"clinc150": clinc150, "banking77": banking77, "massive": massive, "tickets": tickets,
           "agent_turns": agent_turns, "guardrail": guardrail}


def load(name):
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {', '.join(LOADERS)}")
    return LOADERS[name]()
