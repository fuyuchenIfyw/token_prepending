"""Audit pinned external test sets against the seven main STS benchmarks and their available splits."""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
import statistics
import tarfile
import unicodedata


DATASETS = {
    "STS22-en": ("mteb/sts22-crosslingual-sts", "en",
                 "91d97a5b9d761e285ac3e1b4f239797bbd21c4b8", "test/en.jsonl.gz", "score", (1, 4), 197),
    "SemRel-eng": ("SemRel/SemRel2024", "eng",
                   "ef5c383d1b87eb8feccde3dfb7f95e42b1b050dd", "eng/test-00000-of-00001.parquet", "label", (0, 1), 2600),
    "STS17-en": ("mteb/sts17-crosslingual-sts", "en-en",
                 "bb1de64ee6fd9ccd66e0bdbadcafe990f652d887", "test/en-en.jsonl.gz", "score", (0, 5), 250),
}
SENTEVAL_REPO = "princeton-nlp/datasets-for-simcse"
SENTEVAL_REVISION = "e145e8bb659b2aa2669f32ef79cb4cdef6c58fef"
TEST_TASKS = (*(f"STS{year}" for year in range(12, 17)), "STS-B/test", "SICK-R/test")
OTHER_SPLITS = ("STS-B/train", "STS-B/dev", "SICK-R/train", "SICK-R/dev")


def check_snapshot(path, revision):
    """Validate a Hub cache path before following local blob symlinks."""
    path = Path(path).absolute()
    if not any(p.name == revision and p.parent.name == "snapshots" for p in (path, *path.parents)):
        raise ValueError(f"Expected Hub cache snapshot {revision}, got {path}")
    return path


def pinned_file(repo, revision, filename, repo_type="dataset"):
    from huggingface_hub import hf_hub_download

    return check_snapshot(hf_hub_download(repo, filename, revision=revision, repo_type=repo_type), revision)


def load_pairs(name):
    repo, subset, revision, filename, label, bounds, expected_n = DATASETS[name]
    path = pinned_file(repo, revision, filename)
    if filename.endswith(".parquet"):
        from pyarrow.parquet import read_table

        table = read_table(path)
        schema = {field.name: str(field.type) for field in table.schema}
        raw = table.to_pylist()
    else:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            raw = [json.loads(line) for line in f]
        schema = {key: sorted({type(row[key]).__name__ for row in raw if key in row})
                  for key in sorted({key for row in raw for key in row})}

    columns = ("sentence1", "sentence2", label)
    if set(columns) - schema.keys():
        raise ValueError(f"{name} is missing required columns {set(columns) - schema.keys()}")
    missing = {key: sum(row.get(key) is None or row.get(key) == "" for row in raw) for key in schema}
    if len(raw) != expected_n or any(missing[key] for key in columns):
        raise ValueError(f"{name}: expected {expected_n} rows, got {len(raw)}, missing values {missing}")

    pairs = []
    for i, row in enumerate(raw):
        left, right, score = (row[key] for key in columns)
        if not all(isinstance(s, str) and s.strip() for s in (left, right)):
            raise ValueError(f"{name}: invalid sentence at row {i}")
        if type(score) not in (int, float) or not math.isfinite(score) or not bounds[0] <= score <= bounds[1]:
            raise ValueError(f"{name}: invalid {label} at row {i}: {score!r}; expected {bounds}")
        pairs.append((left, right, float(score)))
    info = dict(name=name, repo=repo, subset=subset, split="test", revision=revision, file=filename,
                schema=schema, missing=missing, label=label, label_bounds=bounds)
    return pairs, info


def pair_key(left, right):
    def normalize(text):
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

    return tuple(sorted((normalize(left), normalize(right))))


def benchmark_pairs(archive):
    by_task = {task: set() for task in (*TEST_TASKS, *OTHER_SPLITS)}
    sick_files = {"SICK/SICK_test_annotated.txt": "test", "SICK/SICK_train.txt": "train",
                  "SICK/SICK_trial.txt": "dev"}
    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.removeprefix("./")
            match = re.fullmatch(r"STS/(STS1[2-6])-en-test/STS\.input\..+\.txt", name)
            stsb = re.fullmatch(r"STS/STSBenchmark/sts-(train|dev|test)\.csv", name)
            if match:
                task, columns = match[1], slice(0, 2)
            elif stsb:
                task, columns = "STS-B/" + stsb[1], slice(5, 7)
            elif name in sick_files:
                task, columns = "SICK-R/" + sick_files[name], slice(1, 3)
            else:
                continue

            with tar.extractfile(member) as f:
                lines = f.read().decode("utf-8-sig").splitlines()
            if match:
                with tar.extractfile(member.name.replace("STS.input.", "STS.gs.")) as gold:
                    scores = gold.read().splitlines()
                if len(scores) != len(lines):
                    raise ValueError(f"Mismatched SentEval pairs and labels in {name}")
                lines = [line for line, score in zip(lines, scores) if score.strip()]
            if name in sick_files:
                lines = lines[1:]
            for line in lines:
                by_task[task].add(pair_key(*line.split("\t")[columns]))
    if not all(by_task.values()):
        raise ValueError(f"Incomplete SentEval archive; missing {[k for k, v in by_task.items() if not v]}")
    return by_task


def describe(values):
    p25, median, p75 = statistics.quantiles(values, n=4, method="inclusive")
    return dict(min=min(values), p25=p25, median=median, p75=p75, max=max(values),
                mean=statistics.mean(values), stdev=statistics.pstdev(values))


def audit(pairs, benchmarks):
    keys = [pair_key(left, right) for left, right, _ in pairs]
    counts = Counter(keys)
    overlap = set().union(*benchmarks.values())
    test_overlap = set().union(*(benchmarks[task] for task in TEST_TASKS))
    scores = [score for _, _, score in pairs]
    return dict(rows=len(pairs), scores=describe(scores), distinct_scores=len(set(scores)),
                sentence_lengths={f"sentence{i + 1}_{unit}": describe([measure(row[i]) for row in pairs])
                                  for i in range(2)
                                  for unit, measure in (("chars", len), ("words", lambda s: len(s.split())))},
                duplicate_rows=len(keys) - len(counts), duplicate_pair_groups=sum(n > 1 for n in counts.values()),
                overlap_rows=sum(key in overlap for key in keys),
                overlap_test_rows=sum(key in test_overlap for key in keys),
                overlap_by_task={task: sum(key in ref for key in keys) for task, ref in benchmarks.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--senteval_archive", type=Path, help="Local SentEval tar for offline audit")
    args = parser.parse_args()
    archive = args.senteval_archive or pinned_file(SENTEVAL_REPO, SENTEVAL_REVISION, "senteval.tar")
    benchmarks = benchmark_pairs(archive)
    reports = []
    for name in DATASETS:
        pairs, info = load_pairs(name)
        reports.append({**info, **audit(pairs, benchmarks)})
    print(json.dumps(dict(benchmark_archive=str(archive) if args.senteval_archive else SENTEVAL_REPO,
                          benchmark_revision=None if args.senteval_archive else SENTEVAL_REVISION,
                          pair_normalization="Unicode NFKC, casefold, whitespace, unordered pairs",
                          benchmark_pairs={task: len(keys) for task, keys in benchmarks.items()},
                          datasets=reports), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
