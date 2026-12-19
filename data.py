"""Download the official SciFact archive and load its BEIR test split."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile


def download_dataset(root, config):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "scifact.zip"
    if not archive.exists():
        temporary = root / "scifact.zip.part"
        print("Downloading SciFact...")
        try:
            with urllib.request.urlopen(config["dataset_url"], timeout=120) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    checksum = hashlib.md5(archive.read_bytes()).hexdigest()
    if checksum != config["dataset_md5"]:
        raise ValueError(f"Archive checksum mismatch: {archive}. Delete it and retry.")
    dataset = root / "scifact"
    # Extract only the expected files, not arbitrary paths from the archive.
    with zipfile.ZipFile(archive) as source:
        for name in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv"):
            target = dataset / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(f"scifact/{name}") as inp, target.open("wb") as out:
                shutil.copyfileobj(inp, out)
    return dataset


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_dataset(path, config):
    path = Path(path)
    documents = {}
    for row in read_jsonl(path / "corpus.jsonl"):
        key = str(row["_id"])
        if key in documents:
            raise ValueError(f"Duplicate document: {key}")
        documents[key] = (row.get("title", "") + " " + row["text"]).strip()
    queries = {}
    for row in read_jsonl(path / "queries.jsonl"):
        key = str(row["_id"])
        if key in queries:
            raise ValueError(f"Duplicate query: {key}")
        queries[key] = row["text"]
    qrels = {}
    with (path / "qrels" / f'{config["split"]}.tsv').open(
        encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            query, doc = row["query-id"], row["corpus-id"]
            relevance = int(row["score"])
            if query not in queries or doc not in documents:
                raise ValueError(f"Unknown qrel ID: {query}, {doc}")
            if relevance > 0:
                qrels.setdefault(query, {})[doc] = relevance
    # BEIR queries.jsonl may include both train and test. Qrels defines the split.
    queries = {key: queries[key] for key in sorted(qrels)}
    documents = dict(sorted(documents.items()))
    if len(documents) != config["expected_documents"]:
        raise ValueError(f"Unexpected corpus size: {len(documents)}")
    if len(queries) != config["expected_queries"]:
        raise ValueError(f"Unexpected test query count: {len(queries)}")
    return documents, queries, qrels
