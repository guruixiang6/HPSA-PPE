"""Write experiment records and hash frozen sample sequences."""

import hashlib
import json
import random
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def store(path, doc):
    path = Path(path)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes((json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    partial.replace(path)


def inner(source, target):
    compact = json.dumps({"source": source, "target": target}, separators=(",", ":")).encode()
    return hashlib.sha256(compact).hexdigest()
