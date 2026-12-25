"""Check the tracked release tree and, on request, reachable Git history."""

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIRS = {"data", "corpus", "index_store", "results", "backups", ".venv", "__pycache__"}
FORBIDDEN_FILES = {
    ".streamlit/secrets.toml",
}
WEIGHTS = {".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".onnx", ".bin", ".joblib", ".pkl"}
PATTERNS = {
    "possible credential": re.compile(
        rb"gsk_[A-Za-z0-9]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{30,}|gh[pousr]_[A-Za-z0-9]{30,}"
        rb"|github_pat_[A-Za-z0-9_]{40,}|AIza[A-Za-z0-9_-]{35}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    ),
    "personal home directory": re.compile(rb"(?:/(?:Users|home)/|[A-Z]:\\Users\\)[\w.-]+[/\\]"),
}


def forbidden(name):
    path = Path(name.lower())
    return (
        bool(set(path.parts[:-1]) & FORBIDDEN_DIRS)
        or name in FORBIDDEN_FILES
        or path.name in {".ds_store", "secrets.toml"}
        or (path.name.startswith(".env") and name != ".env.example")
        or path.suffix in WEIGHTS
        or bool(re.search(r"\.(?:sqlite3?|db)(?:-(?:shm|wal|journal))?$", path.name))
    )


def inspect_content(data, location):
    # Do not echo matched text or credentials in CI output.
    for reason, pattern in PATTERNS.items():
        if pattern.search(data):
            yield f"{location}: {reason}"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def inspect_history():
    if git("rev-parse", "--is-shallow-repository").strip() == b"true":
        raise SystemExit("Fetch full history before running --history.")
    objects = git("rev-list", "--objects", "--no-object-names", "HEAD", "--tags").splitlines()
    failures = []
    # Read one object at a time, including deleted files and commit/tag messages.
    with subprocess.Popen(
        ["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for oid in objects:
            proc.stdin.write(oid + b"\n")
            proc.stdin.flush()
            _, kind, size = proc.stdout.readline().split()
            data = proc.stdout.read(int(size))
            if len(data) != int(size) or proc.stdout.read(1) != b"\n":
                raise RuntimeError("Incomplete Git object")
            failures.extend(inspect_content(data, f"{kind.decode()} {oid[:12].decode()}"))
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("Could not inspect Git history.")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        action="store_true",
        help="Also scan content reachable from HEAD and local tags.",
    )
    args = parser.parse_args()
    names = [n for n in git("ls-files", "-z").decode().split("\0") if n]
    failures = []
    for name in names:
        path = ROOT / name
        if forbidden(name):
            failures.append(f"Private or legacy artifact tracked: {name}")
        elif path.is_symlink() or not path.is_file():
            failures.append(f"Missing or non-regular tracked file: {name}")
        else:
            failures.extend(inspect_content(path.read_bytes(), name))
    if args.history:
        failures.extend(inspect_history())
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Release-tree checks passed for {len(names)} tracked files.")
    if args.history:
        print("Content checks passed for HEAD history and local tags.")


if __name__ == "__main__":
    main()
