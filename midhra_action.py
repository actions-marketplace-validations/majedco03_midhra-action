"""Find functions in a pull request that duplicate code already in the repo.

Every function in the repo is parsed with Midhra's tree-sitter scanner. The
functions the pull request adds or changes are compared with all of them, in
two ways:

* identical bodies (names, comments and formatting aside), by hash;
* similar code, by cosine similarity of code embeddings from a small local
  model, run on the CPU with fastembed. No LLM and no API key.

The result is one pull request comment, edited in place on every push, and the
same table in the job summary. Nothing in the repo is changed.
"""

from __future__ import annotations

import argparse
import difflib
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

MARKER = "<!-- midhra-action -->"
MIDHRA_URL = "https://github.com/majedco03/Midhra"
DEFAULT_MODEL = "jinaai/jina-embeddings-v2-base-code"
# Long functions are cut before embedding: the start of a function says most
# about what it does, and attention cost grows with the square of the length.
MAX_EMBED_CHARS = 4000

DEFAULT_TEST_PATTERNS = (
    "test_*.py", "*_test.py", "tests/*", "*/tests/*", "test/*", "*/test/*",
    "*_test.go", "*.test.*", "*.spec.*", "__tests__/*", "*/__tests__/*",
    "*Test.java", "*Tests.java", "*Test.kt", "*Tests.cs", "*_spec.rb", "spec/*", "*/spec/*",
)

Embedder = Callable[[Sequence[str]], np.ndarray]


# -- changed lines ---------------------------------------------------------


def changed_lines(diff: str) -> dict[str, set[int]]:
    """New-side line numbers touched by a unified diff made with -U0.

    A pure deletion marks the lines on either side of it, so a function that
    only lost lines still counts as changed.
    """
    out: dict[str, set[int]] = {}
    path: str | None = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            path = None if target == "/dev/null" else target[2:] if target.startswith("b/") else target
            if path is not None:
                out.setdefault(path, set())
        elif line.startswith("@@") and path is not None:
            m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
            if not m:
                continue
            start, count = int(m.group(1)), int(m.group(2) or "1")
            if count == 0:
                out[path].update({start, start + 1})
            else:
                out[path].update(range(start, start + count))
    return out


def git_diff(base: str, root: Path) -> str:
    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)

    if run("cat-file", "-e", f"{base}^{{commit}}").returncode != 0:
        run("fetch", "--no-tags", "--depth=1", "origin", base)
    res = run("diff", "-U0", "--no-color", "-M", base, "HEAD")
    if res.returncode != 0:
        raise RuntimeError(f"git diff against {base} failed: {res.stderr.strip()}")
    return res.stdout


# -- functions -------------------------------------------------------------


@dataclass
class Fn:
    id: str
    name: str
    qualified_name: str
    kind: str
    language: str
    path: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    code: str
    body_hash: str
    trivial: bool = False
    changed: bool = False
    signature: str = ""
    parent: str | None = None
    nested: bool = False

    @property
    def loc(self) -> int:
        return self.end_line - self.start_line + 1

    @property
    def key(self) -> str:
        return f"{self.path}::{self.qualified_name}"


def scan(root: Path, exclude: Sequence[str]) -> list[Fn]:
    from midhra.scanner import Scanner

    result = Scanner(root, exclude=exclude).scan()
    return [
        Fn(
            id=r.id, name=r.name, qualified_name=r.qualified_name, kind=r.kind,
            language=r.language, path=r.path, start_line=r.start_line, end_line=r.end_line,
            start_byte=r.start_byte, end_byte=r.end_byte, code=r.code, body_hash=r.body_hash,
            trivial=bool(r.extra.get("trivial")) or is_stub(r.code, r.signature),
            signature=r.signature, parent=r.parent,
        )
        for r in result.records
    ]


# Statements that make a body a placeholder: an abstract method, an interface
# default or a TODO. Pairing a real function with one of these is noise.
_STUB_STATEMENT = re.compile(
    r"""^(?:
        pass | \.\.\. | return(?:\s+(?:None|null|nil|undefined))?
      | raise\s+NotImplementedError\b(?:\((?:[^()]|\([^()]*\))*\))?
      | throw\s+(?:new\s+)?\w*(?:NotImplemented|Unsupported)\w*\b(?:\((?:[^()]|\([^()]*\))*\))?
      | (?:unimplemented|todo)!\([^()]*\) | panic\("(?:not implemented|unimplemented|todo)[^"]*"\)
    )\s*;?\s*""",
    re.VERBOSE | re.IGNORECASE,
)
_COMMENTS = re.compile(r"/\*.*?\*/|(?:#|//)[^\n]*", re.DOTALL)
_STRING = re.compile(r'^(?:[rbuRBU]{0,2})(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\')\s*;?')


def is_stub(code: str, signature: str) -> bool:
    """True for a body that only holds a docstring, pass, ``...`` or a
    not-implemented error."""
    body = code[len(signature):] if signature and code.startswith(signature) else code
    body = body.strip().lstrip(":").strip()
    if body.startswith("{") and body.endswith("}"):
        body = body[1:-1]
    body = _COMMENTS.sub("", body).strip()
    body = _STRING.sub("", body, count=1).strip()  # docstring
    while body:
        m = _STUB_STATEMENT.match(body)
        if not m or not m.group(0):
            return False
        body = body[m.end():].strip()
    return True


def mark_nested(fns: Sequence[Fn]) -> None:
    """Flag functions defined inside another function. Their bodies are also
    part of the enclosing function, so they pair with look-alikes of it, and a
    closure cannot be merged on its own anyway."""
    by_path: dict[str, list[Fn]] = {}
    for f in fns:
        by_path.setdefault(f.path, []).append(f)
    for group in by_path.values():
        group.sort(key=lambda f: (f.start_byte, -f.end_byte))
        open_: list[Fn] = []
        for f in group:
            while open_ and open_[-1].end_byte <= f.start_byte:
                open_.pop()
            f.nested = bool(open_)
            open_.append(f)


def language_group(language: str) -> str:
    try:
        from midhra.languages import language_group as group
    except ImportError:  # tests without Midhra installed
        return language
    return group(language)


def comparable(a: Fn, b: Fn, min_lines: int) -> bool:
    if a.id == b.id or language_group(a.language) != language_group(b.language):
        return False
    if "constructor" in (a.kind, b.kind) or a.trivial or b.trivial or a.nested or b.nested:
        return False
    if a.loc < min_lines or b.loc < min_lines:
        return False
    if a.path == b.path and (
        a.start_byte <= b.start_byte < a.end_byte or b.start_byte <= a.start_byte < b.end_byte
    ):
        return False  # one is nested in the other
    return True


# Same-named methods of different classes are usually overrides of one
# interface: they look alike by design and cannot be merged. They need this much
# more similarity than the threshold before they are reported.
OVERRIDE_MARGIN = 0.04


_TOKEN = re.compile(r"\w+|[^\w\s]")


def _body_tokens(f: Fn) -> list[str]:
    body = f.code[len(f.signature):] if f.signature and f.code.startswith(f.signature) else f.code
    return _TOKEN.findall(_COMMENTS.sub("", body))


def near_copy(a: Fn, b: Fn) -> bool:
    """Bodies that differ in only a few tokens, such as a class name: a copy
    that was pasted and lightly edited, not a separate implementation."""
    ta, tb = _body_tokens(a), _body_tokens(b)
    if not ta or not tb:
        return False
    matcher = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    changed = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in matcher.get_opcodes() if op != "equal")
    return changed <= max(2, len(max(ta, tb, key=len)) // 20)


def needs_override_margin(a: Fn, b: Fn) -> bool:
    return (
        a.name == b.name and a.kind == "method" and b.kind == "method"
        and a.parent != b.parent and not near_copy(a, b)
    )


def mark_changed(fns: Iterable[Fn], lines: dict[str, set[int]]) -> None:
    for f in fns:
        touched = lines.get(f.path)
        f.changed = bool(touched) and any(f.start_line <= n <= f.end_line for n in touched)


def load_ignore(root: Path) -> tuple[set[str], set[frozenset[str]]]:
    """``.midhra-ignore``: one ``path::name`` per line hides a function, two on
    one line (separated by spaces) hide that pair. ``#`` starts a comment."""
    single: set[str] = set()
    pairs: set[frozenset[str]] = set()
    path = root / ".midhra-ignore"
    if not path.is_file():
        return single, pairs
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.split("#", 1)[0].split()
        if len(parts) == 1:
            single.add(parts[0])
        elif len(parts) == 2:
            pairs.add(frozenset(parts))
    return single, pairs


# -- embeddings ------------------------------------------------------------


def fastembed_embedder(model: str, cache_dir: str | None) -> Embedder:
    from fastembed import TextEmbedding

    engine = TextEmbedding(model_name=model, cache_dir=cache_dir, threads=os.cpu_count())

    def embed(texts: Sequence[str]) -> np.ndarray:
        return np.asarray(list(engine.embed(list(texts), batch_size=16)), dtype=np.float32)

    return embed


def embed_key(model: str, code: str) -> str:
    return hashlib.sha256(f"{model}\0{code[:MAX_EMBED_CHARS]}".encode()).hexdigest()


class EmbeddingCache:
    """Vectors by hash of model and code, saved as one .npz file.

    Kept between runs with actions/cache, so a pull request only embeds the
    functions that are not already cached from the default branch.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.vectors: dict[str, np.ndarray] = {}
        if path is not None and path.is_file():
            try:
                with np.load(path) as data:
                    for k, v in zip(data["keys"], data["vectors"]):
                        self.vectors[str(k)] = v.astype(np.float32)
            except Exception as exc:  # a broken cache only costs time
                print(f"::warning::Ignoring unreadable embedding cache: {exc}")

    def save(self, keep: Iterable[str]) -> None:
        if self.path is None:
            return
        keys = [k for k in dict.fromkeys(keep) if k in self.vectors]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        vectors = np.stack([self.vectors[k] for k in keys]) if keys else np.zeros((0, 1))
        np.savez(self.path, keys=np.array(keys), vectors=vectors.astype(np.float16))


def embed_all(fns: Sequence[Fn], model: str, embedder: Embedder, cache: EmbeddingCache) -> np.ndarray:
    keys = [embed_key(model, f.code) for f in fns]
    missing = list(dict.fromkeys(k for k in keys if k not in cache.vectors))
    if missing:
        text = {k: f.code[:MAX_EMBED_CHARS] for k, f in zip(keys, fns)}
        print(f"Embedding {len(missing)} functions ({len(fns) - len(missing)} cached)", flush=True)
        for start in range(0, len(missing), 256):
            chunk = missing[start : start + 256]
            for k, v in zip(chunk, embedder([text[k] for k in chunk])):
                cache.vectors[k] = np.asarray(v, dtype=np.float32)
    else:
        print(f"All {len(fns)} function embeddings were cached", flush=True)
    matrix = np.stack([cache.vectors[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


# -- pairs -----------------------------------------------------------------


@dataclass
class Pair:
    new: Fn
    old: Fn
    similarity: float
    identical: bool


def find_pairs(
    fns: Sequence[Fn],
    vectors: np.ndarray | None,
    *,
    threshold: float,
    min_lines: int,
    only_changed: bool = True,
    ignore: tuple[set[str], set[frozenset[str]]] = (set(), set()),
) -> list[Pair]:
    """Pairs with a new or changed function on one side and any function in the
    repo on the other, most similar first. With ``only_changed`` false, every
    function counts as new (a full report of the repo)."""
    single, ignored_pairs = ignore
    queries = [i for i, f in enumerate(fns) if (f.changed or not only_changed) and f.key not in single]
    best: dict[frozenset[str], Pair] = {}

    def offer(i: int, j: int, sim: float, identical: bool) -> None:
        a, b = fns[i], fns[j]
        if b.key in single or not comparable(a, b, min_lines):
            return
        key = frozenset((a.id, b.id))
        if frozenset((a.key, b.key)) in ignored_pairs:
            return
        # Show the PR's function first; when both are new, keep a stable order.
        new, old = (a, b) if a.changed or not b.changed else (b, a)
        if new.changed and old.changed and (old.path, old.start_line) < (new.path, new.start_line):
            new, old = old, new
        if key not in best or best[key].similarity < sim:
            best[key] = Pair(new, old, round(float(sim), 4), identical)

    by_hash: dict[str, list[int]] = {}
    for i, f in enumerate(fns):
        if f.body_hash:
            by_hash.setdefault(f.body_hash, []).append(i)
    for i in queries:
        for j in by_hash.get(fns[i].body_hash, ()):
            offer(i, j, 1.0, True)

    if vectors is not None and len(queries):
        for start in range(0, len(queries), 512):
            chunk = queries[start : start + 512]
            sims = vectors[chunk] @ vectors.T
            for row, i in enumerate(chunk):
                for j in np.nonzero(sims[row] >= threshold)[0]:
                    sim = float(sims[row, j])
                    if fns[j].body_hash == fns[i].body_hash and fns[i].body_hash:
                        continue  # already reported as identical
                    if sim < threshold + OVERRIDE_MARGIN and needs_override_margin(fns[i], fns[j]):
                        continue
                    offer(i, int(j), sim, False)

    return sorted(best.values(), key=lambda p: (-p.identical, -p.similarity, p.new.path, p.new.start_line))


# -- report ----------------------------------------------------------------


def link(repo: str, sha: str, f: Fn) -> str:
    return f"https://github.com/{repo}/blob/{sha}/{f.path}#L{f.start_line}-L{f.end_line}"


def cell(f: Fn, repo: str | None, sha: str | None) -> str:
    name = f"`{f.qualified_name}`"
    where = f"`{f.path}:{f.start_line}`"
    if repo and sha:
        name = f"[{name}]({link(repo, sha, f)})"
    return f"{name} in {where}"


def render(
    pairs: Sequence[Pair],
    *,
    max_pairs: int,
    repo: str | None = None,
    head_sha: str | None = None,
    base_sha: str | None = None,
    changed_paths: set[str] = frozenset(),
    full_report: bool = False,
) -> str:
    def sha_for(f: Fn) -> str | None:
        return head_sha if (f.changed or f.path in changed_paths or not base_sha) else base_sha

    lines = [MARKER]
    if not pairs:
        lines += [
            "### Midhra: no likely duplicate functions",
            "",
            "No new or changed function in this pull request looks like code already in the repo."
            if not full_report else "No likely duplicate functions found.",
        ]
    else:
        n = len(pairs)
        noun = "function" if n == 1 else "functions"
        lines += [
            f"### Midhra: {n} possible duplicate {noun}",
            "",
            "These functions look like code that already exists in the repo."
            if full_report else
            "This pull request adds or changes functions that look like code already in the repo.",
            "",
            "| New or changed | Looks like | Match |" if not full_report else "| Function | Looks like | Match |",
            "| --- | --- | --- |",
        ]
        for p in pairs[:max_pairs]:
            match = "identical" if p.identical else f"{p.similarity:.0%} similar"
            lines.append(f"| {cell(p.new, repo, sha_for(p.new))} | {cell(p.old, repo, sha_for(p.old))} | {match} |")
        if n > max_pairs:
            lines += ["", f"And {n - max_pairs} more. Raise `max-pairs` to see them."]
    lines += [
        "",
        f"<sub>Found by [Midhra]({MIDHRA_URL}) by comparing code embeddings, with no API calls. "
        "To merge duplicates with your tests checking every change, run "
        "`pip install midhra && midhra run`. To hide a pair, add both "
        "`path::name` entries on one line of `.midhra-ignore`.</sub>",
    ]
    return "\n".join(lines) + "\n"


# -- GitHub ----------------------------------------------------------------


def github(method: str, url: str, token: str, body: dict | None = None) -> object:
    req = urllib.request.Request(
        url,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "midhra-action",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    return json.loads(data) if data else None


def upsert_comment(api: str, repo: str, number: int, token: str, body: str, has_pairs: bool) -> None:
    existing = None
    page = 1
    while existing is None:
        got = github("GET", f"{api}/repos/{repo}/issues/{number}/comments?per_page=100&page={page}", token)
        if not got:
            break
        existing = next((c for c in got if MARKER in (c.get("body") or "")), None)
        page += 1
    if existing is not None:
        github("PATCH", f"{api}/repos/{repo}/issues/comments/{existing['id']}", token, {"body": body})
        print(f"Updated comment {existing['html_url']}")
    elif has_pairs:
        made = github("POST", f"{api}/repos/{repo}/issues/{number}/comments", token, {"body": body})
        print(f"Posted comment {made['html_url']}")
    else:
        print("No duplicates and no earlier comment: nothing to post")


def write_output(name: str, value: str) -> None:
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


# -- main ------------------------------------------------------------------


def split_globs(value: str) -> list[str]:
    return [g.strip() for g in re.split(r"[\n,]", value or "") if g.strip()]


def truthy(value: str) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def main(argv: Sequence[str] | None = None, embedder: Embedder | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--base", default=os.environ.get("MIDHRA_BASE_SHA", ""), help="compare against this commit; empty = full report")
    ap.add_argument("--threshold", type=float, default=float(os.environ.get("INPUT_THRESHOLD") or 0.94))
    ap.add_argument("--max-pairs", type=int, default=int(os.environ.get("INPUT_MAX_PAIRS") or 10))
    ap.add_argument("--min-lines", type=int, default=int(os.environ.get("INPUT_MIN_LINES") or 3))
    ap.add_argument("--paths", default=os.environ.get("INPUT_PATHS", ""))
    ap.add_argument("--exclude", default=os.environ.get("INPUT_EXCLUDE", ""))
    ap.add_argument("--include-tests", default=os.environ.get("INPUT_INCLUDE_TESTS", "false"))
    ap.add_argument("--model", default=os.environ.get("INPUT_MODEL") or DEFAULT_MODEL)
    ap.add_argument("--model-cache", default=os.environ.get("MIDHRA_MODEL_CACHE"))
    ap.add_argument("--embedding-cache", default=os.environ.get("MIDHRA_EMBEDDING_CACHE"))
    ap.add_argument("--no-embeddings", action="store_true", help="identical bodies only")
    ap.add_argument("--comment", default=os.environ.get("INPUT_COMMENT", "true"))
    ap.add_argument("--fail-on-duplicates", default=os.environ.get("INPUT_FAIL_ON_DUPLICATES", "false"))
    ap.add_argument("--json", help="also write the pairs to this file")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    exclude = split_globs(args.exclude)
    if not truthy(args.include_tests):
        exclude += DEFAULT_TEST_PATTERNS
    fns = scan(root, exclude)
    only = split_globs(args.paths)
    if only:
        fns = [f for f in fns if any(fnmatch.fnmatch(f.path, g) for g in only)]
    print(f"Found {len(fns)} functions", flush=True)

    full_report = not args.base
    lines: dict[str, set[int]] = {}
    if not full_report:
        lines = changed_lines(git_diff(args.base, root))
        mark_changed(fns, lines)
        print(f"{sum(f.changed for f in fns)} of them are new or changed in this pull request", flush=True)

    mark_nested(fns)
    candidates = [
        f for f in fns
        if not f.trivial and not f.nested and f.kind != "constructor" and f.loc >= args.min_lines
    ]
    vectors = None
    if not args.no_embeddings and (full_report or any(f.changed for f in candidates)):
        cache = EmbeddingCache(Path(args.embedding_cache) if args.embedding_cache else None)
        if embedder is None:
            embedder = fastembed_embedder(args.model, args.model_cache)
        vectors = embed_all(candidates, args.model, embedder, cache)
        cache.save(embed_key(args.model, f.code) for f in candidates)

    pairs = find_pairs(
        candidates, vectors, threshold=args.threshold, min_lines=args.min_lines,
        only_changed=not full_report, ignore=load_ignore(root),
    )
    print(f"{len(pairs)} likely duplicate pairs", flush=True)

    event = {}
    if os.environ.get("GITHUB_EVENT_PATH") and Path(os.environ["GITHUB_EVENT_PATH"]).is_file():
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    pr = event.get("pull_request") or {}
    repo = os.environ.get("GITHUB_REPOSITORY")
    head_sha = (pr.get("head") or {}).get("sha") or os.environ.get("GITHUB_SHA")
    body = render(
        pairs, max_pairs=args.max_pairs, repo=repo, head_sha=head_sha,
        base_sha=args.base or None, changed_paths=set(lines), full_report=full_report,
    )
    print(body)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(body.replace(MARKER + "\n", ""))
    if args.json:
        Path(args.json).write_text(json.dumps([
            {
                "new": p.new.key, "old": p.old.key,
                "new_lines": [p.new.start_line, p.new.end_line],
                "old_lines": [p.old.start_line, p.old.end_line],
                "similarity": p.similarity, "identical": p.identical,
            }
            for p in pairs
        ], indent=2))
    write_output("duplicates", str(len(pairs)))

    token = os.environ.get("GITHUB_TOKEN")
    if pr and truthy(args.comment) and token and repo:
        api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
        try:
            upsert_comment(api, repo, int(pr["number"]), token, body, bool(pairs))
        except urllib.error.HTTPError as exc:
            # Pull requests from forks get a read-only token: the job summary still has the table.
            print(f"::warning::Could not comment on the pull request ({exc.code}). "
                  "The results are in the job summary.")

    if pairs and truthy(args.fail_on_duplicates):
        print(f"::error::{len(pairs)} likely duplicate functions")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
