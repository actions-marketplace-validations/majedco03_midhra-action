import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import midhra_action as ma  # noqa: E402


def bag_of_words(texts):
    """A stand-in for the model: similar token sets give similar vectors."""
    out = []
    for t in texts:
        v = np.zeros(256, np.float32)
        for tok in t.replace("(", " ").replace(")", " ").replace(":", " ").split():
            v[hash(tok) % 256] += 1
        out.append(v)
    return np.stack(out)


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "t@example.com")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "pricing.py").write_text(
        "def total_price(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item.price * item.qty\n"
        "    return total\n"
        "\n\n"
        "def greet(name):\n"
        "    message = 'hello ' + name\n"
        "    print(message)\n"
        "    return message\n"
    )
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "base")
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    (tmp_path / "cart.py").write_text(
        "def cart_sum(products):\n"
        "    # same thing, other names\n"
        "    total = 0\n"
        "    for item in products:\n"
        "        total += item.price * item.qty\n"
        "    return total\n"
        "\n\n"
        "def order_total(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item.price * item.qty\n"
        "    return total\n"
        "\n\n"
        "def parse_date(text):\n"
        "    year, month, day = text.split('-')\n"
        "    return int(year), int(month), int(day)\n"
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_cart.py").write_text(
        "def helper(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item.price * item.qty\n"
        "    return total\n"
    )
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "pr")
    return tmp_path, base


def test_changed_lines_parses_additions_and_deletions():
    diff = (
        "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
        "@@ -3,0 +4,2 @@\n+a\n+b\n@@ -10,2 +12,0 @@\n-c\n-d\n"
        "diff --git a/gone.py b/gone.py\n--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
    )
    assert ma.changed_lines(diff) == {"x.py": {4, 5, 12, 13}}


def test_pull_request_pairs(repo, tmp_path_factory):
    root, base = repo
    out = tmp_path_factory.mktemp("out") / "pairs.json"
    cache = tmp_path_factory.mktemp("cache") / "emb.npz"
    code = ma.main(
        ["--root", str(root), "--base", base, "--threshold", "0.9", "--json", str(out),
         "--embedding-cache", str(cache), "--comment", "false"],
        embedder=bag_of_words,
    )
    assert code == 0
    pairs = json.loads(out.read_text())
    keys = {(p["new"], p["old"]) for p in pairs}
    # The PR's functions match the old one and each other; identical bodies are exact.
    assert ("cart.py::order_total", "pricing.py::total_price") in keys
    assert any(p["identical"] for p in pairs)
    # Tests are skipped by default, unrelated functions are not reported,
    # and an old function is never on the "new" side.
    flat = {k for pair in keys for k in pair}
    assert "tests/test_cart.py::helper" not in flat
    assert "cart.py::parse_date" not in flat
    assert all(not p["new"].startswith("pricing.py") for p in pairs)
    assert cache.is_file()


def test_cache_is_reused(repo, tmp_path_factory):
    root, base = repo
    cache = tmp_path_factory.mktemp("cache") / "emb.npz"
    args = ["--root", str(root), "--base", base, "--embedding-cache", str(cache), "--comment", "false"]
    ma.main(args, embedder=bag_of_words)

    def boom(texts):
        raise AssertionError("should have come from the cache")

    assert ma.main(args, embedder=boom) == 0


def test_ignore_file_hides_pair(repo, tmp_path_factory):
    root, base = repo
    (root / ".midhra-ignore").write_text(
        "cart.py::order_total pricing.py::total_price  # same on purpose\ncart.py::cart_sum\n"
    )
    out = tmp_path_factory.mktemp("out") / "pairs.json"
    ma.main(["--root", str(root), "--base", base, "--json", str(out), "--comment", "false"],
            embedder=bag_of_words)
    pairs = {(p["new"], p["old"]) for p in json.loads(out.read_text())}
    assert ("cart.py::order_total", "pricing.py::total_price") not in pairs
    assert not any("cart_sum" in k for pair in pairs for k in pair)


def test_fail_on_duplicates(repo):
    root, base = repo
    code = ma.main(["--root", str(root), "--base", base, "--fail-on-duplicates", "true",
                    "--comment", "false"], embedder=bag_of_words)
    assert code == 1


def test_render_links_and_footer():
    f = ma.Fn("1", "a", "a", "function", "python", "x.py", 3, 9, 0, 10, "", "h", changed=True)
    g = ma.Fn("2", "b", "B.b", "method", "python", "y.py", 1, 5, 0, 10, "", "h")
    body = ma.render([ma.Pair(f, g, 0.95, False)], max_pairs=10, repo="o/r",
                     head_sha="HEAD1", base_sha="BASE1", changed_paths={"x.py"})
    assert body.startswith(ma.MARKER)
    assert "https://github.com/o/r/blob/HEAD1/x.py#L3-L9" in body
    assert "https://github.com/o/r/blob/BASE1/y.py#L1-L5" in body
    assert "95% similar" in body
    assert ma.MIDHRA_URL in body


def test_render_caps_pairs():
    f = ma.Fn("1", "a", "a", "function", "python", "x.py", 1, 5, 0, 10, "", "h", changed=True)
    body = ma.render([ma.Pair(f, f, 1.0, True)] * 4, max_pairs=2)
    assert "And 2 more" in body


def test_is_stub():
    assert ma.is_stub('def get(self, key):\n    """Fetch."""\n    raise NotImplementedError(\n        "subclasses must"\n    )', "def get(self, key):")
    assert ma.is_stub("void run() {\n  throw new UnsupportedOperationException();\n}", "void run()")
    assert not ma.is_stub("def f(x):\n    return x + 1", "def f(x):")


def fn(id, name, parent, start, end, path="a.py", kind="method"):
    return ma.Fn(id, name, f"{parent}.{name}" if parent else name, kind, "python", path,
                 1, 10, start, end, "", id, parent=parent)


def test_nested_functions_are_marked():
    outer, inner, other = fn("1", "f", None, 0, 100, kind="function"), fn("2", "g", "f", 10, 50, kind="function"), fn("3", "h", None, 120, 200, kind="function")
    ma.mark_nested([outer, inner, other])
    assert (outer.nested, inner.nested, other.nested) == (False, True, False)


def test_overrides_need_a_higher_bar():
    a, b = fn("1", "get", "RedisCache", 0, 10), fn("2", "get", "FileCache", 0, 10, path="b.py")
    a.changed = True
    vectors = np.array([[1.0, 0.0], [0.95, (1 - 0.95**2) ** 0.5]], np.float32)
    assert ma.find_pairs([a, b], vectors, threshold=0.94, min_lines=1) == []
    b.name = "fetch"
    assert len(ma.find_pairs([a, b], vectors, threshold=0.94, min_lines=1)) == 1


def test_pasted_override_keeps_the_normal_threshold():
    def method(id, cls, child):
        code = (f"def _tuple_from_ptr(cls, ptr):\n"
                f"    return tuple({child}._tuple_from_ptr(capi.get_geomn(ptr, i)) for i in range(capi.get_num_geoms(ptr)))")
        f = fn(id, "_tuple_from_ptr", cls, 0, 10, path=f"{id}.py")
        f.code, f.signature = code, "def _tuple_from_ptr(cls, ptr):"
        return f
    a, b = method("1", "MultiPoint", "Point"), method("2", "MultiLineString", "LineString")
    assert ma.near_copy(a, b) and not ma.needs_override_margin(a, b)
    c = fn("3", "_tuple_from_ptr", "GeometryCollection", 0, 10, path="c.py")
    c.signature = "def _tuple_from_ptr(cls, ptr):"
    c.code = c.signature + "\n    geoms = []\n    for i in range(capi.get_num_geoms(ptr)):\n        g = capi.get_geomn(ptr, i)\n        geoms.append(GEOS_CLASSES[capi.geos_typeid(g)]._tuple_from_ptr(g))\n    return tuple(geoms)"
    assert ma.needs_override_margin(a, c)
