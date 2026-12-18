# Midhra Duplicate Check

**Catch duplicate functions in pull requests before they land.** Free, runs on the GitHub runner, no API key.

AI coding tools write the same helper again instead of finding the one you already have. This Action looks at every function a pull request adds or changes, compares it with every function in your repo, and leaves one comment listing the likely duplicates, with links to both.

```
### Midhra: 2 possible duplicate functions

| New or changed                        | Looks like                                  | Match       |
| ------------------------------------- | ------------------------------------------- | ----------- |
| `order_total` in `shop/cart.py:12`    | `total_price` in `shop/pricing.py:4`        | identical   |
| `format_user` in `api/views.py:88`    | `User.display_name` in `models/user.py:31`  | 94% similar |
```

It only reports. It never changes your code and, unless you ask it to, never fails the build. To merge the duplicates it finds, with your tests checking every change, use [Midhra](https://github.com/majedco03/Midhra) itself.

## Usage

```yaml
# .github/workflows/duplicates.yml
name: Duplicate functions
on:
  pull_request:
  push:
    branches: [main]   # keeps the embedding cache warm, so pull requests run fast

permissions:
  contents: read
  pull-requests: write

jobs:
  midhra:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: majedco03/midhra-action@v1
```

On a pull request it comments. On a push to main it writes a report of the whole repo to the job summary and saves the embeddings, so the next pull request only embeds the functions it touches.

## How it works

1. **Scan.** Midhra's tree-sitter scanner finds every function in the repo, in 15 languages: Python, JavaScript, TypeScript, TSX, Java, Go, Rust, C, C++, C#, Ruby, PHP, Kotlin, Swift and Scala.
2. **Pick the pull request's functions.** Any function whose lines the pull request adds or changes.
3. **Exact copies.** Bodies are compared with comments, whitespace and formatting removed. Equal bodies are reported as identical.
4. **Similar code.** Each function's code is embedded with [jina-embeddings-v2-base-code](https://huggingface.co/jinaai/jina-embeddings-v2-base-code), a small open model trained on code, run on the CPU with [fastembed](https://github.com/qdrant/fastembed). Pairs at or above the similarity threshold are reported.
5. **Comment.** One comment per pull request, edited in place on each push. The same table goes to the job summary.

Skipped: tests (unless `include-tests`), functions shorter than 3 lines, stubs and abstract methods, constructors, nested functions, and functions in languages that cannot call each other.

## Inputs

| Input | Default | What it does |
| --- | --- | --- |
| `threshold` | `0.94` | Similarity, 0 to 1, at or above which two functions are reported. Lower finds more, with more false alarms. |
| `max-pairs` | `10` | Most pairs listed in the comment. |
| `min-lines` | `3` | Skip functions shorter than this. |
| `paths` | | Only check files matching these globs. |
| `exclude` | | Skip files matching these globs, for example `migrations/*, *_pb2.py`. |
| `include-tests` | `false` | Also check test files. |
| `comment` | `true` | Comment on the pull request. |
| `fail-on-duplicates` | `false` | Fail the job when duplicates are found. |
| `model` | `jinaai/jina-embeddings-v2-base-code` | Any [fastembed text model](https://qdrant.github.io/fastembed/examples/Supported_Models/). |
| `github-token` | `github.token` | Token used to comment. |

Output: `duplicates`, the number of pairs found.

## Hiding a pair

Some duplication is on purpose. Add a `.midhra-ignore` file at the repo root:

```
# hide this pair
shop/cart.py::order_total  shop/pricing.py::total_price
# never report this function
legacy/compat.py::old_total
```

## Speed

Measured on an Apple M1 Pro (8 cores). A standard GitHub runner has 4, so expect the first run to take longer there.

| Repo | Functions | First run | Each pull request after that |
| --- | --- | --- | --- |
| [aider](https://github.com/Aider-AI/aider) | 829 | 3 min, including the 640 MB model download | 0.5 to 2 s |
| [Django](https://github.com/django/django) | 9,527 | 13 min | 1 to 3 s |

The first run embeds every function once. After that the embeddings come from the Actions cache, so a pull request only embeds the functions it changes. Add the `push` trigger shown above so the cache on your main branch stays current.

## How noisy is it?

Replayed on the last 30 commits of aider and of Django at the default threshold, it flagged one pair, and that pair was a real duplicate: a method pasted into two Django geometry classes. To keep the comments worth reading, it leaves out:

- abstract methods and stubs (a docstring, `pass` or `raise NotImplementedError`),
- functions nested inside another function,
- overrides: methods with the same name in different classes need 0.04 more similarity, unless their bodies are near copies.
## Pull requests from forks

GitHub gives pull requests from forks a read-only token, so the Action cannot comment there. The results are still in the job summary.

## License

[AGPL-3.0](LICENSE), like Midhra. Using the Action in your workflows places no obligations on your own code.
