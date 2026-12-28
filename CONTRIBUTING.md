# Contributing to Marceline

Contributions are welcome, especially hardware benchmark reports, bug fixes, RAG improvements, and backend compatibility fixes.

## Development Setup

```bash
python -m venv .venv
# Activate your virtual environment, then install the lightweight core:
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Submitting a Hardware Benchmark Row

If you run Marceline on a consumer GPU (6 GB, 8 GB, 12 GB, Apple Silicon, or AMD), you can help others by sharing your real numbers in [Community Hardware Benchmarks (#1)](https://github.com/danielharderpi-png/Marceline/issues/1):

1. Start Marceline (`python server.py`).
2. Run `python benchmark_hardware.py`.
3. Post the generated Markdown row as a comment on Issue #1.

## Pull Request Guidelines

- Keep PRs focused and include unit tests under `tests/` for new backend or API behavior.
- Never commit personal documents (`docs/`), local databases (`chroma_db/`), model weights (`models/`, `*_lora/`), or `collectors_config.json`.
- Run `python -m unittest discover -s tests -v` before opening a PR.

## AI-Assisted Contributions

AI assistance is welcome. The same quality standards apply regardless of how a patch was written:

- **You are responsible for the diff.** Only submit code you have read, understood, and can explain during review.
- **Test before opening.** Run the local test and build checks listed above and verify the actual behavior; generated code that merely compiles is not enough.
- **Disclosure is optional, and welcome.** You are not required to disclose AI assistance, though noting it in the PR description can be helpful context for reviewers.
- **No drive-by slop.** Bulk-generated, untested, or clearly unreviewed pull requests will be closed.
