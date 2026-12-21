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

If you run Marceline on a consumer GPU (6 GB, 8 GB, 12 GB, Apple Silicon, or AMD), you can help others by adding your real numbers to the `README.md` Hardware Compatibility table:

1. Start Marceline (`python server.py`).
2. Run `python benchmark_hardware.py`.
3. Open a pull request adding the generated Markdown row to `README.md`.

## Pull Request Guidelines

- Keep PRs focused and include unit tests under `tests/` for new backend or API behavior.
- Never commit personal documents (`docs/`), local databases (`chroma_db/`), model weights (`models/`, `*_lora/`), or `collectors_config.json`.
- Run `python -m unittest discover -s tests -v` before opening a PR.
