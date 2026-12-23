# AGENTS.md

little_questions classifies a sentence by type, gives the expected answer type of an English question, and gives the polarity of an answer. Inference uses ONNX models.

## Map

| Path | Content |
| :--- | :--- |
| `little_questions/__init__.py` | `Sentence`, its subclasses and the helper functions |
| `little_questions/classifiers.py` | the three classifiers and the EAT feature tokens |
| `little_questions/models.py` | where each model file loads from |
| `little_questions/models/` | the models in the package |
| `train/` | training and benchmark scripts, and the committed reports in `train/reports/` |
| `datasets/` | the EAT dataset and its tools |
| `test/` | unit tests and the docs tests |
| `docs/` | user documentation, reading order in `docs/index.md` |

## Setup and tests

```bash
uv venv
uv pip install --prerelease=allow -e ".[test]" matplotlib
.venv/bin/python -m pytest -q test/
.venv/bin/python -m pytest -q test/ --integration
```

## Rules that tests enforce (`test/test_docs.py`)

- A Python block in the README or `docs/` with a `print(...)  # value` line runs, and prints each value.
- The tables in `docs/classification.md` and the figure alt texts equal the reports in `train/reports/`.
- `docs/img/eat-models.json` equals a fresh read of the reports.
- The feature token table in `docs/models.md` equals the code.

Never edit `little_questions/version.py`: the release workflow writes it.
