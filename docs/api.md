# API Reference
<!-- agent-hint
covers: the classes, attributes and functions of the package
source: little_questions/__init__.py, little_questions/classifiers.py
generated: no
verify: pytest -q test/test_docs.py && python3 -c 'import re,inspect,little_questions as q,little_questions.classifiers as c,little_questions.constants as k,little_questions.models as m; t=open("docs/api.md",encoding="utf-8").read().split("\n-"+"->\n",1)[1]; n={"two":2,"three":3,"four":4,"five":5}[re.search(r"`Statement` adds (\w+) lazy",t)[1]]; own=[x for x in vars(q.Statement) if isinstance(vars(q.Statement)[x],property)]; s=t.split("\n### `Statement`: answer polarity")[1].split("\n### ")[0]; assert len(own)==n and set(own)==set(re.findall(r"^\| `(\w+)` \|",s,re.M)),own; p=t.split("**Properties:**\n")[1].split("\n---")[0]; assert all(isinstance(getattr(q.Sentence,x),property) for x in re.findall(r"^\| `(\w+)` \|",p,re.M)); f=re.findall(r"^(get_\w+)\(([^)]*)\) -> (\w+)$",t,re.M); assert len(f)==3 and all(str(inspect.signature(getattr(q,a))).replace(chr(39),"").replace("little_questions.classifiers.","")=="(%s) -> %s"%(b.replace(chr(34),""),r) for a,b,r in f),f; assert all(hasattr(k,x) for x in re.findall(r"^    ([A-Z_0-9]+), ",t,re.M)) and all(hasattr(m,x) for x in re.findall(r"^    (get_\w+), ",t,re.M)); assert set(re.search(r"ONNX inference: (.*?)\. Raises",t)[1].replace("`","").split(", "))==set(m.SENTENCE_TYPE_ONNX)'
see: models.md
-->

This page lists the classes and functions of the package.

## `little_questions` (top-level package)

### `Sentence`

```python
class Sentence(str)
```

A classified sentence. Subclasses `str`, so all string operations work normally. The concrete subclass (`Question`, `Statement`, `Command`, `Request`, `Exclamation`) is chosen automatically at construction time.

**Construction:**

```python
Sentence(content: str, lang: str = "en", punctuated: bool = True) -> Sentence
```

Returns a concrete subclass. Raises `RuntimeError` if no ONNX model is available for the requested language. `punctuated=False` selects the EAT models for text with no punctuation. Those models do not load ([#78](https://github.com/TigreGotico/little_questions/issues/78)).

**Class method:**

```python
Sentence.parse(text: str, lang: str = "en") -> Sentence
```

Equivalent to `Sentence(text, lang)`.

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `sentence_type` | `str` | `question` / `statement` / `command` / `request` / `exclamation` |
| `classification` | `str` | Full EAT label, e.g. `"HUM:ind"` |
| `classification_scores` | `dict[str, float]` | Calibrated probabilities over all 53 EAT labels (sum ≈ 1.0) |
| `confidence` | `float` | Max value from `classification_scores` |
| `lang` | `str` | Language code used at construction |
| `punctuated` | `bool` | The `punctuated` argument |

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `main_label` | `str` | Top-level EAT category (ABBR/BOOL/DESC/ENTY/HUM/LOC/NUM) |
| `secondary_label` | `str \| None` | EAT sub-type, or `None` |
| `pretty_label` | `str` | Human-readable, e.g. `"individual (Human)"` |
| `is_question` | `bool` | `sentence_type == "question"` |
| `is_statement` | `bool` | `sentence_type == "statement"` |
| `is_command` | `bool` | `sentence_type in ("command", "request")` |
| `is_request` | `bool` | `sentence_type == "request"` |
| `is_exclamation` | `bool` | `sentence_type == "exclamation"` |

---

### Concrete subclasses

All subclass `Sentence` (and `str`).

| Class | `sentence_type` | Notes |
|-------|----------------|-------|
| `Question` | `question` | |
| `Statement` | `statement` | Adds `answer_polarity`, see below |
| `Command` | `command` | |
| `Request` | `request` | Subclass of `Command`. Also satisfies `is_command` |
| `Exclamation` | `exclamation` | |

---

### `Statement`: answer polarity

`Statement` adds four lazy-loaded properties for classifying yes/no responses. The yes/no ONNX model loads on first access. The multilingual model is in the package. A `RuntimeError` is raised if no model is available.

| Property | Type | Description |
|----------|------|-------------|
| `answer_polarity` | `str` | `"yes"`, `"no"`, or `"maybe"` |
| `answer_polarity_scores` | `dict[str, float]` | Calibrated probabilities over `yes`/`no`/`maybe` |
| `is_affirmative` | `bool` | `answer_polarity == "yes"` |
| `is_negative` | `bool` | `answer_polarity == "no"` |

Most answers do not become a `Statement`: the sentence-type model classifies "Yes, absolutely." as `Command` ([#77](https://github.com/TigreGotico/little_questions/issues/77)). Until #77 is fixed, call `get_yesno_classifier().predict(text)` for the polarity.

---

### Helper functions

```python
get_classifier(lang: str = "en", punctuated: bool = True) -> EatClassifier
```
Return the `EatClassifier` singleton for *lang*.

```python
get_scorer(lang: str = "en") -> SentenceTypeClassifier
```
Return the `SentenceTypeClassifier` singleton for *lang*.

```python
get_yesno_classifier(lang: str = "en") -> YesNoClassifier
```
Return the `YesNoClassifier` singleton for *lang*.

---

## `little_questions.classifiers`

### `EatClassifier`

Two-stage calibrated EAT classifier. Stage 1 (`eat7_svm_cal`) predicts the main category. Stage 2 (`eat53_svm_cal`) scores all 53 labels and renormalises within the predicted main category.

```python
EatClassifier.get_instance(lang: str, punctuated: bool = True) -> EatClassifier
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `predict` | `(text: str) -> str` | Top EAT label, e.g. `"HUM:ind"` |
| `score` | `(text: str) -> dict[str, float]` | Calibrated probabilities over all 53 labels |

Raises `RuntimeError` if no model is available for *lang*.

---

### `SentenceTypeClassifier`

ONNX sentence-type classifier. The English model is in the package. The other models download from `TigreGotico/sentence-types` with the `hf` extra.

```python
SentenceTypeClassifier.get_instance(lang: str) -> SentenceTypeClassifier
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `predict` | `(text: str) -> str` | Sentence type: `question`/`statement`/`command`/`request`/`exclamation` |
| `score` | `(text: str) -> dict[str, float]` | Softmax probabilities over sentence types |

Supported languages for ONNX inference: `en`, `de`, `es`, `fr`, `it`, `nl`, `pt`. Raises `RuntimeError` for unsupported languages.

---

### `YesNoClassifier`

ONNX yes/no polarity classifier. The multilingual model is in the package. With the `hf` extra, a model for the language downloads from `TigreGotico/yes-no-classifiers` first.

```python
YesNoClassifier.get_instance(lang: str) -> YesNoClassifier
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `predict` | `(text: str) -> str` | `"yes"`, `"no"`, or `"maybe"` |
| `score` | `(text: str) -> dict[str, float]` | Calibrated probabilities over `yes`/`no`/`maybe` |

Tries a language-specific model first, then falls back to the multilingual model. Raises `RuntimeError` if neither is available.

---

### Cache utilities

```python
from little_questions.classifiers import clear_classifier_cache, list_supported_languages
clear_classifier_cache()        # force reload on next use
list_supported_languages()      # languages with a sentence-type ONNX model
```

---

## `little_questions.constants`

```python
from little_questions.constants import (
    EAT_LABELS_7,       # ["ABBR","BOOL","DESC","ENTY","HUM","LOC","NUM"]
    EAT_LABELS_53,      # full 53-label list
    SENTENCE_TYPES,     # ["command","exclamation","question","request","statement"]
    MAIN_LABEL_NAMES,   # {"ABBR": "Abbreviation", "BOOL": "Boolean", ...}
    SEC_LABEL_NAMES,    # {"yesno": "yes/no question", "ind": "individual", ...}
)
```

---

## `little_questions.models`

```python
from little_questions.models import (
    get_eat_model_path,           # (filename) -> str | None
    get_sentence_type_model_path, # (lang) -> str | None
    get_yesno_model_path,         # (lang, version) -> str | None
)
```

Each function returns the path of the model file. It looks in the package, then in `~/.local/share/little_questions/`, and downloads the file from Hugging Face only when neither has it. The download needs the `hf` extra. The function returns `None` when it finds no file. `get_yesno_model_path` looks for the model of the language first, then for the multilingual model.

HuggingFace repos:
- EAT models: `TigreGotico/eat-classifiers`
- Sentence-type models: `TigreGotico/sentence-types`
- Yes/no models: `TigreGotico/yes-no-classifiers`

---
[← Usage](usage.md) · [Home](index.md) · [Models →](models.md)
