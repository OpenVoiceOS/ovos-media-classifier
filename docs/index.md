# ovos-media-classifier documentation

<!-- agent-hint
covers: entry point of the docs and reading order
source: ovos_media_classifier/__init__.py, test/test_public_api.py
generated: no
verify: python3 docs/check_examples.py
see: README.md
-->

`ovos-media-classifier` tells a voice assistant what kind of media a request asks for. These pages are for the developers who call it, configure it, extend it or train a model for it.

The keyword backend reaches **17 media types**. The test `test_each_non_sentinel_type_reachable` asserts one request for each of them.

## Quickstart

```bash
uv pip install --prerelease=allow ovos-media-classifier
```

```python
from ovos_media_classifier import load_media_classifier

clf = load_media_classifier()
clf.classify("play some music", "en-us")   # MediaType.MUSIC with confidence 0.6
```

## Pages

| Page | What you get |
|---|---|
| [Backends](backends.md) | the order in which the factory selects a backend, the config keys and the extras |
| [Keyword backend](keyword-backend.md) | how the default backend decides, and which languages it reads |
| [Public API](stable-api.md) | the functions, the classifier methods and the result type |
| [Classification model](classification-model.md) | the axes of a result and their values |
| [Contextual classification](contextual-classification.md) | how the player state and the known entities change a result |
| [Content filtering](content-filtering.md) | how a request is blocked |
| [Entity lists](entity-lists.md) | the backend that matches the names in your media library |
| [Embedding router](embedding-router.md) | the learned router for titles with no keyword |
| [ONNX bundle](model.md) | the format of a trained model |
| [Extending](extending.md) | write a plugin, train a bundle, add a network |
| [Dataset](dataset.md) | build the training set |
| [Data sources](data-sources.md) | where the entity names come from |
| [Routing eval](routing-eval.md) | measure how a backend routes real requests |
