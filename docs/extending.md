# Extending the classifier

<!-- agent-hint
covers: writing a plugin, training bundles and adding a network
source: ovos_media_classifier/plugins.py, ovos_media_classifier/base.py, training/train_sklearn.py, training/train_torch.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: docs/stable-api.md, docs/dataset.md
-->

You can add a backend as a plugin, or train a model for the ONNX backend. This page covers both.

## Part A: write a plugin

A plugin is a subclass of `AbstractMediaClassifier`. Only `classify` is required. The [method table](stable-api.md) gives the default of each other method.

```python
from ovos_media_classifier import AbstractMediaClassifier, MediaType


class MyMediaClassifier(AbstractMediaClassifier):
    def __init__(self, config=None):
        self.config = config or {}

    def classify(self, query, lang, valid_labels=None):
        if "#podcast" in query:
            return MediaType.PODCAST, 0.9
        return MediaType.GENERIC, 0.0
```

Override `classify_genres` when your backend knows genres, or the [content filter](content-filtering.md) cannot block with it.

Register the class in your `pyproject.toml`:

```toml
[project.entry-points."opm.media.classifier"]
my-classifier = "my_pkg:MyMediaClassifier"
```

Then select it by name:

```python
from ovos_media_classifier import load_media_classifier

clf = load_media_classifier({"media_classifier_plugin": "my-classifier"})
```

The class gets the whole config as `config=`. A class that takes no `config` argument is also accepted. Discovery needs `ovos-plugin-manager`, which this package does not install. `find_media_classifier_plugins()` lists the installed plugins.

This package registers its own backend as `ovos-media-classifier-keyword`.

## Part B: train a bundle

Training runs from a checkout of the repository. The `training/` folder is not in the installed package.

```bash
git clone https://github.com/OpenVoiceOS/ovos-media-classifier
cd ovos-media-classifier
uv pip install --prerelease=allow -e ".[train,huggingface]"

python -m training.ingest_entities --relations
python -m training.imdb_relations   # needs access to the IMDb datasets, skip it without access
python -m training.build_dataset
python -m training.train_sklearn
```

`train_sklearn` writes two bundles below `data/models/`: `context` uses the keyword columns, and `context_ner` also uses the `ner_` columns. The runtime makes no `ner_` columns, so load the `context` bundle. The `data/` folder is not in git. See [Dataset](dataset.md) for the steps before the training.

```python
from ovos_media_classifier import OnnxMediaClassifier

clf = OnnxMediaClassifier.from_path("data/models/context")
```

`python -m training.train_text_pipelines` trains bundles that take the raw request.

## Part C: neural networks

`train_torch` trains a shared network with PyTorch and writes the same [bundle format](model.md). Its word-vector variants need the vectors from `build_corpus`.

```bash
python -m training.build_corpus
python -m training.train_torch
```

To add an architecture, add an entry to `VARIANTS` in `training/train_torch.py`. An entry has `blocks` (`cat`, `text`, `wordvec`), `hidden` (layer sizes) and `residual`. Then run `python -m training.train_torch --variants <name>`.

---
[← Prev](model.md) · [Home](index.md) · [Next →](dataset.md)
