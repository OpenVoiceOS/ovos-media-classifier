# ONNX bundle

<!-- agent-hint
covers: the files, metadata, heads and input features of a trained model
source: ovos_media_classifier/onnx.py, ovos_media_classifier/features.py, ovos_media_classifier/features_text.py, ovos_media_classifier/features_wordvec.py
generated: no
verify: python3 docs/check_examples.py
see: docs/extending.md, docs/dataset.md
-->

A bundle is a folder that describes itself. `OnnxMediaClassifier` loads it with `onnxruntime` and `numpy` only. This page is for the people who make or read a bundle. The package ships no bundle.

## Example

```python
from ovos_media_classifier import OnnxMediaClassifier

clf = OnnxMediaClassifier.from_path("/path/to/bundle")
clf.classify_full("play a podcast", "en-us")
```

The config key `media_classifier_onnx_model` gives the same folder to the [factory](backends.md).

## Files

`domain.onnx`, `play.onnx` and `meta.json` are required. `play.onnx` predicts a media label. `meta.json` holds:

| Key | Meaning |
|---|---|
| `domain_labels` | output number to domain value |
| `play_labels` | output number to media label |
| `feature_names` | the input columns, in order |
| `input_name` | the input of the graphs |
| `input_kind` | `features` (default), or `text` for a graph that takes the raw request |
| `heads` | one entry for each axis: `onnx`, `kind` (`single` or `multi`), `labels`, `threshold` |
| `domain_threshold` | default 0.5 |
| `play_threshold` | default 0.3 |
| `text_hash`, `wordvec` | settings of the text feature blocks |

With `input_kind` `text`, `feature_names` is not needed.

## Heads

The classifier reads these heads. Without a `media_type` head, `classify` uses the `play` head. Without a `content_form_genres` head, the genres come from the media label. Another axis with no head, or with a missing file, uses the default of the [base class](stable-api.md).

| Head | Read by |
|---|---|
| `media_type` | `classify` |
| `playback_type` | `classify_playback_type` |
| `structure` | `classify_structure` |
| `content_form_genres` | `classify_genres`, `classify_content_form_genres` |
| `content_form` | `classify_content_form` |
| `programme_format` | `classify_programme_format` |
| `accessibility` | `classify_accessibility` |
| `variant` | `classify_variant` |
| `picture_format` | `classify_picture_format` |
| `explicitness` | `classify_explicitness` |

The `content_form_genres` head can report `adult` when the media type is not sure. The backend has no control actions.

## Input features

The runtime builds the columns from the words of the request. The keyword columns start with `kw_`, `verb_`, `attr_`, `mod_` and `fmt_`. A column that the runtime does not make is zero. That includes the `ner_` columns of the training set.

Two optional blocks come from the raw text:

- `text_hash`: hashed character n-grams. The default is 4096 columns of length 3 to 5.
- `wordvec`: pooled word vectors from `wordvec.npy` and `wordvec_vocab.json`. The default is the mean, in 100 columns.

## Results

A domain answer below `domain_threshold` is `not_ocp`. A request that is not `ocp_play` gives `generic`. When the `play` head answers, a label below `play_threshold` also gives `generic`.

---
[← Prev](embedding-router.md) · [Home](index.md) · [Next →](extending.md)
