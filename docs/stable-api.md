# Public API

<!-- agent-hint
covers: the exported names, the classifier methods and the result type
source: ovos_media_classifier/__init__.py, ovos_media_classifier/base.py, ovos_media_classifier/axes.py
generated: no
verify: python3 docs/check_examples.py
see: docs/classification-model.md, docs/extending.md
-->

This page lists what you can import from `ovos_media_classifier` and what each classifier method returns.

## Example

```python
from ovos_media_classifier import load_media_classifier

clf = load_media_classifier()

result = clf.classify_full("play a podcast", "en-us")
result.as_dict()          # media_type, playback_type, structure, domain, genres, confidence, control_intent

signals = clf.to_signals("play some jazz", "en-us")
signals.title             # 'play some jazz'
signals.language          # 'en'
```

## Exported names

| Group | Names |
|---|---|
| Factory and plugins | `load_media_classifier`, `find_media_classifier_plugins`, `load_media_classifier_plugin` |
| Classifiers | `AbstractMediaClassifier`, `KeywordMediaClassifier`, `OnnxMediaClassifier`, `EmbeddingMediaClassifier`, `HybridMediaClassifier`, `AhocorasickMediaClassifier`, `MetadatarrMediaClassifier` |
| Result | `MediaClassification`, `MediaType`, `Structure`, `MEDIA_TYPE_TO_STRUCTURE`, `infer_structure` |
| Domain and control | `OCPDomain`, `OCPControlIntent` |
| Context | `PlayerStatus`, `PlayerState` |
| Filter | `ContentFilter` |
| Labels | `OCPEntityLabel`, `LABEL_TO_MEDIA_TYPE`, `LABEL_TO_GENRES`, `NER_LABEL_TO_MEDIA_TYPE`, `NER_LABEL_TO_GENRES`, `genres_for_label` |
| Keyword feature slots | `KeywordFeatureSlot`, `KEYWORD_FEATURE_SLOTS`, `slot_for_label`, `slots_for_media_type` |
| Gazetteer | `build_gazetteer`, `load_default_gazetteer` |
| Version | `__version__` |

`OnnxMediaClassifier`, `AhocorasickMediaClassifier` and `MetadatarrMediaClassifier` load on first use, so their extras stay optional.

## Classifier methods

Every backend is a subclass of `AbstractMediaClassifier`. Only `classify` is abstract. The table gives the result of the base class for each method.

| Method | Base class result |
|---|---|
| `classify(query, lang, valid_labels=None)` | abstract. Returns `(MediaType, confidence)` |
| `classify_domain(query, lang)` | control, else play, else `not_ocp` |
| `classify_control(query, lang)` | `None` |
| `is_ocp_query(query, lang)` | the domain is not `not_ocp` |
| `classify_genres(query, lang)` | `[]` |
| `classify_content_form_genres(query, lang)` | the result of `classify_genres` |
| `classify_explicitness(query, lang)` | `adult` or `clean`, from the content form genres |
| `classify_playback_type(query, lang)` | derived from the media type |
| `classify_structure(query, lang)` | derived from the media type |
| `classify_content_form(query, lang)` | `None` |
| `classify_programme_format(query, lang)` | `None` |
| `classify_accessibility(query, lang)` | `[]` |
| `classify_variant(query, lang)` | `None` |
| `classify_picture_format(query, lang)` | `[]` |
| `classify_control_intent(query, lang)` | the result of `classify_control` |
| `classify_full(query, lang, player_status=None, ner_list=None)` | a `MediaClassification` |
| `to_signals(query, lang="en-us")` | a `mediavocab.Signals` |

`valid_labels` limits the answer. When nothing fits, `classify` returns `(MediaType.GENERIC, 0.0)`.

## The result

`classify_full` returns a `MediaClassification` with these fields. `as_dict()` gives the enum values as strings.

| Field | Type |
|---|---|
| `media_type` | `mediavocab.MediaType` |
| `playback_type` | `mediavocab.PlaybackType` |
| `structure` | `Structure` |
| `domain` | `OCPDomain` |
| `genres` | list of strings |
| `confidence` | number from 0 to 1 |
| `control_intent` | `OCPControlIntent` or `None` |

## Signals for providers

`to_signals` returns a query for the media providers:

- `title` is the whole request.
- `medium` is the media type. It is empty for `generic`, `not_media` and `control`.
- `playback_type`, `content_genres`, `content_form`, `programme_format`, `variant_kind` and `accessibility` come from the matching methods.
- `picture_format` is the first picture format.
- `language` is the first part of the language tag.

`to_signals` calls `classify_full` without player state and entities.

---
[← Prev](keyword-backend.md) · [Home](index.md) · [Next →](classification-model.md)
