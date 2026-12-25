# Embedding router

<!-- agent-hint
covers: the router folder, the hybrid order, the title list and the network layer
source: ovos_media_classifier/embedding.py, ovos_media_classifier/gazetteer.py, ovos_media_classifier/metadatarr_backend.py, training/train_embedding_router.py
generated: no
verify: python3 docs/check_examples.py
see: docs/backends.md, docs/contextual-classification.md
-->

The embedding router is a learned model that routes a title with no keyword. It abstains with `generic` when it is not sure. Use it with the keyword rules in front of it.

## What it needs

- The `onnx` extra.
- The Python package `guided_categorical_embeddings`. No extra of this package installs it, and PyPI has no package with that name.
- A router folder. The repository ships none. `training/train_embedding_router.py` makes one, and it needs the same package.

When the router cannot load, the factory logs a warning and uses the next backend.

## Example

```python
from ovos_media_classifier import HybridMediaClassifier

clf = HybridMediaClassifier.from_path("/path/to/router")
clf.register_default_gazetteer()
clf.register_user_library({"anime_title": ["Attack on Titan"]})
```

## Router folder

The folder holds `router_meta.json` with the keys `axes` and `thresholds`, and one folder for each axis. `media_type` is required and `playback_type` is optional. Each axis folder has `metadata.json`, `vocab.json` and `classifier.onnx`. Without a value in `thresholds`, the threshold of an axis is 0.5.

## Hybrid order

`HybridMediaClassifier` is the default when the factory loads a router. It takes the first answer of this list:

1. An entity of your own library in the request.
2. The media type of the keyword backend.
3. The router.
4. The network layer, when it is on.

The domain, the control word and the genres always come from the keyword backend.

`EmbeddingMediaClassifier` is the router alone. It derives the domain from its media type. It has no control actions and no genres.

## Title list

The package ships a list of common titles, the gazetteer. The router loads at most 1000 titles for each type. It gets no answer from the list for a title that is in more than one type. The list has no adult titles. `media_classifier_gazetteer_size` sets a different maximum. The bundled list holds 1000 titles for each type, so a larger value, 0 or a negative value loads the whole list. Matching time grows with the number of titles.

`build_gazetteer(entities_dir, top_n)` builds a list from the entity CSV files of [training](dataset.md).

## Network layer

`media_classifier_online_metadatarr` turns on a last step that asks `metadatarr` about the request. It needs the `online` extra. It sends the request text to the metadata providers, and it is off by default. An answer below `media_classifier_online_min_confidence` or later than `media_classifier_online_timeout` counts as no answer.

## Limits

The hybrid uses the base `classify_full`, so a control request gets `control_intent` only when `player_status` has an active session, which is playing or paused. Call `classify_control` for it in the other cases. The hybrid does not pass the content form, programme format, accessibility and picture format of the keyword backend, so `to_signals` leaves them empty.

---
[← Prev](entity-lists.md) · [Home](index.md) · [Next →](model.md)
