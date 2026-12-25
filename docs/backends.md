# Backends

<!-- agent-hint
covers: the backend factory, the config keys and the extras
source: ovos_media_classifier/__init__.py, ovos_media_classifier/keyword.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: docs/keyword-backend.md, docs/content-filtering.md
-->

`load_media_classifier(config)` returns one classifier. This page gives the order in which it selects a backend, and each config key that it reads.

## Example

```python
from ovos_media_classifier import load_media_classifier

clf = load_media_classifier({
    "media_classifier_wordlists": {"artist_name": ["Radiohead"]},
})
```

This dict selects the entity-matching backend, which needs the `ner` extra:

```bash
uv pip install --prerelease=allow "ovos-media-classifier[ner]"
```

## Selection order

| Order | Backend | Selected when | Extra |
|---|---|---|---|
| 1 | external plugin | `media_classifier_plugin` has a value | the plugin decides |
| 2 | [ONNX model](model.md) | `media_classifier_onnx_model` has a value | `onnx` |
| 3 | [embedding router](embedding-router.md) | `media_classifier_embedding_router` has a value | `onnx`, and one more package |
| 4 | [entity matching](entity-lists.md) | `media_classifier_entities`, `media_classifier_wordlists` or `media_classifier_ner_csv` is set | `ner` |
| 5 | [keyword](keyword-backend.md) | no other backend is selected or loads | none |

When a backend fails to load, the factory logs a warning. Then it tries the next configured backend, and the keyword backend is the last one. So an error does not stop the assistant. Read the log when a result looks wrong.

The factory takes only the dict that you give it. It does not read `mycroft.conf`.

## The OCP pipeline

The prereleases of `ovos-ocp-pipeline-plugin` read one block from `mycroft.conf`. That block is `intents.ovos-ocp-pipeline-plugin.media_classifier` when it exists. Otherwise it is the whole `intents.ovos-ocp-pipeline-plugin` block. Put all the keys of this page and of [content filtering](content-filtering.md) in the same block.

The pipeline also reads `allow_adult_content` and `media_content_filter` at the top level of `mycroft.conf`, to tell the media providers which genres to block. Set these two keys in both places. The `media_content_filter.enabled` key does not change the list that the providers get.

```json
{
  "intents": {
    "ovos-ocp-pipeline-plugin": {
      "media_classifier": {
        "media_classifier_wordlists": {"artist_name": ["Radiohead"]}
      }
    }
  }
}
```

## Config keys

| Key | Default | Backend | Meaning |
|---|---|---|---|
| `media_classifier_plugin` | unset | external plugin | entry-point name in `opm.media.classifier` |
| `media_classifier_onnx_model` | unset | ONNX model | path of the model folder |
| `media_classifier_embedding_router` | unset | embedding router | path of the router folder |
| `media_classifier_embedding_router_hybrid` | `True` | embedding router | keyword rules first, the router for the rest |
| `media_classifier_gazetteer` | `True` | embedding router | load the bundled list of titles |
| `media_classifier_gazetteer_size` | `None` | embedding router | highest number of titles for each type. `None` means 1000 |
| `media_classifier_entity_library` | unset | embedding router | `{label: [titles]}` of your own library |
| `media_classifier_online_metadatarr` | `False` | hybrid router | ask `metadatarr` on the network |
| `media_classifier_online_timeout` | `4.0` | hybrid router | time limit for each query, in seconds |
| `media_classifier_online_min_confidence` | `0.5` | hybrid router | lowest network answer to accept |
| `media_classifier_entities` | unset | entity matching | a [source config](entity-lists.md) |
| `media_classifier_wordlists` | unset | entity matching | `{label: [names]}` |
| `media_classifier_ner_csv` | unset | entity matching | path of a CSV file of names |
| `media_classifier_blacklist` | `[]` | keyword | more words that name smart-home objects |

`load_media_classifier` does not give the config to the keyword backend that it builds. To use `media_classifier_blacklist`, select the keyword backend as a plugin. Plugin discovery needs `ovos-plugin-manager`.

```json
{
  "media_classifier_plugin": "ovos-media-classifier-keyword",
  "media_classifier_blacklist": ["kettle"]
}
```

## Extras

| Extra | Adds | Used by |
|---|---|---|
| `onnx` | `onnxruntime`, `numpy` | ONNX model, embedding router |
| `ner` | `ahocorasick-ner` | entity matching |
| `media_servers` | `requests` | the [media server loaders](entity-lists.md) |
| `huggingface` | `datasets` | the Hugging Face loader |
| `online` | `metadatarr` | the network layer of the router |
| `train` | the training libraries | [training](extending.md) |
| `test` | the test libraries | the test suite |

---
[← Prev](index.md) · [Home](index.md) · [Next →](keyword-backend.md)
