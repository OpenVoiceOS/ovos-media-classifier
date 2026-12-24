# Entity lists

<!-- agent-hint
covers: the entity-matching backend and the entity list loaders
source: ovos_media_classifier/ahocorasick.py, ovos_media_classifier/entities.py
generated: no
verify: python3 docs/check_examples.py
see: docs/backends.md, docs/content-filtering.md
-->

The entity-matching backend finds the names of your media library in a request, such as artists or show titles. It needs the `ner` extra.

```bash
uv pip install --prerelease=allow "ovos-media-classifier[ner]"
```

## Example

```python
from ovos_media_classifier import AhocorasickMediaClassifier

clf = AhocorasickMediaClassifier.from_wordlists({
    "artist_name": ["Radiohead"],
    "movie_title": ["The Matrix"],
})
clf.classify("play radiohead", "en-us")    # MediaType.MUSIC with confidence 0.6
```

## Results

A matched entity gives its media type with confidence 0.6, and the domain `ocp_play`. Without a match the result is `generic` and `not_ocp`. The backend has no control actions. When more than one entity matches, the order of `_MEDIA_TYPE_PRIORITY` in `ahocorasick.py` selects one. The genres come from the matched labels of the selected type. A matched label of another type adds no genre.

This command prints the labels:

```bash
python -c "from ovos_media_classifier import OCPEntityLabel; print([x.value for x in OCPEntityLabel])"
```

## Keep a list up to date

```python
from ovos_media_classifier.entities import EntitiesContainer
from ovos_media_classifier import AhocorasickMediaClassifier

container = EntitiesContainer()
clf = AhocorasickMediaClassifier.from_container(container)
container.add("artist_name", "Radiohead")   # the classifier sees it at once
```

## Sources

`EntitiesContainer.load_source` reads one source:

| Source | Read as |
|---|---|
| a path that ends in `.csv` | CSV with a header: `label,entity` or `label,value` |
| a path that ends in `.tsv` | the same, with tabs |
| a path that ends in `.jsonl` | one `{"label": ..., "entity": ...}` or `{label: [names]}` object on each line |
| a dict with `dataset` | a Hugging Face dataset (`huggingface` extra) |
| `{"type": "radarr", ...}` or `{"radarr": {...}}` | a media server |
| any other dict | inline `{label: [names]}` |

The media servers are `radarr`, `sonarr`, `lidarr`, `jellyfin` and `music_assistant`. The loaders need the `media_servers` extra. `radarr`, `sonarr`, `lidarr` and `jellyfin` take `url` and `api_key`. `jellyfin` also takes `user_id`. `music_assistant` takes `url`.

## Config

`media_classifier_entities` is a dict for `EntitiesContainer.from_config`:

```json
{
  "media_classifier_entities": {
    "entity_lists": [
      "/path/to/names.csv",
      {"artist_name": ["Radiohead"]},
      {"radarr": {"url": "http://localhost:7878", "api_key": "<key>"}}
    ]
  }
}
```

The dict also reads the keys `wordlists`, `csv`, `huggingface`, `radarr`, `sonarr`, `lidarr`, `jellyfin` and `music_assistant`. A source that fails is logged and skipped. A larger list makes matching slower, so load your own library and not a whole catalogue.

---
[← Prev](content-filtering.md) · [Home](index.md) · [Next →](embedding-router.md)
