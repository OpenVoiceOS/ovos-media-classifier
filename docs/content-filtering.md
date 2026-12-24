# Content filtering

<!-- agent-hint
covers: ContentFilter and its config keys
source: ovos_media_classifier/content_filter.py, ovos_media_classifier/base.py
generated: no
verify: python3 docs/check_examples.py
see: docs/keyword-backend.md, docs/backends.md
-->

`ContentFilter` decides if the assistant can act on a request. By default it blocks requests with the genre `adult`. The adult words and data exist to detect and block requests, not to find content.

## Example

```python
from ovos_media_classifier import ContentFilter, load_media_classifier

clf = load_media_classifier()

ContentFilter().check(clf, "play porn", "en-us")
# (True, 'blocked genre: adult')

ContentFilter({"allow_adult_content": True}).check(clf, "play porn", "en-us")
# (False, '')
```

## How it decides

`check` calls `classify` and `classify_content_form_genres` on your classifier. A request is blocked when one of its genres is a blocked genre. It is also blocked when its media type is a blocked media type. `is_blocked(media_type, genres)` applies the same rule to values that you have.

The factory does not apply the filter. Call it on each request. The prereleases of `ovos-ocp-pipeline-plugin` call it.

## Config keys

| Key | Default | Meaning |
|---|---|---|
| `allow_adult_content` | `False` | `True` takes `adult` out of the blocked genres |
| `media_content_filter.enabled` | `True` | `False` turns the filter off |
| `media_content_filter.blocked_genres` | `["adult"]` | genres to block |
| `media_content_filter.blocked_media_types` | `[]` | media types to block, such as `game` |

A `blocked_genres` list replaces the default. When the list does not hold `adult`, adult requests pass.

```json
{
  "media_content_filter": {
    "blocked_genres": ["adult", "asmr"],
    "blocked_media_types": ["game"]
  }
}
```

## Limits

The filter blocks only what the backend reports.

- The keyword backend reports `adult` from its word lists.
- The [entity matching backend](entity-lists.md) reports it only for a matched adult entity.
- The embedding router alone, with `media_classifier_embedding_router_hybrid` set to `False`, reports no genres. Keep the hybrid when you use the filter.
- A plugin that does not override `classify_genres` reports none.

The word lists do not cover every language and spelling. See issues [77](https://github.com/OpenVoiceOS/ovos-media-classifier/issues/77), [79](https://github.com/OpenVoiceOS/ovos-media-classifier/issues/79), [88](https://github.com/OpenVoiceOS/ovos-media-classifier/issues/88), [76](https://github.com/OpenVoiceOS/ovos-media-classifier/issues/76) and [114](https://github.com/OpenVoiceOS/ovos-media-classifier/issues/114).

---
[← Prev](contextual-classification.md) · [Home](index.md) · [Next →](entity-lists.md)
