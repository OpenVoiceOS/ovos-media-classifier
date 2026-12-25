# The classification model

<!-- agent-hint
covers: the axes of a result, their values and the label maps
source: ovos_media_classifier/axes.py, ovos_media_classifier/intents.py, ovos_media_classifier/base.py
generated: no
verify: python3 docs/check_examples.py
see: docs/stable-api.md
-->

A request gets an answer on several axes, not one label. This page describes the axes and where their values come from.

## Axes

| Axis | Question | Values |
|---|---|---|
| domain | is this a media request | `ocp_play`, `ocp_control`, `not_ocp` |
| media type | what kind of item | `mediavocab.MediaType` |
| playback type | how you use it | `audio`, `video`, `paged`, `interactive`, `unknown` |
| structure | how it is laid out in time | `single`, `episodic`, `continuous`, `collection`, `unknown` |
| genres | which tags apply | `mediavocab.KNOWN_GENRES` |
| control intent | which player action | `OCPControlIntent` |

`mediavocab` owns the values of the media type, the playback type, the structure and the genres. This command prints the media types:

```bash
python -c "from mediavocab import MediaType; print([m.value for m in MediaType])"
```

`generic` means no confident answer. It is a safe answer, because each provider can still search for the request. `not_media` and `control` are the other markers.

The methods of [Public API](stable-api.md) give more detail. Examples are the content form, such as a trailer, and the programme format, such as a documentary. The others are accessibility, variant, picture format and explicitness. Their values are `mediavocab` enums, except explicitness, which is `adult` or `clean`.

## Derived and predicted axes

The base class derives the playback type and the structure from the media type. The keyword backend predicts them from its word lists. The ONNX backend predicts them when the bundle has a head for them.

## From labels to media types

The entity and training labels are finer than the media types. `ovos_media_classifier/intents.py` maps each label to a media type and to genres.

| Label | Media type | Genres |
|---|---|---|
| `anime` | `episodic_series` | `anime` |
| `cartoon` | `episodic_series` | `animation` |
| `documentary` | `movie` | none |
| `adult` | `movie` | `adult` |
| `adult_audio` | `music` | `adult` |
| `hentai` | `episodic_series` | `anime`, `adult` |

This command prints the whole map:

```bash
python -c "from ovos_media_classifier import LABEL_TO_MEDIA_TYPE as m; print(m)"
```

## Requests and catalogue items

This package classifies a request: what does the user want. `mediavocab.text` reads catalogue titles and metadata: what kind of item is this. Both use `mediavocab.MediaType`, but do not use one in the place of the other.

---
[← Prev](stable-api.md) · [Home](index.md) · [Next →](contextual-classification.md)
