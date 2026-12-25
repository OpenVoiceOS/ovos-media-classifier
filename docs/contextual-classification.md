# Contextual classification

<!-- agent-hint
covers: player_status and ner_list in classify_full
source: ovos_media_classifier/base.py, ovos_media_classifier/context.py, ovos_media_classifier/keyword.py, ovos_media_classifier/embedding.py
generated: no
verify: python3 docs/check_examples.py
see: docs/stable-api.md, docs/embedding-router.md
-->

`classify_full` can use what the player does and which media the user has. Both inputs are optional and neither needs a new model.

## Example

```python
from ovos_media_classifier import MediaType, PlayerState, PlayerStatus, load_media_classifier

clf = load_media_classifier()
playing = PlayerStatus(now_playing=MediaType.MUSIC, state=PlayerState.PLAYING)

clf.classify_full("play something else", "en-us", player_status=playing).media_type
# MediaType.MUSIC
```

## Player status

`PlayerStatus` has `now_playing` (a `MediaType` or `None`) and `state` (`playing`, `paused` or `stopped`).

`PlayerStatus.from_dict` builds it from a plain dict. An unknown value becomes `None` or `stopped`.

A session is active when it plays or is paused. The classifier then changes the result in this order:

1. No active session: the result stays.
2. A play request that names a media type: the result stays.
3. A control word, such as "next", when the domain is not `ocp_play`: the domain becomes `ocp_control`. This step needs a backend with control actions.
4. A play request with no media type: the media type of the session is used.
5. A follow-up phrase, such as "one more": the media type of the session is used.
6. Other text: the result stays, so the player does not take unrelated speech.

Steps 4 and 5 need a `now_playing` value.

The follow-up phrases are in `RelativeFollowup.voc`. A backend without word lists knows a small English set.

## Known entities

`ner_list` is `{label: [entity, ...]}`: the media that the user has. Each backend uses it in its own way:

| Backend | Use of `ner_list` |
|---|---|
| keyword | media evidence against smart-home words: a song with the title "Lights" stays media |
| embedding router and hybrid | the entities join the user library and can route a bare title |
| ONNX and entity matching | not used |

The embedding router keeps each entity that it gets. A later call does not remove the entities of an earlier call.

`classify` and `classify_domain` do not take these inputs. Use `classify_full`.

---
[← Prev](classification-model.md) · [Home](index.md) · [Next →](content-filtering.md)
