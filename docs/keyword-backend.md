# Keyword backend

<!-- agent-hint
covers: the rules, confidence values and languages of the default backend
source: ovos_media_classifier/keyword.py, ovos_media_classifier/constants.py, ovos_media_classifier/locale
generated: no
verify: python3 docs/check_examples.py
see: docs/classification-model.md, docs/content-filtering.md
-->

The keyword backend is the default. It reads the words of a request and compares them with the `.voc` files of the language. It runs without a model file and without a network.

## Example

```python
from ovos_media_classifier import KeywordMediaClassifier

clf = KeywordMediaClassifier()

clf.classify_domain("pause the music", "en-us")    # OCPDomain.OCP_CONTROL
clf.classify_control("pause the music", "en-us")   # OCPControlIntent.PAUSE
clf.classify_domain("play some jazz", "en-us")     # OCPDomain.OCP_PLAY
```

## Matching

A word of a `.voc` file matches a whole word of the request. The match ignores case, diacritics and punctuation.

The backend reads the folder of the language tag. Without that folder, `ovos-spec-tools` selects a folder of a close language, if one exists. When the folder has no word list of a name, the backend reads the `en-us` list. The adult, hentai and adult exception lists are different: the backend reads the list of the language and the `en-us` list together.

Some phrases hold an adult word with a different meaning, such as "hardcore punk". The `AdultKeywordException*.voc` files list them, and the adult word does not count inside such a phrase. A phrase of `AdultKeywordExceptionEnd.voc` counts only at the end of the request. A phrase of `AdultKeywordExceptionWhole.voc` counts only when it is the whole request.

## Domain

The backend applies these rules to select `ocp_play`, `ocp_control` or `not_ocp`:

| Request | Domain |
|---|---|
| a smart-home object, with no media word, play request or strong control word | `not_ocp` |
| a question about the media that plays, such as "what song is this" | `not_ocp` |
| a media word or a play request, and no control word | `ocp_play` |
| a play request with a control word other than play or resume | `ocp_play` |
| a control word with no play request, or a `resume` action with or without one | `ocp_control` |
| none of these | `not_ocp` |

The backend finds a question when the request starts with a question word and a media word follows it directly. One preposition can come before the question word. A phrase of `question_meaning.voc` at the start also makes a question.

After a question word, a verb from `VerbVideo`, `VerbAudio`, `VerbTune`, `VerbGame` or `VerbRead` keeps the request, so "which movies can I watch" is `ocp_play`. A phrase about the present cancels this, so "what movie am I watching" is `not_ocp`. The verb does not change a question from `question_meaning.voc`.

"Turn off the lights" has a smart-home object and a weak control word, so it is `not_ocp`. A media word alone makes a play request: see [issue 104](https://github.com/OpenVoiceOS/ovos-media-classifier/issues/104).

## Control actions

The backend checks the control word lists in this order, and the first match wins.

| Word list | Action |
|---|---|
| `CtrlShuffle` | `shuffle` |
| `CtrlRepeat` | `repeat` |
| `CtrlPause` | `pause` |
| `CtrlStop` | `stop` |
| `CtrlStopWeak` | `stop` |
| `CtrlResume` | `resume` |
| `CtrlSeekBackward` | `seek_backward` |
| `CtrlSeekForward` | `seek_forward` |
| `CtrlNext` | `next` |
| `CtrlPrev` | `prev` |
| `CtrlLoadGame` | `load_game` |
| `CtrlSaveGame` | `save_game` |
| `CtrlOpen` | `open` |
| `CtrlLike` | `like_song` |

These rules change the result:

- A `CtrlStopWeak` phrase, such as "quiet", counts when it is alone or has only English filler words, such as "please", around it. It also counts when the other words name media or an entity of `ner_list`.
- A seek word list counts when the request has a duration, or when the `Explicit` list of that direction matches.
- A split verb such as "turn the TV off" is `stop` when a media word comes before the particle.
- After the word lists, a word of `Resume.voc` anywhere in the request is `resume`. A play verb of one word, alone, is `play`.
- No word list gives `play_favorites`.

## Media type

The backend resolves the media type in three steps:

1. The adult and hentai words come first. See the table below.
2. Specific words come next, such as "podcast" or "audiobook". The order is in `_match_leaf_chain` of `keyword.py`.
3. Without a specific word, the playback type and the structure give a default type.

| Adult request | Media type | Genres |
|---|---|---|
| with a hentai, cartoon or anime word | `episodic_series` | `anime`, `adult` |
| with an audio word | `music` | `adult` |
| other | `movie` | `adult` |

## Confidence

| Constant | Value | When |
|---|---|---|
| `DEFAULT_KEYWORD_HIGH_CONFIDENCE` | 0.7 | a very specific word, such as "music video" or "short film" |
| `DEFAULT_KEYWORD_CONFIDENCE` | 0.6 | most media words, a control, or a play request with no media word |
| `DEFAULT_KEYWORD_LOW_CONFIDENCE` | 0.4 | adult, comic, game, ASMR, audio description, video and audio words, and the default types |

When a request names a smart-home object and media, the media type keeps half of its confidence. A control action keeps 0.6.

## Other axes

The backend reads the content form, the programme format, the accessibility assets and the picture format from word lists. It never gives a variant.

## Languages

The counts are the files in `ovos_media_classifier/locale/<folder>/`. The dataset templates are for [training](dataset.md) only.

| Tag | Folder | Word lists | Dataset templates |
|---|---|---|---|
| pt-PT | `pt-pt` | 65 | 34 |
| pt-BR | `pt-br` | 61 | 0 |
| es-CO | no folder, reads `es-es` | 0 | 0 |
| fr-FR | `fr-fr` | 63 | 34 |
| it-IT | `it-it` | 63 | 34 |
| de-DE | `de-de` | 67 | 34 |
| nl-NL | `nl-nl` | 70 | 34 |
| da-DK | `da-dk` | 92 | 34 |
| kab | `kab` | 1 | 0 |
| hi-IN | no folder, reads `en-us` | 0 | 0 |
| bn-IN | no folder, reads `en-us` | 0 | 0 |
| mwr | no folder, reads `en-us` | 0 | 0 |
| ca-ES | `ca-es` | 59 | 0 |
| en-US | `en-us` | 91 | 34 |
| es-ES | `es-es` | 67 | 34 |
| eu-ES | `eu-es` | 36 | 0 |
| gl-ES | `gl-es` | 59 | 0 |
| pl-PL | `pl-pl` | 22 | 0 |

Kabyle has one word list, for audio description, so the other lists come from `en-us`.

A tag with no folder also gets word lists. es-CO reads the `es-es` folder. hi-IN, bn-IN and mwr have no close folder, so the backend reads the `en-us` lists for them.

Known limits:

- [issue 113](https://github.com/OpenVoiceOS/ovos-media-classifier/issues/113): some Spanish control and radio requests are wrong.
- [issue 99](https://github.com/OpenVoiceOS/ovos-media-classifier/issues/99): the Danish word "tegneserie" has more than one meaning.
- [issue 77](https://github.com/OpenVoiceOS/ovos-media-classifier/issues/77): most languages have short adult word lists.

## Use your own word matcher

`KeywordMediaClassifier(voc_match_func=...)` calls your function in the place of the bundled files. The signature is `(phrase, vocab_name, *, lang) -> bool`. `KeywordMediaClassifier.from_locale_dir(path)` reads another `locale` folder.

---
[← Prev](backends.md) · [Home](index.md) · [Next →](stable-api.md)
