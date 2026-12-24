# ovos-media-classifier

<!-- agent-hint
covers: what the package does, install, quickstart, links to the pages
source: pyproject.toml, ovos_media_classifier/__init__.py, ovos_media_classifier/keyword.py, ovos_media_classifier/content_filter.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md, AGENTS.md
-->

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

`ovos-media-classifier` tells a voice assistant what kind of media a request asks for. It reads the text of the request. It returns a media type, a playback type, a structure, a domain and genre tags. The default backend matches the words in bundled `.voc` files, so it needs no model file and no network.

The package routes a request. It does not find a stream. That is the job of the media providers.

The prereleases of [ovos-ocp-pipeline-plugin](https://github.com/OpenVoiceOS/ovos-ocp-pipeline-plugin) depend on this package and call it to classify media requests.

The version is below 1.0, so the API can change between releases.

## Install

PyPI holds only prereleases of this package, so the command needs `--prerelease=allow`.

```bash
uv pip install --prerelease=allow ovos-media-classifier
```

## Quickstart

```python
from ovos_media_classifier import ContentFilter, load_media_classifier

clf = load_media_classifier()

clf.classify("play some music", "en-us")
# MediaType.MUSIC with confidence 0.6

ContentFilter().check(clf, "play porn", "en-us")
# (True, 'blocked genre: adult')
```

`classify_full` returns all the axes at once. It can also read what the player does:

```python
from ovos_media_classifier import MediaType, PlayerState, PlayerStatus

status = PlayerStatus(now_playing=MediaType.MUSIC, state=PlayerState.PLAYING)
result = clf.classify_full("play something else", "en-us", player_status=status)

result.domain.value   # 'ocp_play'
result.media_type     # MediaType.MUSIC
```

## Documentation

| Page | What you get |
|---|---|
| [Index](docs/index.md) | all the pages in reading order |
| [Backends](docs/backends.md) | how the factory selects a backend, and each config key |
| [Keyword backend](docs/keyword-backend.md) | the default backend: its rules and its languages |
| [Public API](docs/stable-api.md) | classes, methods and the result type |
| [Content filtering](docs/content-filtering.md) | how adult requests are blocked |
| [Extending](docs/extending.md) | write a classifier plugin |
| [OVOS technical manual: media plugins](https://openvoiceos.github.io/beta-technical-manual/media-plugins/) | where this package sits among the OVOS media plugins |

The [examples/](examples/) folder has short scripts for the public API.

## Credits

Media-metadata datasets by **TigreGotico** on [Hugging Face](https://huggingface.co/collections/TigreGotico/media-metadata).

## License

[Apache-2.0](LICENSE).
