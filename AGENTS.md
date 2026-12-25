# ovos-media-classifier: agent guide

Offline media-request classifier for OVOS Common Playback. Given a request it answers if it is a media request (`ocp_play`, `ocp_control`, `not_ocp`) and, if so, the media type, playback type, structure and genres.

## Map

| Path | What |
|---|---|
| `ovos_media_classifier/__init__.py` | `load_media_classifier`, the backend order |
| `ovos_media_classifier/base.py` | `AbstractMediaClassifier`, context handling, `to_signals` |
| `ovos_media_classifier/keyword.py` | default backend |
| `ovos_media_classifier/onnx.py` | trained multi-head backend |
| `ovos_media_classifier/embedding.py` | embedding router and hybrid |
| `ovos_media_classifier/ahocorasick.py`, `entities.py` | entity matching and list loaders |
| `ovos_media_classifier/metadatarr_backend.py` | network layer |
| `ovos_media_classifier/gazetteer.py`, `data/gazetteer.json` | bundled title list |
| `ovos_media_classifier/content_filter.py` | adult block |
| `ovos_media_classifier/intents.py` | domains, control actions, label maps |
| `ovos_media_classifier/plugins.py` | `opm.media.classifier` discovery |
| `ovos_media_classifier/locale/` | `.voc` word lists and `.intent` dataset templates |
| `training/` | dataset and training scripts, not in the wheel |
| `benchmarks/` | routing eval and benchmarks, not in the wheel |
| `examples/` | example scripts |
| `docs/` | documentation. Start at `docs/index.md` |

## Setup and test

```bash
uv venv
. .venv/bin/activate
uv pip install --prerelease=allow -e ".[test,onnx,ner,media_servers,huggingface]"
pytest test/
uvx ruff check .
python3 docs/check_examples.py
```

The extras match `.github/workflows/build-tests.yml` and `coverage.yml`.

- `coverage.yml` needs 80 percent coverage.
- `lint.yml` runs `ruff`.

Some tests skip when a trained bundle or a training library is absent.

## Rules

- `docs/check_examples.py` compares the tables of the docs with the source. Change both together.
- The keyword entry point in `pyproject.toml` has a test in `test/test_public_api.py`.
- `test/test_public_api.py` checks that each name in `__all__` resolves.
- Releases are automated. Do not edit `ovos_media_classifier/version.py`.
- Branches: work from `dev`. A push to `master` starts `publish_stable.yml`, which publishes a stable release.
- Keep metadata in `pyproject.toml`. Add no lockfile.
