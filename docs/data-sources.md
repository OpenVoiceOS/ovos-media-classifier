# Data sources

<!-- agent-hint
covers: where the entity pools come from
source: training/ingest_entities.py, training/seed_entities, training/imdb_relations.py
generated: no
verify: python3 docs/check_examples.py
see: docs/dataset.md, docs/content-filtering.md
-->

The entity names in the training set come from media metadata. This page shows where to find the mapping from each source to its labels.

## Sources

`training/ingest_entities.py` reads each source into `data/entities/<label>.csv`. The list `SOURCE_SPECS` in that file is the source of truth. It names each source and the function that reads it. That function gives the labels.

The script first reads the local `metadatarr` scraper cache in `~/.cache/metadatarr/scrapers/`. Without a cache file, it downloads the `TigreGotico/<name>` dataset from Hugging Face. Hugging Face redirects the public ones to the `LeData` organisation. Many of them are in the [media-metadata collection](https://huggingface.co/collections/LeData/media-metadata). The IMDb, MusicBrainz releases and adult datasets are not public. The script prints an error for a source that it cannot read, and continues with the next one.

Labels with no metadata source, such as news providers, use lists in `training/seed_entities/<label>.csv`.

## Options

| Option | Effect |
|---|---|
| `--output` | folder of the pools, default `data/entities` |
| `--only` | only these sources, or the groups `adult` or `media` |
| `--cap` | highest number of names for a label, default 200000 |
| `--no-local` | do not read the `metadatarr` cache |
| `--relations` | also write records that keep related names together |
| `--relational-dir` | folder of the records, default `data/relational` |

## Adult data

The adult sources fill labels for the [content filter](content-filtering.md). They exist to detect and block such requests. The dataset caps the adult rows with `--adult-cap`.

---
[← Prev](dataset.md) · [Home](index.md) · [Next →](routing-eval.md)
