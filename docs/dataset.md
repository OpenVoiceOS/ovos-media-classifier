# Dataset

<!-- agent-hint
covers: the steps, options and columns of the training set
source: training/build_dataset.py, training/ingest_entities.py, training/imdb_relations.py
generated: no
verify: python3 docs/check_examples.py
see: docs/data-sources.md, docs/extending.md
-->

The training set is built from sentence templates and real entity names. This page is for the people who build or change it. The setup commands are in [Extending](extending.md).

## Build it

```bash
python -m training.ingest_entities --relations   # entity pools in data/entities, records in data/relational
python -m training.imdb_relations                # IMDb records and popularity weights
python -m training.build_dataset                 # data/release
```

`training.imdb_relations` needs access to the IMDb datasets, which are not public. Without access, skip it. `build_dataset` also runs without its files, but then the names in one sentence can come from different works. A template with a slot that has no names, such as `{episode_title}`, gives no row.

`build_dataset` writes `full`, `train`, `validation` and `test` as CSV and parquet, and a `README.md` card. The split is 80/10/10 by media type. The same seed gives the same result.

## Options of build_dataset

| Option | Default |
|---|---|
| `--out-dir` | `data/release` |
| `--entities-dir` | `data/entities` |
| `--relational-dir` | `data/relational` |
| `--langs` | the languages of `CORE_LANGS` |
| `--fills-per-template` | `6` |
| `--target-per-type` | `20000` |
| `--adult-cap` | `7000` |
| `--seed` | `42` |
| `--asr-noise-fraction` | `0.0` |
| `--repo` | `TigreGotico/ocp-media-intents` |
| `--push` | off. When on, push the splits to the Hugging Face dataset of `--repo` |
| `--private` | off. When on with `--push`, make the dataset private |

`--asr-noise-fraction` also writes rows that look like speech recognition output.

## Columns

| Group | Columns |
|---|---|
| core | `sentence`, `lang`, `domain`, `intent`, `media_type`, `genres`, `playback_type`, `structure`, `binary_label` |
| axes | `content_form_genres`, `content_genres`, `content_form`, `programme_format`, `accessibility`, `variant`, `year`, `picture_format`, `explicitness`, `control_intent` |
| keyword features | `kw_`, `verb_`, `attr_`, `mod_` and `fmt_` columns |
| entity features | `ner_` columns, set where a template slot was filled |
| provenance | `template_id`, `template`, `n_slots`, `entity_labels`, `slot_values`, `asr_noise` |

`genres`, `content_form_genres`, `content_genres`, `accessibility`, `picture_format`, `entity_labels` and `slot_values` are JSON strings.

## Templates

The templates are `.intent` files in `ovos_media_classifier/locale/<lang>/dataset/`, one file for each label. The shared openers are `.voc` files in the folder of the language. `training/generate_agentpipe_templates.py` can append `en-us` sentences to the `.intent` files. To add a sentence, edit these files. To add a language, add its files and give its tag to `--langs`. The default languages do not include `da-dk`, which has templates.

---
[← Prev](extending.md) · [Home](index.md) · [Next →](data-sources.md)
