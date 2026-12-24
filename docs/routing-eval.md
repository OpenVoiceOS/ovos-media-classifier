# Routing eval

<!-- agent-hint
covers: the routing eval cases, metrics and commands
source: benchmarks/routing_eval.py, benchmarks/routing_eval.jsonl
generated: no
verify: python3 docs/check_examples.py
see: docs/model.md, docs/embedding-router.md
-->

The routing eval measures how a backend routes real requests. A wrong confident answer can hide the provider that has the content, so the eval counts it as the main error. A `generic` answer is safe.

## Run it

From a checkout of the repository:

```bash
python -m benchmarks.routing_eval --only-keyword
```

| Option | Effect |
|---|---|
| `--bundle <dir>` | also score this ONNX bundle |
| `--only-keyword` | score only the keyword backend. It also ignores `--bundle` |
| `--online` | also score the network layer, which calls the network. It needs a router folder, and `--only-keyword` turns it off |
| `--latency-sweep` | print the request time for each size of the title list. It needs a router folder |

Without `--only-keyword`, the script also scores the ONNX bundles that it finds below `data/models/`, `data/models_text/`, `data/models_torch/` and `data/release/models/`. It scores the router folders below `data/models/` and `data/release/models/`. It writes `benchmarks/routing_eval_results.md` and `benchmarks/routing_eval_results.json`. The files in the repository are the output of one run with bundles that the repository does not hold. Run the script to measure the code that you have.

## Cases

The cases are in `benchmarks/routing_eval.jsonl`, written by hand. They do not copy the dataset templates.

| Category | Cases |
|---|---|
| `media` | 59 |
| `gate_negative` | 41 |
| `conversational` | 36 |
| `control` | 28 |
| `keywordless` | 21 |
| `content_policy` | 21 |
| `playback_divergent` | 13 |
| `noise` | 3 |

| Language | Cases |
|---|---|
| `en-us` | 176 |
| `es-es` | 16 |
| `de-de` | 15 |
| `pt-pt` | 15 |

Each case gives the utterance and the expected domain, media type and playback type. It also says if the request is adult and if `generic` is acceptable.

## Metrics

| Metric | Meaning |
|---|---|
| mis-route rate | play requests that get a wrong media type |
| false hijack | non-media requests that the backend takes |
| false miss | media requests that the backend rejects |
| adult leak rate | adult requests that are not flagged |
| resolved rate | open titles that get the correct type |

## In-distribution benchmarks

`python -m benchmarks.run` scores backends on `benchmarks/eval_set.csv`, which comes from the bundled word lists. A high score there shows only that a backend agrees with its own lists. `python -m benchmarks.ladder` compares trained bundles on the test split of the [dataset](dataset.md). See [benchmarks/README.md](../benchmarks/README.md).

---
[← Prev](data-sources.md) · [Home](index.md)
