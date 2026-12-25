#!/usr/bin/env python3
"""Compare the tables in README.md and docs/ with the source files.

Standard library only: the source is read as text or as an AST, never imported.
Exits 1 on a difference.
"""
import ast
import json
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "ovos_media_classifier"
DOCS = ROOT / "docs"
PAGES = [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]
errors = []


def check(what, documented, source):
    if documented != source:
        errors.append(f"{what}: documented {documented!r}, source {source!r}")
    print(f"compared {what}")


def page(name):
    return (DOCS / name).read_text(encoding="utf-8")


def table(name, first_header):
    """Rows (lists of cells, backticks removed) of the table whose first header is given."""
    lines = page(name).splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"| {first_header} |"):
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip().replace("`", "") for c in row.strip("|").split("|")])
            return rows
    errors.append(f"{name}: no table starting with {first_header!r}")
    return []


def tree(path):
    return ast.parse((ROOT / path).read_text(encoding="utf-8"))


def assigned(path, name):
    for node in ast.walk(tree(path)):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                return node.value
    raise LookupError(f"{name} not in {path}")


def enum_values(path, cls):
    for node in ast.walk(tree(path)):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {s.targets[0].id: s.value.value for s in node.body
                    if isinstance(s, ast.Assign) and isinstance(s.value, ast.Constant)}
    raise LookupError(cls)


def argparse_flags(path):
    flags = {}
    for node in ast.walk(tree(path)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            kw = {k.arg: k.value for k in node.keywords}
            flags[node.args[0].value] = kw
    return flags


pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
project = pyproject["project"]

# entry point
for name in project["entry-points"]["opm.media.classifier"]:
    for doc in ("backends.md", "extending.md"):
        check(f"{doc} names entry point {name}", name in page(doc), True)

# extras
extras = project["optional-dependencies"]
rows = table("backends.md", "Extra")
check("extras", sorted(r[0] for r in rows), sorted(extras))
for extra, adds, _ in rows:
    deps = {re.split(r"[<>=!~\[ ]", d)[0] for d in extras.get(extra, [])}
    for pkg in adds.split(", "):
        if not pkg.startswith("the "):
            check(f"extra {extra} adds {pkg}", pkg in deps, True)

# config keys and defaults of the factory
init = tree("ovos_media_classifier/__init__.py")
keys = {}
for node in ast.walk(init):
    if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "get"
            and node.args and str(getattr(node.args[0], "value", "")).startswith("media_classifier_")):
        keys[node.args[0].value] = node.args[1].value if len(node.args) > 1 else None
for node in ast.walk(init):
    if isinstance(node, ast.Constant) and re.fullmatch(r"media_classifier_[a-z_]+", str(node.value)):
        keys.setdefault(node.value, None)
keys.pop("media_classifier_", None)
keys["media_classifier_blacklist"] = []
check("keyword reads media_classifier_blacklist",
      "media_classifier_blacklist" in (PKG / "keyword.py").read_text(encoding="utf-8"), True)
rows = table("backends.md", "Key")
check("config keys", sorted(r[0] for r in rows), sorted(keys))
for key, default, *_ in rows:
    value = keys.get(key)
    if key == "media_classifier_gazetteer_size":
        check(f"default {key}", default, "None")
    else:
        check(f"default {key}", default, "unset" if value is None else str(value))

# content filter
genres = [e.value for e in assigned("ovos_media_classifier/content_filter.py", "DEFAULT_BLOCKED_GENRES").elts]
filter_src = (PKG / "content_filter.py").read_text(encoding="utf-8")
for needle in ('get("enabled", True)', 'get("blocked_media_types", [])'):
    check(f"content_filter.py has {needle}", needle in filter_src, True)
check("filter defaults",
      {r[0]: r[1] for r in table("content-filtering.md", "Key")},
      {"allow_adult_content": "False", "media_content_filter.enabled": "True",
       "media_content_filter.blocked_genres": json.dumps(genres),
       "media_content_filter.blocked_media_types": "[]"})

# control word lists
intents = enum_values("ovos_media_classifier/intents.py", "OCPControlIntent")
order = [[e.elts[0].value, intents[e.elts[1].attr]]
         for e in assigned("ovos_media_classifier/keyword.py", "_CONTROL_VOC_ORDER").elts]
check("control word lists", table("keyword-backend.md", "Word list"), order)

# confidence constants
for constant, value, _ in table("keyword-backend.md", "Constant"):
    check(constant, float(value), assigned("ovos_media_classifier/constants.py", constant).value)

# languages
LEADERS = ["pt-PT", "pt-BR", "es-CO", "fr-FR", "it-IT", "de-DE", "nl-NL", "da-DK",
           "kab", "hi-IN", "bn-IN", "mwr"]
folders = {d.name for d in (PKG / "locale").iterdir() if d.is_dir()}
rows = table("keyword-backend.md", "Tag")
tags = [r[0] for r in rows]
check("leader language order", tags[:len(LEADERS)], LEADERS)
check("other language order", tags[len(LEADERS):], sorted(tags[len(LEADERS):]))
check("locale folders listed", {r[1] for r in rows if not r[1].startswith("no folder")}, folders)
for tag, folder, vocs, templates in rows:
    if folder.startswith("no folder"):
        check(f"{tag} has no folder", tag.lower() in folders, False)
        check(f"{tag} reads an existing folder", folder.removeprefix("no folder, reads ") in folders, True)
        continue
    base = PKG / "locale" / folder
    check(f"{tag} counts", (int(vocs), int(templates)),
          (len(list(base.glob("*.voc"))), len(list(base.glob("dataset/*.intent")))))

# public API
exported = {e.value for e in assigned("ovos_media_classifier/__init__.py", "__all__").elts}
documented = {n for r in table("stable-api.md", "Group") for n in r[1].split(", ")}
check("exported names", documented, exported)
base = next(n for n in tree("ovos_media_classifier/base.py").body
            if isinstance(n, ast.ClassDef) and n.name == "AbstractMediaClassifier")
methods = {n.name for n in base.body
           if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
check("classifier methods", {r[0].split("(")[0] for r in table("stable-api.md", "Method")}, methods)

# label map
labels = {k.value: v.attr.lower()
          for k, v in zip(assigned("ovos_media_classifier/intents.py", "LABEL_TO_MEDIA_TYPE").keys,
                          assigned("ovos_media_classifier/intents.py", "LABEL_TO_MEDIA_TYPE").values)}
label_genres = ast.literal_eval(assigned("ovos_media_classifier/intents.py", "_RAW_LABEL_GENRES"))
for label, media_type, genre_cell in table("classification-model.md", "Label"):
    check(f"label {label}", (media_type, genre_cell),
          (labels.get(label), ", ".join(label_genres.get(label, [])) or "none"))

# ONNX heads
head_calls = {"_has_head", "_single_head", "_multi_head", "_enum_from_single_head",
              "_enums_from_multi_head"}
heads = {n.args[0].value for n in ast.walk(tree("ovos_media_classifier/onnx.py"))
         if isinstance(n, ast.Call) and getattr(n.func, "attr", "") in head_calls
         and isinstance(n.args[0], ast.Constant)}
check("ONNX heads", {r[0] for r in table("model.md", "Head")}, heads)
meta = dict(table("model.md", "Key"))
for key, constant in (("domain_threshold", "DEFAULT_DOMAIN_THRESHOLD"),
                      ("play_threshold", "DEFAULT_PLAY_THRESHOLD")):
    check(key, meta.get(key),
          f"default {assigned('ovos_media_classifier/constants.py', constant).value}")

# dataset builder options and columns
flags = argparse_flags("training/build_dataset.py")
rows = table("dataset.md", "Option")
check("build_dataset options", {r[0] for r in rows}, set(flags))
for flag, default in rows:
    node = flags.get(flag, {}).get("default")
    if isinstance(node, ast.Constant):
        check(f"default {flag}", default, str(node.value))
columns = {r[0]: r[1].split(", ") for r in table("dataset.md", "Group")}
for group, constant in (("core", "_CORE"), ("axes", "_AXES"), ("provenance", "_PROV")):
    check(f"{group} columns", columns.get(group),
          [e.value for e in assigned("training/build_dataset.py", constant).elts])

# other command flags
for doc, script in (("data-sources.md", "training/ingest_entities.py"),
                    ("routing-eval.md", "benchmarks/routing_eval.py")):
    check(f"{script} options", {r[0].split()[0] for r in table(doc, "Option")},
          set(argparse_flags(script)))

# routing eval cases
cases = [json.loads(line) for line in
         (ROOT / "benchmarks/routing_eval.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for header, field in (("Category", "category"), ("Language", "lang")):
    check(f"routing cases by {field}", {r[0]: int(r[1]) for r in table("routing-eval.md", header)},
          dict(Counter(c[field] for c in cases)))

# headline number of the index
for node in ast.walk(tree("test/test_public_api.py")):
    if isinstance(node, ast.FunctionDef) and node.name == "test_each_non_sentinel_type_reachable":
        reached = next(len(a.value.keys) for a in node.body
                       if isinstance(a, ast.Assign) and isinstance(a.value, ast.Dict))
headline = re.search(r"\*\*(\d+) media types\*\*", page("index.md"))
check("headline number", headline and int(headline.group(1)), reached)

# media servers and gazetteer size
servers = [e.value for e in assigned("ovos_media_classifier/entities.py", "_MEDIA_SERVER_LOADERS").elts]
listed = re.search(r"The media servers are (.*?)\. The loaders", page("entity-lists.md")).group(1)
check("media servers", re.findall(r"`(\w+)`", listed), servers)
size = assigned("ovos_media_classifier/gazetteer.py", "DEFAULT_TOP_N").value
check("gazetteer size", f"loads at most {size} titles for each type" in page("embedding-router.md"), True)


# names that the Python examples import
def defined(module):
    path = PKG / ("__init__.py" if module == "ovos_media_classifier"
                  else module.split(".", 1)[1] + ".py")
    if module == "ovos_media_classifier":
        return exported
    return {n.name for n in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef))}


imports = 0
for doc in PAGES:
    text = doc.read_text(encoding="utf-8")
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("ovos_media_classifier"):
                for alias in node.names:
                    imports += 1
                    if alias.name not in defined(node.module):
                        errors.append(f"{doc.name}: {node.module} has no {alias.name}")
    for key in re.findall(r"(?<![a-z_])media_classifier_[a-z_]+", text):
        if key not in keys:
            errors.append(f"{doc.name}: unknown config key {key}")
    hint = re.search(r"^source: (.*)$", text, re.M)
    for source in hint.group(1).split(", ") if hint else []:
        if not (ROOT / source).exists():
            errors.append(f"{doc.name}: agent-hint source {source} does not exist")
print(f"compared {imports} imported names in {len(PAGES)} pages")

for error in errors:
    print("DIFF", error)
print(f"check_examples: {len(errors)} differences")
sys.exit(1 if errors else 0)
