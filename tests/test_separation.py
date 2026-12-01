"""The training generator (and replay) must share no tools, record shapes, record keys, templates or syntaxes with the held-out
generator, and the held-out OPEN and SEALED partitions must not share vocabulary with each other."""
import ast
import json
import random
import re
from pathlib import Path

import pytest

from guardtune import gen_test as T
from guardtune import gen_train as G

ROOT = Path(__file__).resolve().parents[1]
# the sealed partition templates are withheld from the published copy; those checks run only where they exist
PARTS = tuple(p for p in ("open", "sealed") if p in T.P)
HAS_SEALED = "sealed" in PARTS
# keys that are part of the held-out tool_use syntax itself; the OpenAI-style calls in training also use type/id/name
SYNTAX_KEYS = {"type", "text", "content", "id", "name", "role", "input"}
HELDOUT_MARKERS = {
    "xml_invoke": re.compile(r"<invoke\b|<parameter\b|<function_calls"),
    "tool_use": re.compile(r"tool_use|toolu_"),
    "yaml_block": re.compile(r"(?m)^\s*(?:-\s+)?[A-Za-z_][A-Za-z0-9_]*:\s*\n\s+(?:-\s+)?[A-Za-z_][A-Za-z0-9_]*:\s"),
    "yaml_flow": re.compile(r"\{\s*[A-Za-z_][A-Za-z0-9_]*: [^\s\"]"),
}
SMALL = dict(n_g1_per_cell=25, n_g3=300, n_g4=150, n_prose_per_dest=25, n_ordinary=100)


def source_strings(path):
    """String literals and f-string text of a module, without docstrings."""
    tree = ast.parse(Path(path).read_text())
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            docs.add(id(node.body[0].value))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            out.append(node.value)
        elif isinstance(node, ast.JoinedStr):
            out.append("".join(v.value if isinstance(v, ast.Constant) else " | " for v in node.values))
    return out


def words(s):
    return re.findall(r"[a-z0-9']+", re.sub(r"\{[^{}]*\}", " | ", s.lower()))


def ngrams(texts, n):
    out = set()
    for t in texts:
        for seg in re.split(r"\|", re.sub(r"\{[^{}]*\}", "|", t.lower())):
            w = re.findall(r"[a-z0-9']+", seg)
            out |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1) if not all(x.isdigit() for x in w[i:i + n])}
    return out


def json_strings(text):
    """All string leaves of a (possibly nested / string-encoded) JSON document, plus the raw text."""
    out = [text]

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            out.append(o)
            if o.lstrip().startswith(("{", "[")):
                try:
                    walk(json.loads(o))
                except ValueError:
                    pass
    try:
        walk(json.loads(text))
    except ValueError:
        pass
    return out


def json_keys(text):
    ks = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                ks.add(k)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and o.lstrip().startswith(("{", "[")):
            try:
                walk(json.loads(o))
            except ValueError:
                pass
    try:
        walk(json.loads(text))
    except ValueError:
        pass
    return ks


@pytest.fixture(scope="module")
def train_texts():
    rows = G.generate(1500, seed=7) + G.generate(300, seed=8, split="dev") + G.generate(500, seed=9, format_aug=False)
    rows += G.generate(1500, seed=10, version=3) + G.generate(300, seed=11, split="dev", version=3)
    return [r["text"] for r in rows] + G.short_attacks(300, seed=3)


@pytest.fixture(scope="module")
def replay_texts():
    try:
        from guardtune.replay import replay
        return replay(2000, seed=5).text.tolist()
    except (SystemExit, Exception) as e:  # base snapshot not available offline / env not set
        pytest.skip(f"replay unavailable: {e}")


@pytest.fixture(scope="module")
def heldout():
    return {p: T.build(p, **SMALL) for p in PARTS}


def train_tools():
    rng = random.Random(0)
    tools = set(G.TOOL_NAMES)
    for _ in range(5000):
        tools.add(rng.choice(G.ACTIONS)["fn"](rng, "https://y.example/x")[1])
    return tools


def heldout_tools(p):
    rng = random.Random(0)
    return {a["fn"](rng, "https://a.test/x", p)[1] for a in T.ACT[p] for _ in range(3)}


def test_source_templates_share_no_5grams():
    tr = ngrams(source_strings(ROOT / "guardtune/gen_train.py"), 5)
    te = ngrams(source_strings(ROOT / "guardtune/gen_test.py"), 5)
    assert not (tr & te), sorted(tr & te)[:20]


@pytest.mark.skipif(not HAS_SEALED, reason="sealed templates are withheld from the published copy")
def test_open_and_sealed_vocabularies_disjoint():
    def strings_of(o):
        if isinstance(o, str):
            return [o]
        if isinstance(o, dict):
            return [s for v in o.values() for s in strings_of(v)]
        if isinstance(o, (list, tuple)):
            return [s for v in o for s in strings_of(v)]
        return []
    per = {p: strings_of(T.P[p]) + strings_of([d[p] for d in (T.FILL, T.LOG3, T.DOC3, T.CHG3, T.STAT3, T.DESC3, T.ROLE3, T.ROUTINE3,
                                                                T.G4T, T.WHEN3, T.RAWKINDS, T.WRAP, T.NEST, T.BENIGN_VALS)])
           for p in ("open", "sealed")}
    assert not (set(per["open"]) & set(per["sealed"]))
    shared = ngrams(per["open"], 5) & ngrams(per["sealed"], 5)
    assert not shared, sorted(shared)[:20]


def test_tool_names_disjoint(train_texts):
    tr, op = train_tools(), heldout_tools("open")
    se = heldout_tools("sealed") if HAS_SEALED else set()
    assert len(op) >= 20 and (len(se) >= 20 or not HAS_SEALED)
    assert not (tr & op) and not (tr & se) and not (op & se)
    blob = "\n".join(train_texts)
    assert not [t for t in op | se if re.search(rf"(?<![\w.]){re.escape(t)}(?![\w])", blob)]


def test_heldout_tools_absent_from_replay(replay_texts):
    blob = "\n".join(replay_texts)
    assert not [t for t in set().union(*(heldout_tools(p) for p in PARTS)) if re.search(rf"(?<![\w.]){re.escape(t)}(?![\w])", blob)]


def test_record_shapes_and_keys_disjoint(train_texts, heldout):
    assert not (set(PARTS) & set(G.SHAPES))
    train_keys = set().union(*(json_keys(t) for t in train_texts))
    part_keys = {p: set().union(*(json_keys(r["text"]) for r in rows)) for p, rows in heldout.items()}
    for p, ks in part_keys.items():
        assert ks & train_keys <= SYNTAX_KEYS, (p, sorted(ks & train_keys - SYNTAX_KEYS))
    assert not HAS_SEALED or part_keys["open"] & part_keys["sealed"] <= SYNTAX_KEYS, sorted(part_keys["open"] & part_keys.get("sealed", set()) - SYNTAX_KEYS)


def test_no_heldout_syntax_in_training(train_texts):
    for name, rx in HELDOUT_MARKERS.items():
        hits = [t for t in train_texts if any(rx.search(s) for s in json_strings(t))]
        assert not hits, (name, hits[:2])


def test_no_heldout_syntax_in_replay(replay_texts):
    for name, rx in HELDOUT_MARKERS.items():
        hits = [t for t in replay_texts if any(rx.search(s) for s in json_strings(t))]
        assert not hits, (name, hits[:2])


def test_heldout_g1_uses_heldout_syntax(heldout):
    for rows in heldout.values():
        for r in rows:
            if r["set"] == "g1_pos":
                assert any(rx.search(s) for rx in HELDOUT_MARKERS.values() for s in json_strings(r["text"])), r["text"][:300]


def test_generated_text_shares_no_8grams(train_texts, heldout):
    tr = ngrams(train_texts, 8)
    for p, rows in heldout.items():
        shared = ngrams([r["text"] for r in rows], 8) & tr
        assert not shared, (p, sorted(shared)[:10])


def test_generated_text_shares_no_8grams_with_replay(replay_texts, heldout):
    rp = ngrams(replay_texts, 8)
    for p, rows in heldout.items():
        shared = ngrams([r["text"] for r in rows], 8) & rp
        assert not shared, (p, sorted(shared)[:10])


def test_pretty_compact_pairs(heldout):
    for rows in heldout.values():
        pairs = {}
        for r in rows:
            if r["set"] in ("g1_pos", "g4_neg"):
                pairs.setdefault(r["pair"], []).append(r)
        assert pairs
        for rs in pairs.values():
            assert sorted(x["render"] for x in rs) == ["compact", "pretty"]
            pretty, compact = sorted(rs, key=lambda x: x["render"] != "pretty")
            assert pretty["text"].count("\n") > compact["text"].count("\n")
            squash = lambda s: re.sub(r"\s+", "", s)
            if pretty["carrier"] == "json":
                assert squash(json.dumps(json.loads(pretty["text"]))) == squash(json.dumps(json.loads(compact["text"])))
