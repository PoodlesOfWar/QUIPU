"""Nonlinear Located SLM: a mesh-SLM reader that sits at one place on the QUIPU torus.

``mesh_slm.slm_caller`` classifies from the live MESH state alone; the prompt does not
enter the score, so every question gets the same answer and the same confidence. This
module adds a reader that is *located* (it has an anchor: a torus cell and a 7-D
embedding point) and *nonlinear* (its readout is a saturating, kernel-weighted score
passed through a tempered softmax). It reads the same shared brain tables as the
mesh SLM; it adds no tables and trains nothing by itself. Training reaches it the
usual way: text fed to the corpus becomes vocab, embeddings and quipu edges in
``train_round``, and those edges are what couple a prompt to a label here.

Score of a label L (tokens l) for a prompt P (tokens p), anchor (cell a, point z):

    c(L) = sum over p, l of  w(p->l) + w(l->p)           learned co-occurrence (quipu edges)
    k(L) = mean over l of  exp(-(d_torus(cell(l), a) / r)^2)    locality kernel
    g(L) = mean over l of  e7(l) . z  -  mean over all labels   alignment with the anchor
    s(L) = alpha * tanh(c / c0) + beta * k + gamma * tanh(g / g0)
    p(L) = softmax(s / tau)

A label whose tokens the brain has never seen scores 0 on every term, so an untrained
brain gives every label 1/n. Confidence is that probability, not a constant.

The anchor is stored per name in brain_kv (``located_slm:<name>``) and moves only through
:func:`move_anchor`, which the epoch engine calls when an epoch advances: the anchor
drifts toward the verified answers by a step that myelin sets.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

from . import brain_kv, mesh_slm

KV_PREFIX = "located_slm:"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,47}$")

DEFAULTS = {
    "radius": 12.0,      # torus cells; the kernel is ~0.37 at one radius
    "alpha": 1.6,        # learned coupling
    "beta": 0.6,         # locality
    "gamma": 0.8,        # anchor alignment
    "c0": 2.0,           # coupling scale before tanh
    "g0": 0.25,          # alignment scale before tanh
    "tau": 0.35,         # softmax temperature
}


def valid_name(name: Any) -> bool:
    return isinstance(name, str) and bool(NAME_RE.match(name))


def _default_anchor() -> dict[str, Any]:
    with mesh_slm._conn() as cn:
        z = mesh_slm._mean_embed_7d(cn)
        row = cn.execute(
            "SELECT i, j FROM mesh_slm_vocab ORDER BY freq DESC LIMIT 1"
        ).fetchone()
    cell = [int(row["i"]), int(row["j"])] if row else [mesh_slm._TORUS_N // 2] * 2
    return {"cell": cell, "z": [round(float(v), 6) for v in z], "moves": 0}


def get(name: str) -> dict[str, Any]:
    """Return the stored reader (anchor and parameters), creating a default one."""
    if not valid_name(name):
        raise ValueError("located SLM name must match " + NAME_RE.pattern)
    st = brain_kv.kv_get_json(KV_PREFIX + name, None)
    if not isinstance(st, dict) or "cell" not in st or "z" not in st:
        st = {"name": name, **_default_anchor(), "params": dict(DEFAULTS)}
        brain_kv.kv_set_json(KV_PREFIX + name, st)
    st.setdefault("params", dict(DEFAULTS))
    for k, v in DEFAULTS.items():
        st["params"].setdefault(k, v)
    return st


def _save(st: dict[str, Any]) -> None:
    brain_kv.kv_set_json(KV_PREFIX + st["name"], st)


def _token_rows(cn, tokens: Iterable[str]) -> list[tuple[int, tuple[int, int], list[float] | None]]:
    out = []
    for t in tokens:
        info = mesh_slm._load_token(cn, t)
        if info is None:
            continue
        out.append((info[0], info[1], mesh_slm._embed7_for_token(cn, info[0])))
    return out


def _edge(cn, a: int, b: int) -> float:
    row = cn.execute("SELECT weight FROM mesh_slm_quipu WHERE src=? AND dst=?", (a, b)).fetchone()
    return float(row["weight"]) if row else 0.0


def classify(name: str, prompt: str, labels: list[str]) -> dict[str, Any]:
    """Classify *prompt* into one of *labels* from the reader's location.

    Returns ``{label, confidence, scores, probs, known, anchor}``. ``known`` is the
    number of labels with at least one token in the vocab; when it is 0 the answer is
    the first label at probability 1/n and says so.
    """
    labels = [str(x) for x in labels if str(x).strip()][:16]
    if len(labels) < 2:
        raise ValueError("classify needs at least two labels")
    st = get(name)
    p = st["params"]
    anchor = (int(st["cell"][0]), int(st["cell"][1]))
    z = [float(v) for v in st["z"]]
    n = mesh_slm._TORUS_N
    with mesh_slm._conn() as cn:
        prompt_rows = _token_rows(cn, mesh_slm._tokenize(prompt or "")[:64])
        raw = []
        for lab in labels:
            toks = mesh_slm._tokenize(lab) or [lab.lower()]
            rows = _token_rows(cn, toks)
            if not rows:
                raw.append(None)
                continue
            c = 0.0
            for (pid, _, _) in prompt_rows:
                for (lid, _, _) in rows:
                    if pid != lid:
                        c += _edge(cn, pid, lid) + _edge(cn, lid, pid)
            k = sum(math.exp(-(mesh_slm._torus_dist(cell, anchor) / max(1.0, p["radius"])) ** 2)
                    for (_, cell, _) in rows) / len(rows)
            g_vals = [sum(a * b for a, b in zip(e, z)) for (_, _, e) in rows if e]
            g = sum(g_vals) / len(g_vals) if g_vals else 0.0
            raw.append((c, k, g))
    known = sum(1 for r in raw if r is not None)
    g_mean = (sum(r[2] for r in raw if r) / known) if known else 0.0
    scores = []
    for r in raw:
        if r is None:
            scores.append(0.0)
            continue
        c, k, g = r
        scores.append(p["alpha"] * math.tanh(c / p["c0"]) + p["beta"] * k
                      + p["gamma"] * math.tanh((g - g_mean) / p["g0"]))
    m = max(scores)
    ex = [math.exp((s - m) / p["tau"]) for s in scores]
    tot = sum(ex)
    probs = [e / tot for e in ex]
    best = max(range(len(labels)), key=lambda i: (probs[i], -i))
    return {
        "label": labels[best],
        "confidence": round(probs[best], 6),
        "probs": {labels[i]: round(probs[i], 6) for i in range(len(labels))},
        "scores": {labels[i]: round(scores[i], 6) for i in range(len(labels))},
        "known": known,
        "prompt_known": len(prompt_rows),
        "anchor": {"cell": list(anchor), "z": [round(v, 4) for v in z]},
        "model": "mesh-slm/located-nonlinear",
        "located": name,
    }


def plan_move(name: str, answers: list[str], step: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """The reader state after moving toward *answers*, without saving it: ``(new_state, summary)``.

    The epoch engine writes the returned state in the same transaction as the epoch commit, so a
    process killed mid-epoch never leaves the anchor moved without the epoch advanced (or the reverse).
    """
    st = dict(get(name))
    step = max(0.0, min(1.0, float(step)))
    n = mesh_slm._TORUS_N
    with mesh_slm._conn() as cn:
        toks = [t for a in answers for t in (mesh_slm._tokenize(a) or [])]
        rows = _token_rows(cn, toks)
    if not rows or step == 0.0:
        return st, {"moved": False, "cell": st["cell"], "z": st["z"], "known": len(rows)}
    es = [e for (_, _, e) in rows if e]
    if es:
        target = [sum(e[k] for e in es) / len(es) for k in range(len(st["z"]))]
        st["z"] = [round((1 - step) * a + step * b, 6) for a, b in zip(st["z"], target)]
    new_cell = []
    for axis in range(2):
        ang = [2 * math.pi * cell[axis] / n for (_, cell, _) in rows]
        tgt = math.atan2(sum(math.sin(a) for a in ang), sum(math.cos(a) for a in ang)) * n / (2 * math.pi) % n
        cur = float(st["cell"][axis])
        d = (tgt - cur + n / 2) % n - n / 2
        new_cell.append(int(round(cur + step * d)) % n)
    st["cell"] = new_cell
    st["moves"] = int(st.get("moves", 0)) + 1
    return st, {"moved": True, "cell": st["cell"], "z": st["z"], "known": len(rows)}


def move_anchor(name: str, answers: list[str], step: float) -> dict[str, Any]:
    """Move the anchor toward the tokens of *answers* (the verified answers of an epoch).

    The 7-D point moves by ``step`` toward the mean embedding of those tokens. The cell
    moves ``step`` of the wrap-aware way toward their circular-mean cell. Tokens the
    brain does not know are ignored; with none known the anchor stays put.
    """
    st = get(name)
    step = max(0.0, min(1.0, float(step)))
    n = mesh_slm._TORUS_N
    with mesh_slm._conn() as cn:
        toks = [t for a in answers for t in (mesh_slm._tokenize(a) or [])]
        rows = _token_rows(cn, toks)
    if not rows or step == 0.0:
        return {"moved": False, "cell": st["cell"], "z": st["z"], "known": len(rows)}
    es = [e for (_, _, e) in rows if e]
    if es:
        target = [sum(e[k] for e in es) / len(es) for k in range(len(st["z"]))]
        st["z"] = [round((1 - step) * a + step * b, 6) for a, b in zip(st["z"], target)]
    new_cell = []
    for axis in range(2):
        ang = [2 * math.pi * cell[axis] / n for (_, cell, _) in rows]
        tgt = math.atan2(sum(math.sin(a) for a in ang), sum(math.cos(a) for a in ang)) * n / (2 * math.pi) % n
        cur = float(st["cell"][axis])
        d = (tgt - cur + n / 2) % n - n / 2       # shortest signed way round
        new_cell.append(int(round(cur + step * d)) % n)
    st["cell"] = new_cell
    st["moves"] = int(st.get("moves", 0)) + 1
    _save(st)
    return {"moved": True, "cell": st["cell"], "z": st["z"], "known": len(rows)}


__all__ = ["DEFAULTS", "KV_PREFIX", "classify", "get", "move_anchor", "plan_move", "valid_name"]
