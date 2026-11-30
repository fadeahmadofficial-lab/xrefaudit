"""Paper 3 Phase 0: loading and checking the scoring inputs.

Inputs (searched recursively under one folder): v5_refs.npz (the three references: image ids, diagnosis, labels;
EASY's individual reads), markups.json (EASY superpixel markups), v5_logits_seed<s>.npz and v5a_logits_seed<s>.npz
(A0), v6_bridge_seed11/12.npz (A0 re-trained in the v6 environment, for the bridge rule),
v6_logits_<A1|A2|A3>_seed<s>.npz; s = 11-18.

Checks that stop the analysis: every model file lists the reference images in the same order as v5_refs.npz;
the EASY reads rebuilt from markups.json equal the stored reads, read by read; the bridge rule (v6 protocol 5.1).

Ported from Paper 3's v6_score_driver.py (_finder, _load_npz, load_refs, attach_extent, bridge_rule, load_inputs,
score_matrix) and v8_floor.load; same checks and arithmetic. The MONET columns of v7 are not loaded (Phase 0 does not
use them; the remaining columns keep their positions).
"""
import glob
import json
import os

import numpy as np

from ..estimands import concept_metrics, set_mean
from ..readerfloor import make_data

CONCEPTS = ["STR_irr", "DaG_irr", "PIG_irr", "RS", "PN_atyp", "VS_atyp"]
CI = {c: j for j, c in enumerate(CONCEPTS)}
NC = len(CONCEPTS)
K = ["STR_irr", "DaG_irr", "PN_atyp"]
KJ = [CI[c] for c in K]
O_SET = {"EASY": K, "D7CAL": ["STR_irr", "PIG_irr", "RS", "PN_atyp"], "PH2": ["STR_irr", "DaG_irr"]}
REFS = ["EASY", "D7CAL", "PH2"]
SEEDS = (11, 12, 13, 14, 15, 16, 17, 18)
ARCHS = ["A0", "A1", "A2", "A3"]
NEW_ARCHS = ["A1", "A2", "A3"]
ARMS6 = ["P1f", "C0f", "SOFT"]
COLS = [(s, "A0", "DX") for s in SEEDS] + [(s, a, m) for s in SEEDS for a in ARCHS for m in ARMS6]
COL = {c: i for i, c in enumerate(COLS)}
MODEL_COLS = [(A, a, s) for A in ARCHS for a in ARMS6 for s in SEEDS]       # reader-floor column order (v8)
MCOL = {c: i for i, c in enumerate(MODEL_COLS)}
BRIDGE_SEEDS, BRIDGE_TOL = (11, 12), 0.02
EASY_MAP_A = {"STR_irr": ["Lines : Pseudopods", "Lines : Radial streaming"],
              "DaG_irr": ["Dots : Irregular", "Globules / Clods : Irregular"],
              "PIG_irr": ["Structureless : Blotch irregular"],
              "RS": ["Regression structures : Peppering / Granularity",
                     "Regression structures : Scarlike depigmentation"],
              "PN_atyp": ["Network : Atypical pigment network / Reticulation",
                          "Network : Broadened pigment network / Reticulation"],
              "VS_atyp": ["Vessels : Dotted", "Vessels : Linear irregular", "Vessels : Polymorphous"]}


def _finder(folder):
    def find(name, required=True):
        hits = sorted(glob.glob(os.path.join(folder, "**", name), recursive=True))
        if not hits:
            if required:
                raise FileNotFoundError(f"{name} not found under {folder}")
            return None
        return hits[0]
    return find


def _load_npz(path, REFD, what):
    q = np.load(path, allow_pickle=False)
    for r in REFS:
        if [str(x) for x in q[f"ids|{r}"]] != REFD[r]["ids"]:
            raise RuntimeError(f"Reference order differs between {what} and v5_refs.npz ({r}).")
    return {k: q[k] for k in q.files}


def load_refs(find):
    z = np.load(find("v5_refs.npz"), allow_pickle=False)
    REFD = {}
    for r in REFS:
        REFD[r] = dict(ids=[str(x) for x in z[f"ids|{r}"]], d=z[f"d|{r}"].astype(int), L=z[f"L|{r}"].astype(float))
    REFD["EASY"]["reads"] = z["reads|EASY"].astype(float)
    REFD["EASY"]["read_img"] = z["read_img|EASY"].astype(int)
    return REFD


def attach_extent(REFD, markups_path):
    """Per read and concept: number of superpixels in the union of the features mapped to the concept.
    Stops unless the marks rebuilt from markups.json equal the stored EASY reads, read by read."""
    with open(markups_path) as fh:
        mk = json.load(fh)
    rows, ext = [], []
    for iid in REFD["EASY"]["ids"]:
        for _, feats in mk[iid].items():
            rows.append([int(any(len(feats.get(t, [])) for t in EASY_MAP_A[c])) for c in CONCEPTS])
            ext.append([len(set().union(*[set(feats.get(t, [])) for t in EASY_MAP_A[c]])) for c in CONCEPTS])
    rows, ext = np.array(rows, float), np.array(ext, float)
    ri = np.repeat(np.arange(len(REFD["EASY"]["ids"])), [len(mk[i]) for i in REFD["EASY"]["ids"]])
    if rows.shape != REFD["EASY"]["reads"].shape or not np.array_equal(rows, REFD["EASY"]["reads"]) \
            or not np.array_equal(ri, REFD["EASY"]["read_img"]):
        raise RuntimeError("Implementation check failed: markups.json does not reproduce the stored EASY reads.")
    REFD["EASY"]["ext"] = ext


def bridge_rule(find, REFD, A0v5):
    """v6 protocol 5.1: Delta = O_EASY(C0f) - O_EASY(P1f) on the full EASY reference, per bridge seed; fires if the
    v6 re-training moves Delta by more than BRIDGE_TOL."""
    d, L = REFD["EASY"]["d"], REFD["EASY"]["L"]
    out = dict(seeds={}, tolerance=BRIDGE_TOL)
    for s in BRIDGE_SEEDS:
        p = find(f"v6_bridge_seed{s}.npz", required=False)
        if p is None:
            raise FileNotFoundError(f"v6_bridge_seed{s}.npz missing: the bridge rule must be applied first.")
        B = _load_npz(p, REFD, f"bridge seed {s}")
        vals = {}
        for src, Z in (("v5", A0v5[s]), ("v6", B)):
            S = np.stack([Z["P1f|EASY"], Z["C0f|EASY"]], 1).astype(float)
            m = concept_metrics(S, L, d)
            o = set_mean(m["offset"], [CI[c] for c in O_SET["EASY"]])
            vals[src] = dict(O_P1f=float(o[0]), O_C0f=float(o[1]), Delta=float(o[1] - o[0]))
        vals["abs_diff_Delta"] = abs(vals["v6"]["Delta"] - vals["v5"]["Delta"])
        vals["max_abs_logit_diff"] = float(max(np.abs(B[f"{a}|{r}"] - A0v5[s][f"{a}|{r}"]).max()
                                               for a in ("P1f", "C0f") for r in REFS))
        out["seeds"][s] = vals
    out["fired"] = any(v["abs_diff_Delta"] > BRIDGE_TOL for v in out["seeds"].values())
    return out


def load_inputs(folder):
    """Returns LOG {seed: {(arch, arm, ref): logits (n, NC)}}, REFD, bridge. Stops if the bridge rule fires."""
    find = _finder(folder)
    REFD = load_refs(find)
    attach_extent(REFD, find("markups.json"))
    A0v5 = {}
    for s in SEEDS:
        Z = _load_npz(find(f"v5_logits_seed{s}.npz"), REFD, f"v5 seed {s}")
        Za = _load_npz(find(f"v5a_logits_seed{s}.npz"), REFD, f"v5a seed {s}")
        A0v5[s] = {f"{a}|{r}": (Z if a != "SOFT" else Za)[f"{a}|{r}"] for a in ("DX", "P1f", "C0f", "SOFT") for r in REFS}
    bridge = bridge_rule(find, REFD, A0v5)
    if bridge["fired"]:
        raise RuntimeError("The v6 bridge rule fired; Phase 0 is specified for the v5/v5a A0 outputs.")
    LOG = {s: {} for s in SEEDS}
    for s in SEEDS:
        for r in REFS:
            for a in ("DX", "P1f", "C0f", "SOFT"):
                LOG[s][("A0", a, r)] = np.asarray(A0v5[s][f"{a}|{r}"], float)
        for A in NEW_ARCHS:
            Z = _load_npz(find(f"v6_logits_{A}_seed{s}.npz"), REFD, f"{A} seed {s}")
            for r in REFS:
                for a in ARMS6:
                    LOG[s][(A, a, r)] = np.asarray(Z[f"{a}|{r}"], float)
    return LOG, REFD, bridge


def score_matrix(LOG, r):
    """(n, len(COLS), NC); the A0 DX logit is repeated over concepts (diagnosis-only baseline)."""
    blocks = []
    for s, A, a in COLS:
        z = LOG[s][(A, a, r)]
        blocks.append(np.repeat(z[:, None], NC, 1) if a == "DX" else z)
    return np.stack(blocks, 1).astype(float)


def floor_data(LOG, REFD):
    """The reader-floor analysis data on EASY for the concepts K (as v8_floor.load)."""
    E = REFD["EASY"]
    n = len(E["d"])
    reads = [E["reads"][E["read_img"] == i][:, KJ] for i in range(n)]
    ext = [E["ext"][E["read_img"] == i][:, KJ] for i in range(n)]
    X = np.stack([LOG[s][(A, a, "EASY")][:, KJ] for A, a, s in MODEL_COLS], 1).astype(float)
    return make_data(E["d"], reads, ext, X, E["L"][:, KJ])
