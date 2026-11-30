"""Paper 3 Phase 0: loading and checking the scoring inputs.

Inputs (searched recursively under one folder): v5_refs.npz (the three references: image ids, diagnosis, labels;
EASY's individual reads), markups.json (EASY superpixel markups), v5_logits_seed<s>.npz and v5a_logits_seed<s>.npz
(A0), v6_bridge_seed11/12.npz (A0 re-trained in the v6 environment, for the bridge rule),
v6_logits_<A1|A2|A3>_seed<s>.npz; s = 11-18.

Checks that stop the analysis: every input file equals its recorded SHA-256 (RECORDED_INPUTS); every model file lists the reference images in the same order as v5_refs.npz;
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
from ..integrity import StopCheckFailed, sha256_file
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
# SHA-256 of every input file the analysis reads, as recorded for the v9 Phase 0 run (44 files; v4_monet.npz is
# not read). load_inputs stops before computing anything if any file is missing or differs.
RECORDED_INPUTS = {
    "markups.json": "b9d63dbff0f9f34755807b6df79476a57f6953faa88e3aa5bab3dd204fc9798e",
    "v5_logits_seed11.npz": "1052d4298696de2d81ada06bc3d78b139ff7a5e674acc6da8a315d8e194a54b2",
    "v5_logits_seed12.npz": "de1354f102a9bd94928a1851a0200807b058dfa54dbde826c1e4dba7547abdfd",
    "v5_logits_seed13.npz": "c3c3934d577ecb2123ffb3638b05b0ddd301dddffcbf97e2f81cd2ba990770ea",
    "v5_logits_seed14.npz": "a8abf99b1a4da5a167e9726b641635847378e1f14c8e7496fbfdee3ef7d6061f",
    "v5_logits_seed15.npz": "8883e9748a3d0babd562203593f529c8f1a486e252ea97e82ba26e769937f633",
    "v5_logits_seed16.npz": "c25f13620e0ecf21acbc933f592889a50c8ea34c7ec124de8d163981eaf181a8",
    "v5_logits_seed17.npz": "561087af90707bb80ef1455dde4680b5cb9cb452a07059fbce1e50b8744e43a1",
    "v5_logits_seed18.npz": "a8f7f2ffa89406eb0429bc3d2494eb13d247192c94295712eb562263be11ac11",
    "v5_refs.npz": "3f3d409cd1942fba6b88c9a865bdd54071b27fa8a864954a40f55c13cf671848",
    "v5a_logits_seed11.npz": "bbf9817522a3531507b4145b476d43f69c89cd4624099c8d196cef1bd4b6a17f",
    "v5a_logits_seed12.npz": "b6afe93c7a476fe92e201072168e5c697f187a68a815f8d1f3ec67b4163a3de3",
    "v5a_logits_seed13.npz": "a2fd3508fb5fed2ff42bdd4056e4b7f84f12ca8a851df1ca824d09192e5b84eb",
    "v5a_logits_seed14.npz": "91b69f0393b29677492eff6017f5bb441063de58219e505feadf07e10d459d3f",
    "v5a_logits_seed15.npz": "4edec082ec418f361ae91b02edb37688726b9db556fc33ee553a342417110ad0",
    "v5a_logits_seed16.npz": "fbec61fea4df4fa129c49b13db667c5d0ffb81ca3042338302a538f03dd63de6",
    "v5a_logits_seed17.npz": "7f8b220d5f0ac17b8c31559b7dbcaa0e1d38a0722905e291e76e50abb7eb8096",
    "v5a_logits_seed18.npz": "95b74842ce669b767393ba737dd0d32b6419b677dec8185b90220d3abf033376",
    "v6_bridge_seed11.npz": "b5d475547d369962445fd53379e69423c878c5156e5e08dd337d2cd9c226e078",
    "v6_bridge_seed12.npz": "50cb5350447dc5b19d8d284b37438d124eaf2ca415fe61f3ec13b6b2a32dc7e3",
    "v6_logits_A1_seed11.npz": "0e41324a7cf3768a47909b25bd2e7de2c21f2883bd60a9ca81bcb168404147be",
    "v6_logits_A1_seed12.npz": "1111cccc215b5ad3b06c5b41015c8f64eb2967f97c824e0cf5fde6c1b2fd9c11",
    "v6_logits_A1_seed13.npz": "02f1fac964c7f21ed38d613caa6eb84af03b859944288228f645b9e1666b706b",
    "v6_logits_A1_seed14.npz": "87c0fd3e9eb58f4aba117eb56f47d8519c6b276df4d314ac3b4040ecefe73b94",
    "v6_logits_A1_seed15.npz": "58fcb1bced1aedcf76e9ef015a07fb46e73619215bcfe9e3aaeaa023a040f568",
    "v6_logits_A1_seed16.npz": "710211bd21b482cf448da618b1df28b4f63829792f49961df7b27009faecb05c",
    "v6_logits_A1_seed17.npz": "bd119dd660f58b74d163952ada50a0ab4eea876ded3d44286b487d52eab80492",
    "v6_logits_A1_seed18.npz": "1e4b96139cc41e930face79337e26db3914ebd8f94eecaedffa8bad58c0dce42",
    "v6_logits_A2_seed11.npz": "ebb106a341f35ea5a3c55faf84f083efd33f5c8a76e3b196383cd6c8752cc7bf",
    "v6_logits_A2_seed12.npz": "dadc412d2649ed1651ad83743e61b04207209afa1f63c32096a8ce4498b86706",
    "v6_logits_A2_seed13.npz": "2cf524c4a608adf20ec5c68352a5ffd7aa454c511c4b3e601d2d89f6e2e532f3",
    "v6_logits_A2_seed14.npz": "77a8fcfd7766b5fd5efd9a4e44bb3c3a5ded4398f56111529d06cc230d5ef561",
    "v6_logits_A2_seed15.npz": "c6449d3d498f8692cf5159af64c3350a1f0e627b6145ce76afe8f359e973987e",
    "v6_logits_A2_seed16.npz": "c7811c75f434504fff351096596a5313057c83ceabe68b636408fd98af6e48d7",
    "v6_logits_A2_seed17.npz": "3638194614994eff0ef7aa71631bf353ec4f73a58a3a126b13f170334723e64b",
    "v6_logits_A2_seed18.npz": "bbe051019d38b82aadcd7538c3cf54d1d203a9450d6ec63d42a9f371193eabda",
    "v6_logits_A3_seed11.npz": "a5348b304e5358b9a69cc9fe0e1d80e1417e14e0cf642190cb35714628e94fc2",
    "v6_logits_A3_seed12.npz": "9cbba41450d3b76bffa0bd8b75f65911bc8f1ab73d3451e2eb01bce036f0ee5e",
    "v6_logits_A3_seed13.npz": "6021e574eee785a8daef36bf49e6c8747af00cad1dc07e23f6936d115d0739f9",
    "v6_logits_A3_seed14.npz": "3ae56ef860e59726a999910c3984ff79e76aff9cc1dd3f049b3fcf13dee3db16",
    "v6_logits_A3_seed15.npz": "96b16ee0915cf989461347cf49a7ae9344c3fea720be5a7232cb647d1d9570ac",
    "v6_logits_A3_seed16.npz": "739b6b8b8ca3b4230e264ad8e9f27cac0c4c3b199b8595ff121f394bcb6a1f58",
    "v6_logits_A3_seed17.npz": "cee2350cdef9ba8520a82b5300bd58ef18ef6c0da8e2b9d17c967066c94132fc",
    "v6_logits_A3_seed18.npz": "d96cada20efd8af4cd39bb67402c4e118351ed400e8d27f34574f94827a491a1",
}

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


def verify_inputs(find, recorded=None):
    """Stop-check: every recorded input file is found and equals its recorded SHA-256. Returns {name: SHA-256}."""
    recorded = RECORDED_INPUTS if recorded is None else recorded
    got = {}
    for name, want in recorded.items():
        p = find(name, required=False)
        if p is None:
            raise StopCheckFailed(f"input {name} is missing.")
        got[name] = sha256_file(p)
        if got[name] != want:
            raise StopCheckFailed(f"input {name} differs from the recorded SHA-256.")
    return got


def load_inputs(folder):
    """Returns LOG {seed: {(arch, arm, ref): logits (n, NC)}}, REFD, bridge. Stops before reading any array if an
    input file is missing or differs from its recorded SHA-256, and stops if the bridge rule fires."""
    find = _finder(folder)
    verify_inputs(find)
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
