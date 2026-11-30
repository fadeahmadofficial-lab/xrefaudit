"""Phase 0 engine substitution: runs Paper 3's locked Phase 0 scorer (phase0.py, unchanged, with Deviation 3's
TOL = 1e-9) after replacing every shared statistical function it uses with the XRefAudit version, then compares
the output with the recorded v9/results_phase0.json (SHA-256 123f15a5...) to within 1e-9.

What this shows: the package's estimands (AUROC, W, O, DCE), t distribution, VC-t, Holm and classification
reproduce Phase 0. What it does not show: the Phase 0-specific code (the transfer-gap T assembly in phase0.py, the
v6/v7 bootstrap drivers, the v8 reader-floor code) still runs from the legacy files here; porting those is separate.
Each substituted function counts its calls, so a function that was never used cannot pass silently.

Usage: python phase0_engine_substitution.py <legacy code dir> <protocol> <inputs dir> <v5 json> <v6 json> <v7 json>
                                            <results_phase0.json> <out dir>"""
import json
import os
import sys
from collections import Counter

code, protocol, in_dir, v5j, v6j, v7j, results, out_dir = sys.argv[1:9]
sys.path.insert(0, code)
import v5_lib_score as L5                                         # noqa: E402

import xrefaudit.estimands as E                                    # noqa: E402
import xrefaudit.inference as INF                                  # noqa: E402
import xrefaudit.tdist as TD                                       # noqa: E402
from xrefaudit.integrity import compare_results, sha256_file       # noqa: E402

RESULTS_SHA = "123f15a50ba412e96957cedba84e293eb90d482663808d5bb1357b3c11aad878"
CALLS = Counter()


def counted(name, fn):
    def w(*a, **k):
        CALLS[name] += 1
        return fn(*a, **k)
    return w


SUB = {"rank_avg_cols": E.rank_avg_cols, "auc_cols": E.auc_cols, "wauc_cols": E.wauc_cols,
       "concept_metrics_cols": lambda S, L, d, weights=None: E.concept_metrics(S, L, d, weights),
       "mset": lambda v, cols: E.set_mean(v, [L5.CI[c] for c in cols]),
       "_betacf": TD._betacf, "_betai": TD._betai, "norm_cdf": TD.norm_cdf, "t_cdf": TD.t_cdf, "t_ppf": TD.t_ppf,
       "vc_t": INF.vc_t, "holm": INF.holm, "classify": INF.classify, "finalize": INF.finalize,
       "is_effect": INF.is_effect}
ORIG = {name: getattr(L5, name) for name in SUB}
for name, fn in SUB.items():
    setattr(L5, name, counted(name, fn))
import v7_score_driver as V7                                       # noqa: E402  (imports after the patch)
ORIG["rates_and_dce"] = V7.rates_and_dce
V7.rates_and_dce = counted("rates_and_dce", lambda S, L, d, rule: E.rates_and_dce(S, L, d, [L5.CI[c] for c in L5.K], rule))
import phase0 as P0                                                # noqa: E402
P0.TOL = 1e-9                                                      # Deviation 3 (as phase0_run_dev3.py)

for mod in ("v6_score_driver", "v7_score_driver", "v8_floor", "phase0", "v5a_lib_extra", "v5_score_driver"):
    m = sys.modules[mod]
    for name in vars(m):                       # no module may still hold an original library function
        if any(getattr(m, name) is f for f in ORIG.values()):
            raise SystemExit(f"{mod}.{name} still refers to the original library function")

assert sha256_file(results) == RESULTS_SHA
got = json.loads(json.dumps(P0.main(protocol, in_dir, v5j, v6j, v7j, out_dir), default=float))
ref = json.load(open(results))
worst, bad = compare_results(got, ref, tol=1e-9, skip=("minutes",))
print("\nSubstituted functions and call counts:", dict(sorted(CALLS.items())))
unused = sorted((set(SUB) | {"rates_and_dce"}) - set(CALLS))
print("Not called directly (classify runs inside finalize, _betai/_betacf inside t_cdf; the rest are not used by Phase 0):", unused)
print(f"Phase 0 engine substitution: largest numeric difference {worst:.3e}; mismatches {len(bad)}")
for b in bad[:20]:
    print("  ", b)
json.dump(dict(worst=worst, mismatches=bad, calls=dict(CALLS), unused=unused), open(os.path.join(out_dir, "substitution_result.json"), "w"), indent=1)
sys.exit(1 if bad else 0)
