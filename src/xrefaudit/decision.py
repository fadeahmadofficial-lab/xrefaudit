"""Locked decision rules, applied mechanically to classified contrasts.

replication_rule: the Paper 3 Phase 2 rule (protocol section 5), stated for any set of architectures. Checked in
order; the first that applies is the outcome:
  CONFIRMED        the primary contrast is EFFECT in the predicted direction in every architecture;
  CONFIRMED-SMALL  in every architecture Holm-adjusted p0 < alpha with the predicted sign, and at least one is
                   NEGLIGIBLE ("nonzero, smaller than delta");
  PARTIAL          EFFECT in the predicted direction in one architecture and no EFFECT in the opposite direction in
                   any other (the architecture is named);
  NOT CONFIRMED    otherwise.

Ported from Paper 3's p2_score.decision (sign = +1 there); the CONFIRMED-SMALL sentence is the protocol's.
"""
from .inference import ALPHA, is_effect


def replication_rule(res, archs, key="P2T_{A}", sign=+1, alpha=ALPHA, delta=0.03):
    st = {A: res[key.format(A=A)] for A in archs}
    eff_pred = {A: is_effect(st[A], sign) for A in archs}
    eff_opp = {A: is_effect(st[A], -sign) for A in archs}
    if all(eff_pred.values()):
        return "CONFIRMED", ""
    if all(st[A]["p0_used"] < alpha and st[A]["m"] * sign > 0 for A in archs) and \
            any(st[A]["class"] == "NEGLIGIBLE" and st[A]["detail"] == "nonzero, smaller than delta" for A in archs):
        return "CONFIRMED-SMALL", ("a dose-response in the predicted direction was found, smaller than the pre-set "
                                   f"delta = {delta:g} per unit lambda")
    for A in archs:
        others = [B for B in archs if B != A]
        if eff_pred[A] and not any(eff_opp[B] for B in others):
            return "PARTIAL", f"EFFECT {'>' if sign > 0 else '<'} 0 in {A} only"
    return "NOT CONFIRMED", ""
