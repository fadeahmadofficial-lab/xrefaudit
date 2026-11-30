"""Power planner: before (more) training, can this audit reach a conclusion?

Works from variance components, which come from a pilot audit or an earlier result (from_result), or are entered
directly. The VC-t standard error of a contrast is
    se^2 = v_img + sd_seed^2 / S
where v_img is the image-bootstrap variance of the seed mean and sd_seed the spread of the per-seed values. With the
reference image sets scaled by a factor k (k = 2: twice the images), v_img is projected as v_img / k (bootstrap
variance of a mean-type statistic is inversely proportional to the number of images; for AUROC-type estimands this
is an approximation, checked against simulation in tests/test_planner.py). With S' seeds, the seed term is
sd_seed^2 / S'. Degrees of freedom follow VC-t's Satterthwaite rule.

Outputs, at a two-sided level alpha (divided by family_size for the strictest Holm step when asked):
  mde        smallest true effect detected (EFFECT) with the target power
  power      probability of EFFECT in the true effect's direction, for a given true effect
  p_negligible  probability that a true effect of the given size is classified NEGLIGIBLE at margin delta
  negligible_attainable  whether NEGLIGIBLE is possible at all (it needs se < delta / t_{1-alpha})
  image_scale_for_negligible  the k that makes NEGLIGIBLE attainable, or None if more images cannot (seed term too
                large: more seeds are needed)
The planner uses a shifted Student t for power (the usual approximation to the noncentral t).
"""
import math

from .inference import ALPHA, DELTA
from .tdist import t_cdf, t_ppf


def from_result(st):
    """Variance components from an XRefAudit statistics dict (vc_t or transfer_gap output):
    returns dict(v_img, sd_seed, n_seeds)."""
    v_img = st["v_img"] if "v_img" in st else st["v_img_ind"] + st["v_img_src"]
    return dict(v_img=float(v_img), sd_seed=float(st["sd_seed"]), n_seeds=len(st["per_seed"]))


def project(v_img, sd_seed, n_seeds, image_scale=1.0, seeds=None):
    """Projected se and df with the images scaled by image_scale and `seeds` seeds (default: unchanged)."""
    S = n_seeds if seeds is None else seeds
    vi = v_img / image_scale
    vs = sd_seed ** 2 / S
    se = math.sqrt(vi + vs)
    nu = 1e6 if vs == 0 else min(1e6, se ** 4 / (vs ** 2 / (S - 1)))
    return se, nu


def power(effect, se, nu, alpha=ALPHA):
    """P(EFFECT in the direction of `effect`) for a two-sided test at alpha."""
    tq = t_ppf(1 - alpha / 2, nu)
    return 1 - t_cdf(tq - abs(effect) / se, nu)


def mde(se, nu, alpha=ALPHA, target_power=0.80):
    return (t_ppf(1 - alpha / 2, nu) + t_ppf(target_power, nu)) * se


def p_negligible(effect, se, nu, delta=DELTA, alpha=ALPHA):
    """P(NEGLIGIBLE): the TOST passes when |m| < delta - t_{1-alpha} se."""
    w = delta - t_ppf(1 - alpha, nu) * se
    if w <= 0:
        return 0.0
    return max(0.0, t_cdf((w - effect) / se, nu) - t_cdf((-w - effect) / se, nu))


def plan(v_img, sd_seed, n_seeds, effect=None, delta=DELTA, alpha=ALPHA, target_power=0.80, family_size=1,
         image_scale=1.0, seeds=None):
    """One planning row. family_size > 1 uses alpha / family_size (the strictest Holm step) for EFFECT."""
    se, nu = project(v_img, sd_seed, n_seeds, image_scale, seeds)
    a = alpha / family_size
    out = dict(se=se, nu=nu, image_scale=image_scale, seeds=n_seeds if seeds is None else seeds,
               mde=mde(se, nu, a, target_power), alpha_effect=a, delta=delta,
               negligible_attainable=t_ppf(1 - alpha, nu) * se < delta,
               se_needed_for_negligible=delta / t_ppf(1 - alpha, nu))
    if effect is not None:
        out["power"] = power(effect, se, nu, a)
        out["p_negligible"] = p_negligible(effect, se, nu, delta, alpha)
    out["image_scale_for_negligible"] = image_scale_for_negligible(v_img, sd_seed, out["seeds"], delta, alpha)
    return out


def image_scale_for_negligible(v_img, sd_seed, seeds, delta=DELTA, alpha=ALPHA):
    """Smallest image scale k at which NEGLIGIBLE becomes attainable (t_{1-alpha, df} se < delta), with df from
    VC-t's Satterthwaite rule at that k; None if even unlimited images do not suffice (more seeds are needed)."""
    def ok(k):
        se, nu = project(v_img, sd_seed, seeds, k)
        return t_ppf(1 - alpha, nu) * se < delta
    if not ok(1e12):
        return None
    lo, hi = 1e-6, 1e12
    if ok(lo):
        return lo
    for _ in range(200):                     # bisection on log k
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
        if hi / lo < 1 + 1e-9:
            break
    return hi
