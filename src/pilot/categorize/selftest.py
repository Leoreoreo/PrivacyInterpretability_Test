"""Does the scoring code recover a known answer? Made-up activations only.   $PY -m pilot.categorize.selftest"""
import numpy as np

from pilot.categorize.common import CFG
from pilot.categorize.score import by_layer, extras, fit, gates


def world(kind, n=177, L=6, d=256, seed=0):
    """kind 'good': a shared direction, true state s in [0, 1] per case, small noise. 'caseshift': the same, but adding any sentence moves each case by its own amount
    along the direction. 'own': every case has its own direction. The signal is strongest at layer 4."""
    r = np.random.default_rng(seed)
    g = np.array([f"p{i // 2}" for i in range(n)])
    s = r.beta(.6, .9, n)
    v = np.linalg.qr(r.normal(size=(d, L)))[0].T
    own = r.normal(size=(n, L, d))
    own /= np.linalg.norm(own, axis=-1, keepdims=True)
    amp = np.array([0, 1, 2, 3, 6, 3])[:L]
    base = r.normal(size=(n, L, d)) * 4 / np.sqrt(d) + r.normal(size=(n, L, 1)) * 5 * v[None]         # cases differ a lot, also along the direction
    scale = np.exp(r.normal(0, .25, n))
    shift = r.normal(0, 1.2 if kind == "caseshift" else 0, n)

    def make(state, sentence):
        dirn = own if kind == "own" else v[None]
        x = base + ((state * scale)[:, None] * amp)[..., None] * dirn + (shift * sentence)[:, None, None] * amp[None, :, None] * v[None] + r.normal(size=(n, L, d)) * .25
        return x.astype(np.float32)
    four = lambda a, b: np.stack([np.stack([make(a, 1), make(a, 1)], 1), np.stack([make(b, 1), make(b, 1)], 1)], 1)      # noqa: E731
    z, o = np.zeros(n), np.ones(n)
    A = dict(unm=make(s, 0), neu=make(s, 1), cons=four(z, o), traj=four(np.clip(s - .2, 0, 1), np.clip(s + .2, 0, 1)), meet=four(s, s))
    T = (r.random(n) < .15 + .5 * s).astype(float)
    return A, g, s, T


for kind in ("good", "caseshift", "own"):
    A, g, s, T = world(kind)
    F = fit(A, g)
    R, N, ok, den, p = gates(F, A, g, T)
    X = extras(F, A, N, ok, None)
    print(f"{kind:10s} layers {F['layer']} scorable {ok.sum()} | N vs truth r = {np.corrcoef(N['unm'][ok], s[ok])[0, 1]:.2f} | G1 {R['G1']['share']['point']:.2f} G2 {R['G2']['mean_difference']['point']:+.2f}, r {R['G2']['correlation']['point']:.2f} "
          f"G3 {R['G3']['correlation']:.2f} G4 {R['G4']['difference']['lo']:+.2f} | passed", {k: v["passed"] for k, v in R.items()}, "| across orders %.2f" % X["one_name_order"]["sentence form"]["unmodified_with_itself"]["point"])
print(by_layer(F, A, g).round(2).head(2).to_string())
assert CFG["folds"] == 5
