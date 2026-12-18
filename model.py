import hashlib

import jax
import jax.numpy as jnp
import numpy as np

LATENT_DIM = 32
HIDDEN = (512, 512, 256)
N_MIX = 5
Z_MAX = 12.0
REPRESENTATIONS = ("asinh", "anchor")

ANCHOR_WINDOW = (4000.0, 10000.0)


def anchor_index(lam_eff):
    lam = np.asarray(lam_eff)
    idx = np.nonzero((lam > ANCHOR_WINDOW[0]) & (lam < ANCHOR_WINDOW[1]))[0]
    return idx if len(idx) else np.arange(len(lam))


def input_dim(n_bands, representation):
    return 3 * n_bands + (1 if representation == "anchor" else 0)


def make_input(f, sigma, mask, representation, lam_eff=None):
    f = np.asarray(f, np.float64)
    s = np.asarray(sigma, np.float64)
    m = np.asarray(mask, np.float64)

    if representation == "asinh":
        s_safe   = np.where(m > 0, np.maximum(s, 1e-8), 1.0)
        snr_like = np.arcsinh(f / (2.0 * s_safe)) * m
        log_sig  = np.log10(s_safe) * m
        out = np.concatenate([snr_like, log_sig, m], axis=1)

    elif representation == "anchor":
        if lam_eff is None:
            raise ValueError("anchor representation needs lam_eff")
        fo  = f * m
        ai  = anchor_index(lam_eff)
        has = m[:, ai].sum(1, keepdims=True) > 0
        # no anchor band observed -> constant scale, not a fallback over
        # whatever is observed (which would reintroduce mask dependence)
        scale = np.sqrt(np.sum(fo[:, ai] ** 2, axis=1, keepdims=True))
        scale = np.maximum(np.where(has, scale, 1.0), 1e-6)
        out = np.concatenate([fo / scale, (s * m) / scale, m,
                              np.log10(scale)], axis=1)
    else:
        raise ValueError(f"unknown representation {representation!r}")

    out = out.astype(np.float32)
    assert np.isfinite(out).all(), "non-finite value entering the network"
    return out


def fingerprint(params, latent, representation, bands):
    h = hashlib.sha256()
    for k in sorted(params):
        v = params[k]
        if isinstance(v, dict):
            for kk in sorted(v):
                h.update(kk.encode())
                h.update(np.ascontiguousarray(v[kk], dtype=np.float32).tobytes())
        else:
            h.update(k.encode())
            h.update(np.ascontiguousarray(v, dtype=np.float32).tobytes())
    h.update(repr((int(latent), str(representation), list(bands))).encode())
    return h.hexdigest()[:16]


def _dense(key, i, o):
    return {"w": jax.random.normal(key, (i, o)) * jnp.sqrt(2.0 / i),
            "b": jnp.zeros(o)}


def _ln(d):
    return {"g": jnp.ones(d), "b": jnp.zeros(d)}


def init_params(key, n_in, latent=LATENT_DIM, hidden=HIDDEN, n_mix=N_MIX):
    k = jax.random.split(key, 6)
    p = {}
    dims = (n_in,) + tuple(hidden)
    for i in range(len(hidden)):
        p[f"e{i}"]   = _dense(k[i], dims[i], dims[i + 1])
        p[f"eln{i}"] = _ln(dims[i + 1])
    p["elat"] = _dense(k[3], hidden[-1], latent)
    p["z0"]   = _dense(k[4], latent, 128)
    p["zln"]  = _ln(128)
    p["z1"]   = _dense(k[5], 128, 3 * n_mix)
    return p


def _lin(x, layer):
    return x @ layer["w"] + layer["b"]


def _norm(x, layer, eps=1e-5):
    mu = jnp.mean(x, -1, keepdims=True)
    v  = jnp.var(x,  -1, keepdims=True)
    return layer["g"] * (x - mu) / jnp.sqrt(v + eps) + layer["b"]


def encode(p, x, n_hidden=len(HIDDEN)):
    """Input -> latent."""
    h = x
    for i in range(n_hidden):
        h = jax.nn.gelu(_norm(_lin(h, p[f"e{i}"]), p[f"eln{i}"]))
    return _lin(h, p["elat"])


def z_head(p, z):
    h = jax.nn.gelu(_norm(_lin(z, p["z0"]), p["zln"]))
    return _lin(h, p["z1"])


def mdn_nll(out, z_true, n_mix=N_MIX):
    logit, mu, logs = jnp.split(out, 3, axis=-1)
    logw  = jax.nn.log_softmax(logit, axis=-1)
    mu    = jax.nn.sigmoid(mu) * Z_MAX
    logs  = jnp.clip(logs, -6.0, 1.0)
    zt    = z_true[:, None]
    lp    = -0.5 * ((zt - mu) / jnp.exp(logs)) ** 2 - logs - 0.5 * jnp.log(2 * jnp.pi)
    return -jnp.mean(jax.scipy.special.logsumexp(logw + lp, axis=-1))