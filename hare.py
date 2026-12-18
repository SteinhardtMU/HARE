import os
import pickle
import numpy as np

import bands as _bands
import tail as _tail

_HERE = os.path.dirname(os.path.abspath(__file__))

_ENCODER_FILE = {
    "jwst_hst":   os.path.join(_HERE, "encoders", "jwst_hst_121526_encoder.pkl"),
    "roman":      os.path.join(_HERE, "encoders", "roman_121526_encoder.pkl"),
    "cosmos2020": os.path.join(_HERE, "encoders", "cosmos2020_121526_encoder.pkl"),
}
_TAIL_FILE = {
    "jwst_hst":   os.path.join(_HERE, "tails", "jwst_hst_121526_tail.pkl"),
    "roman":      os.path.join(_HERE, "tails", "roman_121526_tail.pkl"),
    "cosmos2020": os.path.join(_HERE, "tails", "cosmos2020_121526_tail.pkl"),
}


class HareModel:
    """Loaded HARE encoder + TAIL. Use hare.load() rather than constructing directly."""

    def __init__(self, survey_name, encoder_dict, tail_dict):
        import jax
        import jax.numpy as jnp
        import model as M

        self.survey      = _bands.get(survey_name)
        self._enc_dict   = encoder_dict
        self._encoder_id = M.fingerprint(
            encoder_dict["params"],
            encoder_dict["latent"],
            encoder_dict["representation"],
            encoder_dict["bands"],
        )

        p_jax        = jax.tree_util.tree_map(jnp.array, encoder_dict["params"])
        n_hid        = encoder_dict["n_hidden"]
        self._enc_fn = jax.jit(lambda x: M.encode(p_jax, x, n_hid))
        self._rep    = encoder_dict["representation"]
        self._lam    = encoder_dict["lam_eff"]

        self._tail_models   = tail_dict["xgb_models"]
        self._dropout_rates = tail_dict.get("dropout_rates")
        self._tail_meta     = {k: v for k, v in tail_dict.items()
                               if k != "xgb_models"}

        tail_enc_id = tail_dict.get("encoder_id")
        if tail_enc_id is not None and tail_enc_id != self._encoder_id:
            raise ValueError(
                "Encoder fingerprint does not match TAIL — "
                "use the matching tail for this encoder.")

    def _encode(self, F, E, mask, batch=50_000):
        import jax.numpy as jnp
        import model as M
        out = []
        for i in range(0, len(F), batch):
            x = M.make_input(
                F[i:i+batch], E[i:i+batch], mask[i:i+batch],
                self._rep, self._lam)
            out.append(np.array(self._enc_fn(jnp.array(x))))
        return np.concatenate(out, 0)

    def predict(self, F, E, mask):
        if not self._tail_models:
            raise RuntimeError(
                "No TAIL loaded. Call model.calibrate(F, E, mask, z_spec) first, "
                "or reload with hare.load(survey) to use the pre-calibrated TAIL.")
        F    = np.asarray(F,    np.float32)
        E    = np.asarray(E,    np.float32)
        mask = np.asarray(mask, bool)
        return _tail._predict(self._tail_models, self._encode(F, E, mask))

    def calibrate(self, F, E, mask, z_spec,
                  field=None, srcid=None,
                  dropout_rates=None,
                  verbose=True):
        _tail.calibrate(self, F, E, mask, z_spec,
                        field=field, srcid=srcid,
                        dropout_rates=dropout_rates,
                        verbose=verbose)

    def survey_info(self):
        survey_info(self.survey["name"])


def load(survey_name, encoder_path=None, tail_path=None):
    """Load encoder + TAIL for a survey ("jwst_hst", "roman", or "cosmos2020").

    tail_path=False loads the encoder only, for recalibration scripts.
    """
    _bands.get(survey_name)

    if encoder_path is None:
        encoder_path = _ENCODER_FILE[survey_name]

    skip_tail = tail_path is False
    if not skip_tail and tail_path is None:
        tail_path = _TAIL_FILE[survey_name]

    if not os.path.exists(encoder_path):
        raise FileNotFoundError(
            f"encoder file not found: {encoder_path}\n"
            "Make sure you have cloned the full repo including the encoders/ folder.")

    if not skip_tail and not os.path.exists(tail_path):
        raise FileNotFoundError(
            f"tail file not found: {tail_path}\n"
            "Make sure the tails/ folder is present, or pass tail_path=False "
            "to load the encoder only and generate a tail with model.calibrate().")

    with open(encoder_path, "rb") as f:
        enc = pickle.load(f)

    if skip_tail:
        tail_dict = dict(
            xgb_models=[], encoder_id=None, survey=survey_name,
            n_spec=0, z_range=(0.0, 0.0), dropout_rates=None,
            description="no tail loaded — call model.calibrate() to fit one",
        )
    else:
        tail_dict = _tail.load(tail_path)

    return HareModel(survey_name, enc, tail_dict)


def save_tail(model, path):
    _tail.save(model, path)


def load_catalog(fits_path, survey_name, hdu=1):
    from astropy.table import Table
    t      = Table.read(fits_path, hdu=hdu)
    survey = _bands.get(survey_name)
    bands  = survey["band_names"]
    n, nb  = len(t), len(bands)

    F    = np.zeros((n, nb), np.float32)
    E    = np.zeros((n, nb), np.float32)
    mask = np.zeros((n, nb), bool)

    for j, b in enumerate(bands):
        fc = survey["flux_col"](b)
        ec = survey["err_col"](b)
        hc = survey["has_col"](b) if survey["has_col"] is not None else None

        if fc not in t.colnames:
            continue

        flux = np.asarray(t[fc], np.float32)
        err  = np.asarray(t[ec], np.float32)

        if hc is not None and hc in t.colnames:
            ok = np.asarray(t[hc], bool) & (err > 0)
        else:
            # COSMOS2020 has no flag column; infer detection from finite flux
            ok = np.isfinite(flux) & np.isfinite(err) & (err > 0) & (np.abs(flux) < 1e9)

        F[ok, j]    = flux[ok]
        E[ok, j]    = err[ok]
        mask[ok, j] = True

    return F, E, mask, t


def survey_info(survey_name):
    s = _bands.get(survey_name)
    print(f"\nSurvey : {s['name']}")
    print(f"Info   : {s['description']}\n")
    print(f"  {'Band':<18}  {'lam_eff (Å)':>12}  flux column")
    for b, lam in zip(s["band_names"], s["lam_eff"]):
        print(f"  {b:<18}  {lam:>12.0f}  {s['flux_col'](b)}")
    if s["has_col"] is None:
        print("\n  Detection: inferred from finite flux + positive error (no flag column)")
    else:
        print(f"\n  Detection flag column: {s['has_col'](s['band_names'][0])} (pattern)")