import pickle
import numpy as np

_XGB_PARAMS = dict(
    n_estimators=2000, learning_rate=0.03, max_depth=7,
    min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=1.0, tree_method="hist", n_jobs=-1,
    early_stopping_rounds=80,
)

_N_FOLDS     = 5
_CELL_ZBINS  = [0, 1, 2, 3, 4, 6, 8, 10, 99]
_WEIGHT_BINS = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 12)]
_N_AUG       = 4
_MIN_BANDS   = 3


def _stratified_parts(field, z, group, n_parts):
    zb = np.digitize(z, _CELL_ZBINS) - 1
    _, first, inv = np.unique(group, return_index=True, return_inverse=True)
    g_field, g_zb, g_z = field[first], zb[first], z[first]
    part_g = np.empty(len(first), np.int16)
    pos = 0
    for f in np.unique(g_field):
        for b in np.unique(g_zb):
            idx = np.nonzero((g_field == f) & (g_zb == b))[0]
            if not len(idx):
                continue
            idx = idx[np.lexsort((idx, g_z[idx]))]
            part_g[idx] = (pos + np.arange(len(idx))) % n_parts
            pos = (pos + len(idx)) % n_parts
    return part_g[inv]


def _equalised_weights(z):
    w = np.ones(len(z), np.float32)
    counts = [((z >= lo) & (z < hi)).sum() for lo, hi in _WEIGHT_BINS]
    n_max  = max(counts)
    for (lo, hi), n in zip(_WEIGHT_BINS, counts):
        if n > 0:
            w[(z >= lo) & (z < hi)] = n_max / n
    return w


def _augment(encode_fn, F, E, mask, z, dropout_rates, band_names, rng, n_copies):
    drop_p  = np.array([dropout_rates.get(b, 0.0) for b in band_names], np.float32)
    all_lat = [encode_fn(F, E, mask)]
    all_z   = [z]
    n = len(z)
    for _ in range(n_copies):
        keep = (rng.random((n, len(band_names))) >= drop_p[None, :]) & mask
        ok   = keep.sum(1) >= _MIN_BANDS
        if ok.sum() == 0:
            continue
        F_a = np.where(keep[ok], F[ok], 0.0).astype(np.float32)
        E_a = np.where(keep[ok], E[ok], 0.0).astype(np.float32)
        all_lat.append(encode_fn(F_a, E_a, keep[ok]))
        all_z.append(z[ok])
    return np.concatenate(all_lat, 0), np.concatenate(all_z, 0)


def calibrate(model, F, E, mask, z_spec,
              field=None, srcid=None,
              dropout_rates=None,
              n_aug_copies=_N_AUG,
              verbose=True,
              seed=42):
    try:
        from xgboost import XGBRegressor
    except ImportError:
        raise SystemExit("xgboost required:  pip install xgboost")

    rng        = np.random.default_rng(seed)
    n          = len(z_spec)
    band_names = model.survey["band_names"]

    if field is None:
        field = np.full(n, "field0")
    if srcid is None:
        srcid = np.arange(n, dtype=np.int64)

    if dropout_rates is None:
        dropout_rates = {b: float(1.0 - mask[:, i].mean())
                         for i, b in enumerate(band_names)}
        if verbose:
            nonzero = {b: v for b, v in dropout_rates.items() if v > 0.001}
            if nonzero:
                print("  Auto-measured dropout rates: "
                      + "  ".join(f"{b}={v:.2f}" for b, v in nonzero.items()))

    group  = np.char.add(np.char.add(field.astype(str), ":"), srcid.astype(str))
    cvfold = _stratified_parts(field, z_spec, group, _N_FOLDS)
    z_cv   = np.full(n, np.nan, np.float32)
    xgb_models = []

    lat_clean = model._encode(F, E, mask)

    if verbose:
        print(f"  Calibrating TAIL: {n:,} spec-z galaxies, "
              f"{_N_FOLDS}-fold CV + {n_aug_copies}× dropout augmentation ...")

    for k in range(_N_FOLDS):
        te      = cvfold == k
        tr_idx  = np.nonzero(~te)[0]
        part    = _stratified_parts(field[tr_idx], z_spec[tr_idx],
                                    group[tr_idx], 20)
        itr_idx = tr_idx[part >= 3]
        iva_idx = tr_idx[part < 3]

        lat_tr, z_tr = _augment(
            model._encode,
            F[itr_idx], E[itr_idx], mask[itr_idx], z_spec[itr_idx],
            dropout_rates, band_names, rng, n_aug_copies)

        if verbose:
            n_aug = len(z_tr) - len(itr_idx)
            print(f"    fold {k}: {len(itr_idx):,} train "
                  f"+ {n_aug:,} augmented  |  {te.sum():,} test")

        m = XGBRegressor(**_XGB_PARAMS)
        m.fit(lat_tr, z_tr,
              sample_weight=_equalised_weights(z_tr),
              eval_set=[(lat_clean[iva_idx], z_spec[iva_idx])],
              sample_weight_eval_set=[np.ones(len(iva_idx), np.float32)],
              verbose=False)
        z_cv[te] = m.predict(lat_clean[te])
        xgb_models.append(m)

        if verbose:
            eta = np.mean(np.abs(
                (z_cv[te] - z_spec[te]) / (1 + z_spec[te])) > 0.15)
            print(f"      trees {m.best_iteration + 1}  η={eta:.1%}")

    model._tail_models   = xgb_models
    model._dropout_rates = dropout_rates
    model.z_cv           = z_cv
    model._tail_meta = dict(
        encoder_id=model._encoder_id, survey=model.survey["name"],
        n_spec=int(n), z_range=(float(z_spec.min()), float(z_spec.max())),
        dropout_rates=dropout_rates, description="User-calibrated TAIL",
    )

    if verbose:
        ok   = np.isfinite(z_cv)
        dz   = (z_cv[ok] - z_spec[ok]) / (1 + z_spec[ok])
        eta  = np.mean(np.abs(dz) > 0.15)
        nmad = 1.4826 * np.median(np.abs(dz - np.median(dz)))
        print(f"\n  Overall (out-of-sample):  η={eta:.1%}  NMAD={nmad:.4f}")


def save(model, path):
    if not hasattr(model, '_tail_models'):
        raise ValueError("No TAIL attached — run model.calibrate() first.")
    tail_dict = dict(xgb_models=model._tail_models, **model._tail_meta)
    with open(path, "wb") as f:
        pickle.dump(tail_dict, f)
    print(f"TAIL saved: {path}")


def load(path, encoder_id=None):
    with open(path, "rb") as f:
        d = pickle.load(f)
    if encoder_id is not None and d.get("encoder_id") != encoder_id:
        raise ValueError(
            f"TAIL encoder_id {d.get('encoder_id')!r} does not match "
            f"encoder {encoder_id!r}.")
    return d


def _predict(tail_models, latents):
    preds = np.stack([m.predict(latents).astype(np.float32)
                      for m in tail_models], 0)
    return preds.mean(0)