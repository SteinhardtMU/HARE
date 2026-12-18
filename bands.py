JWST_HST = dict(
    name       = "jwst_hst",
    band_names = [
        "HST_F435W", "HST_F606W", "HST_F814W",
        "NIRCam_F090W", "HST_F105W",
        "NIRCam_F115W", "NIRCam_F150W", "NIRCam_F200W",
        "NIRCam_F277W", "NIRCam_F356W", "NIRCam_F410M", "NIRCam_F444W",
    ],
    lam_eff = [
         4317.0,  5918.0,  8060.0,
         9000.0, 10551.0,
        11540.0, 15007.0, 19886.0,
        27617.0, 35682.0, 40820.0, 44036.0,
    ],
    flux_col    = lambda b: f"flux_{b}",
    err_col     = lambda b: f"err_{b}",
    has_col     = lambda b: f"has_{b}",
    description = (
        "12-band HST ACS + WFC3 + JWST NIRCam encoder. "
        "Pre-calibrated TAIL uses JWST NIRSpec spec-z (14,098 galaxies). "
    ),
)

ROMAN = dict(
    name       = "roman",
    band_names = [
        "Roman_F062", "Roman_F087", "Roman_F106", "Roman_F129",
        "Roman_F158", "Roman_F184", "Roman_F213",
    ],
    lam_eff = [6200.0, 8700.0, 10600.0, 12900.0, 15800.0, 18400.0, 21300.0],
    flux_col    = lambda b: f"flux_{b}",
    err_col     = lambda b: f"err_{b}",
    has_col     = lambda b: f"has_{b}",
    description = (
        "7-band Roman WFI encoder. "
        "Pre-calibrated TAIL uses synthetic galaxies. "
    ),
)

COSMOS_PREFIXES = {
    "CFHT_u": "CFHT_u", "HSC_g": "HSC_g", "HSC_r": "HSC_r",
    "HSC_i": "HSC_i",   "HSC_z": "HSC_z", "HSC_y": "HSC_y",
    "SC_B":  "SC_B",    "SC_V":  "SC_V",  "SC_rp": "SC_rp", "SC_ip": "SC_ip",
    "UVISTA_Y": "UVISTA_Y", "UVISTA_J": "UVISTA_J",
    "UVISTA_H": "UVISTA_H", "UVISTA_Ks": "UVISTA_Ks",
    "IRAC_CH1": "IRAC_CH1", "IRAC_CH2": "IRAC_CH2",
    "IRAC_CH3": "SPLASH_CH3",
    "IRAC_CH4": "SPLASH_CH4",
}

COSMOS_HAS_APER2 = {
    "CFHT_u", "HSC_g", "HSC_r", "HSC_i", "HSC_z", "HSC_y",
    "SC_B", "SC_V", "SC_rp", "SC_ip",
    "UVISTA_Y", "UVISTA_J", "UVISTA_H", "UVISTA_Ks",
}


def _cosmos_flux_col(b):
    p = COSMOS_PREFIXES[b]
    return f"{p}_FLUX_APER2" if b in COSMOS_HAS_APER2 else f"{p}_FLUX"


def _cosmos_err_col(b):
    p = COSMOS_PREFIXES[b]
    return f"{p}_FLUXERR_APER2" if b in COSMOS_HAS_APER2 else f"{p}_FLUXERR"


COSMOS2020 = dict(
    name       = "cosmos2020",
    band_names = [
        "CFHT_u",
        "HSC_g", "HSC_r", "HSC_i", "HSC_z", "HSC_y",
        "SC_B", "SC_V", "SC_rp", "SC_ip",
        "UVISTA_Y", "UVISTA_J", "UVISTA_H", "UVISTA_Ks",
        "IRAC_CH1", "IRAC_CH2", "IRAC_CH3", "IRAC_CH4",
    ],
    lam_eff = [
         3817.0,                                          # CFHT u
         4798.0,  6218.0,  7727.0,  8908.0,  9775.0,    # HSC grizy
         4448.0,  5470.0,  6276.0,  7671.0,              # Subaru BVr'i'
        10215.0, 12525.0, 16466.0, 21557.0,              # UVISTA YJHKs
        35634.0, 45110.0, 57593.0, 79594.0,              # IRAC ch1-4
    ],
    flux_col    = _cosmos_flux_col,
    err_col     = _cosmos_err_col,
    has_col     = None,
    description = (
        "18-band COSMOS2020 Classic encoder. "
        "Pre-calibrated TAIL uses half of COSMOS2020_CLASSIC_R1_v2.2 + C3R2 spec-z (34k galaxies). "
    ),
)

SURVEYS = {
    "jwst_hst":   JWST_HST,
    "roman":      ROMAN,
    "cosmos2020": COSMOS2020,
}


def get(name):
    if name not in SURVEYS:
        raise ValueError(f"Unknown survey {name!r}. Available: {list(SURVEYS)}")
    return SURVEYS[name]