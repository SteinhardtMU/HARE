\----- HARE — Heterogeneous Architecture for Representation-based Estimation -----



HARE predicts photometric redshifts from multi-band flux catalogs using a pre-trained encoder (EARS) and a lightweight XGBoost regression head (TAIL) calibrated on spectroscopic redshifts.  No template fitting or physical models are needed.



Pre-trained encoders (encoders/) and TAILs (tails/) are available for three surveys:



cosmos2020: COSMOS2020 catalog (Weaver et al. 2022), 18 total bands

jwst\_hst: HST ACS WFC3 + JWST bands, 12 total bands

roman: Simulated roman 7-band survey



&#x20;

\----- Installation -----



No compilation is needed, but you will need to pip install numpy astropy xgboost jax 





\----- Quick start -----



import hare

# Load encoder + pre-calibrated TAIL
model = hare.load("jwst\_hst")          # or "roman", "cosmos2020"

# Predict  (F, E, mask are (N, n\_bands) arrays; fluxes in µJy)

F, E, mask, table = hare.load\_catalog("my\_catalog.fits", "jwst\_hst")
z\_phot = model.predict(F, E, mask)







\----- Fine-tuning the TAIL on your own spec-z -----



The pre-calibrated TAILs were fit on survey data as described in the accompanying paper.  


If you have your own spec-z subset, you can recalibrate:



model = hare.load("jwst\_hst") # Or any other starting set of bands
model.calibrate(F\_cal, E\_cal, mask\_cal, z\_spec)

z\_phot = model.predict(F\_new, E\_new, mask\_new)

# Save the new TAIL to reuse later
hare.save\_tail(model, "mysurvey\_tail.pkl")

# Reload next time
model = hare.load("jwst\_hst", tail\_path="mysurvey\_tail.pkl")


Dropout augmentation rates are determined from your mask, so it handles surveys with partial band coverage naturally.

## 

\----- Demo -----

The demo runs on the COSMOS2020 Classic catalog (COSMOS2020\_CLASSIC\_R1\_v2.2\_p3.fits) and specz catalog (cosmos\_specz.fits), which are not part of this GitHub and should be downloaded directly from the COSMOS collaboration website.



You can then run the demo with:


python demo/cosmos2020\_comparison.py    --catalog COSMOS2020\_CLASSIC\_R1\_v2.2\_p3.fits    --specz   cosmos\_specz.fits


or by setting the paths in the demo file.





\----- Citing HARE -----



If you use HARE in published work, please cite Steinhardt, Hubenschmidt, \& Yu 2026 (in prep.); final paper citation to be added at release

