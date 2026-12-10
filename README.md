# SHINE exports: Merrimack Valley parcels

Built 2026-12-10 19:55 UTC from MassGIS Level 3 (23 towns, 168,563 taxable lots).

- `land_value` includes estimated condo land where `condo_land_imputed = 1` (assessor figure in `assessor_land_value`).
- `refined`: Vacant / Underdeveloped / Parking Lot, else blank (built).
- `nbhd_median_land_psf_300m`: median land $/sqft of lots within 300 m.
- `lat`/`lon`: a point inside the lot (not a survey location).
- Assessed values, not appraisals; boundaries are tax-map parcels, not surveys.
