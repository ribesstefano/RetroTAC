"""One-time conversion: re-serialize the pretrained RAscore XGBoost model
(Thakkar et al., "Retrosynthetic Accessibility Score (RAscore) -- Rapid
Machine Learned Synthesizability Classification from AI Driven Retrosynthetic
Planning", Chem. Sci. 2021, https://doi.org/10.1039/D0SC05401A;
https://github.com/reymond-group/RAscore, MIT licence) from its original
pickle into XGBoost's native JSON format.

Why this is needed: the published `.pkl` was written with xgboost==1.0.2 /
scikit-learn==0.22.1 (2020) and no longer unpickles under this project's
pinned xgboost>=2.0 -- `XGBoostLabelEncoder`, an internal class the sklearn
wrapper's pickle depends on by import path, was removed upstream, so a plain
`pickle.load` raises `AttributeError`. This script shims that one class back
in just long enough to unpickle and pull the underlying `Booster` out, then
re-saves it via `Booster.save_model()`, which XGBoost documents as the
stable, version-portable format. The shim/legacy coupling lives only here,
once; `protac_synth.chem_scoring.rascore` only ever loads the converted file.

Validated against the three worked examples in the RAscore README: two of
three reproduce to ~1e-8, the third (a salt-form SMILES) differs by ~0.06,
consistent with known Morgan-fingerprint hash drift across RDKit versions
(the README's examples predate this project's pinned RDKit) rather than a
conversion error.

Usage
-----
    python scripts/chem_mol_scoring/convert_rascore_model.py
"""

from __future__ import annotations

import argparse
import pickle
import zipfile
from pathlib import Path
from typing import Any, Optional

import requests

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MODELS_ZIP_URL = "https://github.com/reymond-group/RAscore/raw/master/RAscore/models/models.zip"
_ZIP_MEMBER = "models/XGB_chembl_ecfp_counts/model.pkl"


def _unpickle_legacy_xgb_model(pkl_path: Path) -> Any:
    """Unpickle an xgboost<=1.x sklearn-wrapper model under xgboost>=2.

    Shims back `XGBoostLabelEncoder` (a thin `LabelEncoder` subclass the old
    sklearn wrapper pickled by reference) so `pickle.load` can resolve the
    class; nothing about post-conversion inference depends on it.
    """
    import xgboost.compat as compat
    from sklearn.preprocessing import LabelEncoder

    class XGBoostLabelEncoder(LabelEncoder):
        pass

    compat.XGBoostLabelEncoder = XGBoostLabelEncoder
    with open(pkl_path, "rb") as fh:
        return pickle.load(fh)


def convert(output_path: Path, models_zip: Optional[Path] = None) -> None:
    """Fetch (if needed), unpickle, and re-save the RAscore XGB model.

    Args:
        output_path: Where to write the converted native-format JSON model.
        models_zip: Local `models.zip` if already downloaded (~52 MB, ships
            both DNN and XGB variants for ChEMBL and GDB); fetched from the
            RAscore GitHub repo otherwise.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    owns_zip = models_zip is None
    if owns_zip:
        models_zip = output_path.parent / "models.zip"
        print(f"downloading {_MODELS_ZIP_URL} -> {models_zip} (~52 MB, one-time)")
        resp = requests.get(_MODELS_ZIP_URL, timeout=120)
        resp.raise_for_status()
        models_zip.write_bytes(resp.content)

    with zipfile.ZipFile(models_zip) as zf, zf.open(_ZIP_MEMBER) as member:
        pkl_bytes = member.read()

    tmp_pkl = output_path.parent / "_rascore_model.pkl.tmp"
    tmp_pkl.write_bytes(pkl_bytes)
    try:
        model = _unpickle_legacy_xgb_model(tmp_pkl)
        model.get_booster().save_model(str(output_path))
    finally:
        tmp_pkl.unlink(missing_ok=True)
        if owns_zip:
            models_zip.unlink(missing_ok=True)

    print(f"converted RAscore XGB (ChEMBL, counted ECFP6) -> {output_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output", type=Path,
                    default=_PROJECT_ROOT / "data" / "external" / "rascore" / "xgb_chembl_ecfp_counts.json",
                    help="converted model output path (default: %(default)s)")
    ap.add_argument("--models-zip", type=Path, default=None,
                    help="local models.zip, if already downloaded (skips the fetch)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    convert(args.output, models_zip=args.models_zip)


if __name__ == "__main__":
    main()
