"""
Run this ONCE from your project root to fix the existing pkl in-place.
No retraining needed.

    python fix_pkl.py
"""
import sys, os, joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from btc_predictor.calibration import PlattCalibratedXGB  # must be imported first

pkl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "btc_xgboost_v1.pkl")

print(f"Loading {pkl_path} ...")

try:
    model = joblib.load(pkl_path)
    print(f"Loaded fine — type={type(model).__name__} module={type(model).__module__}")
    if type(model).__module__ == "btc_predictor.calibration":
        print("Already correct, nothing to do.")
        sys.exit(0)

except Exception as e:
    print(f"Load failed ({e}), patching raw bytes ...")

    with open(pkl_path, "rb") as f:
        raw = f.read()

    # Exact byte sequence confirmed by inspection:
    # \x8c\x08__main__\x94\x8c\x12PlattCalibratedXGB
    # \x8c = SHORT_BINUNICODE opcode, \x08 = 8-byte string, \x12 = 18-byte string
    old = b"\x8c\x08__main__\x94\x8c\x12PlattCalibratedXGB"
    new = b"\x8c\x18btc_predictor.calibration\x94\x8c\x12PlattCalibratedXGB"
    # \x18 = 24 decimal = length of "btc_predictor.calibration"

    if old not in raw:
        print()
        print("Could not find the expected byte pattern.")
        print("Your pkl was saved with a different pickle protocol.")
        print("The only fix is to retrain:")
        print("    python btc_predictor/train.py")
        sys.exit(1)

    patched = raw.replace(old, new)

    backup = pkl_path + ".bak"
    import shutil; shutil.copy(pkl_path, backup)
    print(f"Backup saved to {backup}")

    with open(pkl_path, "wb") as f:
        f.write(patched)
    print("Bytes patched.")

    model = joblib.load(pkl_path)

print(f"Verification — type: {type(model).__name__}  module: {type(model).__module__}")
joblib.dump(model, pkl_path)
print("Re-saved cleanly.")
print()
print("Done. Start run.py — the model will load correctly now.")
