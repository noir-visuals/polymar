"""
Run from your project root:
    py fix_pkl_final.py
"""
import os, sys, shutil, joblib, struct

pkl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "btc_xgboost_v1.pkl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

with open(pkl_path, "rb") as f:
    raw = f.read()

old_mod = b"__main__"
new_mod = b"btc_predictor.calibration"
delta   = len(new_mod) - len(old_mod)  # +17

old_bytes = b"\x8c" + bytes([len(old_mod)]) + old_mod + b"\x94\x8c\x12PlattCalibratedXGB"
new_bytes = b"\x8c" + bytes([len(new_mod)]) + new_mod + b"\x94\x8c\x12PlattCalibratedXGB"

if old_bytes not in raw:
    print("Pattern not found — pkl may already be correct or uses a different format.")
    print("Try retraining: py btc_predictor/train.py")
    sys.exit(1)

# 1. Patch module name
patched = raw.replace(old_bytes, new_bytes)

# 2. Update FRAME length header (pickle protocol 4+)
if patched[2:3] == b"\x95":
    old_frame = struct.unpack_from("<Q", patched, 3)[0]
    new_frame  = old_frame + delta
    patched    = patched[:3] + struct.pack("<Q", new_frame) + patched[11:]
    print(f"Frame size updated: {old_frame} -> {new_frame}")

shutil.copy(pkl_path, pkl_path + ".bak")
with open(pkl_path, "wb") as f:
    f.write(patched)

# Verify
from btc_predictor.calibration import PlattCalibratedXGB
model = joblib.load(pkl_path)
print(f"Verified: {type(model).__name__} | {type(model).__module__}")
joblib.dump(model, pkl_path)
print("Done. Run py run.py")
