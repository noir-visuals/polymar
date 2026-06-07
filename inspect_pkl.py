"""
Run from your project root:
    python inspect_pkl.py

Shows exactly what module path is stored in the pkl bytes,
then patches it if needed.
"""
import os, sys, shutil, joblib

pkl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "btc_xgboost_v1.pkl")

with open(pkl_path, "rb") as f:
    raw = f.read()

# Find PlattCalibratedXGB in the raw bytes and show context
idx = raw.find(b"PlattCalibratedXGB")
if idx == -1:
    print("PlattCalibratedXGB not found in pkl — this is a plain XGBoost model, not wrapped.")
    print("You need to retrain: python btc_predictor/train.py")
    sys.exit(1)

# Show 40 bytes before and after to see the module name
context = raw[max(0, idx-40):idx+30]
print(f"Raw bytes around class name:")
print(repr(context))
print()

# Extract the module name — it's the string before PlattCalibratedXGB
# Find the last \x8c before PlattCalibratedXGB (SHORT_BINUNICODE opcode)
search_start = max(0, idx - 40)
chunk = raw[search_start:idx]
last_opcode = chunk.rfind(b"\x8c")
if last_opcode != -1:
    str_len = chunk[last_opcode + 1]
    module_name = chunk[last_opcode + 2: last_opcode + 2 + str_len].decode("utf-8", errors="replace")
    print(f"Stored module name: '{module_name}'")
    print()

    if module_name == "__main__":
        print("BROKEN — stored as __main__, needs patching.")
        # Build exact old and new byte sequences
        old = b"\x8c" + bytes([str_len]) + module_name.encode() + b"\x94\x8c\x12PlattCalibratedXGB"
        correct = "btc_predictor.calibration"
        new = b"\x8c" + bytes([len(correct)]) + correct.encode() + b"\x94\x8c\x12PlattCalibratedXGB"

        if old not in raw:
            # Try without \x94 separator
            old = b"\x8c" + bytes([str_len]) + module_name.encode() + b"\x8c\x12PlattCalibratedXGB"
            new = b"\x8c" + bytes([len(correct)]) + correct.encode() + b"\x8c\x12PlattCalibratedXGB"

        if old in raw:
            backup = pkl_path + ".bak"
            shutil.copy(pkl_path, backup)
            print(f"Backup: {backup}")
            patched = raw.replace(old, new)
            with open(pkl_path, "wb") as f:
                f.write(patched)
            print("Patched. Verifying...")

            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from btc_predictor.calibration import PlattCalibratedXGB
            model = joblib.load(pkl_path)
            print(f"Load OK: {type(model).__name__} | module: {type(model).__module__}")
            joblib.dump(model, pkl_path)
            print("Re-saved cleanly.")
            print()
            print("DONE. Run py run.py now.")
        else:
            print("Could not build patch pattern. Printing full hex around class name:")
            print(raw[max(0,idx-50):idx+30].hex())
            print()
            print("Please paste the hex output here so we can fix it manually,")
            print("OR just retrain: python btc_predictor/train.py")
    elif module_name == "btc_predictor.calibration":
        print("Module name is already correct.")
        print("The problem is sys.path when bot_engine loads.")
        print("Run this to diagnose:")
        print("  python -c \"import sys; sys.path.insert(0,''); import bot_engine\"")
    else:
        print(f"Unexpected module: '{module_name}'")
        print("Retrain: python btc_predictor/train.py")
