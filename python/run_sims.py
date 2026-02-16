import os
import subprocess
import numpy as np
import pandas as pd

# ---- Robust imports across PyLTSpice/spicelib packaging ----
try:
    # many installs re-export these from PyLTSpice
    from PyLTSpice import SpiceEditor, RawRead
except Exception:
    # fallback if they are only in spicelib
    from spicelib import SpiceEditor
    from spicelib.raw.raw_read import RawRead


LTSPICE_EXE = r"C:\Program Files\ADI\LTspice\LTspice.exe"

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root (python/ is one level down)
TEMPLATE_CIR = ROOT / "ltspice" / "netlists" / "buck_hello.cir"
RUN_DIR      = ROOT / "ltspice" / "runs" / "buck_hello"
RESULTS_DIR  = ROOT / "results"

RUN_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_one(vin, rload):
    # Create a unique netlist per run
    run_name = f"buck_VIN{vin}_R{rload}".replace(".", "p")
    cir_path = os.path.join(RUN_DIR, run_name + ".cir")

    # Edit parameters into the per-run netlist
    ed = SpiceEditor(TEMPLATE_CIR)
    ed.set_parameter("VIN", vin)
    ed.set_parameter("RLOAD", rload)
    ed.save_netlist(cir_path)

    # Run LTspice in batch
    cmd = [LTSPICE_EXE, "-b", "-run", cir_path]
    subprocess.run(cmd, check=True)

    raw_path = cir_path.replace(".cir", ".raw")
    log_path = cir_path.replace(".cir", ".log")

    # Read waveforms
    raw = RawRead(raw_path)

    # Be tolerant to case differences
    def trace(name_variants):
        last_err = None
        for nm in name_variants:
            try:
                return raw.get_trace(nm).get_wave()
            except Exception as e:
                last_err = e
        raise last_err

    t    = trace(["time"])
    vout = trace(["V(vout)", "V(VOUT)"])
    iin  = trace(["I(V1)", "I(v1)"])

    # Metrics over final portion of sim to avoid startup
    idx0 = int(0.6 * len(t))
    vout_ss = vout[idx0:]
    iin_ss  = iin[idx0:]

    vout_avg = float(np.mean(vout_ss))
    vout_pp  = float(np.max(vout_ss) - np.min(vout_ss))

    # Note: LTspice current through a voltage source is defined from + to - terminal.
    # Often input current comes out negative, so take Pin = -VIN * mean(I(V1))
    pin  = float(-vin * np.mean(iin_ss))
    pout = float(np.mean((vout_ss ** 2) / rload))
    eff  = pout / pin if pin > 1e-9 else np.nan

    return {
        "VIN": vin,
        "RLOAD": rload,
        "VOUT_AVG": vout_avg,
        "VOUT_RIPPLE_PP": vout_pp,
        "PIN_W": pin,
        "POUT_W": pout,
        "EFF": eff,
        "raw": raw_path,
        "log": log_path,
    }


if __name__ == "__main__":
    VIN_LIST = [8, 12, 16]
    RLOAD_LIST = [2, 5, 10]

    rows = []
    for vin in VIN_LIST:
        for rload in RLOAD_LIST:
            rows.append(run_one(vin, rload))

    df = pd.DataFrame(rows).sort_values(["VIN", "RLOAD"])
    out_csv = os.path.join(RESULTS_DIR, "metrics.csv")
    df.to_csv(out_csv, index=False)
    print(df)
    print(f"\nSaved: {out_csv}")