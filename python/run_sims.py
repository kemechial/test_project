import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PyLTSpice import SimRunner, SpiceEditor, RawRead  # may vary by version

LTSPICE_EXE = r"C:\Program Files\ADI\LTspice\LTspice.exe"
NETLIST = r"..\ltspice\netlists\buck_hello.cir"
RUN_DIR = r"..\ltspice\runs\buck_hello"

os.makedirs(RUN_DIR, exist_ok=True)

def run_one(vin, rload):
    editor = SpiceEditor(NETLIST)
    editor.set_parameter("VIN", vin)
    editor.set_parameter("RLOAD", rload)

    runner = SimRunner(output_folder=RUN_DIR, simulator=LTSPICE_EXE)
    raw_path, log_path = runner.run_now(editor)

    raw = RawRead(raw_path)
    t = raw.get_trace("time").get_wave()
    vout = raw.get_trace("V(vout)").get_wave()
    iin = raw.get_trace("I(V1)").get_wave()

    # compute metrics over the last 40% of sim (avoid startup)
    t0 = t[int(0.6*len(t))]
    mask = t >= t0
    vout_avg = float(np.mean(vout[mask]))
    vout_pp = float(np.max(vout[mask]) - np.min(vout[mask]))

    # crude power estimate (sign conventions can vary; sanity-check)
    pin = float(np.mean(vin * iin[mask]))
    pout = float(np.mean((vout[mask]**2) / rload))
    eff = pout / pin if pin > 1e-9 else np.nan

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

VIN_LIST = [8, 12, 16]
RLOAD_LIST = [2, 5, 10]

rows = []
for vin in VIN_LIST:
    for rload in RLOAD_LIST:
        rows.append(run_one(vin, rload))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RUN_DIR, "metrics.csv"), index=False)
print(df)

# Example plot: Vout_avg vs load for each VIN
plt.figure()
for vin in VIN_LIST:
    sub = df[df["VIN"] == vin].sort_values("RLOAD")
    plt.plot(sub["RLOAD"], sub["VOUT_AVG"], marker="o", label=f"VIN={vin}V")
plt.xlabel("RLOAD (ohm)")
plt.ylabel("VOUT_AVG (V)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "vout_avg_vs_rload.png"), dpi=200)
plt.show()