import re
import subprocess
from pathlib import Path
import pandas as pd

LTSPICE_EXE = r"C:\Program Files\ADI\LTspice\LTspice.exe"

ROOT = Path(__file__).resolve().parents[1]
ASC  = ROOT / "ltspice" / "schematics" / "buck_hello_step.asc"
LOG  = ASC.with_suffix(".log")
OUT  = ROOT / "results" / "metrics.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)


def run_ltspice(asc_path: Path) -> None:
    cmd = [LTSPICE_EXE, "-b", "-run", str(asc_path)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"LTspice failed ({p.returncode}).\n"
            f"STDOUT:\n{p.stdout}\n\nSTDERR:\n{p.stderr}"
        )


def parse_meas_tables(log_path: Path) -> pd.DataFrame:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()

    # -------- parse step announcements in encounter order --------
    # Example: ".step vin=8 rload=2"
    step_line_re = re.compile(r"^\s*\.step\s+(.*)$", re.IGNORECASE)
    kv_re = re.compile(r"(\w+)\s*=\s*([^\s]+)")

    step_params = []
    for ln in lines:
        m = step_line_re.match(ln)
        if not m:
            continue
        rest = m.group(1)
        d = {k.upper(): v for k, v in kv_re.findall(rest)}
        step_params.append(d)

    steps_by_idx = {i + 1: step_params[i] for i in range(len(step_params))}

    # -------- parse measurement blocks --------
    # Example:
    # Measurement: vout_avg
    #    1  2.8278  0.003  0.005
    meas_start_re = re.compile(r"^\s*Measurement:\s*(\S+)\s*$", re.IGNORECASE)
    row_re = re.compile(r"^\s*(\d+)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b")

    meas = {}  # meas_name -> {step_idx -> value}
    current = None

    for ln in lines:
        m = meas_start_re.match(ln)
        if m:
            current = m.group(1).strip()
            meas.setdefault(current, {})
            continue

        if current:
            rm = row_re.match(ln)
            if rm:
                step_idx = int(rm.group(1))
                val = float(rm.group(2))
                meas[current][step_idx] = val

    # -------- join into dataframe --------
    rows = []
    meas_names = sorted(meas.keys())
    for step_idx in sorted(steps_by_idx.keys()):
        r = {"STEP": step_idx}
        r.update(steps_by_idx[step_idx])  # VIN/RLOAD as strings
        for mn in meas_names:
            r[mn] = meas[mn].get(step_idx, float("nan"))
        rows.append(r)

    df = pd.DataFrame(rows)

    # convert stepped params to numeric if present
    for col in ["VIN", "RLOAD"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


if __name__ == "__main__":
    run_ltspice(ASC)
    if not LOG.exists():
        raise FileNotFoundError(f"Expected .log not found: {LOG}")

    df = parse_meas_tables(LOG)

    # optional derived metrics from your current three measurements
    # (Pin uses sign convention: I(V1) negative when sourcing)
    if {"VIN", "RLOAD", "vout_avg", "iin_avg"}.issubset(df.columns):
        df["pin_w"] = -df["VIN"] * df["iin_avg"]
        df["pout_w_est"] = (df["vout_avg"] ** 2) / df["RLOAD"]
        df["eff_est"] = df["pout_w_est"] / df["pin_w"]

    df = df.sort_values(["VIN", "RLOAD"], na_position="last")
    df.to_csv(OUT, index=False)
    print(df)
    print(f"Saved: {OUT}")