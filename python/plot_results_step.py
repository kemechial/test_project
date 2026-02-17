from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Robust import (PyLTSpice vs spicelib packaging)
try:
    from PyLTSpice import RawRead
except Exception:
    from spicelib.raw.raw_read import RawRead


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

METRICS_CSV = RESULTS_DIR / "metrics.csv"

# Single stepped RAW produced by: ltspice/schematics/buck_hello_step.asc
STEPPED_RAW = ROOT / "ltspice" / "schematics" / "buck_hello_step.raw"


def get_trace_obj(raw: RawRead, name_variants):
    """Return trace object (not wave) trying multiple possible names."""
    last_err = None
    for nm in name_variants:
        try:
            return raw.get_trace(nm)
        except Exception as e:
            last_err = e
    raise last_err


def wave_for_step(trace_obj, step_idx_1based: int):
    """
    Extract waveform for a specific step from a stepped .raw.
    Handles common PyLTSpice/spicelib RawRead API variants.
    """
    s0 = int(step_idx_1based) - 1

    # Variant A: trace.get_wave(step=<0-based>)
    try:
        w = trace_obj.get_wave(step=s0)
        return np.asarray(w)
    except TypeError:
        pass
    except Exception:
        pass

    # Variant B: trace.get_wave(step=<1-based>) (rare)
    try:
        w = trace_obj.get_wave(step=step_idx_1based)
        return np.asarray(w)
    except TypeError:
        pass
    except Exception:
        pass

    # Variant C: trace.get_wave() returns list-of-steps or 2D array
    w = np.asarray(trace_obj.get_wave())

    if w.ndim == 1:
        # Unstepped (or library already selected a step)
        return w

    if w.ndim == 2:
        # Assume shape (nsteps, nsamples)
        return w[s0, :]

    raise RuntimeError(f"Unsupported wave shape from RawRead: {w.shape}")


def plot_summary(df: pd.DataFrame):
    # Your CSV uses lowercase measurement names from LTspice log
    vout_avg_col = "vout_avg"
    ripple_col = "vout_ripple_pp"

    # 1) VOUT avg vs RLOAD for each VIN
    fig, ax = plt.subplots()
    for vin, sub in df.groupby("VIN"):
        sub = sub.sort_values("RLOAD")
        ax.plot(sub["RLOAD"], sub[vout_avg_col], marker="o", label=f"VIN={vin:g} V")
    ax.set_xlabel("RLOAD (ohm)")
    ax.set_ylabel("VOUT avg (V)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "summary_vout_avg_vs_rload.png", dpi=200)

    # 2) Ripple vs RLOAD for each VIN
    fig, ax = plt.subplots()
    for vin, sub in df.groupby("VIN"):
        sub = sub.sort_values("RLOAD")
        ax.plot(sub["RLOAD"], sub[ripple_col], marker="o", label=f"VIN={vin:g} V")
    ax.set_xlabel("RLOAD (ohm)")
    ax.set_ylabel("VOUT ripple pk-pk (V)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "summary_ripple_vs_rload.png", dpi=200)

    # 3) Efficiency estimate vs RLOAD for each VIN (from derived columns)
    if "eff_est" in df.columns:
        fig, ax = plt.subplots()
        for vin, sub in df.groupby("VIN"):
            sub = sub.sort_values("RLOAD")
            ax.plot(sub["RLOAD"], 100.0 * sub["eff_est"], marker="o", label=f"VIN={vin:g} V")
        ax.set_xlabel("RLOAD (ohm)")
        ax.set_ylabel("Efficiency estimate (%)")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "summary_eff_vs_rload.png", dpi=200)


def plot_vout_overlays(df: pd.DataFrame, vin_to_plot: float = 12.0):
    """
    Overlay V(VOUT) for all RLOAD at a chosen VIN using ONE stepped .raw.
    Uses df['STEP'] to select the correct waveform per curve.
    """
    if "STEP" not in df.columns:
        raise ValueError("metrics.csv must contain a STEP column.")

    sub = df[np.isclose(df["VIN"].astype(float), float(vin_to_plot))].copy()
    if sub.empty:
        raise ValueError(f"No rows found for VIN={vin_to_plot}. Available VIN: {sorted(df['VIN'].unique())}")

    if not STEPPED_RAW.exists():
        raise FileNotFoundError(f"Stepped raw not found: {STEPPED_RAW}")

    raw = RawRead(str(STEPPED_RAW))
    t_tr = get_trace_obj(raw, ["time", "Time"])
    v_tr = get_trace_obj(raw, ["V(vout)", "V(VOUT)"])

    fig, ax = plt.subplots()
    for _, row in sub.sort_values("RLOAD").iterrows():
        step_idx = int(row["STEP"])
        t = wave_for_step(t_tr, step_idx)
        v = wave_for_step(v_tr, step_idx)
        ax.plot(t * 1e3, v, label=f"RLOAD={row['RLOAD']}Ω (step {step_idx})")

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("VOUT (V)")
    ax.set_title(f"VOUT overlays (stepped raw) @ VIN={vin_to_plot:g} V")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"waveform_vout_overlays_VIN{vin_to_plot:g}.png", dpi=200)


if __name__ == "__main__":
    df = pd.read_csv(METRICS_CSV)

    # Ensure numeric types for grouping/sorting
    df["VIN"] = pd.to_numeric(df["VIN"], errors="coerce")
    df["RLOAD"] = pd.to_numeric(df["RLOAD"], errors="coerce")
    df["STEP"] = pd.to_numeric(df["STEP"], errors="coerce").astype("Int64")

    plot_summary(df)
    plot_vout_overlays(df, vin_to_plot=12.0)

    print("Saved plots under:", RESULTS_DIR)
