from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Robust imports (depends on how PyLTSpice/spicelib is packaged)
try:
    from PyLTSpice import RawRead
except Exception:
    from spicelib.raw.raw_read import RawRead


ROOT = Path(__file__).resolve().parents[1]     # project root (python/ is one level down)
RESULTS_DIR = ROOT / "results"
RUN_DIR = ROOT / "ltspice" / "runs" / "buck_hello"

METRICS_CSV = RESULTS_DIR / "metrics.csv"


def get_trace(raw: RawRead, name_variants):
    """Try multiple possible trace names (case differences etc.)."""
    last_err = None
    for nm in name_variants:
        try:
            return raw.get_trace(nm).get_wave()
        except Exception as e:
            last_err = e
    raise last_err


def plot_summary(df: pd.DataFrame):
    # 1) VOUT_AVG vs RLOAD for each VIN
    fig, ax = plt.subplots()
    for vin, sub in df.groupby("VIN"):
        sub = sub.sort_values("RLOAD")
        ax.plot(sub["RLOAD"], sub["VOUT_AVG"], marker="o", label=f"VIN={vin:g} V")
    ax.set_xlabel("RLOAD (ohm)")
    ax.set_ylabel("VOUT_AVG (V)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "summary_vout_avg_vs_rload.png", dpi=200)

    # 2) Ripple vs RLOAD for each VIN
    fig, ax = plt.subplots()
    for vin, sub in df.groupby("VIN"):
        sub = sub.sort_values("RLOAD")
        ax.plot(sub["RLOAD"], sub["VOUT_RIPPLE_PP"], marker="o", label=f"VIN={vin:g} V")
    ax.set_xlabel("RLOAD (ohm)")
    ax.set_ylabel("VOUT ripple pk-pk (V)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "summary_ripple_vs_rload.png", dpi=200)


def plot_waveform_overlays(df: pd.DataFrame, vin_to_plot=12.0):
    """
    Overlay V(vout) for different RLOAD at a chosen VIN.
    Assumes df contains a 'raw' column with file paths (absolute or relative).
    """
    sub = df[np.isclose(df["VIN"].astype(float), float(vin_to_plot))].copy()
    if sub.empty:
        raise ValueError(f"No rows found for VIN={vin_to_plot}. Available VIN: {sorted(df['VIN'].unique())}")

    fig, ax = plt.subplots()

    for _, row in sub.sort_values("RLOAD").iterrows():
        raw_path = Path(row["raw"])
        if not raw_path.is_absolute():
            raw_path = (ROOT / raw_path).resolve()

        raw = RawRead(str(raw_path))
        t = get_trace(raw, ["time"])
        vout = get_trace(raw, ["V(vout)", "V(VOUT)"])

        ax.plot(t * 1e3, vout, label=f"RLOAD={row['RLOAD']}Ω")

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("VOUT (V)")
    ax.set_title(f"VOUT overlays @ VIN={vin_to_plot:g} V")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"waveform_vout_overlays_VIN{vin_to_plot:g}.png", dpi=200)


if __name__ == "__main__":
    df = pd.read_csv(METRICS_CSV)

    # Summary plots from the CSV
    plot_summary(df)

    # Waveform overlay example
    plot_waveform_overlays(df, vin_to_plot=12.0)

    print("Saved plots under:", RESULTS_DIR)