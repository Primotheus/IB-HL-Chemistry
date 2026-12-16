"""
Overlay unknown samples on an existing calibration curve.

1. Choose a calibration results file (the Analysis_Results.csv made by
   calibration_analysis.py).
2. Choose the CSV with the sample spectra (same "Data Set N:..." column format).
3. Each sample is read at the calibration wavelength, converted to a concentration
   with the calibration line, and plotted on top of the calibration curve.

Everything is saved in the same folder as the chosen calibration.
"""

import os
import re
import tkinter as tk
from tkinter import filedialog

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# SETTINGS
# ==========================================

SPECTRA_XLIM = None             # e.g. (380, 750); None shows the full wavelength range
SAVE_OVER_ORIGINAL_PLOT = False # True also overwrites 03_Calibration_Curve.png in the calibration folder
MAX_INDIVIDUAL_SAMPLES = 10     # above this, samples share one legend entry / colour


# ==========================================
# HELPERS
# ==========================================

WL_PATTERN = re.compile(r"^\s*Data Set\s*(\d+)\s*:\s*Wavelength\s*\(nm\)\s*$", re.IGNORECASE)
ABS_PATTERN = re.compile(r"^\s*Data Set\s*(\d+)\s*:\s*Absorbance\s*$", re.IGNORECASE)


def select_csv(root, title):
    path = filedialog.askopenfilename(
        parent=root,
        title=title,
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
    )
    if not path:
        raise SystemExit("No file selected.")
    return path


def detect_datasets(columns):
    """Return a sorted list of (dataset_number, wavelength_col, absorbance_col)."""
    wl_cols, abs_cols = {}, {}
    for col in columns:
        m = WL_PATTERN.match(str(col))
        if m:
            wl_cols[int(m.group(1))] = col
        m = ABS_PATTERN.match(str(col))
        if m:
            abs_cols[int(m.group(1))] = col

    complete = sorted(set(wl_cols) & set(abs_cols))
    incomplete = sorted(set(wl_cols) ^ set(abs_cols))
    if incomplete:
        print(f"Warning: data sets {incomplete} are missing a wavelength or absorbance column and were skipped.")
    if not complete:
        raise ValueError(
            "No 'Data Set N:Wavelength(nm)' / 'Data Set N:Absorbance' column pairs found. "
            "Check the CSV column names."
        )
    return [(n, wl_cols[n], abs_cols[n]) for n in complete]


def load_spectra(data, datasets):
    spectra = []
    for n, wl_col, abs_col in datasets:
        spectrum = pd.DataFrame({
            "Wavelength": pd.to_numeric(data[wl_col], errors="coerce"),
            "Absorbance": pd.to_numeric(data[abs_col], errors="coerce"),
        }).dropna().sort_values("Wavelength").reset_index(drop=True)
        if spectrum.empty:
            raise ValueError(f"Data Set {n} contains no numeric data.")
        spectra.append(spectrum)
    return spectra


def nearest_point(spectrum, target_wl, name):
    wl = spectrum["Wavelength"].to_numpy()
    ab = spectrum["Absorbance"].to_numpy()
    i = np.argmin(np.abs(wl - target_wl))
    if abs(wl[i] - target_wl) > 2:
        print(f"Warning: {name}: nearest wavelength to {target_wl:.1f} nm is {wl[i]:.1f} nm.")
    return wl[i], ab[i]


# ==========================================
# CALIBRATION
# ==========================================

def load_calibration(path):
    """
    Read the standards from an Analysis_Results.csv and refit the calibration line.
    Works with the current column names and the older "Absorbance at ... nm" layout.
    """
    df = pd.read_csv(path)

    conc_col = next((c for c in df.columns if re.match(r"^\s*Concentration\s*\(", str(c))), None)
    abs_col = "Calibration absorbance" if "Calibration absorbance" in df.columns else next(
        (c for c in df.columns if str(c).startswith("Absorbance at")), None
    )
    wl_col = next(
        (c for c in ("Calibration wavelength (nm)", "Measurement wavelength used (nm)") if c in df.columns),
        None,
    )

    if conc_col is None or abs_col is None or wl_col is None:
        raise ValueError(
            "This doesn't look like a calibration results file. Choose the "
            "Analysis_Results.csv made by calibration_analysis.py.\n"
            f"Columns found: {list(df.columns)}"
        )

    m = re.match(r"^\s*Concentration\s*\((.*)\)\s*$", str(conc_col))
    unit = m.group(1) if m else ""

    cal = pd.DataFrame({
        "x": pd.to_numeric(df[conc_col], errors="coerce"),
        "y": pd.to_numeric(df[abs_col], errors="coerce"),
        "wl": pd.to_numeric(df[wl_col], errors="coerce"),
    }).dropna()

    if len(cal) < 2 or np.ptp(cal["x"]) == 0:
        raise ValueError("The calibration file needs at least 2 standards with different concentrations.")

    x, y = cal["x"].to_numpy(), cal["y"].to_numpy()
    n = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    if slope == 0:
        raise ValueError("The calibration slope is zero, so concentrations can't be calculated.")

    residuals = y - (slope * x + intercept)
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)

    wl_values = cal["wl"].to_numpy()
    wl_mean = float(wl_values.mean())
    varied = bool(np.ptp(wl_values) > 0)

    return {
        "x": x, "y": y, "n": n, "unit": unit,
        "slope": slope, "intercept": intercept,
        "r_squared": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "s_err": np.sqrt(ss_res / (n - 2)) if n > 2 else np.nan,
        "sxx": np.sum((x - x.mean()) ** 2),
        "y_mean": y.mean(),
        "wl": wl_mean,
        "wl_text": f"{'~' if varied else ''}{wl_mean:.1f} nm",
    }


def predict_concentration(a, cal):
    """Inverse prediction: concentration and its standard error for absorbance a."""
    conc = (a - cal["intercept"]) / cal["slope"]
    se = np.nan
    if not np.isnan(cal["s_err"]):
        se = cal["s_err"] / abs(cal["slope"]) * np.sqrt(
            1 + 1 / cal["n"] + (a - cal["y_mean"]) ** 2 / (cal["slope"] ** 2 * cal["sxx"])
        )
    return conc, se


def range_check(a, cal):
    if a < cal["y"].min():
        return "Below lowest standard"
    if a > cal["y"].max():
        return "Above highest standard"
    return "Within calibration range"


def analyze_samples(spectra, names, cal):
    unit = cal["unit"]
    rows = []
    for spectrum, name in zip(spectra, names):
        wl, a = nearest_point(spectrum, cal["wl"], name)
        conc, se = predict_concentration(a, cal)
        rows.append({
            "Sample": name,
            "Wavelength used (nm)": wl,
            "Absorbance": a,
            f"Concentration ({unit})": conc,
            f"Std. error ({unit})": se,
            "Range check": range_check(a, cal),
        })
    return pd.DataFrame(rows)


# ==========================================
# PLOTS
# ==========================================

def plot_overlay(cal, results, conc_col, paths):
    x, y = cal["x"], cal["y"]
    sx = results[conc_col].to_numpy(dtype=float)
    sy = results["Absorbance"].to_numpy(dtype=float)
    unit = cal["unit"]

    lo, hi = min(x.min(), sx.min()), max(x.max(), sx.max())
    pad = 0.05 * (hi - lo) if hi > lo else 1.0
    x_line = np.linspace(lo - pad, hi + pad, 200)
    y_line = cal["slope"] * x_line + cal["intercept"]

    sign = "+" if cal["intercept"] >= 0 else "-"
    equation = f"A = {cal['slope']:.6f}C {sign} {abs(cal['intercept']):.6f}"

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x, y, s=65, label="Standards", zorder=3)
    ax.plot(x_line, y_line, linestyle="--", color="tab:blue", alpha=0.8, label="Linear regression")

    few = len(sx) <= MAX_INDIVIDUAL_SAMPLES
    colors = plt.cm.tab10.colors
    if few:
        for i, (cx, cy, name) in enumerate(zip(sx, sy, results["Sample"])):
            ax.scatter(
                cx, cy, marker="D", s=85, color=colors[(i + 1) % 10], edgecolor="black",
                zorder=5, label=f"{name} ({cx:.3g} {unit})",
            )
    else:
        ax.scatter(
            sx, sy, marker="D", s=70, color="tab:red", edgecolor="black",
            zorder=5, label=f"Samples (n = {len(sx)})",
        )

    # Dotted guide lines from each sample to the axes
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    if few:
        for i, (cx, cy) in enumerate(zip(sx, sy)):
            c = colors[(i + 1) % 10]
            ax.hlines(cy, x0, cx, linestyle=":", color=c, alpha=0.7, zorder=2)
            ax.vlines(cx, y0, cy, linestyle=":", color=c, alpha=0.7, zorder=2)
    if x0 < 0 < x1:
        ax.axvline(0, color="gray", linewidth=0.8, zorder=1)
    if y0 < 0 < y1:
        ax.axhline(0, color="gray", linewidth=0.8, zorder=1)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    ax.set_xlabel(f"Concentration ({unit})")
    ax.set_ylabel(f"Absorbance at {cal['wl_text']}")
    ax.set_title(f"Calibration Curve at {cal['wl_text']} with Samples")
    ax.text(
        0.05, 0.95, f"{equation}\n$R^2$ = {cal['r_squared']:.6f}\nn = {cal['n']} standards",
        transform=ax.transAxes, verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.8),
    )
    ax.legend(loc="best", fontsize="small")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for p in paths:
        fig.savefig(p, dpi=300)
    plt.close(fig)


def plot_sample_spectra(spectra, names, results, cal, path):
    colors = plt.cm.tab10.colors
    few = len(spectra) <= MAX_INDIVIDUAL_SAMPLES

    fig, ax = plt.subplots(figsize=(11, 7))
    for i, (spectrum, name) in enumerate(zip(spectra, names)):
        ax.plot(
            spectrum["Wavelength"], spectrum["Absorbance"],
            color=colors[(i + 1) % 10] if few else "tab:gray",
            alpha=1.0 if few else 0.5,
            label=name if few else ("Samples" if i == 0 else None),
        )

    ax.axvline(cal["wl"], linestyle=":", color="black", label=f"Calibration wavelength ({cal['wl']:.1f} nm)")
    ax.scatter(
        results["Wavelength used (nm)"], results["Absorbance"],
        color="black", s=30, zorder=3, label="Value read",
    )

    if SPECTRA_XLIM:
        ax.set_xlim(*SPECTRA_XLIM)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Absorbance")
    ax.set_title("Sample Spectra")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ==========================================
# MAIN
# ==========================================

def main():
    root = tk.Tk()
    root.withdraw()

    cal_path = select_csv(root, "Select the calibration results file (Analysis_Results.csv)")
    sample_path = select_csv(root, "Select the CSV with the sample spectra")
    root.destroy()

    cal = load_calibration(cal_path)

    data = pd.read_csv(sample_path)
    datasets = detect_datasets(data.columns)
    names = [f"Sample {n}" for n, _, _ in datasets]
    spectra = load_spectra(data, datasets)

    results = analyze_samples(spectra, names, cal)
    unit = cal["unit"]
    conc_col = f"Concentration ({unit})"

    # Everything goes in the same folder as the chosen calibration
    out_folder = os.path.dirname(os.path.abspath(cal_path))
    stem = os.path.splitext(os.path.basename(sample_path))[0]

    overlay_paths = [os.path.join(out_folder, f"{stem}_On_Calibration_Curve.png")]
    if SAVE_OVER_ORIGINAL_PLOT:
        overlay_paths.append(os.path.join(out_folder, "03_Calibration_Curve.png"))

    plot_overlay(cal, results, conc_col, overlay_paths)
    plot_sample_spectra(
        spectra, names, results, cal,
        os.path.join(out_folder, f"{stem}_Sample_Spectra.png"),
    )

    out_csv = results.copy()
    out_csv["Calibration file"] = os.path.basename(cal_path)
    out_csv.to_csv(os.path.join(out_folder, f"{stem}_Sample_Results.csv"), index=False)

    # ---- report ----
    print("\nSAMPLE ANALYSIS COMPLETE")
    print("=" * 40)
    print(f"Calibration: A = {cal['slope']:.6f}C {'+' if cal['intercept'] >= 0 else '-'} {abs(cal['intercept']):.6f}"
          f"   (R^2 = {cal['r_squared']:.6f}, n = {cal['n']})")
    print(f"Samples read at {cal['wl']:.1f} nm\n")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    concs = results[conc_col].to_numpy(dtype=float)
    if len(concs) > 1:
        print(f"\nMean concentration: {concs.mean():.4f} {unit}  (SD {concs.std(ddof=1):.4f}, n = {len(concs)})")

    flagged = results[results["Range check"] != "Within calibration range"]
    if not flagged.empty:
        print(
            f"\nWarning: {len(flagged)} of {len(results)} samples fall outside the range of the "
            "standards, so their concentrations are extrapolated and less reliable."
        )

    print(f"\nFiles saved to:\n{out_folder}")


if __name__ == "__main__":
    main()