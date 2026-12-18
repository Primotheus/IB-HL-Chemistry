"""
Spectrophotometer calibration curve analysis (any number of standards).

The script auto-detects every "Data Set N:Wavelength(nm)" / "Data Set N:Absorbance"
column pair in the CSV, finds the absorbance peak of each spectrum directly from the
data, and builds the calibration curve from those peak values.
"""

import os
import re
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# SETTINGS
# ==========================================

# How the calibration absorbance is chosen:
#   "peak"       -> each standard's own maximum absorbance (found in the CSV)
#   "lambda_max" -> find the peak wavelength of the strongest standard, then read ALL
#                   standards at that one wavelength (standard Beer-Lambert practice)
#   "fixed"      -> read all standards at FIXED_WAVELENGTH
CALIBRATION_MODE = "peak"
FIXED_WAVELENGTH = 628         # nm, only used when CALIBRATION_MODE = "fixed"

PEAK_MIN = 400                 # nm, search range for the absorbance peak
PEAK_MAX = 700
PLOT_XLIM = (380, 750)         # nm, x-range for spectra plots
CONCENTRATION_LABEL = "Relative concentration (% of Stock A)"
CONCENTRATION_UNIT = "%"
PLOT_INDIVIDUAL_SPECTRA = True # set False to skip one-plot-per-standard

# Concentrations, one per data set, in the same order as the data sets in the CSV.
# Example for the original experiment:  CONCENTRATIONS = [1, 2, 3, 4, 5, 7, 10]
# Leave as None to be asked for them when the script runs.
CONCENTRATIONS = None


# ==========================================
# HELPERS
# ==========================================

WL_PATTERN = re.compile(r"^\s*Data Set\s*(\d+)\s*:\s*Wavelength\s*\(nm\)\s*$", re.IGNORECASE)
ABS_PATTERN = re.compile(r"^\s*Data Set\s*(\d+)\s*:\s*Absorbance\s*$", re.IGNORECASE)

CAL_WL = "Calibration wavelength (nm)"
CAL_ABS = "Calibration absorbance"


def select_csv(root):
    path = filedialog.askopenfilename(
        parent=root,
        title="Select spectrophotometer CSV file",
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


def parse_concentrations(text):
    values = [float(v) for v in re.split(r"[,;\s]+", text.strip()) if v]
    return np.array(values, dtype=float)


def get_concentrations(root, n_sets):
    """Use the CONCENTRATIONS setting, or ask the user until the count matches."""
    if CONCENTRATIONS is not None:
        conc = np.asarray(CONCENTRATIONS, dtype=float)
        if len(conc) != n_sets:
            raise ValueError(
                f"CONCENTRATIONS has {len(conc)} values but the CSV has {n_sets} data sets."
            )
        return conc

    prompt = (
        f"Found {n_sets} data sets in the file.\n"
        f"Enter {n_sets} concentrations ({CONCENTRATION_UNIT}), in data-set order,\n"
        "separated by commas or spaces:"
    )
    while True:
        text = simpledialog.askstring("Standard concentrations", prompt, parent=root)
        if text is None:
            raise SystemExit("No concentrations entered.")
        try:
            conc = parse_concentrations(text)
        except ValueError:
            messagebox.showerror("Invalid input", "Please enter numbers only.", parent=root)
            continue
        if len(conc) != n_sets:
            messagebox.showerror(
                "Wrong count",
                f"You entered {len(conc)} values, but there are {n_sets} data sets.",
                parent=root,
            )
            continue
        return conc


def fmt_conc(value):
    return f"{value:g}"


# ==========================================
# ANALYSIS
# ==========================================

def find_peak(spectrum):
    """Peak (wavelength, absorbance) inside PEAK_MIN-PEAK_MAX, or (nan, nan)."""
    wl = spectrum["Wavelength"].to_numpy()
    ab = spectrum["Absorbance"].to_numpy()
    mask = (wl >= PEAK_MIN) & (wl <= PEAK_MAX)
    if not mask.any():
        return np.nan, np.nan
    idx = np.argmax(np.where(mask, ab, -np.inf))
    return wl[idx], ab[idx]


def nearest_point(spectrum, target_wl, name):
    wl = spectrum["Wavelength"].to_numpy()
    ab = spectrum["Absorbance"].to_numpy()
    i = np.argmin(np.abs(wl - target_wl))
    if abs(wl[i] - target_wl) > 2:
        print(f"Warning: {name}: nearest wavelength to {target_wl:.1f} nm is {wl[i]:.1f} nm.")
    return wl[i], ab[i]


def analyze_spectra(spectra, names, concentrations):
    """
    Returns (results_df, wl_text, ref_wavelength).
    wl_text is the wavelength description used in plot titles, e.g. "628.0 nm".
    ref_wavelength is the single wavelength used for all standards, or None in "peak" mode.
    """
    if CALIBRATION_MODE not in ("peak", "lambda_max", "fixed"):
        raise ValueError('CALIBRATION_MODE must be "peak", "lambda_max" or "fixed".')

    peaks = [find_peak(s) for s in spectra]
    peak_wl = np.array([p[0] for p in peaks])
    peak_abs = np.array([p[1] for p in peaks])

    if CALIBRATION_MODE != "fixed" and np.isnan(peak_abs).any():
        bad = [names[i] for i in np.where(np.isnan(peak_abs))[0]]
        raise ValueError(f"No data between {PEAK_MIN} and {PEAK_MAX} nm for: {', '.join(bad)}.")

    ref_wl = None
    if CALIBRATION_MODE == "peak":
        cal_wl, cal_abs = peak_wl.copy(), peak_abs.copy()
        mean_wl = float(np.mean(cal_wl))
        # "~" shows the peak moved slightly between standards
        varied = np.ptp(cal_wl) > 0
        wl_text = f"{'~' if varied else ''}{mean_wl:.1f} nm"
    else:
        if CALIBRATION_MODE == "lambda_max":
            strongest = int(np.nanargmax(peak_abs))
            ref_wl = peak_wl[strongest]
            print(f"Peak wavelength taken from {names[strongest]}: {ref_wl:.1f} nm")
        else:
            ref_wl = FIXED_WAVELENGTH
        points = [nearest_point(s, ref_wl, n) for s, n in zip(spectra, names)]
        cal_wl = np.array([p[0] for p in points])
        cal_abs = np.array([p[1] for p in points])
        wl_text = f"{ref_wl:g} nm" if CALIBRATION_MODE == "fixed" else f"{ref_wl:.1f} nm"

    df = pd.DataFrame({
        "Standard": names,
        f"Concentration ({CONCENTRATION_UNIT})": concentrations,
        "Peak wavelength (nm)": peak_wl,
        "Maximum absorbance": peak_abs,
        CAL_WL: cal_wl,
        CAL_ABS: cal_abs,
    })
    return df, wl_text, ref_wl


def linear_regression(x, y):
    """Least-squares fit with R-squared, standard errors, LOD and LOQ."""
    n = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    residuals = y - predicted

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    stats = {
        "n": n, "slope": slope, "intercept": intercept, "r_squared": r_squared,
        "predicted": predicted, "residuals": residuals,
        "se_regression": np.nan, "se_slope": np.nan, "se_intercept": np.nan,
        "lod": np.nan, "loq": np.nan,
    }

    if n > 2:  # standard errors need n - 2 degrees of freedom
        s_err = np.sqrt(ss_res / (n - 2))
        sxx = np.sum((x - np.mean(x)) ** 2)
        stats["se_regression"] = s_err
        stats["se_slope"] = s_err / np.sqrt(sxx)
        stats["se_intercept"] = s_err * np.sqrt(1 / n + np.mean(x) ** 2 / sxx)
        if slope != 0:
            stats["lod"] = 3.3 * s_err / abs(slope)
            stats["loq"] = 10 * s_err / abs(slope)
    return stats


# ==========================================
# PLOTS
# ==========================================

def plot_all_spectra(spectra, names, concentrations, path):
    n = len(spectra)
    colors = plt.cm.viridis(np.linspace(0, 1, n))
    rank = np.argsort(np.argsort(concentrations))  # colour by concentration order

    fig, ax = plt.subplots(figsize=(11, 7))
    for spectrum, name, conc, r in zip(spectra, names, concentrations, rank):
        ax.plot(
            spectrum["Wavelength"], spectrum["Absorbance"],
            color=colors[r], label=f"{name} ({fmt_conc(conc)}{CONCENTRATION_UNIT})",
        )

    ax.set_xlim(*PLOT_XLIM)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Absorbance")
    ax.set_title(f"Absorption Spectra of All {n} Standards")
    ax.grid(alpha=0.3)
    if n > 10:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize="small")
    else:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_individual_spectra(spectra, names, results_df, folder):
    os.makedirs(folder, exist_ok=True)
    width = len(str(len(spectra)))

    for i, (spectrum, name) in enumerate(zip(spectra, names), start=1):
        row = results_df.iloc[i - 1]

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(spectrum["Wavelength"], spectrum["Absorbance"], label=name)
        if not np.isnan(row["Peak wavelength (nm)"]):
            ax.axvline(
                row["Peak wavelength (nm)"], linestyle="--", color="tab:red",
                label=f"Peak: {row['Peak wavelength (nm)']:.1f} nm",
            )
        ax.scatter(
            [row[CAL_WL]], [row[CAL_ABS]], color="tab:green", zorder=3, s=60,
            label=f"Calibration point: A = {row[CAL_ABS]:.4f} at {row[CAL_WL]:.1f} nm",
        )

        ax.set_xlim(*PLOT_XLIM)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Absorbance")
        ax.set_title(f"Absorption Spectrum - {name}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, f"Spectrum_{i:0{width}d}.png"), dpi=300)
        plt.close(fig)


def plot_calibration(x, y, fit, equation, wl_text, path):
    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = fit["slope"] * x_line + fit["intercept"]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x, y, s=65, label="Experimental data", zorder=3)
    ax.plot(x_line, y_line, linestyle="--", label="Linear regression")
    ax.set_xlabel(CONCENTRATION_LABEL)
    ax.set_ylabel(f"Absorbance at {wl_text}")
    ax.set_title(f"Calibration Curve at {wl_text}")
    ax.text(
        0.05, 0.95, f"{equation}\n$R^2$ = {fit['r_squared']:.6f}\nn = {fit['n']}",
        transform=ax.transAxes, verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.8),
    )
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_residuals(x, residuals, path):
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x, residuals, s=65, zorder=3)
    ax.axhline(0, linestyle="--", color="gray", label="Zero residual")
    ax.set_xlabel(CONCENTRATION_LABEL)
    ax.set_ylabel("Residual (observed - predicted absorbance)")
    ax.set_title("Calibration Curve Residual Plot")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_peak_wavelength(x, peak_wl, ref_wl, path):
    order = np.argsort(x)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(x[order], np.asarray(peak_wl)[order], marker="o", label="Peak wavelength")
    if ref_wl is not None:
        ax.axhline(ref_wl, linestyle="--", color="tab:green", label=f"Calibration wavelength ({ref_wl:.1f} nm)")
    ax.set_xlabel(CONCENTRATION_LABEL)
    ax.set_ylabel("Peak wavelength (nm)")
    ax.set_title("Peak Wavelength vs Relative Concentration")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ==========================================
# EXPORT
# ==========================================

def mode_description(ref_wl):
    if CALIBRATION_MODE == "peak":
        return "Each standard's own peak absorbance (wavelength may differ slightly between standards)"
    if CALIBRATION_MODE == "lambda_max":
        return f"All standards read at the peak wavelength of the strongest standard ({ref_wl:.1f} nm)"
    return f"All standards read at a fixed wavelength ({ref_wl:g} nm)"


def write_summary(path, names, x, y, fit, equation, ref_wl):
    def fmt(v, digits=8):
        return "n/a" if np.isnan(v) else f"{v:.{digits}f}"

    with open(path, "w", encoding="utf-8") as f:
        f.write("SPECTROPHOTOMETER CALIBRATION ANALYSIS\n")
        f.write("=" * 45 + "\n\n")
        f.write(f"Calibration absorbance: {mode_description(ref_wl)}\n")
        f.write(f"Peak search range: {PEAK_MIN}-{PEAK_MAX} nm\n")
        f.write(f"Number of standards: {fit['n']}\n")
        f.write(f"Concentration basis: {CONCENTRATION_LABEL}\n\n")

        f.write("LINEAR REGRESSION\n")
        f.write("-" * 25 + "\n")
        f.write(f"Equation: {equation}\n")
        f.write(f"Slope: {fmt(fit['slope'])}  (SE: {fmt(fit['se_slope'])})\n")
        f.write(f"Intercept: {fmt(fit['intercept'])}  (SE: {fmt(fit['se_intercept'])})\n")
        f.write(f"R-squared: {fmt(fit['r_squared'])}\n")
        f.write(f"Standard error of regression: {fmt(fit['se_regression'])}\n")
        f.write(f"LOD (3.3 s/slope): {fmt(fit['lod'], 4)} {CONCENTRATION_UNIT}\n")
        f.write(f"LOQ (10 s/slope): {fmt(fit['loq'], 4)} {CONCENTRATION_UNIT}\n\n")

        f.write("INTERPRETATION\n")
        f.write("-" * 25 + "\n")
        f.write(
            "R-squared describes how closely the experimental data fit the linear "
            "regression model.\n"
            "It does not independently prove that the calibration is accurate or that "
            "the relationship is linear throughout other concentration ranges.\n"
        )
        if fit["n"] <= 2:
            f.write(
                "\nWith only 2 standards the line passes through both points exactly "
                "(R-squared = 1), so it says nothing about linearity.\n"
            )
        f.write("\n")

        f.write("DATA POINTS\n")
        f.write("-" * 25 + "\n")
        for name, xi, yi, pi, ri in zip(names, x, y, fit["predicted"], fit["residuals"]):
            f.write(
                f"{name}: Concentration = {fmt_conc(xi)}{CONCENTRATION_UNIT}, "
                f"Absorbance = {yi:.6f}, Predicted = {pi:.6f}, Residual = {ri:.6f}\n"
            )


# ==========================================
# MAIN
# ==========================================

def main():
    root = tk.Tk()
    root.withdraw()

    file_path = select_csv(root)
    data = pd.read_csv(file_path)

    datasets = detect_datasets(data.columns)
    n_sets = len(datasets)
    if n_sets < 2:
        raise ValueError("At least 2 standards are required for a calibration curve.")

    concentrations = get_concentrations(root, n_sets)
    root.destroy()

    names = [f"Standard {n}" for n, _, _ in datasets]
    spectra = load_spectra(data, datasets)

    output_folder = os.path.splitext(file_path)[0] + "_Analysis"
    os.makedirs(output_folder, exist_ok=True)

    # ---- analysis ----
    results_df, wl_text, ref_wl = analyze_spectra(spectra, names, concentrations)
    x = results_df[f"Concentration ({CONCENTRATION_UNIT})"].to_numpy(dtype=float)
    y = results_df[CAL_ABS].to_numpy(dtype=float)

    fit = linear_regression(x, y)
    results_df["Predicted absorbance"] = fit["predicted"]
    results_df["Residual"] = fit["residuals"]

    sign = "+" if fit["intercept"] >= 0 else "-"
    equation = f"A = {fit['slope']:.6f}C {sign} {abs(fit['intercept']):.6f}"

    # ---- plots ----
    plot_all_spectra(spectra, names, concentrations, os.path.join(output_folder, "01_All_Absorption_Spectra.png"))
    if PLOT_INDIVIDUAL_SPECTRA:
        plot_individual_spectra(spectra, names, results_df, os.path.join(output_folder, "02_Individual_Spectra"))
    plot_calibration(x, y, fit, equation, wl_text, os.path.join(output_folder, "03_Calibration_Curve.png"))
    plot_residuals(x, fit["residuals"], os.path.join(output_folder, "04_Residual_Plot.png"))
    plot_peak_wavelength(
        x, results_df["Peak wavelength (nm)"].to_numpy(), ref_wl,
        os.path.join(output_folder, "05_Peak_Wavelength.png"),
    )

    # ---- export ----
    results_df.to_csv(os.path.join(output_folder, "Analysis_Results.csv"), index=False)
    write_summary(os.path.join(output_folder, "Regression_Summary.txt"), names, x, y, fit, equation, ref_wl)

    # ---- report ----
    print("\nANALYSIS COMPLETE")
    print("=" * 40)
    print(f"Standards analyzed: {n_sets}")
    print(f"Calibration basis: {mode_description(ref_wl)}")
    print(f"Calibration equation: {equation}")
    print(f"R-squared: {fit['r_squared']:.6f}")
    print(f"\nFiles exported to:\n{output_folder}")


if __name__ == "__main__":
    main()