"""
Glacier Melt Prediction — ML Algorithm & Dark-Theme Matplotlib Visualization
Uses: pandas, numpy, matplotlib (no external ML packages required)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. DATA GENERATION (Swap this function with pd.read_csv("your_data.csv"))
# ---------------------------------------------------------------------------
def build_sample_dataset(seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic Himalayan-style glacier dataset (1995-2025)."""
    rng = np.random.default_rng(seed)
    years = np.arange(1995, 2026)
    n = len(years)
    t = years - 1995

    # Synthetic climate drivers with realistic upward warming & slight drying trend
    avg_summer_temp_c = 1.4 + 0.048 * t + rng.normal(0, 0.22, n)
    annual_snowfall_mm = 1180 - 4.2 * t + rng.normal(0, 55, n)
    solar_radiation_wm2 = 215 + 0.35 * t + rng.normal(0, 4.5, n)

    # Physical-inspired melt relationship (meters water equivalent per year)
    # Non-linear acceleration as summer temperature rises above freezing
    melt_rate_m_we = (
        0.28
        + 0.31 * avg_summer_temp_c
        + 0.045 * (avg_summer_temp_c ** 2)
        - 0.00042 * annual_snowfall_mm
        + 0.0022 * (solar_radiation_wm2 - 210)
        + rng.normal(0, 0.045, n)
    )
    melt_rate_m_we = np.clip(melt_rate_m_we, 0.05, None)

    return pd.DataFrame(
        {
            "year": years,
            "avg_summer_temp_c": np.round(avg_summer_temp_c, 2),
            "annual_snowfall_mm": np.round(annual_snowfall_mm, 1),
            "solar_radiation_wm2": np.round(solar_radiation_wm2, 1),
            "melt_rate_m_we": np.round(melt_rate_m_we, 3),
        }
    )


# ---------------------------------------------------------------------------
# 2. MACHINE LEARNING MODEL (Polynomial Ridge Regression via NumPy)
# ---------------------------------------------------------------------------
class GlacierMeltRegressor:
    """
    Regularized Polynomial Linear Regression (Ridge Regression).
    Captures non-linear temperature acceleration while preventing overfitting.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.mean_ = None
        self.std_ = None
        self.weights_ = None
        self.bias_ = None

    @staticmethod
    def _build_features(df: pd.DataFrame) -> np.ndarray:
        temp = df["avg_summer_temp_c"].to_numpy(dtype=float)
        snow = df["annual_snowfall_mm"].to_numpy(dtype=float)
        rad = df["solar_radiation_wm2"].to_numpy(dtype=float)
        # Include temp^2 to model accelerating melt at warmer temperatures
        return np.column_stack([temp, temp ** 2, snow, rad])

    def fit(self, df: pd.DataFrame, target_col: str = "melt_rate_m_we"):
        X = self._build_features(df)
        y = df[target_col].to_numpy(dtype=float)

        # Standardize features using training set statistics
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
        X_scaled = (X - self.mean_) / self.std_

        # Add bias column (not regularized)
        X_aug = np.column_stack([np.ones(len(X_scaled)), X_scaled])
        reg = self.alpha * np.eye(X_aug.shape[1])
        reg[0, 0] = 0.0  # do not penalize intercept

        # Closed-form Ridge solution: (X^T X + alpha * I)^(-1) X^T y
        params = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
        self.bias_ = params[0]
        self.weights_ = params[1:]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self._build_features(df)
        X_scaled = (X - self.mean_) / self.std_
        return self.bias_ + X_scaled @ self.weights_


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    errors = y_true - y_pred
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


# ---------------------------------------------------------------------------
# 3. FUTURE SCENARIO PROJECTION (2026-2050)
# ---------------------------------------------------------------------------
def build_future_scenarios(last_df: pd.DataFrame, end_year: int = 2050):
    future_years = np.arange(int(last_df["year"].max()) + 1, end_year + 1)
    steps = future_years - int(last_df["year"].max())

    # Anchor scenarios to the latest observed year for smooth transition
    last_row = last_df.iloc[-1]
    base_temp = float(last_row["avg_summer_temp_c"])
    base_snow = float(last_row["annual_snowfall_mm"])
    base_rad = float(last_row["solar_radiation_wm2"])

    moderate = pd.DataFrame(
        {
            "year": future_years,
            "avg_summer_temp_c": base_temp + 0.040 * steps,
            "annual_snowfall_mm": base_snow - 3.0 * steps,
            "solar_radiation_wm2": base_rad + 0.25 * steps,
        }
    )

    high = pd.DataFrame(
        {
            "year": future_years,
            "avg_summer_temp_c": base_temp + 0.085 * steps,
            "annual_snowfall_mm": base_snow - 6.5 * steps,
            "solar_radiation_wm2": base_rad + 0.50 * steps,
        }
    )
    return moderate, high


# ---------------------------------------------------------------------------
# 4. DARK-THEME MATPLOTLIB LINE VISUALIZATION
# ---------------------------------------------------------------------------
def plot_dark_theme_predictions(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    moderate_df: pd.DataFrame,
    high_df: pd.DataFrame,
    metrics: dict,
    output_path: str,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#263043",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8.2), dpi=180, sharex=True, gridspec_kw={"height_ratios": [1.25, 1]}
    )
    fig.patch.set_facecolor("#090B10")

    for ax in (ax1, ax2):
        ax.set_facecolor("#0F131C")
        ax.grid(True, color="#1E2636", linestyle="--", linewidth=0.7, alpha=0.85)
        ax.tick_params(colors="#A3B1C6", labelsize=10)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    # Combine historical for smooth line continuity
    hist_df = pd.concat([train_df, test_df], ignore_index=True)
    last_year = hist_df["year"].iloc[-1]
    last_melt = hist_df["melt_rate_m_we"].iloc[-1]

    # --- Panel 1: Annual Melt Rate ---
    ax1.plot(
        hist_df["year"],
        hist_df["melt_rate_m_we"],
        color="#00E5FF",
        linewidth=2.3,
        marker="o",
        markersize=3.8,
        label="Observed Melt Rate (1995–2025)",
    )
    ax1.plot(
        test_df["year"],
        test_df["predicted_melt"],
        color="#A855F7",
        linewidth=2.4,
        linestyle="--",
        marker="s",
        markersize=4.0,
        label=f"ML Test Prediction (R² = {metrics['R2']:.2f}, RMSE = {metrics['RMSE']:.3f})",
    )

    # Connect 2025 -> 2026 seamlessly
    mod_years = np.concatenate([[last_year], moderate_df["year"].to_numpy()])
    mod_preds = np.concatenate([[last_melt], moderate_df["predicted_melt"].to_numpy()])
    high_years = np.concatenate([[last_year], high_df["year"].to_numpy()])
    high_preds = np.concatenate([[last_melt], high_df["predicted_melt"].to_numpy()])

    ax1.plot(
        mod_years,
        mod_preds,
        color="#F59E0B",
        linewidth=2.4,
        label="Forecast: Moderate Warming (2026–2050)",
    )
    ax1.plot(
        high_years,
        high_preds,
        color="#FF4D6D",
        linewidth=2.4,
        label="Forecast: High Warming (2026–2050)",
    )
    ax1.fill_between(
        mod_years,
        mod_preds,
        high_preds,
        color="#FF4D6D",
        alpha=0.14,
        label="Projected Scenario Range",
    )

    # Vertical split markers & non-overlapping bottom phase labels
    ax1.axvline(2018.5, color="#64748B", linestyle=":", linewidth=1.2)
    ax1.axvline(2025.5, color="#94A3B8", linestyle=":", linewidth=1.2)
    ax1.set_ylim(0, max(high_preds) * 1.12)
    ax1.text(2006.5, 0.14, "TRAIN (1995–2018)", color="#94A3B8", fontsize=9, fontweight="bold", ha="center")
    ax1.text(2022.0, 0.14, "TEST", color="#A855F7", fontsize=9, fontweight="bold", ha="center")
    ax1.text(2038.0, 0.14, "ML FORECAST (2026–2050)", color="#F59E0B", fontsize=9, fontweight="bold", ha="center")

    ax1.set_ylabel("Annual Melt Rate (m w.e./yr)", color="#E2E8F0", fontsize=11, fontweight="bold")
    ax1.set_title(
        "Glacier Melt Prediction — Ridge Regression Model (Synthetic Demo Data)",
        color="#F8FAFC",
        fontsize=14,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    ax1.legend(
        loc="upper left",
        facecolor="#131926",
        edgecolor="#263043",
        labelcolor="#E2E8F0",
        fontsize=9,
        framealpha=0.92,
    )

    # --- Panel 2: Cumulative Ice Loss ---
    hist_cum = hist_df["melt_rate_m_we"].cumsum().to_numpy()
    base_cum = hist_cum[-1]
    mod_cum = np.concatenate([[base_cum], base_cum + moderate_df["predicted_melt"].cumsum().to_numpy()])
    high_cum = np.concatenate([[base_cum], base_cum + high_df["predicted_melt"].cumsum().to_numpy()])

    ax2.plot(hist_df["year"], hist_cum, color="#00E5FF", linewidth=2.3, label="Historical Cumulative Loss")
    ax2.plot(mod_years, mod_cum, color="#F59E0B", linewidth=2.3, label=f"Moderate by 2050: {mod_cum[-1]:.1f} m w.e.")
    ax2.plot(high_years, high_cum, color="#FF4D6D", linewidth=2.3, label=f"High by 2050: {high_cum[-1]:.1f} m w.e.")
    ax2.fill_between(mod_years, mod_cum, high_cum, color="#F59E0B", alpha=0.12)
    ax2.axvline(2025.5, color="#94A3B8", linestyle=":", linewidth=1.2)

    ax2.set_xlabel("Year", color="#E2E8F0", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Cumulative Loss (m w.e.)", color="#E2E8F0", fontsize=11, fontweight="bold")
    ax2.legend(
        loc="upper left",
        facecolor="#131926",
        edgecolor="#263043",
        labelcolor="#E2E8F0",
        fontsize=9,
        framealpha=0.92,
    )

    plt.tight_layout(h_pad=1.6)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, facecolor=fig.get_facecolor(), dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. RUN PIPELINE
# ---------------------------------------------------------------------------
def main():
    df = build_sample_dataset()

    # Chronological train/test split (no time-series leakage)
    train_df = df[df["year"] <= 2018].copy()
    test_df = df[df["year"] > 2018].copy()

    # Fit ML model
    model = GlacierMeltRegressor(alpha=1.5)
    model.fit(train_df)

    # Evaluate on unseen test years
    test_df["predicted_melt"] = model.predict(test_df)
    metrics = evaluate_predictions(
        test_df["melt_rate_m_we"].to_numpy(),
        test_df["predicted_melt"].to_numpy(),
    )

    # Refit on all historical data (1995-2025) for future forecasting
    full_model = GlacierMeltRegressor(alpha=1.5).fit(df)
    moderate_df, high_df = build_future_scenarios(df, end_year=2050)
    moderate_df["predicted_melt"] = full_model.predict(moderate_df)
    high_df["predicted_melt"] = full_model.predict(high_df)

    print("=== Model Evaluation (Test Set: 2019–2025) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print("\n=== Forecast Summary (2050) ===")
    print(f"  Moderate Warming 2050 melt rate: {moderate_df['predicted_melt'].iloc[-1]:.2f} m w.e./yr")
    print(f"  High Warming 2050 melt rate:     {high_df['predicted_melt'].iloc[-1]:.2f} m w.e./yr")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    chart_path = os.path.join(out_dir, "glacier_melt_prediction.png")
    plot_dark_theme_predictions(train_df, test_df, moderate_df, high_df, metrics, chart_path)
    print(f"\nSaved dark-theme chart to: {chart_path}")


if __name__ == "__main__":
    main()