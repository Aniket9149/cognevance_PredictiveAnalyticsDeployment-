"""
4-Page Executive PDF Report Generator (Phase 6)
-----------------------------------------------
Generates `docs/Predictive_Analytics_Report.pdf`:
  - Page 1: Executive Summary, KPI Cards, End-to-End Architecture Diagram,
            Dataset & Feature Engineering Summary
  - Page 2: Multi-Model Benchmark Table + Target & Correlation Charts
  - Page 3: Model Evaluation Charts (Comparison, ROC Curves, Confusion Matrix,
            Top 12 Feature Importances)
  - Page 4: FastAPI REST Deployment Specs, Dashboard Overview & Business
            Retention Recommendations
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
REPORT_PATH = PROJECT_ROOT / "docs" / "Predictive_Analytics_Report.pdf"

NAVY = "#0F172A"
TEAL = "#0F766E"
TEAL_SOFT = "#F0FDFA"
BLUE = "#1D4ED8"
MUTED = "#475569"
BORDER = "#CBD5E1"
AMBER = "#B45309"


def add_header(fig: plt.Figure, title: str, subtitle: str, page_num: int) -> None:
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(plt.Rectangle((0, 0.915), 1, 0.085, color=NAVY))
    ax.add_patch(plt.Rectangle((0, 0.910), 1, 0.005, color=TEAL))
    ax.text(0.055, 0.962, "COGNEVANCE TECHNOLOGIES  |  PREDICTIVE ANALYTICS & DEPLOYMENT (LEVEL 3: ADVANCED)", color="#99F6E4", fontsize=7.9, fontweight="bold", va="center")
    ax.text(0.055, 0.933, title, color="white", fontsize=16, fontweight="bold", va="center")
    ax.text(0.945, 0.933, subtitle, color="#CBD5E1", fontsize=9, va="center", ha="right")

    ax.plot([0.055, 0.945], [0.042, 0.042], color=BORDER, linewidth=0.8)
    ax.text(0.055, 0.025, "Repository: cognevance_PredictiveAnalyticsDeployment  |  IBM Telco Customer Churn (7,043 rows)", color=MUTED, fontsize=7.5, va="center")
    ax.text(0.945, 0.025, f"Page {page_num} of 4", color=MUTED, fontsize=7.8, fontweight="bold", va="center", ha="right")


def draw_kpi(fig: plt.Figure, x: float, y: float, w: float, h: float, label: str, val: str) -> None:
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.01", facecolor=TEAL_SOFT, edgecolor="#99F6E4"))
    ax.text(x + w / 2, y + h * 0.63, val, fontsize=12.8, fontweight="bold", color=TEAL, ha="center", va="center")
    ax.text(x + w / 2, y + h * 0.27, label, fontsize=7.8, color=MUTED, ha="center", va="center")


def draw_architecture_diagram(ax: plt.Axes) -> None:
    stages = [
        ("Raw Data\n(7,043 rows)", "#E0F2FE", "#0369A1"),
        ("Feature Pipeline\n(ColumnTransformer)", "#DCFCE7", "#15803D"),
        ("4-Model Benchmark\n+ Tuning", "#FEF3C7", "#B45309"),
        ("Model Registry\nbest_model.joblib", "#F3E8FF", "#6D28D9"),
        ("FastAPI + Streamlit\nREST & UI", "#FFE4E6", "#BE123C"),
    ]
    n = len(stages)
    w = 0.165
    gap = (1.0 - n * w) / (n - 1)
    for i, (label, fc, ec) in enumerate(stages):
        x = i * (w + gap)
        box = FancyBboxPatch(
            (x, 0.25),
            w,
            0.52,
            boxstyle="round,pad=0.006,rounding_size=0.018",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.2,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, 0.51, label, fontsize=7.3, fontweight="bold", color=NAVY, ha="center", va="center")
        if i < n - 1:
            arrow = FancyArrowPatch(
                (x + w + 0.004, 0.51),
                (x + w + gap - 0.004, 0.51),
                arrowstyle="-|>",
                mutation_scale=11,
                color=MUTED,
                linewidth=1.2,
            )
            ax.add_patch(arrow)


def build_report() -> Path:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((OUTPUTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    bm = metrics["best_model_metrics"]

    with PdfPages(REPORT_PATH) as pdf:
        # PAGE 1: Executive Summary & Architecture
        fig1 = plt.figure(figsize=(8.27, 11.69))
        add_header(fig1, "Predictive Analytics & AI Deployment", "Executive Summary & Architecture", 1)

        total_rows = metrics["train_samples"] + metrics["test_samples"]
        draw_kpi(fig1, 0.055, 0.805, 0.20, 0.075, "Total Records", f"{total_rows:,}")
        draw_kpi(fig1, 0.285, 0.805, 0.20, 0.075, "Churn Rate", f"{metrics['churn_rate']*100:.1f}%")
        draw_kpi(fig1, 0.515, 0.805, 0.20, 0.075, "Best ROC-AUC", f"{bm['roc_auc']:.4f}")
        draw_kpi(fig1, 0.745, 0.805, 0.20, 0.075, "Selected Model", metrics["best_model"].split()[0])

        ax_arch_title = fig1.add_axes([0.055, 0.74, 0.89, 0.04])
        ax_arch_title.set_axis_off()
        ax_arch_title.text(0, 0.4, "1. End-to-End Production ML Architecture", fontsize=11.2, fontweight="bold", color=TEAL, va="center")
        ax_arch_title.plot([0, 1], [0.02, 0.02], color="#E2E8F0", linewidth=0.9)

        ax_diag = fig1.add_axes([0.055, 0.615, 0.89, 0.12])
        ax_diag.set_axis_off()
        ax_diag.set_xlim(0, 1)
        ax_diag.set_ylim(0, 1)
        draw_architecture_diagram(ax_diag)

        ax1 = fig1.add_axes([0.055, 0.06, 0.89, 0.53])
        ax1.set_axis_off()
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)

        blocks = [
            (
                0.96,
                "2. Problem Framing & Business Objective",
                "Customer acquisition costs significantly exceed retention costs in subscription businesses.\n"
                "This project delivers a leak-free, end-to-end churn prediction platform that scores every\n"
                "account with a calibrated churn probability and Low/Medium/High risk tier, enabling\n"
                "proactive retention campaigns before high-value subscribers cancel.",
            ),
            (
                0.73,
                "3. Dataset & Leakage-Free Feature Engineering (src/preprocess.py)",
                "  • Source: IBM Telco Customer Churn (7,043 accounts, 21 columns, 26.5% positive churn).\n"
                "  • Split Discipline: Stratified 80/20 split (5,634 train / 1,409 test) performed BEFORE\n"
                "    fitting any imputation, outlier capping, scaling, or one-hot encoding.\n"
                "  • Data Hygiene: Coerced TotalCharges to numeric (11 blanks imputed via train median),\n"
                "    applied IQR outlier capping (1.5×IQR) to numeric fields, StandardScaler + OneHotEncoder.\n"
                "  • Engineered Domain Features:\n"
                "    - AvgMonthlySpend  = TotalCharges / max(tenure, 1)\n"
                "    - ChargeRatio      = MonthlyCharges / (AvgMonthlySpend + 1e-6)\n"
                "    - NumAddOnServices = count of active optional add-ons (0 to 6)\n"
                "    - TenureBucket     = lifecycle cohort (0-12m, 13-24m, 25-48m, 49+m)\n"
                "    - IsMonthToMonth   = contract risk flag  |  HasAutoPay = billing stickiness flag",
            ),
            (
                0.28,
                "4. Modeling Strategy & Deep Learning (src/train.py)",
                "  • 4 Distinct Models benchmarked on identical splits with 5-fold stratified CV ROC-AUC:\n"
                "    1) Logistic Regression (balanced class weights)   2) Random Forest (250 trees)\n"
                "    3) Gradient Boosting (HistGradientBoosting)       4) Deep Learning MLP (128-64-32)\n"
                "  • The winning pipeline is tuned with RandomizedSearchCV and serialized end-to-end\n"
                "    (feature engineering + ColumnTransformer + model) to models/best_model.joblib.",
            ),
        ]
        for y_pos, heading, body in blocks:
            ax1.text(0, y_pos, heading, fontsize=11.0, fontweight="bold", color=TEAL, va="top")
            ax1.plot([0, 1], [y_pos - 0.032, y_pos - 0.032], color="#E2E8F0", linewidth=0.9)
            ax1.text(0, y_pos - 0.055, body, fontsize=8.8, color=NAVY, va="top", linespacing=1.46)

        pdf.savefig(fig1)
        plt.close(fig1)

        # PAGE 2: Benchmark Table + EDA Charts
        fig2 = plt.figure(figsize=(8.27, 11.69))
        add_header(fig2, "Model Benchmark & Exploratory Analysis", "Metrics Table & Data Profile", 2)

        ax_t = fig2.add_axes([0.055, 0.65, 0.89, 0.23])
        ax_t.set_axis_off()
        ax_t.text(0, 0.96, "5. Multi-Model Benchmark Comparison (Holdout Test Set & 5-Fold CV)", fontsize=11.0, fontweight="bold", color=TEAL, va="top")

        col_labels = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "5-Fold CV AUC"]
        cell_text = []
        for _, r in comp_df.iterrows():
            cell_text.append([
                r["model"],
                f"{r['accuracy']*100:.2f}%",
                f"{r['precision']*100:.2f}%",
                f"{r['recall']*100:.2f}%",
                f"{r['f1_score']*100:.2f}%",
                f"{r['roc_auc']:.4f}",
                f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f}",
            ])
        table = ax_t.table(
            cellText=cell_text,
            colLabels=col_labels,
            colWidths=[0.22, 0.11, 0.11, 0.10, 0.11, 0.12, 0.23],
            loc="center",
            cellLoc="center",
            bbox=[0.0, 0.14, 1.0, 0.68],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.0)
        for (row_idx, col_idx), cell in table.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if row_idx == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")
            elif row_idx == 1:
                cell.set_facecolor("#CCFBF1")
                cell.set_text_props(color=NAVY, fontweight="bold")
            else:
                cell.set_facecolor("#F8FAFC" if row_idx % 2 == 0 else "white")

        ax_t.text(
            0,
            0.03,
            f"Winner: {metrics['best_model']} (selected by highest ROC-AUC, tuned via RandomizedSearchCV, "
            f"final ROC-AUC = {bm['roc_auc']:.4f}).",
            fontsize=8.2,
            color=MUTED,
        )

        ax_c1 = fig2.add_axes([0.055, 0.12, 0.41, 0.43])
        ax_c1.imshow(mpimg.imread(CHARTS_DIR / "01_target_distribution.png"))
        ax_c1.set_xticks([]); ax_c1.set_yticks([])
        ax_c1.set_title("A. Churn Target Distribution", fontsize=10, fontweight="bold", pad=6)

        ax_c2 = fig2.add_axes([0.495, 0.12, 0.45, 0.43])
        ax_c2.imshow(mpimg.imread(CHARTS_DIR / "02_feature_correlation_heatmap.png"))
        ax_c2.set_xticks([]); ax_c2.set_yticks([])
        ax_c2.set_title("B. Feature Correlation Heatmap", fontsize=10, fontweight="bold", pad=6)

        pdf.savefig(fig2)
        plt.close(fig2)

        # PAGE 3: 4 Model Diagnostic Charts
        fig3 = plt.figure(figsize=(8.27, 11.69))
        add_header(fig3, "Model Diagnostics & Feature Drivers", "ROC, Confusion Matrix & Importance", 3)

        specs = [
            ([0.055, 0.50, 0.425, 0.36], "03_model_comparison.png", "C. Model Comparison Bar Chart"),
            ([0.52, 0.50, 0.425, 0.36], "04_roc_curves_comparison.png", "D. ROC Curves Overlay"),
            ([0.055, 0.09, 0.425, 0.36], "05_confusion_matrix.png", "E. Confusion Matrix (Best Model)"),
            ([0.52, 0.09, 0.425, 0.36], "06_top_feature_importances.png", "F. Top 12 Churn Feature Importances"),
        ]
        for rect, fname, cap in specs:
            axi = fig3.add_axes(rect)
            axi.imshow(mpimg.imread(CHARTS_DIR / fname))
            axi.set_xticks([]); axi.set_yticks([])
            for sp in axi.spines.values():
                sp.set_edgecolor(BORDER); sp.set_linewidth(0.8)
            axi.set_title(cap, fontsize=9.8, fontweight="bold", color=NAVY, pad=6)

        pdf.savefig(fig3)
        plt.close(fig3)

        # PAGE 4: API Specs, Dashboard & Business Recommendations
        fig4 = plt.figure(figsize=(8.27, 11.69))
        add_header(fig4, "Deployment & Recommendations", "FastAPI, Dashboard & Action Plan", 4)

        ax4 = fig4.add_axes([0.055, 0.06, 0.89, 0.83])
        ax4.set_axis_off()
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)

        p4_sections = [
            (
                0.97,
                "6. FastAPI REST Deployment Service (api/main.py)",
                "  • GET  /health         — Liveness probe returning model load status, winner name & ROC-AUC.\n"
                "  • POST /predict        — Strict Pydantic validation (19 raw features); returns prediction,\n"
                "                           churn_label ('Churn'/'Retain'), probability, and risk tier.\n"
                "  • POST /predict-batch  — Vectorized batch scoring for up to 500 customers per call.\n"
                "  • Auto-generated interactive OpenAPI / Swagger documentation served at /docs.\n"
                "  • Risk Tiers:  Low (<35%)  |  Medium (35%–64%)  |  High (≥65%).\n"
                "  • Start server: uvicorn api.main:app --reload",
            ),
            (
                0.68,
                "7. Interactive Analytics Dashboard (dashboard/app.py)",
                "  Built with Streamlit + Plotly featuring three cohesive tabs:\n"
                "    1) Dataset KPIs & EDA: churn rate, ARPU, tenure & contract drilldowns.\n"
                "    2) Model Benchmarks: interactive comparison table, metric bars & feature importances.\n"
                "    3) Live Churn Predictor: interactive form calling FastAPI /predict with automatic\n"
                "       fallback to the local models/best_model.joblib artifact if the API is offline.\n"
                "  • Launch dashboard: streamlit run dashboard/app.py",
            ),
            (
                0.42,
                "8. Actionable Business Retention Recommendations",
                "  1. Convert Month-to-Month Subscribers Early: Customers in their first 12 months on\n"
                "     month-to-month contracts drive the highest churn risk. Offer targeted discounts to\n"
                "     transition high-risk cohorts to 1-year or 2-year plans.\n"
                "  2. Bundle Security & Tech Support Add-Ons: Higher add-on adoption correlates strongly\n"
                "     with retention. Introduce low-friction trial bundles for Fiber optic subscribers.\n"
                "  3. Incentivize Automatic Payments: Electronic-check payers churn disproportionately.\n"
                "     Offer a small monthly bill credit for enrolling in automatic bank/card billing.\n"
                "  4. Prioritize High-Risk Outreach: Route daily /predict-batch scores into CRM alerts\n"
                "     so retention teams focus budget on accounts in the High risk tier (prob ≥ 0.65).",
            ),
            (
                0.13,
                "9. Next Steps for Production Hardening",
                "  • Add Docker containerization + CI smoke tests for automated cloud deployment.\n"
                "  • Track live prediction drift (PSI) and retrain monthly as new billing cycles close.",
            ),
        ]
        for y_pos, heading, body in p4_sections:
            ax4.text(0, y_pos, heading, fontsize=11.0, fontweight="bold", color=TEAL, va="top")
            ax4.plot([0, 1], [y_pos - 0.025, y_pos - 0.025], color="#E2E8F0", linewidth=0.9)
            ax4.text(0, y_pos - 0.044, body, fontsize=8.8, color=NAVY, va="top", linespacing=1.48)

        ax4.text(
            0,
            0.02,
            "Submission: cognevance_PredictiveAnalyticsDeployment  |  Contact: support@cognevance.online",
            fontsize=7.6,
            color=AMBER,
            fontweight="bold",
            va="center",
        )

        pdf.savefig(fig4)
        plt.close(fig4)

    print("Generated 4-page executive PDF report at: docs/Predictive_Analytics_Report.pdf")
    return REPORT_PATH


if __name__ == "__main__":
    build_report()
