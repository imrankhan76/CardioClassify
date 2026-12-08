from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def create_eda_figures(frame, figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    interpretations = {}

    def save(name: str, title: str, interpretation: str) -> None:
        plt.title(title)
        plt.tight_layout()
        plt.savefig(figures_dir / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close()
        interpretations[name] = interpretation

    ax = sns.countplot(data=frame, x="cardio", hue="cardio", palette="Set2", legend=False)
    ax.set_xlabel("Cardiovascular disease (0 = No, 1 = Yes)")
    ax.set_ylabel("Record count")
    save("01_target_distribution", "Cardiovascular Disease Target Distribution",
         "The plot shows the observed count of positive and negative records in the dataset.")

    ax = sns.histplot(data=frame, x="age_years", bins=30, kde=True, color="#4C72B0")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Record count")
    save("02_age_distribution", "Age Distribution",
         "The histogram summarizes the observed age distribution after converting days to years.")

    ax = sns.histplot(data=frame, x="age_years", hue="cardio", bins=30, kde=True,
                      palette="Set1", alpha=0.55)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Record count")
    save("03_age_by_target", "Age Distribution by Cardiovascular Disease Status",
         "The overlaid distributions compare ages for the two target classes and indicate association only.")

    ax = sns.countplot(data=frame, x="gender", hue="cardio", palette="Set2")
    ax.set_xlabel("Gender code")
    ax.set_ylabel("Record count")
    save("04_gender_by_target", "Gender Code Distribution by Target",
         "The plot compares target counts within each dataset gender code; code meanings should not be inferred without documentation.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(data=frame, x="height", bins=30, kde=True, ax=axes[0], color="#55A868")
    axes[0].set_xlabel("Height (cm)")
    axes[0].set_ylabel("Record count")
    sns.histplot(data=frame, x="weight", bins=30, kde=True, ax=axes[1], color="#C44E52")
    axes[1].set_xlabel("Weight (kg)")
    axes[1].set_ylabel("Record count")
    fig.suptitle("Height and Weight Distributions")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_height_weight_distributions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    interpretations["05_height_weight_distributions"] = "These histograms display the observed height and weight distributions after validity screening."

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(data=frame, x="ap_hi", bins=40, kde=True, ax=axes[0], color="#8172B2")
    axes[0].set_xlabel("Systolic blood pressure")
    axes[0].set_ylabel("Record count")
    sns.histplot(data=frame, x="ap_lo", bins=40, kde=True, ax=axes[1], color="#CCB974")
    axes[1].set_xlabel("Diastolic blood pressure")
    axes[1].set_ylabel("Record count")
    fig.suptitle("Blood Pressure Distributions")
    fig.tight_layout()
    fig.savefig(figures_dir / "06_blood_pressure_distributions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    interpretations["06_blood_pressure_distributions"] = "The plots show the cleaned systolic and diastolic blood pressure distributions."

    ax = sns.countplot(data=frame, x="cholesterol", hue="cardio", palette="Set2")
    ax.set_xlabel("Cholesterol category")
    ax.set_ylabel("Record count")
    save("07_cholesterol_by_target", "Cholesterol Category by Target",
         "The count plot compares cardiovascular target status across cholesterol categories.")

    ax = sns.countplot(data=frame, x="gluc", hue="cardio", palette="Set2")
    ax.set_xlabel("Glucose category")
    ax.set_ylabel("Record count")
    save("08_glucose_by_target", "Glucose Category by Target",
         "The count plot summarizes target status across glucose categories.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.countplot(data=frame, x="smoke", hue="cardio", palette="Set2", ax=axes[0])
    axes[0].set_xlabel("Smoking indicator")
    axes[0].set_ylabel("Record count")
    sns.countplot(data=frame, x="alco", hue="cardio", palette="Set2", ax=axes[1])
    axes[1].set_xlabel("Alcohol indicator")
    axes[1].set_ylabel("Record count")
    fig.suptitle("Smoking and Alcohol Indicators by Target")
    fig.tight_layout()
    fig.savefig(figures_dir / "09_smoking_alcohol_by_target.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    interpretations["09_smoking_alcohol_by_target"] = "These plots show binary smoking and alcohol indicator counts by target."

    ax = sns.countplot(data=frame, x="active", hue="cardio", palette="Set2")
    ax.set_xlabel("Physical activity indicator")
    ax.set_ylabel("Record count")
    save("10_activity_by_target", "Physical Activity Indicator by Target",
         "The plot compares cardiovascular target counts for physical activity indicators.")

    plt.figure(figsize=(12, 9))
    numeric = frame.select_dtypes(include="number").drop(columns=["id"], errors="ignore")
    correlation = numeric.corr()
    ax = sns.heatmap(correlation, annot=False, cmap="coolwarm", center=0)
    ax.set_title("Correlation Heatmap for Numeric Features")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.savefig(figures_dir / "11_correlation_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close()
    interpretations["11_correlation_heatmap"] = "The heatmap summarizes linear associations only; correlation does not establish causation."

    ax = sns.histplot(data=frame, x="bmi", bins=40, kde=True, color="#64B5CD")
    ax.set_xlabel("BMI (kg/m^2)")
    ax.set_ylabel("Record count")
    save("12_bmi_distribution", "BMI Distribution",
         "The BMI distribution reflects the BMI feature derived from height and weight.")

    return interpretations
