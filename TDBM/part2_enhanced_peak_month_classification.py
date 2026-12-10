# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportOperatorIssue=false
import pandas as pd
from scipy.stats import ttest_ind, chi2_contingency
import numpy as np
import os
from typing import Dict, Any

# --- Configuration ---
FILE_NAME = "spotify_charts_data.csv"
feature_cols = [
    "danceability",
    "energy",
    "loudness",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo",
    "duration_min",
    "mode",
]
SUMMER_MONTHS = [6, 7, 8]
CONTROL_MONTHS = [1, 2, 10, 11, 12]

# --- STEP 0: LOAD THE DATA ---
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "dataset", FILE_NAME)

try:
    df_raw = pd.read_csv(data_path, index_col=0, on_bad_lines="skip", low_memory=False)
    print(f"Data loaded successfully from {data_path}.")
except FileNotFoundError:
    print(f"\nERROR: Data file not found at {data_path}.")
    print(
        f"Please ensure the file is named '{FILE_NAME}' and placed in the 'data/' folder."
    )
    exit()

# --- STEP 1: DATA CLEANING AND PREPROCESSING ---
df_raw["week"] = pd.to_datetime(df_raw["week"], errors="coerce")
df_raw["rank"] = pd.to_numeric(df_raw["rank"], errors="coerce")

if "duration" in df_raw.columns:
    df_raw["duration"] = pd.to_numeric(df_raw["duration"], errors="coerce")
    df_raw["duration_min"] = df_raw["duration"] / (1000 * 60)
else:
    df_raw["duration_min"] = np.nan
    print("Warning: 'duration' column not found. Duration analysis will be skipped.")

df_filtered = df_raw[
    (df_raw["rank"].fillna(201) <= 200)
    & (df_raw["week"].notna())
    & (df_raw["country"] == "Global")  # Restrict to Global charts
].copy()

# Extract month from week column - ensure it's a Series
week_col: pd.Series = df_filtered["week"]  # type: ignore
df_filtered["month"] = week_col.dt.month

# Convert feature columns to numeric
for col in feature_cols:
    if col in df_filtered.columns:
        df_filtered[col] = pd.to_numeric(df_filtered[col], errors="coerce")

# --- NEW APPROACH: Use Peak Month to Classify Songs ---
# This avoids bias from songs that chart across multiple seasons

print("\n" + "=" * 70)
print("METHODOLOGY: Songs classified by their PEAK CHART POSITION month")
print("This avoids bias from songs charting across multiple seasons")
print("=" * 70)

# Find the month when each song reached its best (lowest) rank
peak_indices = df_filtered.groupby("uri")["rank"].idxmin()
peak_info = df_filtered.loc[peak_indices, ["uri", "month", "rank"]].copy()
peak_month_dict: Dict[Any, Any] = dict(
    zip(peak_info["uri"].tolist(), peak_info["month"].tolist())
)
peak_rank_dict: Dict[Any, Any] = dict(
    zip(peak_info["uri"].tolist(), peak_info["rank"].tolist())
)

# Calculate average features per song
track_features = df_filtered.groupby("uri")[feature_cols].mean().reset_index()
track_features["peak_month"] = track_features["uri"].map(peak_month_dict)
track_features["peak_rank"] = track_features["uri"].map(peak_rank_dict)

# Remove songs without valid peak month data
track_features = track_features[track_features["peak_month"].notna()].copy()


# Classify songs by peak month
def classify_season(month: Any) -> str:
    if month in SUMMER_MONTHS:
        return "summer"
    elif month in CONTROL_MONTHS:
        return "control"
    else:
        return "other"


peak_month_series: pd.Series = track_features["peak_month"]  # type: ignore
track_features["season"] = peak_month_series.apply(classify_season)

summer_songs = track_features[track_features["season"] == "summer"].copy()
control_songs = track_features[track_features["season"] == "control"].copy()

print(f"\nTotal unique songs analyzed: {len(track_features)}")
print(f"Songs peaking in Summer (Jun-Aug): {len(summer_songs)}")
print(f"Songs peaking in Control months (Jan-Feb, Oct-Dec): {len(control_songs)}")
print(
    f"Songs peaking in other months: {len(track_features[track_features['season'] == 'other'])}"
)

# --- ENHANCED APPROACH 1: TOP CHARTING SONGS ONLY ---
TOP_RANK_THRESHOLD = 150

top_summer = summer_songs[summer_songs["peak_rank"] <= TOP_RANK_THRESHOLD].copy()
top_control = control_songs[control_songs["peak_rank"] <= TOP_RANK_THRESHOLD].copy()

print(f"\n{'=' * 70}")
print(f"ANALYSIS 1: TOP {TOP_RANK_THRESHOLD} SONGS ONLY")
print(f"{'=' * 70}")
print(f"Summer songs in top {TOP_RANK_THRESHOLD}: {len(top_summer)}")
print(f"Control songs in top {TOP_RANK_THRESHOLD}: {len(top_control)}")

# T-tests on top songs
comparison_results = []
for feature in feature_cols:
    data_summer: pd.Series = top_summer[feature].dropna()  # type: ignore
    data_control: pd.Series = top_control[feature].dropna()  # type: ignore

    n1, n2 = len(data_summer), len(data_control)
    if n1 > 1 and n2 > 1:
        t_stat, p_val = ttest_ind(data_summer, data_control, equal_var=False)
        mean1, mean2 = data_summer.mean(), data_control.mean()
        s1, s2 = data_summer.std(), data_control.std()
        pooled_std = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
        cohen_d = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0

        sig_marker = ""
        p_val_float = float(p_val)
        if p_val_float < 0.001:
            sig_marker = "***"
        elif p_val_float < 0.01:
            sig_marker = "**"
        elif p_val_float < 0.05:
            sig_marker = "*"

        comparison_results.append(
            {
                "Feature": feature,
                "Summer Mean": f"{mean1:.3f}",
                "Control Mean": f"{mean2:.3f}",
                "Difference": f"{mean1 - mean2:.3f}",
                "Cohen's d": f"{cohen_d:.2f}",
                "P-Value": f"{p_val:.4f}",
                "Significant": sig_marker,
            }
        )

if comparison_results:
    results_df = pd.DataFrame(comparison_results)
    print("\nTop Songs Feature Comparison:")
    print(results_df.to_string(index=False))

# --- ENHANCED APPROACH 2: #1 HITS COMPARISON ---
print(f"\n{'=' * 70}")
print("ANALYSIS 2: #1 HITS COMPARISON")
print(f"{'=' * 70}")

number_one_summer = summer_songs[summer_songs["peak_rank"] == 1]
number_one_control = control_songs[control_songs["peak_rank"] == 1]

print(f"Songs reaching #1 in Summer: {len(number_one_summer)}")
print(f"Songs reaching #1 in Control months: {len(number_one_control)}")

number_one_results = []
for feature in feature_cols:
    s_mean = number_one_summer[feature].mean()
    w_mean = number_one_control[feature].mean()

    s_valid = bool(pd.notna(s_mean))
    w_valid = bool(pd.notna(w_mean))
    if s_valid and w_valid:
        number_one_results.append(
            {
                "Feature": feature,
                "Summer #1s Mean": f"{s_mean:.3f}",
                "Control #1s Mean": f"{w_mean:.3f}",
                "Difference": f"{s_mean - w_mean:.3f}",
            }
        )

if number_one_results:
    print("\n#1 Hits Feature Comparison:")
    print(pd.DataFrame(number_one_results).to_string(index=False))

# --- ENHANCED APPROACH 3: CATEGORICAL PATTERNS ---
print(f"\n{'=' * 70}")
print("ANALYSIS 3: CATEGORICAL PATTERNS")
print(f"{'=' * 70}")

# Create tempo categories
summer_songs_cat = summer_songs.copy()
control_songs_cat = control_songs.copy()

summer_songs_cat["tempo_category"] = pd.cut(
    summer_songs_cat["tempo"],
    bins=[0, 100, 120, 140, 200],
    labels=["Slow (<100)", "Medium (100-120)", "Upbeat (120-140)", "Fast (>140)"],
)
control_songs_cat["tempo_category"] = pd.cut(
    control_songs_cat["tempo"],
    bins=[0, 100, 120, 140, 200],
    labels=["Slow (<100)", "Medium (100-120)", "Upbeat (120-140)", "Fast (>140)"],
)

print("\nTempo Distribution:")
print("\nSummer:")
summer_tempo_series: pd.Series = summer_songs_cat["tempo_category"]  # type: ignore
summer_tempo_dist = summer_tempo_series.value_counts(normalize=True).sort_index() * 100
for cat in summer_tempo_dist.index:
    pct = summer_tempo_dist[cat]
    print(f"  {cat}: {pct:.1f}%")

print("\nControl:")
control_tempo_series: pd.Series = control_songs_cat["tempo_category"]  # type: ignore
control_tempo_dist = (
    control_tempo_series.value_counts(normalize=True).sort_index() * 100
)
for cat in control_tempo_dist.index:
    pct = control_tempo_dist[cat]
    print(f"  {cat}: {pct:.1f}%")

# Chi-square test for tempo categories
tempo_summer: pd.Series = summer_songs_cat["tempo_category"].dropna()  # type: ignore
tempo_control: pd.Series = control_songs_cat["tempo_category"].dropna()  # type: ignore
tempo_combined = pd.concat([tempo_summer, tempo_control], ignore_index=True)
season_labels = pd.Series(
    ["Summer"] * len(tempo_summer) + ["Control"] * len(tempo_control)
)

tempo_contingency = pd.crosstab(tempo_combined, season_labels)
contingency_size = int(tempo_contingency.size)
contingency_rows = int(tempo_contingency.shape[0])
if contingency_size > 0 and contingency_rows > 1:
    chi2, p_val, dof, expected = chi2_contingency(tempo_contingency)
    print(f"\nChi-Square Test for Tempo Distribution: χ²={chi2:.2f}, p={p_val:.4f}")

# Create energy categories
summer_songs_cat["energy_level"] = pd.cut(
    summer_songs_cat["energy"],
    bins=[0, 0.4, 0.6, 1.0],
    labels=["Low", "Medium", "High"],
)
control_songs_cat["energy_level"] = pd.cut(
    control_songs_cat["energy"],
    bins=[0, 0.4, 0.6, 1.0],
    labels=["Low", "Medium", "High"],
)

print("\nEnergy Distribution:")
print("\nSummer:")
summer_energy_series: pd.Series = summer_songs_cat["energy_level"]  # type: ignore
summer_energy_dist = (
    summer_energy_series.value_counts(normalize=True).sort_index() * 100
)
for cat in summer_energy_dist.index:
    pct = summer_energy_dist[cat]
    print(f"  {cat}: {pct:.1f}%")

print("\nControl:")
control_energy_series: pd.Series = control_songs_cat["energy_level"]  # type: ignore
control_energy_dist = (
    control_energy_series.value_counts(normalize=True).sort_index() * 100
)
for cat in control_energy_dist.index:
    pct = control_energy_dist[cat]
    print(f"  {cat}: {pct:.1f}%")

# --- ENHANCED APPROACH 4: LONGEVITY ANALYSIS ---
print(f"\n{'=' * 70}")
print("ANALYSIS 4: LONGEVITY ANALYSIS")
print(f"{'=' * 70}")

# Calculate how many weeks each song stayed on charts
weeks_on_chart_grouped = df_filtered.groupby("uri").size()
weeks_on_chart = pd.DataFrame(
    {
        "uri": list(weeks_on_chart_grouped.index),
        "weeks_charted": list(weeks_on_chart_grouped.values),
    }
)
track_features_with_weeks = track_features.merge(weeks_on_chart, on="uri")

# Update our season-specific dataframes
summer_songs_weeks = track_features_with_weeks[
    track_features_with_weeks["season"] == "summer"
].copy()
control_songs_weeks = track_features_with_weeks[
    track_features_with_weeks["season"] == "control"
].copy()

LONGEVITY_THRESHOLD = track_features_with_weeks["weeks_charted"].quantile(0.75)

summer_longlasting = summer_songs_weeks[
    summer_songs_weeks["weeks_charted"] >= LONGEVITY_THRESHOLD
]
control_longlasting = control_songs_weeks[
    control_songs_weeks["weeks_charted"] >= LONGEVITY_THRESHOLD
]

print(f"Threshold for long-lasting hits: {LONGEVITY_THRESHOLD:.0f} weeks")
print(f"Long-lasting Summer hits: {len(summer_longlasting)}")
print(f"Long-lasting Control hits: {len(control_longlasting)}")

longevity_results = []
for feature in feature_cols:
    s_data: pd.Series = summer_longlasting[feature].dropna()  # type: ignore
    w_data: pd.Series = control_longlasting[feature].dropna()  # type: ignore

    if len(s_data) > 1 and len(w_data) > 1:
        t_stat, p_val = ttest_ind(s_data, w_data, equal_var=False)
        s_mean, w_mean = s_data.mean(), w_data.mean()
        s1, s2 = s_data.std(), w_data.std()
        pooled_std = np.sqrt(
            ((len(s_data) - 1) * s1**2 + (len(w_data) - 1) * s2**2)
            / (len(s_data) + len(w_data) - 2)
        )
        cohen_d = (s_mean - w_mean) / pooled_std if pooled_std > 0 else 0

        sig_marker = ""
        p_val_float = float(p_val)
        if p_val_float < 0.001:
            sig_marker = "***"
        elif p_val_float < 0.01:
            sig_marker = "**"
        elif p_val_float < 0.05:
            sig_marker = "*"

        longevity_results.append(
            {
                "Feature": feature,
                "Summer Mean": f"{s_mean:.3f}",
                "Control Mean": f"{w_mean:.3f}",
                "Cohen's d": f"{cohen_d:.2f}",
                "P-Value": f"{p_val:.4f}",
                "Significant": sig_marker,
            }
        )

if longevity_results:
    print("\nLong-lasting Hits Feature Comparison:")
    print(pd.DataFrame(longevity_results).to_string(index=False))

# --- ENHANCED APPROACH 5: GENRE ANALYSIS ---
if "artist_genre" in df_filtered.columns:
    print("\n" + "=" * 70)
    print("ANALYSIS 5: GENRE DISTRIBUTION")
    print("=" * 70)

    # Map genres to songs based on peak month
    genre_series = df_filtered.groupby("uri")["artist_genre"].first()
    genre_dict: Dict[Any, Any] = dict(
        zip(genre_series.index.tolist(), genre_series.values.tolist())
    )

    track_features_with_genre = track_features_with_weeks.copy()
    track_features_with_genre["artist_genre"] = track_features_with_genre["uri"].map(
        genre_dict
    )

    # Replace missing values
    track_features_with_genre["artist_genre"] = track_features_with_genre[
        "artist_genre"
    ].replace([0, "0", "", None, np.nan], "Other/Unknown")

    summer_genres_series: pd.Series = track_features_with_genre[
        track_features_with_genre["season"] == "summer"
    ]["artist_genre"]  # type: ignore
    control_genres_series: pd.Series = track_features_with_genre[
        track_features_with_genre["season"] == "control"
    ]["artist_genre"]  # type: ignore

    print("\nNote: These are unique songs, not chart entries.")
    print("Each song counted once based on its peak month.")

    print("\nTop 10 Genres in Summer (by unique songs):")
    summer_top = summer_genres_series.value_counts().head(10)
    for idx, (genre, count) in enumerate(summer_top.items(), 1):
        pct = (count / len(summer_genres_series)) * 100
        print(f"{idx}. {genre}: {count} songs ({pct:.1f}%)")

    print("\nTop 10 Genres in Control months (by unique songs):")
    control_top = control_genres_series.value_counts().head(10)
    for idx, (genre, count) in enumerate(control_top.items(), 1):
        pct = (count / len(control_genres_series)) * 100
        print(f"{idx}. {genre}: {count} songs ({pct:.1f}%)")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
