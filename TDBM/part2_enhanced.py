import pandas as pd
from scipy.stats import ttest_ind, chi2_contingency
import numpy as np
import os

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
    (df_raw["rank"].fillna(201) <= 200) & (df_raw["week"].notna())
].copy()

week_series = pd.Series(df_filtered["week"])
df_filtered["month"] = week_series.dt.month

# --- ENHANCED APPROACH 1: Focus on TOP CHARTING songs only ---
# Instead of all songs in top 200, focus on top 50 or top 10
TOP_RANK_THRESHOLD = 50  # Adjust this: 10, 20, 50, etc.

df_top = df_filtered[df_filtered["rank"] <= TOP_RANK_THRESHOLD].copy()

# Create track tags
track_tags_data = []
for uri, months in pd.DataFrame(df_top).groupby("uri")["month"]:
    track_tags_data.append(
        {
            "uri": uri,
            "is_summer_hit": any(m in SUMMER_MONTHS for m in months),
            "is_control_hit": any(m in CONTROL_MONTHS for m in months),
        }
    )
track_tags = pd.DataFrame(track_tags_data)

for col in feature_cols:
    df_top[col] = pd.to_numeric(df_top[col], errors="coerce")

track_features = pd.DataFrame(df_top).groupby("uri")[feature_cols].mean().reset_index()
analysis_df = pd.merge(track_features, track_tags, on="uri")

summer_group = analysis_df[analysis_df["is_summer_hit"]].copy()
control_group = analysis_df[
    analysis_df[
        "is_control_hit"
    ]  # & ~analysis_df["is_summer_hit"] # TODO THIS REMOVES SONGS IN THE SUMMER HIT CATEGORY, MAYBE WE DON'T WANT THAT
].copy()

print(f"\n=== ANALYSIS 1: TOP {TOP_RANK_THRESHOLD} SONGS ONLY ===")
print(f"Unique Summer Hit Songs: {len(summer_group)}")
print(f"Unique Control Hit Songs (Winter Only): {len(control_group)}")

# T-tests on top songs
comparison_results = []
for feature in feature_cols:
    data_summer = summer_group.loc[:, feature].dropna()
    data_control = control_group.loc[:, feature].dropna()

    n1, n2 = len(data_summer), len(data_control)
    if n1 > 1 and n2 > 1:
        t_stat, p_val = ttest_ind(data_summer, data_control, equal_var=False)
        mean1, mean2 = data_summer.mean(), data_control.mean()
        s1, s2 = data_summer.std(), data_control.std()
        pooled_std = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
        cohen_d = (mean1 - mean2) / pooled_std

        comparison_results.append(
            {
                "Feature": feature,
                "Summer Mean": f"{mean1:.3f}",
                "Control Mean": f"{mean2:.3f}",
                "Difference": f"{mean1 - mean2:.3f}",
                "Cohen's d": f"{cohen_d:.2f}",
                "P-Value": f"{p_val:.4f}",
            }
        )

if comparison_results:
    results_df = pd.DataFrame(comparison_results)
    print("\nTop Songs Feature Comparison:")
    print(results_df.to_markdown(index=False))

# --- ENHANCED APPROACH 2: Peak Performance Analysis ---
# Compare songs that reached #1 in summer vs winter
print("\n=== ANALYSIS 2: #1 HITS COMPARISON ===")

df_number_ones = df_filtered[df_filtered["rank"] == 1].copy()

# Ensure month is a Series
month_series = pd.Series(df_number_ones["month"])
summer_ones = df_number_ones[month_series.isin(SUMMER_MONTHS)].copy()
winter_ones = df_number_ones[month_series.isin(CONTROL_MONTHS)].copy()

print(f"Number of #1 hits in Summer: {pd.Series(summer_ones['uri']).nunique()}")
print(f"Number of #1 hits in Winter: {pd.Series(winter_ones['uri']).nunique()}")

for col in feature_cols:
    summer_ones[col] = pd.to_numeric(summer_ones[col], errors="coerce")
    winter_ones[col] = pd.to_numeric(winter_ones[col], errors="coerce")

number_one_results = []
for feature in feature_cols:
    s_mean = pd.Series(summer_ones[feature]).mean()
    w_mean = pd.Series(winter_ones[feature]).mean()
    # Check both means are valid numbers - use isinstance to avoid type issues
    try:
        if isinstance(s_mean, (int, float)) and isinstance(w_mean, (int, float)):
            if not (np.isnan(s_mean) or np.isnan(w_mean)):
                number_one_results.append(
                    {
                        "Feature": feature,
                        "Summer #1s Mean": f"{s_mean:.3f}",
                        "Winter #1s Mean": f"{w_mean:.3f}",
                        "Difference": f"{s_mean - w_mean:.3f}",
                    }
                )
    except (TypeError, ValueError):
        continue

if number_one_results:
    print("\n#1 Hits Feature Comparison:")
    print(pd.DataFrame(number_one_results).to_markdown(index=False))

# --- ENHANCED APPROACH 3: Categorical Feature Analysis ---
# Create bins and test distributions
print("\n=== ANALYSIS 3: CATEGORICAL PATTERNS ===")

# Reload full dataset for this analysis
df_filtered_full = df_raw[
    (df_raw["rank"].fillna(201) <= 200) & (df_raw["week"].notna())
].copy()
df_filtered_full["month"] = pd.to_datetime(pd.Series(df_filtered_full["week"])).dt.month

for col in feature_cols:
    df_filtered_full[col] = pd.to_numeric(df_filtered_full[col], errors="coerce")

# Create track tags
track_tags_full_data = []
for uri, months in df_filtered_full.groupby("uri")["month"]:
    track_tags_full_data.append(
        {
            "uri": uri,
            "is_summer_hit": any(m in SUMMER_MONTHS for m in months),
            "is_control_hit": any(m in CONTROL_MONTHS for m in months),
        }
    )
track_tags_full = pd.DataFrame(track_tags_full_data)

track_features_full = df_filtered_full.groupby("uri")[feature_cols].mean().reset_index()
analysis_df_full = pd.merge(track_features_full, track_tags_full, on="uri")

summer_full = analysis_df_full[analysis_df_full["is_summer_hit"]].copy()
winter_full = analysis_df_full[
    analysis_df_full["is_control_hit"] & ~analysis_df_full["is_summer_hit"]
].copy()

# Create tempo categories
summer_full["tempo_category"] = pd.cut(
    pd.Series(summer_full["tempo"]),
    bins=[0, 100, 120, 140, 200],
    labels=["Slow (<100)", "Medium (100-120)", "Upbeat (120-140)", "Fast (>140)"],
)
winter_full["tempo_category"] = pd.cut(
    pd.Series(winter_full["tempo"]),
    bins=[0, 100, 120, 140, 200],
    labels=["Slow (<100)", "Medium (100-120)", "Upbeat (120-140)", "Fast (>140)"],
)

print("\nTempo Distribution:")
print("Summer:")
print(
    pd.Series(summer_full["tempo_category"]).value_counts(normalize=True).sort_index()
)
print("\nWinter:")
print(
    pd.Series(winter_full["tempo_category"]).value_counts(normalize=True).sort_index()
)

# Chi-square test for tempo categories
tempo_contingency = pd.crosstab(
    pd.concat(
        [
            pd.Series(summer_full["tempo_category"]),
            pd.Series(winter_full["tempo_category"]),
        ]
    ),
    pd.Series(["Summer"] * len(summer_full) + ["Winter"] * len(winter_full)),
)
if tempo_contingency.size > 0:
    chi2, p_val, dof, expected = chi2_contingency(tempo_contingency)
    print(f"\nChi-Square Test for Tempo Distribution: χ²={chi2:.2f}, p={p_val:.4f}")

# Create energy categories
summer_full["energy_level"] = pd.cut(
    pd.Series(summer_full["energy"]),
    bins=[0, 0.4, 0.6, 1.0],
    labels=["Low", "Medium", "High"],
)
winter_full["energy_level"] = pd.cut(
    pd.Series(winter_full["energy"]),
    bins=[0, 0.4, 0.6, 1.0],
    labels=["Low", "Medium", "High"],
)

print("\nEnergy Distribution:")
print("Summer:")
print(pd.Series(summer_full["energy_level"]).value_counts(normalize=True).sort_index())
print("\nWinter:")
print(pd.Series(winter_full["energy_level"]).value_counts(normalize=True).sort_index())

# --- ENHANCED APPROACH 4: Longevity Analysis ---
print("\n=== ANALYSIS 4: LONGEVITY ANALYSIS ===")

# Calculate how many weeks each song stayed on charts
weeks_grouped = pd.DataFrame(df_filtered_full).groupby("uri").size()
weeks_on_chart = pd.DataFrame(
    {"uri": weeks_grouped.index, "weeks_charted": weeks_grouped.values}
)
analysis_with_weeks = pd.merge(analysis_df_full, weeks_on_chart, on="uri")

# Compare long-lasting summer vs winter hits
weeks_series = pd.Series(analysis_with_weeks["weeks_charted"])
LONGEVITY_THRESHOLD = weeks_series.quantile(0.75)  # Top 25%

summer_longlasting = analysis_with_weeks[
    analysis_with_weeks["is_summer_hit"]
    & (analysis_with_weeks["weeks_charted"] >= LONGEVITY_THRESHOLD)
]
winter_longlasting = analysis_with_weeks[
    analysis_with_weeks["is_control_hit"]
    & ~analysis_with_weeks["is_summer_hit"]
    & (analysis_with_weeks["weeks_charted"] >= LONGEVITY_THRESHOLD)
]

print(f"Threshold for long-lasting hits: {LONGEVITY_THRESHOLD:.0f} weeks")
print(f"Long-lasting Summer hits: {len(summer_longlasting)}")
print(f"Long-lasting Winter hits: {len(winter_longlasting)}")

longevity_results = []
for feature in feature_cols:
    s_data = summer_longlasting.loc[:, feature].dropna()
    w_data = winter_longlasting.loc[:, feature].dropna()

    if len(s_data) > 1 and len(w_data) > 1:
        t_stat, p_val = ttest_ind(s_data, w_data, equal_var=False)
        s_mean, w_mean = s_data.mean(), w_data.mean()
        s1, s2 = s_data.std(), w_data.std()
        pooled_std = np.sqrt(
            ((len(s_data) - 1) * s1**2 + (len(w_data) - 1) * s2**2)
            / (len(s_data) + len(w_data) - 2)
        )
        cohen_d = (s_mean - w_mean) / pooled_std

        longevity_results.append(
            {
                "Feature": feature,
                "Summer Mean": f"{s_mean:.3f}",
                "Winter Mean": f"{w_mean:.3f}",
                "Cohen's d": f"{cohen_d:.2f}",
                "P-Value": f"{p_val:.4f}",
            }
        )

if longevity_results:
    print("\nLong-lasting Hits Feature Comparison:")
    print(pd.DataFrame(longevity_results).to_markdown(index=False))

# --- ENHANCED APPROACH 5: Genre Analysis (if available) ---
if "artist_genre" in df_filtered_full.columns:
    print("\n=== ANALYSIS 5: GENRE DISTRIBUTION ===")
    print("\nNote: These counts represent chart entries, not unique songs.")
    print("\nIf a song stays on the charts for multiple weeks, it's counted each week.")

    # Get most common genres
    df_with_genre = pd.merge(pd.DataFrame(df_filtered_full), track_tags_full, on="uri")

    # Replace missing/null genre values with "Other/Unknown"
    df_with_genre["artist_genre"] = df_with_genre["artist_genre"].replace(
        [0, "0", "", None, np.nan], "Other/Unknown"
    )

    summer_genre_series = pd.Series(
        df_with_genre[df_with_genre["is_summer_hit"]]["artist_genre"]
    )
    winter_genre_series = pd.Series(
        df_with_genre[
            df_with_genre["is_control_hit"] & ~df_with_genre["is_summer_hit"]
        ]["artist_genre"]
    )

    summer_genres = summer_genre_series.value_counts().head(10)
    winter_genres = winter_genre_series.value_counts().head(10)

    print("\nTop 10 Genres in Summer:")
    for idx in range(len(summer_genres)):
        genre = summer_genres.index[idx]
        count = summer_genres.iloc[idx]
        pct = (count / len(summer_genre_series)) * 100
        print(f"{idx + 1}. {genre}: {count} songs ({pct:.1f}%)")

    print("\nTop 10 Genres in Winter:")
    for idx in range(len(winter_genres)):
        genre = winter_genres.index[idx]
        count = winter_genres.iloc[idx]
        pct = (count / len(winter_genre_series)) * 100
        print(f"{idx + 1}. {genre}: {count} songs ({pct:.1f}%)")
