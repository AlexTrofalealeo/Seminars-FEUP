# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportOperatorIssue=false
import pandas as pd
import numpy as np
import os
from typing import Dict, Any
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy.stats import zscore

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

# --- LOAD DATA ---
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "dataset", FILE_NAME)

try:
    df_raw = pd.read_csv(data_path, index_col=0, on_bad_lines="skip", low_memory=False)
    print(f"Data loaded successfully from {data_path}.")
except FileNotFoundError:
    print(f"\nERROR: Data file not found at {data_path}.")
    exit()

# --- PREPROCESSING ---
if "country" in df_raw.columns:
    df_raw = df_raw[df_raw["country"] == "Global"].copy()

df_raw["week"] = pd.to_datetime(df_raw["week"], errors="coerce")
df_raw["rank"] = pd.to_numeric(df_raw["rank"], errors="coerce")

if "duration" in df_raw.columns:
    df_raw["duration"] = pd.to_numeric(df_raw["duration"], errors="coerce")
    df_raw["duration_min"] = df_raw["duration"] / (1000 * 60)
else:
    df_raw["duration_min"] = np.nan

df_filtered = df_raw[
    (df_raw["rank"].fillna(201) <= 200) & (df_raw["week"].notna())
].copy()

week_col = df_filtered["week"]
df_filtered["month"] = week_col.dt.month

for col in feature_cols:
    if col in df_filtered.columns:
        df_filtered[col] = pd.to_numeric(df_filtered[col], errors="coerce")

# --- Create track features dataset ---
peak_indices = df_filtered.groupby("uri")["rank"].idxmin()
peak_info = df_filtered.loc[
    peak_indices, ["uri", "month", "rank", "track_name", "artist_names"]
].copy()
peak_month_dict: Dict[Any, Any] = dict(
    zip(peak_info["uri"].tolist(), peak_info["month"].tolist())
)
peak_rank_dict: Dict[Any, Any] = dict(
    zip(peak_info["uri"].tolist(), peak_info["rank"].tolist())
)
track_name_dict: Dict[Any, Any] = dict(
    zip(peak_info["uri"].tolist(), peak_info["track_name"].tolist())
)
artist_dict: Dict[Any, Any] = dict(
    zip(peak_info["uri"].tolist(), peak_info["artist_names"].tolist())
)

track_features = df_filtered.groupby("uri")[feature_cols].mean().reset_index()
track_features["peak_month"] = track_features["uri"].map(peak_month_dict)
track_features["peak_rank"] = track_features["uri"].map(peak_rank_dict)
track_features["track_name"] = track_features["uri"].map(track_name_dict)
track_features["artist_names"] = track_features["uri"].map(artist_dict)

track_features = track_features[track_features["peak_month"].notna()].copy()


def classify_season(month: Any) -> str:
    if month in SUMMER_MONTHS:
        return "summer"
    elif month in CONTROL_MONTHS:
        return "control"
    else:
        return "other"


peak_month_series = track_features["peak_month"]
track_features["season"] = peak_month_series.apply(classify_season)  # type: ignore

# Remove rows with missing features
track_features_clean = track_features.copy()
for col in feature_cols:
    track_features_clean = track_features_clean[track_features_clean[col].notna()]

print("\n" + "=" * 80)
print("FOCUSED OUTLIER ANALYSIS: The Weirdest Songs Only")
print("=" * 80)

# --- THE MISFITS: Songs in wrong season ---
print("\n" + "=" * 80)
print("🎭 THE SEASON MISFITS - Most interesting category!")
print("=" * 80)

summer_data = track_features_clean[track_features_clean["season"] == "summer"].copy()
control_data = track_features_clean[track_features_clean["season"] == "control"].copy()

# Calculate centroids
summer_centroid = summer_data[feature_cols].mean()
control_centroid = control_data[feature_cols].mean()


def calc_distance(row: pd.Series, centroid: pd.Series) -> float:
    diff = row[feature_cols].values - centroid.values  # type: ignore
    return float(np.sqrt((diff**2).sum()))


summer_data["dist_to_summer"] = summer_data.apply(
    lambda r: calc_distance(r, summer_centroid), axis=1
)
summer_data["dist_to_control"] = summer_data.apply(
    lambda r: calc_distance(r, control_centroid), axis=1
)
summer_data["misfit_score"] = (
    summer_data["dist_to_control"] - summer_data["dist_to_summer"]
)

control_data["dist_to_summer"] = control_data.apply(
    lambda r: calc_distance(r, summer_centroid), axis=1
)
control_data["dist_to_control"] = control_data.apply(
    lambda r: calc_distance(r, control_centroid), axis=1
)
control_data["misfit_score"] = (
    control_data["dist_to_summer"] - control_data["dist_to_control"]
)

# Only show TOP 10 misfits that also charted well
summer_misfits = summer_data[
    (summer_data["misfit_score"] < 0)
    & (summer_data["peak_rank"] <= 50)  # Only top 50 hits
].copy()

control_misfits = control_data[
    (control_data["misfit_score"] < 0)
    & (control_data["peak_rank"] <= 50)  # Only top 50 hits
].copy()

print(f"\n🌞 SUMMER HITS THAT SOUND LIKE WINTER (Top 10):")
print("These peaked in summer but have winter vibes\n")

if len(summer_misfits) > 0:
    top_misfits = summer_misfits.nsmallest(10, "misfit_score")
    for idx, (i, row) in enumerate(top_misfits.iterrows(), 1):
        print(f"{idx}. '{row['track_name']}' by {row['artist_names']}")
        print(f"   Peak: #{int(row['peak_rank'])}")
        print(f"   Why it's weird:")
        if row["energy"] < summer_centroid["energy"] - 0.1:
            print(
                f"     • Low energy ({row['energy']:.2f} vs summer avg {summer_centroid['energy']:.2f})"
            )
        if row["valence"] < summer_centroid["valence"] - 0.1:
            print(
                f"     • Not happy/upbeat ({row['valence']:.2f} vs summer avg {summer_centroid['valence']:.2f})"
            )
        if row["acousticness"] > summer_centroid["acousticness"] + 0.2:
            print(
                f"     • Very acoustic ({row['acousticness']:.2f} vs summer avg {summer_centroid['acousticness']:.2f})"
            )
        if row["danceability"] < summer_centroid["danceability"] - 0.1:
            print(
                f"     • Not very danceable ({row['danceability']:.2f} vs summer avg {summer_centroid['danceability']:.2f})"
            )
        print()
else:
    print("  No significant misfits found in top 50")

print(f"\n❄️ WINTER HITS THAT SOUND LIKE SUMMER (Top 10):")
print("These peaked in winter but have summer vibes\n")

if len(control_misfits) > 0:
    top_misfits = control_misfits.nsmallest(10, "misfit_score")
    for idx, (i, row) in enumerate(top_misfits.iterrows(), 1):
        print(f"{idx}. '{row['track_name']}' by {row['artist_names']}")
        print(f"   Peak: #{int(row['peak_rank'])}")
        print(f"   Why it's weird:")
        if row["energy"] > control_centroid["energy"] + 0.1:
            print(
                f"     • High energy ({row['energy']:.2f} vs winter avg {control_centroid['energy']:.2f})"
            )
        if row["valence"] > control_centroid["valence"] + 0.1:
            print(
                f"     • Very happy/upbeat ({row['valence']:.2f} vs winter avg {control_centroid['valence']:.2f})"
            )
        if row["danceability"] > control_centroid["danceability"] + 0.1:
            print(
                f"     • Very danceable ({row['danceability']:.2f} vs winter avg {control_centroid['danceability']:.2f})"
            )
        print()
else:
    print("  No significant misfits found in top 50")

# --- THE EXTREMES: Most unusual songs overall ---
print("\n" + "=" * 80)
print("🚨 THE EXTREMES - Most Statistically Unusual Hits")
print("=" * 80)

all_songs_for_outliers = pd.concat([summer_data, control_data], ignore_index=True)

# Only look at top 100 hits
top_hits = all_songs_for_outliers[all_songs_for_outliers["peak_rank"] <= 100].copy()

print(f"\nAnalyzing {len(top_hits)} songs that reached top 100...")

# Use Isolation Forest on top hits only
scaler = StandardScaler()
features_scaled = scaler.fit_transform(top_hits[feature_cols])

iso_forest = IsolationForest(contamination=0.05, random_state=42, n_estimators=200)
predictions = iso_forest.fit_predict(features_scaled)
scores = iso_forest.score_samples(features_scaled)

top_hits["anomaly_score"] = scores
top_hits["is_outlier"] = predictions == -1

extreme_outliers = top_hits[top_hits["is_outlier"]].copy()

print(f"\n🔥 TOP 15 MOST ANOMALOUS HITS:")
print("(Songs that are just straight up weird)\n")

if len(extreme_outliers) > 0:
    top_extreme = extreme_outliers.nsmallest(15, "anomaly_score")

    for idx, (i, row) in enumerate(top_extreme.iterrows(), 1):
        season_emoji = "🌞" if row["season"] == "summer" else "❄️"
        print(f"{idx}. {season_emoji} '{row['track_name']}' by {row['artist_names']}")
        print(f"   Peak: #{int(row['peak_rank'])} | Season: {row['season'].title()}")

        # Find what makes it weird
        weird_features = []
        for feat in feature_cols:
            feat_mean = top_hits[feat].mean()
            feat_std = top_hits[feat].std()
            z_score = (row[feat] - feat_mean) / feat_std
            if abs(z_score) > 2:
                direction = "very high" if z_score > 0 else "very low"
                weird_features.append(f"{feat}: {direction} ({row[feat]:.2f})")

        if weird_features:
            print(f"   Unusual features: {', '.join(weird_features[:3])}")
        print()

# --- SUPER SHORT SUMMARY ---
print("\n" + "=" * 80)
print("📊 QUICK SUMMARY")
print("=" * 80)

misfit_file = pd.concat(
    [
        summer_misfits.nsmallest(10, "misfit_score"),
        control_misfits.nsmallest(10, "misfit_score"),
    ],
    ignore_index=True,
)

extreme_file = extreme_outliers.nsmallest(15, "anomaly_score")

# Save ONLY the interesting ones
output_path = os.path.join(current_dir, "top_outliers_only.csv")
final_outliers = pd.concat(
    [misfit_file, extreme_file], ignore_index=True
).drop_duplicates(subset=["uri"])
final_outliers = final_outliers.sort_values("anomaly_score")

# Add human-readable labels
final_outliers["outlier_type"] = final_outliers.apply(
    lambda r: "Summer song with winter vibes"
    if r["season"] == "summer" and r["misfit_score"] < 0
    else "Winter song with summer vibes"
    if r["season"] == "control" and r["misfit_score"] < 0
    else "Statistically extreme",
    axis=1,
)

cols_to_save = [
    "track_name",
    "artist_names",
    "season",
    "peak_rank",
    "outlier_type",
    "energy",
    "valence",
    "danceability",
    "acousticness",
    "tempo",
]
final_outliers[cols_to_save].to_csv(output_path, index=False)

print(f"\n✅ Saved {len(final_outliers)} interesting outliers to: {output_path}")
print("\nThese are the ACTUAL weirdos worth investigating!")
print("- Summer hits that sound like winter")
print("- Winter hits that sound like summer")
print("- Statistically bizarre songs that don't fit any pattern")

print("\n" + "=" * 80)
