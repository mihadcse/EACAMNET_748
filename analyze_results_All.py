# %% [markdown]
# # Imports

# %%
import os
import glob
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from IPython.display import display

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 200)

# %% [markdown]
# # Read Every CSV

# %%
DATASET_DIR = "/kaggle/input/datasets/syedhuzzatullahmihad/result-csv-files-eeg-me-mi"

# %%
csv_files = glob.glob(
    os.path.join(DATASET_DIR, "**", "*.csv"),
    recursive=True
)

print(f"Found {len(csv_files)} csv files")

# %% [markdown]
# ## read

# %%
dfs = {}

for f in csv_files:
    try:
        dfs[os.path.basename(f)] = pd.read_csv(f)
    except Exception as e:
        print(f"Cannot read {f}")

# %% [markdown]
# ## List Files

# %%
summary = []

for name, df in dfs.items():
    summary.append({
        "File": name,
        "Rows": len(df),
        "Columns": len(df.columns)
    })

summary = pd.DataFrame(summary)

summary.sort_values("Rows", ascending=False)

# %% [markdown]
# # Select Main benchmark result csv file

# %%
main = dfs["main_benchmark_results.csv"].copy()

# %%
print(main.shape)

display(main.head())

display(main.describe())

display(main.info())

# %%
missing = main.isna().sum()

missing = missing[missing>0]

missing.sort_values(ascending=False)

# %%
categorical = main.select_dtypes(include="object").columns

numerical = main.select_dtypes(exclude="object").columns

print(categorical)

print(numerical)

# %% [markdown]
# ## Experiments

# %%
main["model"].value_counts()

# %%
main["task"].value_counts()

# %%
main["workflow"].value_counts()

# %%
main["channel_set"].value_counts()

# %% [markdown]
# ### Split Seeds

# %%
main.groupby("split_seed").size()

# %% [markdown]
# ### Train Seeds

# %%
main.groupby("train_seed").size()

# %% [markdown]
# ## Best Models

# %%
main.groupby("model")["test_05_auc"].agg([
    "mean",
    "std",
    "max",
    "min",
    "count"
]).sort_values("mean", ascending=False)

# %% [markdown]
# ## Best Tasks

# %%
main.groupby("task")["test_05_auc"].mean()

# %% [markdown]
# ## Best Split

# %%
main.groupby("split_seed")["test_05_auc"].mean()

# %% [markdown]
# ## Heatmap

# %%
pivot = main.pivot_table(
    values="test_05_auc",
    index="model",
    columns="task",
    aggfunc="mean"
)

px.imshow(
    pivot,
    text_auto=True,
    aspect="auto",
    color_continuous_scale="Viridis"
)

# %% [markdown]
# ## Boxplot

# %%
px.box(
    main,
    x="model",
    y="test_05_auc",
    color="model"
)

# %% [markdown]
# ## Best Experiments

# %%
main.sort_values(
    "test_05_auc",
    ascending=False
).head(20)

# %% [markdown]
# ## Stability Across Seeds

# %%
main.groupby(
    ["model","split_seed"]
)["test_05_auc"].agg(
    ["mean","std"]
)

# %% [markdown]
# ## Correlation

# %%
metrics = [
    "test_05_accuracy",
    "test_05_auc",
    "test_05_f1",
    "test_05_precision",
    # "test_05_recall",
]

corr = main[metrics].corr()

px.imshow(corr,text_auto=True)

# %% [markdown]
# ## Leaderboard

# %%
leaderboard = (
    main.groupby("model")
    .agg(
        Mean_AUC=("test_05_auc","mean"),
        Std_AUC=("test_05_auc","std"),
        Mean_ACC=("test_05_accuracy","mean"),
        Mean_F1=("test_05_f1","mean"),
        Runs=("model","count")
    )
    .sort_values("Mean_AUC",ascending=False)
)

leaderboard

# %% [markdown]
# ## Save

# %%
leaderboard.to_csv("leaderboard.csv")

# %% [markdown]
# # Dataset Overview

# %%
print("="*70)
print("MAIN BENCHMARK OVERVIEW")
print("="*70)

print("Experiments :", len(df))
print("Columns     :", len(df.columns))

print("\nTasks")
display(df["task"].value_counts())

print("\nModels")
display(df["model"].value_counts())

print("\nWorkflows")
display(df["workflow"].value_counts())

print("\nChannel Sets")
display(df["channel_set"].value_counts())

print("\nSplit Seeds")
display(df["split_seed"].value_counts().sort_index())

print("\nTrain Seeds")
display(df["train_seed"].value_counts().sort_index())

# %% [markdown]
# ## Missing Experiments

# %%
runs = (
    df.groupby(["task","model"])
      .size()
      .reset_index(name="Runs")
)

display(runs)

# %% [markdown]
# ## Leaderboard

# %%
leaderboard = (
    df.groupby("model")
      .agg(
          Runs=("model","count"),
          Mean_AUC=("test_05_auc","mean"),
          Std_AUC=("test_05_auc","std"),
          Mean_ACC=("test_05_accuracy","mean"),
          Mean_F1=("test_05_f1","mean"),
          Mean_BACC=("test_05_balanced_accuracy","mean"),
      )
      .sort_values("Mean_AUC",ascending=False)
)

leaderboard

# %% [markdown]
# ## Model Ranking by Task

# %%
ranking = (
    df.groupby(["task","model"])
      .test_05_auc
      .mean()
      .unstack()
)

ranking

# %% [markdown]
# ## Seed Stability

# %%
seed = (
    df.groupby(["model","train_seed"])
      .test_05_auc
      .mean()
      .unstack()
)

seed

# %% [markdown]
# ## Subject Split Robustness

# %%
split = (
    df.groupby(["model","split_seed"])
      .test_05_auc
      .mean()
      .unstack()
)

split

# %% [markdown]
# ## Best Experiment

# %%
best = (
    df.sort_values("test_05_auc",ascending=False)
)

display(best.head(20))

# %% [markdown]
# ## Complexity vs Performance

# %%
import plotly.express as px

px.scatter(
    df,
    x="complexity_n_params",
    y="test_05_auc",
    color="model",
    hover_data=["task"],
    log_x=True
)

# %% [markdown]
# ## Speed vs Accuracy

# %%
px.scatter(
    df,
    x="complexity_cpu_ms_per_trial",
    y="test_05_auc",
    color="model",
    hover_name="model"
)

# %% [markdown]
# ## Correlation Between Metrics

# %%
metrics = [
    "test_05_accuracy",
    "test_05_balanced_accuracy",
    "test_05_precision",
    "test_05_recall_sensitivity",
    "test_05_specificity",
    "test_05_f1",
    "test_05_auc"
]

corr = df[metrics].corr()

corr

# %% [markdown]
# ## Publication Table

# %%
paper_table = (
    df.groupby("model")
      .agg(
          Accuracy=("test_05_accuracy","mean"),
          Balanced_ACC=("test_05_balanced_accuracy","mean"),
          Precision=("test_05_precision","mean"),
          Recall=("test_05_recall_sensitivity","mean"),
          Specificity=("test_05_specificity","mean"),
          F1=("test_05_f1","mean"),
          AUC=("test_05_auc","mean"),
          Params=("complexity_n_params","mean"),
      )
      .round(4)
      .sort_values("AUC",ascending=False)
)

paper_table

# %% [markdown]
# # Ablation result

# %% [markdown]
# ![image.png](attachment:cbac46e7-4889-4178-9f27-b92a2faf0a19.png)

# %%
ablation = dfs["ablation_results.csv"].copy()

# %%
print(ablation.shape)

display(ablation.head())

# %% [markdown]
# ## Overview

# %%
print("="*70)
print("ABLATION STUDY OVERVIEW")
print("="*70)

print("Experiments :", len(ablation))
print("Tasks       :", ablation.task.nunique())
print("Models      :", ablation.model.nunique())
print("Split Seeds :", sorted(ablation.split_seed.unique()))
print("Train Seeds :", sorted(ablation.train_seed.unique()))

display(ablation["ablation_factor"].value_counts())

# %% [markdown]
# ## Verify Experiment Completeness

# %%
runs = (
    ablation.groupby(["ablation_factor","task"])
      .size()
      .reset_index(name="Runs")
)

display(runs)

# %% [markdown]
# ## Mean Performance

# %%
ablation_summary = (
    ablation.groupby("ablation_factor")
      .agg(
          Runs=("model","count"),

          Mean_ACC=("test_05_accuracy","mean"),
          Std_ACC=("test_05_accuracy","std"),

          Mean_AUC=("test_05_auc","mean"),
          Std_AUC=("test_05_auc","std"),

          Mean_F1=("test_05_f1","mean"),

          Mean_BACC=("test_05_balanced_accuracy","mean"),
      )
      .round(4)
      .sort_values("Mean_AUC",ascending=False)
)

display(ablation_summary)

# %% [markdown]
# ## Per Task Analysis

# %%
task_summary = (
    ablation.groupby(["task","ablation_factor"])
      .agg(
          AUC=("test_05_auc","mean"),
          ACC=("test_05_accuracy","mean"),
          F1=("test_05_f1","mean")
      )
      .round(4)
)

display(task_summary)

# %% [markdown]
# ## Pivot Table

# %%
pivot = (
    ablation.pivot_table(
        values="test_05_auc",
        index="ablation_factor",
        columns="task",
        aggfunc="mean"
    )
)

display(pivot)

# %% [markdown]
# ## Standard Deviation

# %%
stability = (
    ablation.groupby("ablation_factor")
      .agg(
          Mean=("test_05_auc","mean"),
          Std=("test_05_auc","std")
      )
      .round(4)
)

display(stability)

# %% [markdown]
# ## Train Seed Stability

# %%
seed = (
    ablation.groupby(["ablation_factor","train_seed"])
      .test_05_auc
      .mean()
      .unstack()
)

display(seed)

# %% [markdown]
# ## Subject Split Robustness

# %%
split = (
    ablation.groupby(["ablation_factor","split_seed"])
      .test_05_auc
      .mean()
      .unstack()
)

display(split)

# %% [markdown]
# ## Best Experiments

# %%
best = (
    ablation.sort_values(
        "test_05_auc",
        ascending=False
    )
)

display(best.head(20))

# %% [markdown]
# ## Bar Plot

# %%
import seaborn as sns
plt.figure(figsize=(10,5))

sns.barplot(
    data=ablation,
    x="ablation_factor",
    y="test_05_auc",
    estimator=np.mean,
    errorbar="sd"
)

plt.xticks(rotation=30)
plt.ylabel("Mean Test AUC")
plt.title("Ablation Study")
plt.show()

# %% [markdown]
# ## Boxplot

# %%
plt.figure(figsize=(10,6))

sns.boxplot(
    data=ablation,
    x="ablation_factor",
    y="test_05_auc"
)

plt.xticks(rotation=30)

plt.show()

# %% [markdown]
# ## Complexity

# %%
complexity = (
    ablation.groupby("ablation_factor")
      .agg(
          Params=("complexity_n_params","mean"),
          MACs=("complexity_macs","mean"),
          CPU=("complexity_cpu_ms_per_trial","mean"),
          GPU=("complexity_gpu_ms_per_trial","mean"),
          AUC=("test_05_auc","mean")
      )
      .round(3)
)

display(complexity)

# %% [markdown]
# ## Complexity vs Performance

# %%
plt.figure(figsize=(8,6))

sns.scatterplot(
    data=complexity.reset_index(),
    x="Params",
    y="AUC",
    hue="ablation_factor",
    s=150
)

plt.xscale("log")

plt.show()

# %% [markdown]
# ## Final Thesis Table

# %%
paper_table = (
    ablation.groupby("ablation_factor")
      .agg(
          Accuracy=("test_05_accuracy","mean"),
          Balanced_ACC=("test_05_balanced_accuracy","mean"),
          Precision=("test_05_precision","mean"),
          Recall=("test_05_recall_sensitivity","mean"),
          Specificity=("test_05_specificity","mean"),
          F1=("test_05_f1","mean"),
          AUC=("test_05_auc","mean"),
          Params=("complexity_n_params","mean"),
      )
      .round(4)
      .sort_values("AUC",ascending=False)
)

display(paper_table)

# %% [markdown]
# # CropVoting Results

# %% [markdown]
# ![image.png](attachment:49729bdc-a618-488f-ad2b-60aea2c22005.png)

# %%
cropvote = dfs["cropvote_results.csv"].copy()

# %%
print("="*60)
print("CROP VOTING RESULTS")
print("="*60)

print("Rows:", len(cropvote))
print("Columns:", len(cropvote.columns))

print("\nTasks")
display(cropvote.task.value_counts())

print("\nCrop Ratios")
display(cropvote.crop_ratio.value_counts())

print("\nNumber of Crops")
display(cropvote.n_crops.value_counts())

# %% [markdown]
# ### Missing Values

# %%
cropvote.isna().sum()

# %% [markdown]
# ## Overall Performance

# %%
metrics = [
    "cropvote_accuracy",
    "cropvote_balanced_accuracy",
    "cropvote_precision",
    "cropvote_recall_sensitivity",
    "cropvote_specificity",
    "cropvote_f1",
    "cropvote_auc"
]

display(cropvote[metrics].describe().T)

# %% [markdown]
# ## Task-wise Performance

# %%
task_summary = (
    cropvote.groupby("task")
      .agg(
          Accuracy=("cropvote_accuracy","mean"),
          Balanced_ACC=("cropvote_balanced_accuracy","mean"),
          Precision=("cropvote_precision","mean"),
          Recall=("cropvote_recall_sensitivity","mean"),
          Specificity=("cropvote_specificity","mean"),
          F1=("cropvote_f1","mean"),
          AUC=("cropvote_auc","mean"),
      )
      .round(4)
      .sort_values("AUC",ascending=False)
)

display(task_summary)

# %% [markdown]
# ## Best Checkpoints

# %%
best = (
    cropvote.sort_values(
        "cropvote_auc",
        ascending=False
    )
)

display(best.head(20))

# %% [markdown]
# ## Worst Checkpoints

# %%
worst = (
    cropvote.sort_values(
        "cropvote_auc"
    )
)

display(worst.head(20))

# %% [markdown]
# ## Crop Ratio Analysis

# %%
ratio = (
    cropvote.groupby("crop_ratio")
      .agg(
          Mean_AUC=("cropvote_auc","mean"),
          Std=("cropvote_auc","std"),
          Mean_ACC=("cropvote_accuracy","mean")
      )
)

display(ratio)

# %% [markdown]
# ## Number of Crops Analysis

# %%
crops = (
    cropvote.groupby("n_crops")
      .agg(
          Mean_AUC=("cropvote_auc","mean"),
          Std=("cropvote_auc","std"),
          Mean_ACC=("cropvote_accuracy","mean")
      )
)

display(crops)

# %% [markdown]
# ## Per Task × Crop Ratio

# %%
pivot = (
    cropvote.pivot_table(
        values="cropvote_auc",
        index="task",
        columns="crop_ratio",
        aggfunc="mean"
    )
)

display(pivot)

# %% [markdown]
# ## Per Task × Number of Crops

# %%
pivot = (
    cropvote.pivot_table(
        values="cropvote_auc",
        index="task",
        columns="n_crops",
        aggfunc="mean"
    )
)

display(pivot)

# %% [markdown]
# ## Correlation

# %%
metrics = [
    "cropvote_accuracy",
    "cropvote_balanced_accuracy",
    "cropvote_precision",
    "cropvote_recall_sensitivity",
    "cropvote_specificity",
    "cropvote_f1",
    "cropvote_auc"
]

corr = cropvote[metrics].corr()

display(corr)

# %% [markdown]
# ## Final Thesis Table

# %%
paper_table = (
    cropvote.groupby("task")
      .agg(
          Accuracy=("cropvote_accuracy","mean"),
          Balanced_ACC=("cropvote_balanced_accuracy","mean"),
          Precision=("cropvote_precision","mean"),
          Recall=("cropvote_recall_sensitivity","mean"),
          Specificity=("cropvote_specificity","mean"),
          F1=("cropvote_f1","mean"),
          AUC=("cropvote_auc","mean"),
      )
      .round(4)
)

display(paper_table)

# %% [markdown]
# ![image.png](attachment:a5870d80-e876-43ca-8673-49f1f85350a9.png)

# %% [markdown]
# # Occlusion Result

# %% [markdown]
# ![image.png](attachment:1666bdb3-cc31-484f-b535-8ace21f9f6fc.png)

# %%
occlusion = dfs["occlusion_all.csv"].copy()

# %%
print("="*60)
print("OCCLUSION ANALYSIS")
print("="*60)

print("Rows:", len(occlusion))
print("Channels:", occlusion.channel.nunique())
print("Tasks:", occlusion.task.nunique())

display(occlusion.task.value_counts())

display(occlusion.channel.value_counts())

# %% [markdown]
# ## Overall Channel Importance

# %%
channel_importance = (
    occlusion.groupby("channel")
      .agg(
          Mean_AUC_Drop=("auc_drop","mean"),
          Std_AUC_Drop=("auc_drop","std"),
          Mean_BACC_Drop=("balanced_accuracy_drop","mean"),
          Runs=("channel","count")
      )
      .sort_values("Mean_AUC_Drop",ascending=False)
      .round(4)
)

display(channel_importance)

# %% [markdown]
# ## Most Important Channels

# %%
display(channel_importance.head(10))

# %% [markdown]
# ## Least Important Channels

# %%
display(channel_importance.tail(10))

# %% [markdown]
# ## Task-wise Importance

# %%
task_channel = (
    occlusion.groupby(["task","channel"])
      .agg(
          Mean_AUC_Drop=("auc_drop","mean")
      )
      .reset_index()
)

display(task_channel)

# %% [markdown]
# ## Pivot Table

# %%
pivot = (
    occlusion.pivot_table(
        values="auc_drop",
        index="channel",
        columns="task",
        aggfunc="mean"
    )
)

display(pivot)

# %% [markdown]
# ## Channel Stability

# %%
stability = (
    occlusion.groupby("channel")
      .agg(
          Mean=("auc_drop","mean"),
          Std=("auc_drop","std")
      )
      .sort_values("Mean",ascending=False)
)

display(stability)

# %% [markdown]
# ## Split Analysis

# %%
split = (
    occlusion.groupby(["channel","split_seed"])
      .auc_drop
      .mean()
      .unstack()
)

display(split)

# %% [markdown]
# ## Seed Analysis

# %%
seed = (
    occlusion.groupby(["channel","train_seed"])
      .auc_drop
      .mean()
      .unstack()
)

display(seed)

# %% [markdown]
# ## Best Channels per Task

# %%
best = (
    occlusion.groupby(["task","channel"])
      .auc_drop
      .mean()
      .reset_index()
      .sort_values(
          ["task","auc_drop"],
          ascending=[True,False]
      )
)

display(best)

# %% [markdown]
# ## Negative Drops
# If a channel has negative AUC drop, removing it actually improved performance.

# %%
negative = occlusion[occlusion.auc_drop < 0]

display(negative)

# %% [markdown]
# ## Thesis Table

# %%
paper_table = (
    occlusion.groupby("channel")
      .agg(
          Mean_AUC_Drop=("auc_drop","mean"),
          Std_AUC_Drop=("auc_drop","std"),
          Mean_BACC_Drop=("balanced_accuracy_drop","mean"),
      )
      .round(4)
      .sort_values("Mean_AUC_Drop",ascending=False)
)

display(paper_table)

# %% [markdown]
# ![image.png](attachment:05378fac-1fde-4f09-aed2-fa2628604885.png)

# %%



