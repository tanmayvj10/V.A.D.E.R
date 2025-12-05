import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("training_log.csv")

def add_trendline(ax, x, y, color="black", label="Trend"):
    if len(x) > 1:
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        ax.plot(x, p(x), color=color, linewidth=3, alpha=0.7, label=label)


# ------------------------------
# Detect difficulty-switch points
# ------------------------------
difficulty = df["difficulty"].values
switch_points = []

for i in range(1, len(difficulty)):
    if difficulty[i] != difficulty[i - 1]:
        switch_points.append((df["episode"][i], difficulty[i]))

print("Difficulty switches at episodes:", switch_points)

def draw_difficulty_markers(ax):
    """Draw vertical dashed lines on the given axis for each difficulty change."""
    for ep, lvl in switch_points:
        ax.axvline(ep, color="purple", linestyle="--", alpha=0.5)
        ax.text(ep, ax.get_ylim()[1] * 0.95,
                f"D{lvl}", rotation=90, color="purple",
                verticalalignment="top", horizontalalignment="right",
                fontsize=8)


plt.figure(figsize=(14, 10))


# --------------------- 1. Total Reward ---------------------
ax1 = plt.subplot(2, 2, 1)
ax1.plot(df["episode"], df["reward"], alpha=0.6, label="Reward")
add_trendline(ax1, df["episode"], df["reward"], color="red", label="Reward Trend")

draw_difficulty_markers(ax1)

ax1.set_title("Total Reward")
ax1.set_xlabel("Episode")
ax1.set_ylabel("Reward")
ax1.legend()
ax1.grid()


# --------------------- 2. Food Ratio ------------------------
ax2 = plt.subplot(2, 2, 2)
ax2.plot(df["episode"], df["food_ratio"], color="green", alpha=0.7, label="Food Ratio")
add_trendline(ax2, df["episode"], df["food_ratio"], color="black", label="Food Trend")

draw_difficulty_markers(ax2)

ax2.set_title("Food Ratio (Food eaten / Total food)")
ax2.set_xlabel("Episode")
ax2.set_ylabel("Food Ratio")
ax2.set_ylim(0, 1)
ax2.legend()
ax2.grid()


# --------------------- 3. Danger Ratio ---------------------
ax3 = plt.subplot(2, 2, 3)
ax3.plot(df["episode"], df["danger_ratio"], color="red", alpha=0.7, label="Danger Ratio")
add_trendline(ax3, df["episode"], df["danger_ratio"], color="black", label="Danger Trend")

draw_difficulty_markers(ax3)

ax3.set_title("Danger Ratio (Danger stepped / Total danger)")
ax3.set_xlabel("Episode")
ax3.set_ylabel("Danger Ratio")
ax3.set_ylim(0, 1)
ax3.legend()
ax3.grid()


# --------------------- 4. Completion Rate -------------------
ax4 = plt.subplot(2, 2, 4)
df["rolling_completion"] = df["all_food_collected"].rolling(window=50).mean()

ax4.plot(df["episode"], df["rolling_completion"], color="blue", label="Completion (Rolling)")
add_trendline(ax4, df["episode"], df["rolling_completion"].fillna(0),
              color="black", label="Completion Trend")

draw_difficulty_markers(ax4)

ax4.set_title("All Food Collected (Rolling 50-Episode Avg)")
ax4.set_xlabel("Episode")
ax4.set_ylabel("Completion Rate")
ax4.set_ylim(0, 1)
ax4.legend()
ax4.grid()


plt.tight_layout()
plt.show()
