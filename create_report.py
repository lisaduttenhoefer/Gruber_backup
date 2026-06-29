import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Finde den neuesten Analyse-Ordner
all_dirs = [d for d in os.listdir('.') if d.startswith('Analyse_')]
latest_dir = sorted(all_dirs)[-1]
results_path = os.path.join(latest_dir, "results")
plots_path = os.path.join(latest_dir, "plots")

# Suche Z-Datei
z_file = os.path.join(results_path, [f for f in os.listdir(results_path) if 'Z' in f][0])
z_scores = np.loadtxt(z_file)
if len(z_scores.shape) == 1: z_scores = z_scores.reshape(1, -1)

# Plotting
plt.style.use('ggplot')
fig, ax = plt.subplots(figsize=(12, 7))
sns.histplot(z_scores[0], bins=100, kde=True, color='#2c3e50', ax=ax)
ax.axvline(1.96, color='#e74c3c', linestyle='--', label='Z = 1.96 (p < 0.05)')
ax.axvline(-1.96, color='#e74c3c', linestyle='--')

ax.set_title(f"Z-Score Verteilung - {latest_dir}", fontsize=15)
ax.set_xlabel("Abweichung (Z-Score)")
ax.set_ylabel("Anzahl Voxel")
ax.legend()

plot_name = f"Report_{datetime.now().strftime('%H-%M')}.png"
plt.savefig(os.path.join(plots_path, plot_name), dpi=300)
print(f"Report erstellt: {os.path.join(plots_path, plot_name)}")