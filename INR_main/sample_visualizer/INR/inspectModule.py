import torch
import matplotlib.pyplot as plt

INRWeights = torch.load("1656_model.pth", map_location="cpu")

weightDict = {}

for i in range(5):
    # weightDict[f"layer_{i}_mu_x"] = INRWeights[f'_orig_mod.net.{i}.RBFKernel.mu'].squeeze(0).squeeze(0).numpy()[0, :]
    # weightDict[f"layer_{i}_mu_y"] = INRWeights[f'_orig_mod.net.{i}.RBFKernel.mu'].squeeze(0).squeeze(0).numpy()[1, :]
    weightDict[f"layer_{i}_gamma_x"] = INRWeights[f'_orig_mod.net.{i}.RBFKernel.gamma'].squeeze(0).squeeze(0).numpy()[0, :]
    weightDict[f"layer_{i}_gamma_y"] = INRWeights[f'_orig_mod.net.{i}.RBFKernel.gamma'].squeeze(0).squeeze(0).numpy()[1, :]
    # print(weightDict[f"layer_{i}_gamma_x"])

# Pass the dictionary values directly as a list of arrays, and keys as labels
plt.boxplot(list(weightDict.values()), tick_labels=list(weightDict.keys()))

# Rotate labels so they don't overlap on the X-axis
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
