import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

resToMaxLR = pd.read_csv("ResToMaxLR.csv").to_numpy()

res, log_maxLR = resToMaxLR[:, 0], resToMaxLR[:, 1]


sortIndices = np.argsort(res)
res = res[sortIndices]
log_maxLR = log_maxLR[sortIndices]

# Model is size against log(LR)

slope, intercept = np.polyfit(np.log10(res), log_maxLR, deg=1)
log_maxLR_smooth = slope * np.log10(res) + intercept

plt.plot(res, log_maxLR)
plt.plot(res, log_maxLR_smooth)
plt.xlabel("Resolution")
plt.ylabel("log(LR)")
plt.show()

print(slope, intercept)