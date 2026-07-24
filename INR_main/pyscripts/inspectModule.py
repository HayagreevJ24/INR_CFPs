import torch
import matplotlib.pyplot as plt
from INR import genCoordinates
from modules import models
import numpy as np

fpath = "/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_INR_db/train_INR_models/1656_model.pth"

weights_all: dict = torch.load(fpath, map_location="cuda")

params_sine = dict()
params_gauss = dict()


for paramName, paramTensor in weights_all.items():
    if "sineLayer" in paramName:
        params_sine[paramName.replace("_orig_mod.", "").replace("sineLayer.", "")] = paramTensor
    elif "gaussLayer" in paramName:
        params_gauss[paramName.replace("_orig_mod.", "").replace("gaussLayer.", "")] = paramTensor
    else:
        params_sine[paramName.replace("_orig_mod.", "")] = paramTensor
        params_gauss[paramName.replace("_orig_mod.", "")] = paramTensor

sineModel = models.get_INR(nonlin="siren",
                           in_features=2,
                           out_features=3,
                           hidden_features=192,
                           hidden_layers=4,
                           outermost_linear=True,
                           bias=True,
                           rngSeed=42,
                           w_0=10,
                           hyperparameters_trainable=False,
                           init_weights=True,
                           prior_path=None).to("cuda")

gaussModel = models.get_INR(nonlin="gauss",
                            in_features=2,
                            out_features=3,
                            hidden_features=192,
                            hidden_layers=4,
                            outermost_linear=True,
                            bias=True,
                            complex=False,
                            s_0=30,
                            hyperparameters_trainable=False,
                            prior_path=None).to("cuda")

wireModel = models.get_INR(
    "wire",
    in_features=2,
    out_features=3,
    hidden_features=192,
    hidden_layers=4,
    outermost_linear=True,
    RBFKernelSetup={
        "use": False,
        "W": -1,
        "H": -1,
        "anisotropic": True,
        "trainable": True
    },
    bias=True,
    complex=False,
    rngSeed=42,
    w_0=10,
    s_0=30,
    hyperparameters_trainable=False,
    prior_path=None
).to("cuda")
wireModel = torch.compile(wireModel)

sineModel.load_state_dict(params_sine)
gaussModel.load_state_dict(params_gauss)
wireModel.load_state_dict(weights_all)

coords = genCoordinates(4258, 4258)
chunkingLimit = 20000
reconstruction = torch.zeros(size=(1, coords.shape[1], 3))
with torch.no_grad():
    for startIdx in range(0, coords.shape[1], chunkingLimit):
        reconstruction[:, startIdx:startIdx+chunkingLimit, ...] = sineModel(coords[:, startIdx:startIdx+chunkingLimit, ...])
rec_image = np.clip(reconstruction.view((4258, 4258, 3)).numpy(), 0, 1)

plt.imshow(rec_image)
plt.imsave("sine_rec.png", rec_image)

with torch.no_grad():
    for startIdx in range(0, coords.shape[1], chunkingLimit):
        reconstruction[:, startIdx:startIdx+chunkingLimit, ...] = gaussModel(coords[:, startIdx:startIdx+chunkingLimit, ...])

rec_image = np.clip(reconstruction.view((4258, 4258, 3)).numpy(), 0, 1)

plt.imshow(rec_image)
plt.imsave("gauss_rec.png", rec_image)

with torch.no_grad():
    for startIdx in range(0, coords.shape[1], chunkingLimit):
        reconstruction[:, startIdx:startIdx+chunkingLimit, ...] = wireModel(coords[:, startIdx:startIdx+chunkingLimit, ...])

rec_image = np.clip(reconstruction.view((4258, 4258, 3)).numpy(), 0, 1)

plt.imshow(rec_image)
plt.imsave("wire_rec.png", rec_image)

