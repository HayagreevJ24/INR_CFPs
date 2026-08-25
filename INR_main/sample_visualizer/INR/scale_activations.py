# Script to determine scale factor for activations after RBF gating
# Resources used:
# 1. Batch fitted INRs (prior) without using RBF
# 2. Batch fitted INRs (prior) using RBF.

"""
Register forward hook for each model to store the activations of a forward pass over 100 ** 2 coordinates.
Then, determine the mean over each coord position (L, d), storing it in a tensor for use during training.
"""
import torch
from INR import genCoordinates
from modules import models
from modules.wire import RealWIRELayer

model_RBF = models.get_INR(
    "wire",
    in_features=2,
    out_features=3,
    hidden_features=384,
    hidden_layers=4,
    outermost_linear=True,
    RBFKernelSetup={
        "use": True,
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
).cuda()
model_RBF = torch.compile(model_RBF)
model_RBF_state_dict = torch.load("1656_model.pth", map_location="cuda")
model_RBF.load_state_dict(model_RBF_state_dict)

model_vanilla = models.get_INR(
    "wire",
    in_features=2,
    out_features=3,
    hidden_features=384,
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
).cuda()
model_vanilla = torch.compile(model_vanilla)
model_vanilla_state_dict = torch.load("/home/hayagjey/Desktop/INR_CFPs/INR_main/sample_visualizer/INR/0_model_wo_RBF.pth", map_location="cuda")
model_vanilla.load_state_dict(model_vanilla_state_dict)

activations_RBF = torch.zeros(5, 100 ** 2, 384, device="cuda")  # (L, coords, d)
activations_vanilla = torch.zeros_like(activations_RBF, device="cuda")

def get_hook(i, vanilla):
    def thisLayer_store_activations(module, inTensor, outTensor):
        if vanilla:
            activations_vanilla[i, ...] = outTensor
        else:
            activations_RBF[i, ...] = outTensor
    return thisLayer_store_activations

for i in range(len(model_RBF.net)):
    if isinstance(model_RBF.net[i], RealWIRELayer): # only look at 1 input + 4 hidden layers with d dim feature maps
        model_RBF.net[i].register_forward_hook(get_hook(i, False))

for i in range(len(model_vanilla.net)):
    if isinstance(model_vanilla.net[i], RealWIRELayer): # only look at 1 input + 4 hidden layers with d dim feature maps
        model_vanilla.net[i].register_forward_hook(get_hook(i, True))

coords = genCoordinates(100, 100) # (1, 100**2, 2)
model_RBF.init_coords(coords)
with torch.no_grad():
    _ = model_RBF(coords)
    _ = model_vanilla(coords)

scales = activations_vanilla.mean(1)/(activations_RBF.mean(1) + 1e-4) # (5, 384)
scales = scales.mean(1)
print(scales)