import matplotlib.pyplot as plt
import torch
import numpy as np
from INR import genCoordinates
from modules import models

# Load the weight dictionary
stateDict = torch.load("/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_INR_db/train_INR_models/1656_model.pth", map_location="cuda")

# Initialize the model
persistentINRModel = models.get_INR(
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

stateDict_uncompiled = {}
for k, v in stateDict.items():
    stateDict_uncompiled[k.replace("_orig_mod.", "")] = v

persistentINRModel.load_state_dict(stateDict_uncompiled)

activations = []
handles = []

def hook(layer, inTensor, outTensor):
    activations.append(outTensor)

# Register the hook
for thisLayer in persistentINRModel.net:
    handles.append(thisLayer.register_forward_hook(hook))

coords = genCoordinates(4258, 4258).to("cuda")

with torch.no_grad():
    _ = persistentINRModel(coords)

for handle in handles:
    handle.remove()



def activations_svd(act_tensor: torch.Tensor, nOut: int) -> torch.Tensor:
    """
    Projects a high dimensional tensor onto a lower dimensional tensor with nFeatures.
    Input shape: (m, nIn)
    Output shape: (m, nOut)
    """

    # Prepare the data for SVD: center each feature

    centered = act_tensor - act_tensor.mean(dim=0, keepdim=True)
    U, S, Vt = torch.linalg.svd(centered, full_matrices=False) # U: (m, m) S: (m, nIn), Vt: (nIn, nIn)
    principalComponents = Vt[:nOut] # (nOut, nIn)

    # Project into PCA space
    # the columns of V, i.e rows of Vt are the eigenvectors of the covariance matrix
    act_PCA = torch.matmul(centered, principalComponents.T)

    return act_PCA

for i, thisAct in enumerate(activations[:-1]):
    act_PCA = activations_svd(thisAct.squeeze(0).cpu(), 3) # (nCoords, 3)
    act_PCA = np.clip(act_PCA.view((4258, 4258, 3)).cpu().numpy(), 0, 1)
    plt.imsave(f"layer_{i}_activations.png", act_PCA)
