import copy

import matplotlib.pyplot as plt
import torch
import numpy as np
from tqdm import tqdm
import INR
from modules import models as INRFactory
from PIL import Image

weightPath = "/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_INR_db/train_INR_models/1656_model.pth"
weights_original = torch.load(weightPath, map_location="cuda")
weights_active = copy.deepcopy(weights_original)
rec_image_original = np.array(Image.open("/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_INR_db/train_INR_rec/1656_inference.png"))/255.0

coords = INR.genCoordinates(4258, 4258)
chunkingLimit = 1000000
layers = np.arange(0, 5)
layerMode = np.array(["sine", "gauss"])
torch.manual_seed(42)
model = INRFactory.get_INR(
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
model = torch.compile(model)

for thisHidden in layers:
    for thisMode in layerMode:
        mutationMagnitudes = []
        # Systematically tweak the weights neuron by neuron and measure the difference
        torch.manual_seed(42)
        for i in tqdm(range(192), unit='neuron mutation config', desc=f'testing layer {thisHidden} ({thisMode})'):
            # Construct the key of the weight that needs to be manipulated
            key = f"_orig_mod.net.{thisHidden}.{thisMode}Layer.linear.weight"
            randomMutation = torch.randn(size=(2 if thisHidden == 0 else 192, )).cuda()
            weightPointer = weights_active[key]
            weightPointer[i, :] += randomMutation
            model.load_state_dict(weights_active)
            weights_active = copy.deepcopy(weights_original)


            reconstruction = torch.zeros(size=(1, coords.shape[1], 3))
            with torch.no_grad():
                for startIdx in range(0, coords.shape[1], chunkingLimit):
                    reconstruction[:, startIdx:startIdx+chunkingLimit, ...] = model(coords[:, startIdx:startIdx+chunkingLimit, ...])
            rec_image_mutated = np.clip(reconstruction.view((4258, 4258, 3)).numpy(), 0, 1)
            diff_L2GreyScale = np.clip(np.linalg.norm(rec_image_original - rec_image_mutated, ord=2, axis=-1, keepdims=False), 0, 1)
            diffMean = np.mean(diff_L2GreyScale)
            mutationMagnitudes.append(diffMean)

        neuronArr = np.arange(1, 193)
        plt.plot(neuronArr, mutationMagnitudes)
        plt.xlabel(f"Neuron Number (max neuron: {np.argmax(mutationMagnitudes)} --> mean diff: {mutationMagnitudes[np.argmax(mutationMagnitudes)]}")
        plt.ylabel("Norm of global pixel difference between mutated and original image")
        plt.title(f"Mutation study for layer {thisHidden} ({thisMode})")
        plt.savefig(f"{thisHidden}_{thisMode}_mutationGraph.png")
        plt.clf()