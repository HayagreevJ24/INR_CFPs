"""
This file implements systematic resampling of all high-res data to the median resolution of the dataset.
The aim of this task is to understand how the native resolution affects downstream performance.

Details:
- Fetches the softmax DB with all the labeled images.
- Each image in its original resolution is resampled to the median resolution, 2464 ** 2, reported in inspectDataset.py
- Two resampling techniques are used:
    - a) Bilinear resampling: Implemented using torchvision.transforms.v2: 4 neighboring pixels are used to reconstruct the image.
    - b) learned resampling: The trained INR weights are interpolated at the median resolution.
- All files are organized by their INR index in the destination directory. The filenames are stripped. DatasetDB can be used to retrieve filenames.
- This file can be extended to other resampling techniques, eg: bicubic or lanczos (sinc resampling).
"""
import modules.wire

RESOLUTION = [2464, 2464]
# Essential imports
import torch
from dataset_generator import DatasetDB
from PIL import Image
import concurrent.futures
from tqdm import tqdm
from INR import genCoordinates
from modules import models
import torchvision.transforms.v2.functional as F
import matplotlib.pyplot as plt
import numpy as np
# Auxiliary libraries
from pathlib import Path

# Configure appropriate directories
resampledMaster = Path("/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data_resampled")
mode = "INR" # choose from bilinear, INR
destDir = resampledMaster / mode  # contains (split)_resampled, where split is ["train", "test", "val"]


configurationDict = {}
"""
configurationDict nested structure:
    train: {
        INRIndices (list[int]): [...]
        INRWeightPaths (list[PosixPath]): [...], 
        absoluteImagePaths (list[PosixPath]): [...],
        absoluteDestPaths (list[PosixPath]): [...]
    }
    test: {...}
    val: {...}
"""

# Load dataset and obtain INR indices of all images, along with their image paths and INR weight paths
datasetDB = DatasetDB.from_pkl("/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_INR_db/Classifier Configuration Databases/dbConfig_softmaxAll.pkl")

# Helper function to fetch the destination path of the resampled image
def getDestPath(INRIndex: int, splitType: str) -> str:
    return f"/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data_resampled/{mode}/{splitType}_resampled/{INRIndex}_{mode}_resampled.png"

# Helper functions and functor classes to upsample a given image according to the method described

def bilinearResample(imagePath, destPath):
    image = Image.open(imagePath)
    tensor = F.to_image(image) # tv_tensor class
    tensor_scaled = F.to_dtype(tensor, dtype=torch.float32, scale=True)
    tensor_resized = F.resize(tensor_scaled, size=RESOLUTION)
    image_resampled = F.to_pil_image(tensor_resized)
    image_resampled.save(destPath)

def INRResample(INRWeightPath, destPath):
    weights = torch.load(INRWeightPath, map_location="cuda")
    persistentINRModel.load_state_dict(weights, assign=True)
    with torch.no_grad():
        resampled = persistentINRModel(coords).reshape(*RESOLUTION, 3).detach().cpu().numpy()   # (2464, 2464, 3)
    # Clip the image
    resampled = np.clip(resampled, 0, 1)
    # Convert it into a PIL image
    plt.imsave(destPath, resampled)


# Define a persistent INR model that cycles through all the state dictionaries
persistentINRModel = models.get_INR(
        "wire",
        in_features=2,
        out_features=3,
        hidden_features=384,
        hidden_layers=5,
        outermost_linear=True,
        RBFKernelSetup= {
            "use": True,
            "W": -1,
            "H": -1,
            "anisotropic": True,
            "trainable": False
        },
        bias=True,
        complex=False,
        rngSeed=42,
        w_0=20,
        s_0=10,
        hyperparameters_trainable=False,
        prior_path=None
    ).to("cuda")
persistentINRModel = torch.compile(persistentINRModel)
coords = genCoordinates(*RESOLUTION).to("cuda")
persistentINRModel.init_coords(coords)



# Populate the configuration dict
for splitType in ["train", "test", "val"]:
    imageTupleArr = getattr(datasetDB, f"{splitType}Arr")
    destSplitDir = destDir / f"{splitType}_resampled"
    configurationDict[splitType] = dict()
    configurationDict[splitType]["INRIndices"] = [thisTuple[0] for thisTuple in imageTupleArr]
    configurationDict[splitType]["INRWeightPaths"] = list(map(lambda thisIndex: datasetDB.extendedGetAbsolutePaths(thisIndex, splitType, "modelPaths"), configurationDict[splitType]["INRIndices"]))
    configurationDict[splitType]["absoluteImagePaths"] = datasetDB.getAbsolutePaths(
        [thisTuple[1] for thisTuple in imageTupleArr],
        splitType,
        torch.argmax(torch.tensor([thisTuple[2] for thisTuple in imageTupleArr]), dim=1)
    )
    configurationDict[splitType]["absoluteDestPaths"] = list(map(lambda index: getDestPath(index, splitType),configurationDict[splitType]["INRIndices"]))

# Run the resampler
for splitType in ["train", "test", "val"]:
    if mode == "bilinear":
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            # list(...) forces evaluation of the generator.
            # Exceptions in threads will be raised immediately to the main thread.
            list(
                tqdm(
                    executor.map(
                        bilinearResample,
                        configurationDict[splitType]["absoluteImagePaths"],
                        configurationDict[splitType]["absoluteDestPaths"],
                    ),
                    total=len(
                        configurationDict[splitType]["absoluteImagePaths"]
                    ),
                    unit="images",
                    desc=f"Resampling {splitType} images (bilinear)",
                )
            )
    elif mode == "INR":
        # Cannot use concurrent execution: model state will get corrupted.
        # Zip inputs and iterate with tqdm so every step updates live and failures break immediately.
        for weightPath, destPath in tqdm(
            zip(
                configurationDict[splitType]["INRWeightPaths"],
                configurationDict[splitType]["absoluteDestPaths"],
            ),
            total=len(configurationDict[splitType]["INRWeightPaths"]),
            unit="images",
            desc=f"Resampling {splitType} images (INR)",
        ):
            INRResample(weightPath, destPath)
