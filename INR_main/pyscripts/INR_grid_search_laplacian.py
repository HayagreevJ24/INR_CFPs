# STAGE 3: Hyperparameter Optimizer file
# learningRate and omega_0 are parameters
# width and depth are also parameters, but they are integers
# Optimize a given set of images/either random or chosen deliberately for PSNR, SSIM/Jacobian, and Fitting time. 
# Auxiliary Imports
import os
import numpy as np
from tqdm import tqdm 
import matplotlib
matplotlib.use("Agg")    # Headless Anti-Grain Rendering to save high-quality pixel data to buffer, HPC does not have GUI backend.
import matplotlib.pyplot as plt
from modules import models
from dataset_generator import GenerateDataset
import sys
from datetime import datetime
import seaborn as sns # for heat maps
import utils_local
import pickle
import time
# Configure matplotlib settings
plt.gray()

# PyTorch Main Libraries
# PyTorch Main Libraries
import torch.nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from PIL import Image
from torchvision import transforms
#-----------------------------------------------------------------------------------------------------------------------
# STEP 1: Set Device
# Set PyTorch Device for Hardware Acceleration - This has been planned out with redundancy on the HPC cluster.
device = 'cuda'                 # 'cpu', 'cuda', 'xla', or 'mps'.
deviceUnavailFail = False
device = utils_local.setDevice(device, deviceUnavailFail)
torch.device(device)
#-----------------------------------------------------------------------------------------------------------------------
# STEP 2: Set important global variables and gather data.  
DATASET = "high"  # 'low'or 'high' resolution datasets. 
rootPath = utils_local.getFilePath(DATASET, purpose="root")
dbDir = utils_local.getFilePath(DATASET, purpose="hyperparams")
numClasses = 1
myGenerator = GenerateDataset(rootPath, numClasses)
myGenerator.generateDataset(("AMD", 0, 0, 15))    # Only 15 validation images to compute INR
print(myGenerator)

#----PART OF EXPERIMENT TO DETERMINE FEASIBLE ARCHITECTURE---#
# Short the validation part for highest resolution images: COMMENT THIS OUT
with open("CONCLUDED EXPERIMENTS/dataInspection/top5dataArr_descending.pkl", "rb") as f:
    imageData = pickle.load(f)
print(imageData) # NOTE: DO NOT RELY ON THESE LABELS❗Only use them for image paths. 
classNames = ["AMD"]
alpha = 0.5  # Importance given to laplacian variance L2 difference.
beta = 0.5   # Importance given to pixel-wise mean squared error between images.
gamma = 0  # Importance given to SSIM.
maxPoints = 512 * 512
#-----------------------------------------------------------------------------------------------------------------------
# STEP 3: Helper
def genCoordinates(W, H) -> torch.tensor: 
    xCo = torch.linspace(-1, 1, W)
    yCo = torch.linspace(-1, 1, H)
    X, Y = torch.meshgrid(xCo, yCo, indexing='xy')
    coordinates = torch.hstack((X.reshape(-1, 1), Y.reshape(-1, 1)))[None, ...].to(device)
    return coordinates
#-----------------------------------------------------------------------------------------------------------------------
# Step 4: Define the metric to minimize
# alpha * L + beta * M + gamma (1 - S)
def computeLoss(reconstruction: torch.Tensor, target: torch.Tensor,
                alpha=1.0, beta=1.0, gamma=1.0, epsilon1=1e-8, epsilon2=1e-8) -> torch.Tensor:

    B, C, H, W = reconstruction.shape
    device = reconstruction.device

    # SSIM component
    # Compute per-channel mean over spatial dims
    meanRecon = reconstruction.mean([2, 3], keepdim=True)
    meanTarget = target.mean([2, 3], keepdim=True)
    varRecon = ((reconstruction - meanRecon) ** 2).mean([2, 3])
    varTarget = ((target - meanTarget) ** 2).mean([2, 3])
    covariance = ((reconstruction - meanRecon) * (target - meanTarget)).mean([2, 3])

    SSIM = ((2 * meanRecon.squeeze([2, 3]) * meanTarget.squeeze([2, 3]) + epsilon1) *
            (2 * covariance + epsilon2)) / \
           ((meanRecon.squeeze([2, 3]) ** 2 + meanTarget.squeeze([2, 3]) ** 2 + epsilon1) *
            (varRecon + varTarget + epsilon2))

    # Average SSIM over channels to get per-image SSIM
    SSIM = SSIM.mean(dim=1)  # shape (B,)

    # Laplacian loss
    # 3x3 Laplacian kernel
    kernel = torch.tensor([[0, 1, 0],
                           [1, -4, 1],
                           [0, 1, 0]], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
    kernel = kernel.repeat(C, 1, 1, 1)  # repeat for each channel

    # Convolve each channel separately
    lapRec = F.conv2d(reconstruction, kernel, padding=1, groups=C)
    lapOrig = F.conv2d(target, kernel, padding=1, groups=C)

    # Laplacian loss: L2 difference per image
    lapLoss = ((lapRec - lapOrig) ** 2).mean([1, 2, 3])  # shape (B,)

    # MSE loss
    MSE = F.mse_loss(reconstruction, target, reduction='none').mean([1, 2, 3])  # shape (B,)

    # Combine
    finalLoss = alpha * MSE + beta * (1 - SSIM) + gamma * lapLoss
    return finalLoss.mean()
#--------------------------------------------------------------------------------------------------------
# STEP 5: Configure Hyperparameters (both the optimizer and non-optimizer hyperparameters)

def hyperparameterConfig(*args) -> tuple: 
    hypsDict = {}
    optimizers = []
    opgridsStandalone = []
    opNames = ""
    # Expected function signature: (<name of the hyperparameter>, start, stop, step), ... OR (<name of the hyperparameter>, constant). 
    for thisHyp in args:
        if len(thisHyp) == 2: 
            # Constant variable
            hypsDict[thisHyp[0]] = thisHyp[1]
        else:
            optimizers.append(thisHyp)
    # Once all the optimizers have been collected, define a sweep grid
    for optuple in optimizers:
        print(optuple)
        opgridsStandalone.append(torch.arange(optuple[1], optuple[2] + 1, optuple[3]))
        opNames += optuple[0].capitalize()
    opGridFinal = torch.cartesian_prod(*opgridsStandalone)
    opNames += "Sweep"
    hypsDict[opNames] = opGridFinal
    metricValues = torch.zeros(opGridFinal.shape[0])
    PSNRValues = torch.zeros(opGridFinal.shape[0])
    timeValues = torch.zeros(opGridFinal.shape[0])
    return hypsDict, metricValues, PSNRValues, timeValues
#--------------------------------------------------------------------------------------------------------
# STEP 6: REDEFINED a clean version of INRs below without all the directory logic, intended only to perform hyperparameter optimization. Make this more modular and declutter processINRs in INR.py ❗❗❗

def processINRsOptim(imageData, nonLinearity, computeLoss, thisDepth, thisBreadth, thisLR, thisEpochs, thisw0, thisSigma0, storeIndex) -> tuple:
    # Inputs: generateDataset Data Array, coordinates, loss function, and all the hyperparameters associated with a SINGLE element of the sweep array
    # returns: a tuple with the mean PSNR and the mean loss for that sweep element. 
    configMeanPSNR = 0
    configMeanLoss = 0
    allImagesLoss = np.zeros(len(imageData))
    allPSNRs = np.zeros(len(imageData))
    allTimes = np.zeros(len(imageData))
    start = time.time()
    for i, thisImageTuple in enumerate(imageData):
        try:
            # Store image data
            thisImagePath = thisImageTuple[0]
            thisImage = transforms.ToTensor()(Image.open(thisImagePath)).to(device)
            thisImage = utils_local.cropBorders(thisImage)
            C, H, W = thisImage.shape
            coordinates = genCoordinates(W, H)
            # Instantiate model
            model = models.get_INR(
                nonlin=nonLinearity,
                in_features=2,
                out_features=3,
                hidden_features=thisBreadth,
                hidden_layers=thisDepth,
                first_omega_0=thisw0,
                hidden_omega_0=thisw0,
                scale=thisSigma0,
                pos_encode=False,
                sidelength=H
            )
            model.to(device)
            # Set torch optimizer and LR scheduling
            optim = torch.optim.Adam(lr=thisLR * min(1, maxPoints / (H * W)), params=model.parameters()) # LR scaled down by batch size
            scheduler = LambdaLR(optim, lambda x: 0.1 ** min(x / thisEpochs, 1))

            # Create ground truth (y) from image
            groundTruth = thisImage.permute(1, 2, 0).reshape(1, H * W, 3).to(device)

            # Logic to obtain best reconstruction
            MSEEpochRecord = torch.zeros(thisEpochs, device=device)
            bestMSE = torch.tensor(float('inf'), device=device)
            bestReconstruction = None
            activeReconstruction = torch.zeros_like(groundTruth)
            bestReconstructionPSNR = torch.tensor(0.0, device=device)

            # Training loop
            for epoch in range(thisEpochs):
                indices = torch.randperm(H * W, device=device)

                for thisBatch in range(0, H * W, maxPoints):
                    batchIndices = indices[thisBatch:min(H * W, thisBatch + maxPoints)].to(device)
                    batchX = coordinates[:, batchIndices, ...].to(device)
                    batchY = groundTruth[:, batchIndices, ...].to(device)
                    batchYhat = model(batchX)

                    with torch.no_grad():
                        activeReconstruction[:, batchIndices, ...] = batchYhat

                    batchLoss = (batchYhat - batchY).pow(2).mean()
                    optim.zero_grad()
                    batchLoss.backward()
                    optim.step()
                
                with torch.no_grad():
                    MSEEpochRecord[epoch] = ((groundTruth - activeReconstruction) ** 2).mean().item()
            
                scheduler.step()

                # High score logic
                if MSEEpochRecord[epoch] < bestMSE or epoch == 0:
                    bestMSE = MSEEpochRecord[epoch]
                    bestReconstruction = activeReconstruction.reshape(H, W, 3).detach().cpu().numpy()
                    bestRecTensor = torch.tensor(bestReconstruction, device=device).permute(2, 0, 1).unsqueeze(0)
                    bestReconstructionPSNR = 10 * torch.log10(1/bestMSE)
            allImagesLoss[i] = computeLoss(bestRecTensor, thisImage.unsqueeze(0))
            allPSNRs[i] = bestReconstructionPSNR
            allTimes[i] = time.time() - start
        except Exception as e:
            print(f"Error occured while processing image {i} {thisImageTuple[0]}: {e}")
            with open(f"{dbDir}/hypOptimERR.txt", "a") as f:
                f.write(f"Error occured while processing image {i} {thisImageTuple[0]}: {e}")
        else:
            pass

        if i == storeIndex:
            plt.imsave(f"{dbDir}/features-{thisBreadth}-layers-{thisDepth}.png", np.clip(bestReconstruction, 0, 1))
    configMeanPSNR = np.mean(allPSNRs)
    configMeanLoss = np.mean(allImagesLoss)
    configMeanTime = np.mean(allTimes)
    print(f"Config: ({thisDepth}, {thisBreadth}), PSNR: {configMeanPSNR}, Loss: {configMeanLoss}, Time: {configMeanTime}\n")
    return configMeanPSNR, configMeanLoss, configMeanTime

#--------------------------------------------------------------------------------------------------------
# STEP 7: Run over all configurations. 
# OUTPUT LOGGING (please run the program only from terminal)
start = datetime.now()
print(f"\n\n-----------------------------------------------------------\nFILE: {sys.argv[0]} \nExperiment/Trial Name: {sys.argv[1]}")
print(f"Short description of purpose: {sys.argv[2]}")
print(f"START DATE AND TIME: {start}")

# Implement the model (with the hyperparameter suite from STEP 3)
nonLinearity = "siren"  # FIXED, will not be optimized.
hyperparameterDictionary, lossGrid, PSNRGrid, timeGrid = hyperparameterConfig(("depth", 3, 6, 1), ("breadth", 512, 1280, 256), ("lr", 5e-3), ("numberEpochs", 100), ("omega0", 20), ("sigma0", 30))
sweepGrid:torch.tensor = hyperparameterDictionary["DepthBreadthSweep"] # last item in the dictionary is the meshed variable (depth x breadth)
storeIndex = 0
print(sweepGrid, sweepGrid.shape)
print(lossGrid, PSNRGrid, lossGrid.shape)
for i, config in enumerate(tqdm(sweepGrid, total=sweepGrid.shape[0])):
    PSNRGrid[i], lossGrid[i], timeGrid[i] = processINRsOptim(imageData[:1], nonLinearity, computeLoss, config[0], config[1], hyperparameterDictionary["lr"], 
                     hyperparameterDictionary['numberEpochs'], hyperparameterDictionary['omega0'], hyperparameterDictionary['sigma0'], storeIndex)
# Store the original image for comparison
# Did not modify this for feasibility study - manually saved image
print(f"Path to original: {myGenerator.valArr[storeIndex][0]}")
orig = transforms.ToTensor()(Image.open(myGenerator.valArr[storeIndex][0])).permute(1, 2, 0).detach().cpu().numpy()
plt.imsave(f"{dbDir}/original.png", np.clip(orig, 0, 1))

# Produce heat maps of the loss and PSNR and time
plt.figure(figsize=(14, 12))
plt.subplot(1, 1)
sns.heatmap(PSNRGrid.view(4, 4).detach().cpu().numpy(), annot=True, xticklabels=256 * np.arange(2, 6), yticklabels=np.arange(3, 7), cmap="viridis")
plt.title("PSNR Heatmap")
plt.xlabel("Number of Hidden Features")
plt.ylabel("Number of Hidden Layers")

plt.subplot(1, 2)
sns.heatmap(lossGrid.view(4, 4).detach().cpu().numpy(), annot=True, xticklabels=256 * np.arange(2, 6), yticklabels=np.arange(3, 7), cmap="viridis")
plt.title("Loss Heatmap")
plt.xlabel("Number of Hidden Features")
plt.ylabel("Number of Hidden Layers")
plt.tight_layout()


plt.subplot(1, 3)
sns.heatmap(timeGrid.view(4, 4).detach().cpu().numpy(), annot=True, xticklabels=256 * np.arange(2, 6), yticklabels=np.arange(3, 7), cmap="viridis")
plt.title("INR Fitting Time")
plt.xlabel("Number of Hidden Features")
plt.ylabel("Number of Hidden Layers")
plt.tight_layout()
plt.savefig(f"{dbDir}/hyperparam_heatmaps.png", dpi=300)


# Store configuration results
with open(f"{dbDir}/hyperparameter.txt", "a") as f: 
    for i, config in enumerate(sweepGrid):
        f.write(
            f"Number of Hidden Layers (Depth): {config[0].item()} | "
            f"Number of Hidden Features (Width): {config[1].item()} | "
            f"Mean Loss: {lossGrid[i].item():.6f} | "
            f"Mean PSNR: {PSNRGrid[i].item():.2f} |"
            f"Mean Training Time: {timeGrid[i].item():.3f}\n"
        )

# OUTPUT LOGGING
end = datetime.now()
print(f"END DATE AND TIME: {end}")
print(f"EXECUTION TIME: {end - start}")
print("END OF LOG")