# Stage 2: Cataract vs Healthy Binary Classifier

"""
This file implements the class INR for implementing stage 2 of the INR UROP Project.
"""
import copy
# Auxiliary Imports
import os
import random

import numpy as np
import matplotlib
import traceback

import torchvision.io

matplotlib.use("Agg")    # Headless Anti-Grain Rendering to save high-quality pixel data to buffer, HPC does not have GUI backend.
import matplotlib.pyplot as plt
from modules import models
from dataset_generator import DatasetDB
import utils_local
from datetime import datetime
import time
import threading
import queue
import concurrent.futures  # This is critical to bypass the global interpreter lock and call processINRs in parallel
import argparse
from pathlib import Path
import torch._dynamo
torch._dynamo.config.allow_unspec_int_on_nn_module = True
import torch.nn.functional as F
import tqdm as tqdm

# Configure remaining matplotlib settings
plt.gray()


# PyTorch Main Libraries
import torch.nn
from torch.optim.lr_scheduler import LambdaLR
from PIL import Image
from torchvision import transforms
#------------------------------------------------------------------------------------------------------------
# STEP 1: Implement Data Loading here: This will be substituted for by the generator in "DatasetGenerator.py".

# Set PyTorch Device for Hardware Acceleration - This has been planned out with redundancy on the HPC cluster.
# Set PyTorch Device for Hardware Acceleration - This has been planned out with redundancy on the HPC cluster.
device = 'cuda'                 # 'cpu', 'cuda', 'xla', or 'mps'.
deviceUnavailFail = False
device = utils_local.setDevice(device, deviceUnavailFail, verbose=False)
torch.device(device)

# Device being trained on for directory specifications: "gl" (greatlakes) or "local"
nodeType = "local"

# Declare visualizer mode. In this environment, the INRs and reconstructions are saved to a different folder ("sample_visualizer/INR") and the state of previous INRs, reconstructions, and the arrays is not altered.
visualizer = False
# Choose whether to process the test and validation datasets for further pipelining. Set these to false if using visualizer mode.
saveTest = True
saveVal = True
# Generic INR generation - multiple images
DATASETTYPE = "imagenette2"
rootPath = utils_local.getFilePath(datasetType=DATASETTYPE, visualizer=visualizer, stage="INR", purpose="root", splitType=None, DBsub=None, nodeType=nodeType) # directs to the main storage db
numClasses = 6 # CHANGE THIS as needed

#------------------------------------------------------------------------------------------------------------
# STEP 2: Implement the model

# 2a Configure Hyperparameters
nonLinearity = 'wire'         # type of nonlinearity eg: 'wire', 'siren', 'relu'
maxEpochs = 10000            # Number of passes over the entire image
minEpochs = 2500                 # Number of minimum epochs before early stopping considered
earlyStopping = True
maxPoints = 206 ** 2
# Learning Rate defined in image loop (needs to be adjusted per image)
# Gabor filter constants.
# We suggest omega0 = 4 and sigma0 = 4 for denoising, and omega0=20, sigma0=30 for image representation
omega_0 = 20
s_0 = 10
parallelProcessingCount = 1 # NOTE: DO NOT CHANGE THIS - if you need to, move the model instantiation inside the worker.
# Network parameters
hiddenLayers = 5   # Number of Hidden Layers in the MLP
hiddenFeatures = 384   # Number of perceptron units per Hidden Layer
# Batch size and LR need to be calculated for images using functions found in utils_local.

# Settings for reproducibility
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision('high')


# Set metrics generation hyperparameters
errPlotInterval = 4    # Plot error bars for MSE every 4 epochs.

# Scharr filter weight for loss function
useScharr = False # WARNING: 3x slowdown
scharrWeight = 0.001

# Create a global queue object that lives on the CPU and saves data as INR training completes.
saveQueue = queue.Queue()


# 2b Helper: Generate Normalized co-ordinate space for input into INR.
def genCoordinates(W, H) -> torch.Tensor:
    xCo = torch.linspace(-1, 1, W)
    yCo = torch.linspace(-1, 1, H)
    X, Y = torch.meshgrid(xCo, yCo, indexing='xy')
    coordinates = torch.hstack((X.reshape(-1, 1), Y.reshape(-1, 1)))[None, ...].to(device)
    return coordinates

# 2c: Helper function: Produce Logging directories for logger function
def getDirs(mode:str) -> tuple:
    if visualizer:
        modelDir = reconstructionDir = imageTensorDir = DBDir = metricsDir = utils_local.getFilePath(DATASETTYPE, True, "INR", None, None, None, nodeType)
        if mode == "test" or mode == "val":
            print("Note: With visualizer enabled, all files will be saved to the same directory without distinguishing between train, test, and cross-validation. Ensure your filenames are unique.")
    else:
        metricsDir = utils_local.getFilePath(DATASETTYPE, False, "INR", "metrics", None, None, nodeType)
        DBDir = utils_local.getFilePath(DATASETTYPE, False, "INR", "DB", None, None, nodeType)
        modelDir = utils_local.getFilePath(DATASETTYPE, False, "INR", "DB", mode, "models", nodeType)
        reconstructionDir = utils_local.getFilePath(DATASETTYPE, False, "INR", "DB", mode, "rec", nodeType)
        imageTensorDir = utils_local.getFilePath(DATASETTYPE, False, "INR", "DB", mode, "tensors", nodeType)
    return modelDir, reconstructionDir, imageTensorDir, DBDir, metricsDir

# 2d: Load the saved databases - fixed for reproducibility
_, _, _, DBDir, _ = getDirs("train") # DBDir, mode does not matter here
INRDBObject = DatasetDB.from_pkl(str(Path(DBDir)/"active_config_db"/"dbConfig.pkl"))


# 2d: Create Global variables that the logger will accrue for summarizing training
trainDict = {
    "recMSEsum": 0, 
    "recPSNRsum": 0, 
    "finalMSEsum": 0, 
    "finalPSNRsum": 0, 
    "timesSum": 0, 
    "epochsSum": 0,
    "numImages": 0
}

if saveTest:
    testDict = trainDict.copy()

if saveVal:
    valDict = trainDict.copy()

#------------------------------------------------------------------------------------------------------------------------
# Custom learning rate scheduler, produced using trial and error.
class LRSchedulerObject:
    """
    LR Scheduler for INR fitting
    Parameters:
        holdEpochs: number of epochs for which maximum LR is held
        maxEpochs: maximum number of total epochs for which images can train for
        decayBase: base of exponential decay (s.t. LR will be decayBase * maxLR after maxEpochs)
    """

    def __init__(self, decayBase:float, holdEpochs: int, maxEpochs: int):
        self.holdEpochs = holdEpochs
        self.maxEpochs = maxEpochs
        self.decayBase = decayBase

    def getLRMultiplier(self, thisEpoch:int) -> float:
        # Case one: 0 <= thisEpoch <= holdEpochs: return 1
        # Case two: holdEpochs < thisEpoch <= maxEpochs
        if thisEpoch <= self.holdEpochs:
            return 1
        else:
            decayExponent = (thisEpoch - self.holdEpochs)/(self.maxEpochs - self.holdEpochs)
            return float((self.decayBase) ** decayExponent)


#------------------------------------------------------------------------------- UPDATED LOGIC USING PARALLEL PROCESSING BELOW -----------------------------------
def processImageINR(model, initialWeights, imagePath:str|list[str], index:int, mode:str, synchronous:bool=False, batchImages:bool=False):
    """
    Processes an INR for a single image/an average INR for a batch of images residing at imagePath with global hyperparameters.
    Has the option to use the queue asynchronous logger to prevent GPU I/O bottlenecks. 
    If the INR training is successful, the following data are sent to the loger
    1. the reconstruction tensor 
    2. the final inference result
    3. model's weights
    4. MSE history for image
    5. best reconstruction MSE for image
    6. PSNR history for image
    7. best reconstruction PSNR for image
    8. time taken to fit the INR
    9. Epochs trained for
    10. learning rate
    11. final inference MSE for the image
    12. final infrence PSNR for the image
    13. Image Path
    14. Image INR Index
    15. mode: train/test/val
    16. Uncropped resolution tuple
    17. Cropped resolution tuple
    If the INR training is NOT successful, the following data are instead sent:
    1. An exception string
    2. Image Path
    3. Image INR Index
    4. mode: train/test/val
    In both cases, run is returned immediately. The GPU is pipelined for maximum throughput, so no blocking or synchronous operations are scheduled on it.
    If synchronous training is enabled, the data above is also returned to the calling function for normal processing.
    """
    # Requires checks: cannot have batchImages = False and imagePath being a list[str].
    if batchImages:
        assert isinstance(imagePath, list), "You have specified batch INR training on multiple images. Please ensure that imagePath is a list."

    # Step 1. Initiate stopwatch
    start = time.time()

    try: # Wrap whole loop in exception handling to handle unexpected inconsistencies in the dataset.
        # Step 2. Produce Images (no need to crop them, Automorph has cropped them already)
        # Representation invariant: if batchImages = True, then imagePath is a list[str]. If batchImages is false, then imagePath is a singe string path.
        if not batchImages:
            img_numpy = np.array(Image.open(imagePath).convert('RGB'), dtype=np.uint8)[..., :3] # Loads one image into a numpy array
            H, W, C = img_numpy.shape
            T = 1 # Not batching images
            img_tensor: torch.Tensor = torch.from_numpy(img_numpy).permute((2, 0, 1)).float()/255.0 # (C, H, W) and normalize to float32 tensor
            gt = img_tensor.to(device)
            gt = gt.unsqueeze(0) # for consistency in shapes
            maxEpochs = 10000 # config v3 # TODO: CHANGE THIS BACK to 10k after range find test and remove rangeTestLR from arguments
        else:
            # Batch processing
            # Read image paths and determine the lowest resolution
            # Not needed for low resolution images: they are fixed in size
            allImagesTensors = []
            if DATASETTYPE == "high" or DATASETTYPE == "imagenette2":
                # High-res batching of images: determine the lowest resolution in the list of image paths
                minRes = float("inf")
                minH = 0
                minW = 0
                for thisImagePath in imagePath:
                    img_numpy = np.array(Image.open(thisImagePath), dtype=np.uint8)
                    # Need to crop it and store the tensor
                    img_tensor: torch.Tensor = torch.from_numpy(img_numpy).permute((2, 0, 1)).float() / 255.0  # (C, H, W) and normalize to float32 tensor
                    gt = img_tensor.to(device)
                    allImagesTensors.append(gt)
                    _, thisH, thisW = gt.shape
                    if thisH * thisW < minRes:
                        minRes = thisH * thisW
                        minH = thisH
                        minW = thisW
            else:
                # Low res batching of images
                minH = 224
                minW = 224 # Fixed
                for thisImagePath in imagePath:
                    img_numpy = np.array(Image.open(thisImagePath), dtype=np.uint8)
                    img_tensor: torch.Tensor = torch.from_numpy(img_numpy).permute((2, 0, 1)).float() / 255.0  # (C, H, W) and normalize to float32 tensor
                    gt = img_tensor.to(device)
                    allImagesTensors.append(gt)

            # All images have to be the same resolution: Determine a tensor transform to operate on the images
            batchTransform = transforms.Resize((minH, minW)) # Lowest resolution
            processedTensors = [batchTransform(thisTensor) for thisTensor in allImagesTensors]
            gt = torch.stack(processedTensors, dim=0)
            T, C, H, W = gt.shape
            maxEpochs = 350 # Avoid landing in a valley for prior init.
            # Loading configured into normalized float32 image.
            
        # Step 3: Reset the state dictionary of the model to the prior/standard initialization]
        model.reset_weights(initialWeights)

        # Step 4: Setup optimization
        # Early stopping configuration
        if earlyStopping:
            esObj = INREarlyStopping(minEpochs)
        # If there are fewer pixels in image than sampling count, look at all the pixels per epoch.
        # TODO: Removed for the sake of testing large gamma for RBF, reimplement with LR Range test
        learningRate = utils_local.LRFunction(H)
        maxPoints = 206 ** 2
        optim = torch.optim.Adam(lr=learningRate, params=model.named_parameters())

        # schedulerObject = LRSchedulerObject(0.1, 500, maxEpochs)
        # scheduler = LambdaLR(optim, schedulerObject.getLRMultiplier)
        scheduler = None
        #--------------------------------------------- (Isotropic Scharr Edge detection filter) ----------------------------------------
        # To eliminate spectral bias in MSE loss, include data about edges in the loss function.
        # Step 5a: Compute the Scharr gradients (x edges and y edges)
        if True:
            # 1. AGGRESSIVELY MASK THE OUTER BOUNDARY
            # Kill the outer 30 pixels of the image tensor to eliminate the camera frame entirely
            scharrX = torch.tensor([
                [-3, 0, 3],
                [-10, 0, 10],
                [-3, 0, 3]
            ], dtype=torch.float32, device=device) # shape (3, 3)
            scharrY = scharrX.T
            # Reshape the filters to (1, 1, 3, 3) so convolution is applied correctly, resulting in one output.
            scharrX = scharrX.reshape((1, 1, 3, 3))
            scharrY = scharrY.reshape((1, 1, 3, 3))
            # Then, average the channels to obtain a grayscale image.
            # gt.shape is (T, C, H, W)
            gt_greyScale = gt.mean(dim=1, keepdim=True) # (T, 1, H, W)
            gt_greyScale[:, :, :10, :] = 0.0
            gt_greyScale[:, :, -10:, :] = 0.0
            gt_greyScale[:, :, :, :10] = 0.0
            gt_greyScale[:, :, :, -10:] = 0.0
            # Now, compute the gradients
            gt_dx = torch.conv2d(gt_greyScale, scharrX, padding="same") # (T, 1, H, W)
            gt_dy = torch.conv2d(gt_greyScale, scharrY, padding="same") # (T, 1, H, W)

            # 2. WIDEN THE EROSION MASK so the retinal boundary disappears
            # It shouldn't be the largest scharr gradient.
            retina_mask = (gt_greyScale > 0.05).float()
            # Kernel size 61 with padding 30 aggressively eats inward
            eroded_mask = -F.max_pool2d(-retina_mask, kernel_size=51, stride=1, padding=25)

            gt_dx = gt_dx * eroded_mask
            gt_dy = gt_dy * eroded_mask

            gt_grad = torch.cat([gt_dx, gt_dy], dim=1)

        # Step 5b: Generate INR targets and coordinates
        # Get coords
        fullCoords = genCoordinates(W, H)  # Shape: (1, H * W, 2)
        # Reshape the gt
        groundTruth = gt.permute(0, 2, 3, 1).reshape(T, H * W, C) # shape (T, H * W, C)
        if True:
            gt_grad = gt_grad.permute(0, 2, 3, 1).reshape(T, H * W, 2)     # shape (T, H * W, 2)
            if T != 1:
                # Sum the gradients acros all batched images
                gt_grad = gt_grad.sum(0).unsqueeze(0) # shape (1, H * W, 2)
            # gt_grad_visualize = gt_grad.reshape(H, W, 2).permute(2, 0, 1).cpu() # (2, H, W)
            # torchvision.io.write_png((torch.clip(gt_grad_visualize.norm(dim=0, keepdim=True), 0, 1) * 255).to(dtype=torch.uint8), "scharr_mask_visualiztion.png")
            # model.init_weights_wrapper(gt_grad) # Dynamically reinitialize the RBF kernel's weights using the wrapper. Comment this out to use static mu init.

        #--------------------------------------------- (Isotropic Scharr Edge detection filter) ----------------------------------------
        # Step 6: Reconstruction setup for the image
        MSEHistory = torch.zeros(maxEpochs, device=device)    # Accumulated in mseDataAll after each image
        PSNRHistory = torch.zeros(maxEpochs, device=device)   # The PSNR for each epoch
        bestMSE = torch.tensor(float('inf'), device=device)
        bestPSNR = torch.tensor(float('-inf'), device=device)
        bestReconstruction = None
        finalMSE = torch.tensor(0, device=device)
        finalPSNR = torch.tensor(0, device=device)
        activeReconstruction = torch.zeros((1, H * W, C), dtype=groundTruth.dtype , device=device)
        bestModel = model.state_dict()
        thisEpochs = maxEpochs       
        fittingTime = 0
        indices_all = torch.randperm(H * W, device=device, dtype=torch.int)
        # Shuffle the coords and groundtruth according to the permutation generated in indices_all
        shuffledCoords = fullCoords[:, indices_all, ...]
        shuffledGT = groundTruth[:, indices_all, ...]
        startPointer = 0
        # --------------------------------------------------------------------------------------------------------------
        # Step 7: TRAINING LOOP
        # Structure: We define an epoch to be when the model has seen maxPoints coordinates and backpropagated on them.
        for epoch in tqdm.tqdm(range(maxEpochs), unit="epochs", desc=f"fitting INR epochs for image {index}"):
            # -----------------------------------------------------------------------------------------------------------
            # Step 7a: Generate the maxPoints indices to be trained on in this epoch.
            endPointer = startPointer + maxPoints
            if endPointer <= len(indices_all):
                epochX = shuffledCoords[:, startPointer:endPointer, ...]
                epochY = shuffledGT[:, startPointer:endPointer, ...]
                epochIndices = indices_all[startPointer:endPointer]
            else:
                # Reshuffle the indices after cycling through the entire array
                startPointer = 0
                indices_all = torch.randperm(H * W, device=device, dtype=torch.int)
                shuffledCoords = fullCoords[:, indices_all, ...]
                shuffledGT = groundTruth[:, indices_all, ...]
                endPointer = maxPoints
                epochX = shuffledCoords[:, startPointer:endPointer, ...]
                epochY = shuffledGT[:, startPointer:endPointer, ...]
                epochIndices = indices_all[startPointer:endPointer]
            # Set epoch indices for RBF kernel
            model.init_coords(epochX)
            startPointer = endPointer


            # -----------------------------------------------------------------------------------------------------------
            # Step 7b: select the indices from the coordinates and the ground truth
            # epochX is the Input to INR: co-ordinates of that batch # (1, maxPoints, 2)
            # epochY is the output of INR: signal values of that batch # (T, maxPoints, 3)
            if useScharr:
                # Select the gradient of the ground truth image
                epochGrad = gt_grad[:, epochIndices, ...] # Gradient of output w.r.t x and y of shape (T, maxPoints, 2)
            # -----------------------------------------------------------------------------------------------------------
            # Step 7c(i): Forward propagate
            epochYHat = model(epochX) # (T, maxPoints, 3)
            with torch.no_grad():
                # Store the predicted values in the running reconstruction
                activeReconstruction[:, epochIndices, ...] = epochYHat
            # Step 7c(ii): Backpropagate
            # Loss function: MSELoss
            epochMSELoss = (epochYHat - epochY).pow(2).mean()
            # Loss function: scharr gradient loss
            if useScharr:
                # First, calculate the greyscale output of the predictions
                epochYhat_greyscale = epochYHat.mean(dim=2, keepdim=True)
                # Epsilon method to analytically calculate gradient
                perturbation = 1e-4
                # Perturb along x direction
                perturbedEpochX_alongX = epochX.clone()
                perturbedEpochX_alongX[..., 0] += perturbation  # shift the x coords slightly
                epochYhat_alongX = model(perturbedEpochX_alongX).mean(dim=2, keepdim=True)
                # Perturb along y direction
                perturbedEpochX_alongY = epochX.clone()
                perturbedEpochX_alongY[..., 1] += perturbation
                epochYhat_alongY = model(perturbedEpochX_alongY).mean(dim=2, keepdim=True)

                # Numerical approximation
                epochYHat_dy = (epochYhat_alongY - epochYhat_greyscale) / perturbation
                epochYHat_dx = (epochYhat_alongX - epochYhat_greyscale) / perturbation
                epochYhat_grad = torch.cat([epochYHat_dx, epochYHat_dy], dim=2)  # shape (T, maxPoints, 2)

                # Scharr MSE
                epochScharrLoss = scharrWeight * (epochYhat_grad - epochGrad).pow(2).mean()
            else:
                epochScharrLoss = 0

            epochLoss = epochMSELoss + epochScharrLoss
            # Compute gradients and optimize
            optim.zero_grad(set_to_none=True)
            epochLoss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optim.step()

            # Step 7(d): Save the current epoch's metrics
            with torch.no_grad():
                    # At the end of each epoch, save the MSE and PSNR
                    MSEHistory[epoch] = epochLoss
                    PSNRHistory[epoch] = 10 * torch.log10(1/epochLoss)
            # Arrays have been preserved because we may want to plot loss curves for INR fitting later
            
            # Step 7(e): LR Scheduler
            if scheduler is not None:
                scheduler.step()

            # Step 7(e): Custom High-Frequency Step down Scheduler
            if epoch == 450:
                # 1. The Step Down: Cut the learning rate by 10x for precision mapping
                for param_group in optim.param_groups:
                    param_group['lr'] /= 10.0
                # 2. The Memory Wipe: Destroy Adam's low-frequency momentum hangover
                optim.state.clear()
            elif epoch == 2000:
                for param_group in optim.param_groups:
                    param_group['lr'] /= 10.0

                # 2. The Memory Wipe: Destroy Adam's low-frequency momentum hangover
                optim.state.clear()

            elif epoch > 2000 and (epoch - 2000) % 750 == 0:
                # 3. The Micro-Polish: Gentle 2x cuts every 750 epochs thereafter
                for param_group in optim.param_groups:
                    param_group['lr'] /= 2.0
                optim.state.clear()

            # Step 7f: Update high score (best) records
            if MSEHistory[epoch] < bestMSE:
                bestModel = {k: v.clone() for k, v in model.state_dict().items()}
                bestMSE = MSEHistory[epoch]
                bestPSNR = PSNRHistory[epoch]
                bestReconstruction = activeReconstruction.clone()
            
            # Step 7g: Early stopping (considered after minEpochs)
            if earlyStopping:
                verdict = esObj.update(PSNRHistory[epoch])
                if verdict:
                    # Stop training
                    thisEpochs = epoch + 1
                    break

        # End Step 7: Epochs over, back to main function (per image) body 
        # Step 8: Compute fitting time
        fittingTime = time.time() - start

        # Step 9: Compute the final inference, its PSNR, and MSE
        model.eval()
        output_chunks = []
        limit = 500000 # Cannot process the entire H * W tensor in memory at once.
        with torch.no_grad():
            for k in range(0, fullCoords.shape[1], limit):
                chunk = fullCoords[:, k:k+limit, :]
                # Set RBF kernel indices
                model.init_coords(chunk)
                output_chunks.append(model(chunk))
        finalYHat = torch.cat(output_chunks, dim=1)
        finalMSE = ((groundTruth - finalYHat) ** 2).mean()
        finalPSNR= 10 * torch.log10(1 / finalMSE)
        model.train() 
        
        # Step 10: Enqueue for saving on logging thread
        if device == "cuda":
            torch.cuda.synchronize() # Prevent CPU from reading garbage GPU VRAM data
        # 10(a) Prepare tensors to be stored by moving them to the CPU using the non-blocking operator
        with torch.no_grad():
            # Reshape and move the reconstructions - float32 tensors, unclipped.
            bestReconstruction = activeReconstruction.reshape(H, W, C).to("cpu", non_blocking=False)
            finalYHat = finalYHat.reshape(H, W, C).to("cpu", non_blocking=False)  # Remains asynchronous - GPU doesn't wait for data to move through PcIe bus.
            # Model state dict also has to be moved to GPU to prevent VRAM explosions, if saving takes too long and by then next set of images need it.
            stateDictSave = {k: v.to('cpu', non_blocking=False) for k, v in bestModel.items()}
        # 10(b) Push the dump to the queue for logging.
        if not synchronous:
            saveQueue.put(item=(bestReconstruction,
                        finalYHat, 
                        stateDictSave, 
                        MSEHistory[:thisEpochs],
                        bestMSE, 
                        finalMSE, 
                        PSNRHistory[:thisEpochs], 
                        bestPSNR, 
                        finalPSNR, 
                        fittingTime, 
                        thisEpochs, 
                        learningRate,
                        imagePath, 
                        index, 
                        mode,
                        (W, H), 
                        maxPoints))
        # Step 11: return IMMEDIATELY (so all tensors are cleared for the next image to occupy VRAM)
        if device == "cuda":
            torch.cuda.empty_cache() # https://stackoverflow.com/questions/59129812/how-to-avoid-cuda-out-of-memory-in-pytorch (results in fragmentation and watchdog kills CUDA process after several thousand images being fit perfectly)
        # For synchronous training (using processINRs from outside the script), return metrics in a blocking fashion to be read normally
        if synchronous: 
            return bestReconstruction, finalYHat, stateDictSave, MSEHistory[:thisEpochs],bestMSE, finalMSE, PSNRHistory[:thisEpochs], bestPSNR, finalPSNR, fittingTime, thisEpochs, learningRate, imagePath, index, mode, (W, H), maxPoints
    except Exception:
        # Step 1: Push the exception, image Path, index, to the queue for logging
        saveQueue.put(item=(
            traceback.format_exc(),
            imagePath, 
            index, 
            mode)
        )
        torch.cuda.empty_cache()
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Wrapper of above parallelizable function that produces and saves an INR for a single image.
# Logger function for queue that runs on the CPU thread
def logINRs(nodeNumber=0, verbose=False):
    while True:
        # Attempt to receive data from queue
        INRImageDump = saveQueue.get()
        if INRImageDump is None:
            break    # Exit, activated during threadff
        else:
            # Generate Paths (DBDir is not read here since only the pickle files are dumped there from the driver function.)
            if len(INRImageDump) == 4:
                # Fitting failed
                _, _, _, _, metricsDir = getDirs("train")
                # Whichever image dumped into the queue did not succeed in INR fitting. FAIL template.
                e, imagePath, index, mode = INRImageDump
                estr = f"\nFATAL! Error occurred while attempting to process INRs for {mode} image {index}, {imagePath}: {e}. Please re-run the script after fixing the error."
                print(estr)
                os.chdir(metricsDir)
                # Append error to a log file
                with open("INRErrLog.txt", "a") as f:
                    f.write(estr + "\n")

            else:
                # Fitting was a success
                # MSE and PSNR histories are not being read from the dump because we are not plotting per-image INR loss curves. Too much CPU overhead, but could be done in the future.
                bestReconstruction, finalYHat, stateDictSave, MSEHistory, bestMSE, finalMSE, PSNRHistory, bestPSNR, finalPSNR, fittingTime, thisEpochs, learningRate, imagePath, index, mode, resolution, maxPoints = INRImageDump
                modelDir, reconstructionDir, imageTensorDir, _, metricsDir = getDirs(mode)
                # Save the data
                os.chdir(modelDir)
                torch.save(stateDictSave, f"{index}_model.pth")
                # TODO: Disabled raw tensor storage for now.
                # os.chdir(imageTensorDir)
                # # Images are received as float32 tensors of shape (H, W, C), unclipped (i.e., values can be slightly outside [0, 1]).
                # # File 1: Save the unclipped, float32 image tensors
                # torch.save(bestReconstruction, f"{index}_rec_tensor_unclipped.pt")
                # torch.save(finalYHat, f"{index}_inference_tensor_unclipped.pt")

                os.chdir(reconstructionDir)
                # Save the images as PNG for visualization and ConvNet training
                # NEED TO MANUALLY QUANTIZE IT
                bestRecClippedNP = np.clip(bestReconstruction.numpy(), 0, 1)
                finalYHatClippedNP = np.clip(finalYHat.numpy(), 0, 1)
                bestRecImage = Image.fromarray((bestRecClippedNP * 255).astype(np.uint8))
                bestRecImage.save(f"{index}_reconstruction.png", format="png")
                finalYHatImage = Image.fromarray((finalYHatClippedNP * 255).astype(np.uint8))
                finalYHatImage.save(f"{index}_inference.png", format="png")
                # The images are quantized in uint8 before being saved.

                os.chdir(metricsDir)
                logString = f"{mode.upper()} IMAGE {index}: {imagePath} | MSE: best: {bestMSE} | MSE: final: {finalMSE} | PSNR: best: {bestPSNR} | PSNR: final: {finalPSNR} | Time: {fittingTime} | Epochs: {thisEpochs} | Learning Rate: {learningRate} | maxPoints: {maxPoints} | Resolution: {resolution}.\n"
                with open(f"{mode}INRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
                    f.write(logString)
                if verbose:
                    print(f"INR SUCCESSFUL: {logString}")
                
                # Accumulate the data in the global summary dictionaries 
                match mode:
                    case "train": saveDict = trainDict
                    case "test": saveDict = testDict
                    case "val": saveDict = valDict
                
                saveDict['recMSEsum'] += bestMSE
                saveDict['recPSNRsum'] += bestPSNR
                saveDict['finalMSEsum'] += finalMSE
                saveDict['finalPSNRsum'] += finalPSNR
                saveDict['timesSum'] += fittingTime
                saveDict['epochsSum'] += thisEpochs
                saveDict['numImages'] += 1

                # Finally, need to modify INR Dataset Object once the image is trained.
                splitArrAlias = getattr(INRDBObject, f"{mode}Arr")
                splitCountAlias = getattr(INRDBObject, f"{mode.lower()}Fitted")

                for i, allImageTuples in enumerate(splitArrAlias):
                    if allImageTuples[1] == Path(imagePath).name:
                        splitArrAlias[i] = (allImageTuples[:3], True)
                        setattr(INRDBObject, f"num{mode.capitalize()}", splitCountAlias + 1)
                    break
                # Re-save the database after exception occurs
                INRDBObject.to_pkl(visualizer)

                # plt.plot(np.arange(thisEpochs), PSNRHistory.cpu())
                # plt.xlabel("Epochs")
                # plt.ylabel("PSNR (dB)")
                # plt.title(f"PSNR history curve for image {index}")
                # plt.savefig(f"PSNRHistory_{index}.png")
                # plt.clf()

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------         
# FINAL WORKFLOW - MAIN FUNCTION
def main(startIdx, endIdx, nodeNumber, batchImages:bool=False):
    # Step 0: Dump the arrays into the database
    _, _, _, _, metricsDir = getDirs("train") # Randomly specify the mode here, only the rec and models and tensors are separated by mode, not the DB and metrics.

    os.chdir(metricsDir)
    # Initialize the metrics file
    with open(f"trainINRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
        f.write("\n\n" + "-" * 12 + "INR FITTING RUN TRAINING SPLIT METRICS LOG" + "-" * 12)
        f.write(f"\nNode Type: {nodeType}\nNode Number: {nodeNumber}\nPooled Start Index: {startIdx}\nPooled End Index: {endIdx}\n{'-' * 65}\n")
    
    with open(f"testINRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
        f.write("\n\n" + "-" * 12 + "INR FITTING RUN TESTING SPLIT METRICS LOG" + "-" * 12)
        f.write(f"\nNode Type: {nodeType}\nNode Number: {nodeNumber}\nPooled Start Index: {startIdx}\nPooled End Index: {endIdx}\n{'-' * 65}\n")

    with open(f"valINRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
        f.write("\n\n" + "-" * 12 + "INR FITTING RUN VALIDATION SPLIT METRICS LOG" + "-" * 12)
        f.write(f"\nNode Type: {nodeType}\nNode Number: {nodeNumber}\nPooled Start Index: {startIdx}\nPooled End Index: {endIdx}\n{'-' * 65}\n")

    # Index corresponds to prefix of number on the model.
    # Step 1: Launch the background thread
    # We set daemon=True so this thread automatically dies when your main program finishes
    logger_thread = threading.Thread(
        target=logINRs, 
        kwargs={'nodeNumber': nodeNumber,
                'verbose': True},
        daemon=True
        )
    logger_thread.start()
    # Threading will ensure that the logger can wait for the GPU to empty metrics and INR fits into the queue. get() is non-blocking.
    # Step 2: Initialize the preprocessor pool to run 4 instances of processINR on the entire dataset
    # Step 3: Run processINR
    print(f"Launching {parallelProcessingCount} GPU instances.")
    print(INRDBObject)
    # Create one giant dataset for fitting all the pending INRs. Warn the user if some part of the database has already been fitted.
    # 1. TRAINING set Images

    trainImageRelativePaths = list(imageTuple[1] for imageTuple in INRDBObject.trainArr if not imageTuple[3])
    if len(trainImageRelativePaths) > 0:
        trainImageLabels = torch.tensor(list(imageTuple[2] for imageTuple in INRDBObject.trainArr if not imageTuple[3]))
        trainImagePaths = INRDBObject.getAbsolutePaths(trainImageRelativePaths, "train", torch.argmax(trainImageLabels, dim=-1))
        trainIndices = list(imageTuple[0] for imageTuple in INRDBObject.trainArr if not imageTuple[3])
        trainModes = ["train"] * len(trainImagePaths)
    else:
        trainImagePaths, trainIndices, trainModes = [], [], []


    # 2. TEST: Append the test indices if saveTest is True
    testImageRelativePaths = list(imageTuple[1] for imageTuple in INRDBObject.testArr if not imageTuple[3])
    if len(testImageRelativePaths) > 0:
        testImageLabels = torch.tensor(list(imageTuple[2] for imageTuple in INRDBObject.testArr if not imageTuple[3]))
        testImagePaths = INRDBObject.getAbsolutePaths(testImageRelativePaths, "test", torch.argmax(testImageLabels,dim=-1))
        testIndices = list(imageTuple[0] for imageTuple in INRDBObject.testArr if not imageTuple[3])
        testModes = ["test"] * len(testImagePaths)
    else:
        testImagePaths, testIndices, testModes = [], [], []

    # 3. VAL: Append the bad val indices if saveVal is True
    valImageRelativePaths = list(imageTuple[1] for imageTuple in INRDBObject.valArr if not imageTuple[3])
    if len(valImageRelativePaths) > 0:
        valImageLabels = torch.tensor(list(imageTuple[2] for imageTuple in INRDBObject.valArr if not imageTuple[3]))
        valImagePaths = INRDBObject.getAbsolutePaths(valImageRelativePaths, "val", torch.argmax(valImageLabels, dim=-1))
        valIndices = list(imageTuple[0] for imageTuple in INRDBObject.valArr if not imageTuple[3])
        valModes = ["val"] * len(valImagePaths)
    else:
        valImagePaths, valIndices, valModes = [], [], []

    # Concatenate everything into one big INR fitting array
    allImagePaths = trainImagePaths.copy()
    allIndices = trainIndices.copy()
    allModes = trainModes.copy()

    if saveTest:
        allImagePaths.extend(testImagePaths)
        allIndices.extend(testIndices)
        allModes.extend(testModes)
    if saveVal:
        allImagePaths.extend(valImagePaths)
        allIndices.extend(valIndices)
        allModes.extend(valModes)

    # TODO: Refine this so you can train on any custom image.
    # INR Hyperparameter tuning: Buckets
    # INR Index: 12399 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_769_right_train_dr_severity3.png                                       | Resolution: (206, 206) | Area: 42436
    # INR Index: 368   | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/val/normal/eyePACS+IRF_train_10643_right_val_normal.png                                      | Resolution: (326, 326) | Area: 106276
    # INR Index: 13002 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/cataracts/kaggle1000_unsplit_1ffa9478-8d87-11e8-9daf-6045cb817f5b._train_cataracts.png | Resolution: (480, 480) | Area: 230400
    # INR Index: 17229 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/normal/ODIR+IRF_train_2927_left_train_normal.png                                       | Resolution: (592, 592) | Area: 350464
    # INR Index: 1430  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/test/dr/aptos2019_train_a6c9e96a10d7_test_dr_severity2.png                                   | Resolution: (640, 640) | Area: 409600
    # INR Index: 15915 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/cataracts/kaggle1000_unsplit_1ffa9468-8d87-11e8-9daf-6045cb817f5b._train_cataracts.png | Resolution: (732, 732) | Area: 535824
    # INR Index: 857   | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/val/dr/ODIR_train_3955_left_val_dr.png                                                       | Resolution: (890, 890) | Area: 792100
    # INR Index: 11700 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/messidor2_unsplit_20060412_52174_0200_PP_train_dr_severity2.png                     | Resolution: (904, 904) | Area: 817216
    # INR Index: 3156  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/normal/eyePACS+IRF_train_20942_right_train_normal.png                                  | Resolution: (1052, 1052) | Area: 1106704
    # INR Index: 10272 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/cataracts/kaggle_cataract_unsplit_cataract_027_train_cataracts.png                     | Resolution: (1196, 1196) | Area: 1430416
    # INR Index: 589   | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/test/dr/ODIR_train_22_right_test_dr.png                                                      | Resolution: (1230, 1230) | Area: 1512900
    # INR Index: 12917 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/RFMID_train_346_train_dr.png                                                        | Resolution: (1396, 1396) | Area: 1948816
    # INR Index: 9907  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/myopia/ODIR_train_1562_left_train_myopia.png                                           | Resolution: (1408, 1408) | Area: 1982464
    # INR Index: 1254  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/test/dr/ODIR_train_4386_left_test_dr.png                                                     | Resolution: (1560, 1560) | Area: 2433600
    # INR Index: 2037  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/glaucoma/JustRAIGS_train_TRAIN065038_train_glaucoma.png                                | Resolution: (1662, 1662) | Area: 2762244
    # INR Index: 5308  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/test/normal/ODIR+IRF_train_2642_right_test_normal.png                                        | Resolution: (1700, 1700) | Area: 2890000
    # INR Index: 4330  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/test/dr/ODIR_train_4156_left_test_dr.png                                                     | Resolution: (1860, 1860) | Area: 3459600
    # INR Index: 12047 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/amd/HYAMD_unsplit_217795880_L_train_AMD_severity2.png                                  | Resolution: (1906, 1906) | Area: 3632836
    # INR Index: 20570 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_32615_right_train_dr_severity1.png                                     | Resolution: (2008, 2008) | Area: 4032064
    # INR Index: 22028 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_12398_left_train_dr_severity3.png                                      | Resolution: (2104, 2104) | Area: 4426816
    # INR Index: 20697 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_33645_left_train_dr_severity3.png                                      | Resolution: (2258, 2258) | Area: 5098564
    # INR Index: 1302  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/val/dr/eyePACS_test_106_left_val_dr_severity2.png                                            | Resolution: (2312, 2312) | Area: 5345344
    # INR Index: 12131 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_15972_left_train_dr_severity1.png                                      | Resolution: (2458, 2458) | Area: 6041764
    # INR Index: 20392 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/normal/eyePACS+IRF_train_22458_left_train_normal.png                                   | Resolution: (2558, 2558) | Area: 6543364
    # INR Index: 1290  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/glaucoma/JustRAIGS_train_TRAIN074341_train_glaucoma.png                                | Resolution: (2676, 2676) | Area: 7160976
    # INR Index: 2067  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/aptos2019_train_7bda86d95c5b_train_dr_severity2.png                                 | Resolution: (2730, 2730) | Area: 7452900
    # INR Index: 23994 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_35483_right_train_dr_severity2.png                                     | Resolution: (2894, 2894) | Area: 8375236
    # INR Index: 6282  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/normal/eyePACS+IRF_train_22670_left_train_normal.png                                   | Resolution: (2990, 2990) | Area: 8940100
    # INR Index: 6999  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/aptos2019_train_0953c0ac1735_train_dr_severity2.png                                 | Resolution: (3024, 3024) | Area: 9144576
    # INR Index: 10626 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_20380_left_train_dr_severity2.png                                      | Resolution: (3190, 3190) | Area: 10176100
    # INR Index: 20169 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_34204_left_train_dr_severity2.png                                      | Resolution: (3222, 3222) | Area: 10381284
    # INR Index: 9622  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_22886_right_train_dr_severity3.png                                     | Resolution: (3360, 3360) | Area: 11289600
    # INR Index: 2691  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/val/normal/RFMID_val_619_val_normal.png                                                      | Resolution: (3422, 3422) | Area: 11710084
    # INR Index: 16222 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/normal/eyePACS+IRF_train_20319_right_train_normal.png                                  | Resolution: (3546, 3546) | Area: 12574116
    # INR Index: 5963  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_train_3317_left_train_dr_severity2.png                                      | Resolution: (3620, 3620) | Area: 13104400
    # INR Index: 16788 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_train_38188_right_train_dr_severity1.png                                    | Resolution: (3714, 3714) | Area: 13793796
    # INR Index: 1833  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/amd/RFMID_train_1892_train_amd.png                                                     | Resolution: (3806, 3806) | Area: 14485636
    # INR Index: 14211 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/glaucoma/JustRAIGS_train_TRAIN045807_train_glaucoma.png                                | Resolution: (3954, 3954) | Area: 15634116
    # INR Index: 2943  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/glaucoma/JustRAIGS_train_TRAIN052864_train_glaucoma.png                                | Resolution: (4050, 4050) | Area: 16402500
    # INR Index: 14067 | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/dr/eyePACS_test_24028_right_train_dr_severity2.png                                     | Resolution: (4148, 4148) | Area: 17205904
    # INR Index: 1656  | AbsolutePath: /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/glaucoma/JustRAIGS_train_TRAIN065287_train_glaucoma.png                                | Resolution: (4258, 4258) | Area: 18130564
    # Custom image training specification

    #------------------------------
    import numpy as np

    with open("/home/hayagjey/Desktop/INR_CFPs/INR_main/imagenette2_res_assets/INR_assets/glnodes_INRErrLog.txt", "r") as f:
        fatalErrors = f.readlines()
        fatalErrors = [x.strip() for x in fatalErrors]
        fatalErrors = np.array(fatalErrors)

    with open("/home/hayagjey/Desktop/INR_CFPs/INR_main/imagenette2_res_assets/INR_assets/localnodes_INRErrLog.txt", "r") as f:
        fatalErrors2 = f.readlines()
        fatalErrors2 = [x.strip() for x in fatalErrors2]
        fatalErrors = np.append(fatalErrors, fatalErrors2)

    def is_relevant_traceback(errMessage: str) -> bool:
        return 'FATAL' in errMessage

    fatalErrors_mask = np.vectorize(is_relevant_traceback)(fatalErrors)

    fatalErrors = fatalErrors[fatalErrors_mask]

    def getInfo(errStr: str):
        imageIndex = errStr.find("image", 0, -1)
        commaIndex = errStr.find(", /", 0, -1)

        if errStr[imageIndex - 5: imageIndex - 1] == 'test':
            imageNumber = int(errStr[(imageIndex + 6):commaIndex])
            splitType = "test"
        elif errStr[imageIndex - 6: imageIndex - 1] == 'train':
            imageNumber = int(errStr[(imageIndex + 6):commaIndex])
            splitType = "train"
        return imageNumber, splitType

    fatalErrored_imageInfo: np.ndarray = np.vectorize(getInfo)(fatalErrors)

    allIndices = fatalErrored_imageInfo[0].tolist()
    allModes = fatalErrored_imageInfo[1].tolist()
    allImagePaths = []
    # Find the image path manually
    for thisIndex, thisMode in tqdm.tqdm(zip(allIndices, allModes)):
        # arr to search should be dataset.{thisMode}arr
        arrToSearch = getattr(INRDBObject, f"{thisMode}Arr")
        for thisTuple in arrToSearch:
            if thisTuple[0] == thisIndex:
                long64label = torch.argmax(torch.tensor(thisTuple[2], dtype=torch.long)).unsqueeze(0)
                allImagePaths.append(INRDBObject.getAbsolutePaths([thisTuple[1]], thisMode, long64label)[0])

    #----------------------------------
    


    # Sharding logic for distributed training between 5090 and 6000 and on great lakes nodes.
    print(f"\nDistributed training is active: {nodeType} Machine {nodeNumber}")
    # endIdx is inclusive i
    # eg: if len(allImagePaths) = 100, endIdx = 99, not 100.

    if endIdx is None:
        endIdx = len(allImagePaths) - 1 # No distribution of training
    
    allImagePaths = allImagePaths[startIdx: endIdx + 1]
    allModes = allModes[startIdx:endIdx + 1]
    allIndices = allIndices[startIdx:endIdx + 1]

    # Fitting summary: print out all the information to user
    print(f"INR FITTING: Summary\n"
          f"Train: {INRDBObject.numTrain} \n Already fit: {INRDBObject.trainFitted} \n Pending: {len(trainImagePaths)}\n"
          f"Test: {INRDBObject.numTest} \n Already fit: {INRDBObject.testFitted} \n Pending: {len(testImagePaths)}\n"
          f"Validation: {INRDBObject.numVal} \n Already fit: {INRDBObject.valFitted} \n Pending: {len(valImagePaths)}\n"
          f"Total pending: {len(allImagePaths)}\n"
          f"Machine has been assigned indices: from {startIdx} to {endIdx} inclusive.\n")

    # Load the model once outside the training loop
    model = models.get_INR(
        nonLinearity,
        in_features=2,
        out_features=3,
        hidden_features=hiddenFeatures,
        hidden_layers=hiddenLayers,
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
        w_0=omega_0,
        s_0=s_0,
        hyperparameters_trainable=False,
        prior_path=None
    )

    model.to(device)
    initialWeights = copy.deepcopy(model.state_dict())
    model = torch.compile(model)

    with concurrent.futures.ThreadPoolExecutor(max_workers=parallelProcessingCount) as executor:
        # Jobs list for all images
        # If batching is false, submit them to the executor one-by-one. Otherwise, submit the first image alone as a list of images.
        if batchImages:
            futures = [executor.submit(processImageINR, model, initialWeights, random.sample(allImagePaths, 10), 0, "train", batchImages=batchImages)]
        else:
            futures = [
                executor.submit(processImageINR, model, initialWeights, thisImagePath, thisIndex, thisMode) for thisImagePath, thisIndex, thisMode in zip(allImagePaths, allIndices, allModes)
            ]
        # If a GPU thread crashes, we need to be able to find out if it was OOM/some other error.
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result() # Will throw an error if the function crashes for an image
            except Exception as e:
                print(f"FATAL! GPU Thread has crashed. Please inspect and correct the error: {e}")
        
        # Put "None" in the queue so the logger thread is finally terminated after exiting the while loop
        saveQueue.put(None)

        # IMPORTANT: Finish writing remaining images before finishing main, otherwise the daemon will kill the logger and any images being written to in that process will be lost :(
        logger_thread.join()
        print("All training and logging complete!")

    # Step 4: Save average metrics to file
    os.chdir(metricsDir)
    if trainDict['numImages'] > 0:
        with open(f"trainINRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
            f.write(f"SUMMARY METRICS for TRAIN Dataset\n")
            f.write(f"-------------------------------------\n")
            f.write(f"Pixels per epoch (maxPoints): {maxPoints}\n")
            f.write(f"Number of images: {trainDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction MSE: {trainDict['recMSEsum']/trainDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction PSNR: {trainDict['recPSNRsum']/trainDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction MSE: {trainDict['finalMSEsum']/trainDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction PSNR: {trainDict['finalPSNRsum']/trainDict['numImages']}\n")
            f.write(f"Mean INR fitting time: {trainDict['timesSum']/trainDict['numImages']}\n")
            f.write(f"Mean number of epochs trained for: {trainDict['epochsSum']/trainDict['numImages']}\n")

    if saveTest and testDict["numImages"] > 0:
        with open(f"testINRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
            f.write(f"SUMMARY METRICS for TEST Dataset\n")
            f.write(f"-------------------------------------\n")
            f.write(f"Pixels per epoch (maxPoints): {maxPoints}\n")
            f.write(f"Number of images: {testDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction MSE: {testDict['recMSEsum']/testDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction PSNR: {testDict['recPSNRsum']/testDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction MSE: {testDict['finalMSEsum']/testDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction PSNR: {testDict['finalPSNRsum']/testDict['numImages']}\n")
            f.write(f"Mean INR fitting time: {testDict['timesSum']/testDict['numImages']}\n")
            f.write(f"Mean number of epochs trained for: {testDict['epochsSum']/testDict['numImages']}\n")
    
    if saveVal and valDict['numImages'] > 0:
        with open(f"valINRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
            f.write(f"SUMMARY METRICS for VAL Dataset\n")
            f.write(f"-------------------------------------\n")
            f.write(f"Pixels per epoch (maxPoints): {maxPoints}\n")
            f.write(f"Number of images: {valDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction MSE: {valDict['recMSEsum']/valDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction PSNR: {valDict['recPSNRsum']/valDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction MSE: {valDict['finalMSEsum']/valDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction PSNR: {valDict['finalPSNRsum']/valDict['numImages']}\n")
            f.write(f"Mean INR fitting time: {valDict['timesSum']/valDict['numImages']}\n")
            f.write(f"Mean number of epochs trained for: {valDict['epochsSum']/valDict['numImages']}\n")

    # After all training is done, re-save the database to a new pickle object
    # INRDBObject.to_pkl(visualizer) 
    # TODO: This has been removed for multinode training to prevent race conditions. Write an auxiliary script or view the metrics to see which INRs need to be refitted.

#----------------------------------------------------------------------------------------------------------
# Robust Early Stopping Mechanism for noisy PSNR curves
class INREarlyStopping:
    """
    Early stopping implementation for INR using least squares slope of smoothed loss.
    """

    def __init__(self, 
                 minEpochs:int, 
                 windowHorizon:int=500, 
                 emaSmoothing:float=0.3,
                 slopeEpsilon=1e-5 # tight bounds on slope
                 ):
        self.minEpochs = minEpochs
        self.windowHorizon = windowHorizon
        self.emaSmoothing = emaSmoothing
        self.slopeEpsilon = slopeEpsilon
        
        self.currentEpoch = 0
        self.smoothedMSEs = []

    def update(self, thisEpochMSE) -> bool:
        """
        Call this function at the end of each epoch when the PSNR is ready.
        If it returns true, then command early stopping. Else, let the INR fitting continue.
        """
        # First, add the current PSNR to the history
        if self.currentEpoch == 0:
            self.smoothedMSEs.append(thisEpochMSE if isinstance(thisEpochMSE, float) else thisEpochMSE.item())
        else:
            self.smoothedMSEs.append(self.emaSmoothing * thisEpochMSE if isinstance(thisEpochMSE, float) else thisEpochMSE.item() + (1 - self.emaSmoothing) * self.smoothedMSEs[-1])
        
        self.currentEpoch += 1
        # If we're in warmup, return false straight away. 
        if self.currentEpoch <= self.minEpochs:
            return False
        else:
            # Need to have tracked at least window epochs
            if len(self.smoothedMSEs) < self.windowHorizon:
                return False
            # Fetch last self.window entries
            window = self.smoothedMSEs[-self.windowHorizon:]

            # Calculate least squares model of the data
            x = np.arange(self.windowHorizon)
            slope, intercept = np.polyfit(x, window, 1)
            if abs(slope) < self.slopeEpsilon:
                return True
            else:
                # INR fitting has not yet converged
                return False
            

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run INR Training on a specific chunk of data.")
    parser.add_argument("--start_idx", type=int, default=0, help="Starting index")
    parser.add_argument("--end_idx", type=int, default=None, help="Ending index (inclusive)")
    parser.add_argument("--node_number", type=int, default=0, help="Node number to store logs for distributed training.")
    args = parser.parse_args()
    start = datetime.now()
    # print(f"\n\n-----------------------------------------------------------\nFILE: {sys.argv[0]} \nExperiment/Trial Name: {sys.argv[1]}")
    # print(f"Short description of purpose: {sys.argv[2]}")
    # print(f"START DATE AND TIME: {start}")
    main(startIdx=args.start_idx, endIdx=args.end_idx, nodeNumber=args.node_number, batchImages=False)  # Start and end index have been passed in for distributed INR fitting
    # OUTPUT LOGGING
    end = datetime.now()
    print(f"END DATE AND TIME: {end}")
    print(f"EXECUTION TIME: {end - start}")
    print("END OF LOG")


