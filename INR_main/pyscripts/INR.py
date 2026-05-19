# Stage 2: Cataract vs Healthy Binary Classifier

"""
This file implements the class INR for implementing stage 2 of the INR UROP Project.
"""
# Auxiliary Imports
import os
import pickle
from fontTools.misc.bezierTools import epsilon
import numpy as np
import matplotlib
matplotlib.use("Agg")    # Headless Anti-Grain Rendering to save high-quality pixel data to buffer, HPC does not have GUI backend.
import matplotlib.pyplot as plt
from modules import models
from dataset_generator import GenerateDataset
import utils_local
from datetime import datetime
import time
import threading
import queue
import concurrent.futures  # This is critical to bypass the global interpreter lock and call processINRs in parallel
import argparse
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
device = utils_local.setDevice(device, deviceUnavailFail)
torch.device(device)

# Declare visualizer mode. In this environment, the INRs and reconstructions are saved to a different folder ("sample_visualizer/INR") and the state of previous INRs, reconstructions, and the arrays is not altered.
visualizer = True
if visualizer:
    print("Warning! Visualizer mode is on - previous INRs, Reconstructions, and Databases will not be altered.")
# Choose whether to process the test and validation datasets for further pipelining. Set these to false if using visualizer mode.
saveTest = False
saveVal = False
# Generic INR generation - multiple images
DATASETTYPE = "high"
rootPath = utils_local.getFilePath(DATASETTYPE, purpose="root", stage="inr")
numClasses = 6 # CHANGE THIS
myGenerator = GenerateDataset(rootPath, numClasses)
# myGenerator.generateDataset(("amd", "all", "all", "all"), ("dr", 450, "all", "all"), ("glaucoma", 450, "all", "all"), ("cataracts", "all", "all", "all"), ("myopia", "all", "all", "all"), ("normal" , 450, "all", "all"))


#----PART OF EXPERIMENT TO DETERMINE FEASIBLE ARCHITECTURE---DO NOT UNCOMMENT, IT WILL RESET THE TRAIN ARRAY#
# Short the validation part for highest resolution images: COMMENT THIS OUT
# with open("CONCLUDED EXPERIMENTS/dataInspection/top5dataArr_ascending.pkl", "rb") as f:
#     expImageData = pickle.load(f)
# myGenerator.trainArr = expImageData

# Fixing the broken AMD INR images
myGenerator.trainArr = trainArr = [
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/84.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/85.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/86.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/87.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/90.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/92.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/94.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/95.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/108.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/112.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/143.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/144.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/148.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/167.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/179.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/190.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/191.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/205.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/206.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/207.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/208.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/209.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/210.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/214.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/246.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/247.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/402.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/403.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/409.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/504.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/505.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/506.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/507.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/508.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/509.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/528.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/607.png', [1, 0, 0, 0, 0, 0]),
    ('/home/hayagjey/Desktop/INR_main/pyscripts/../../INR_storage/high_res_data/test/amd/624.png', [1, 0, 0, 0, 0, 0]),
]

filemap = {
    0: 91,    # from 84.png
    1: 1299,  # from 85.png
    2: 907,   # from 86.png
    3: 1038,  # from 87.png
    4: 1678,  # from 90.png
    5: 1326,  # from 92.png
    6: 1901,  # from 94.png
    7: 1619,  # from 95.png
    8: 970,   # from 108.png
    9: 257,   # from 112.png
    10: 2232, # from 143.png
    11: 1966, # from 144.png
    12: 1874, # from 148.png
    13: 1621, # from 167.png
    14: 373,  # from 179.png
    15: 2121, # from 190.png
    16: 1760, # from 191.png
    17: 1096, # from 205.png
    18: 736,  # from 206.png
    19: 1999, # from 207.png
    20: 292,  # from 208.png
    21: 1535, # from 209.png
    22: 1645, # from 210.png
    23: 2127, # from 214.png
    24: 2276, # from 246.png
    25: 1634, # from 247.png
    26: 770,  # from 402.png
    27: 211,  # from 403.png
    28: 1230, # from 409.png
    29: 1748, # from 504.png
    30: 1470, # from 505.png
    31: 1105, # from 506.png
    32: 284,  # from 507.png
    33: 562,  # from 508.png
    34: 122,  # from 509.png
    35: 1851, # from 528.png
    36: 1193, # from 607.png
    37: 1561  # from 624.png
}


#------------------------------------------------------------------------------------------------------------
# STEP 2: Implement the model

# 2a Configure Hyperparameters
nonLinearity = 'siren'         # type of nonlinearity eg: 'wire', 'siren', 'relu'
maxEpochs = 100                # Number of passes over the entire image
minEpochs = 30                 # Number of minimum epochs before early stopping considered
# Learning Rate defined in image loop (needs to be adjusted per image)
epsilon = 0               # Tolerance for early stopping
epsilonESWindow = 15           # Epoch window for determining relative change in epsilon
# Gabor filter constants.
# We suggest omega0 = 4 and sigma0 = 4 for denoising, and omega0=20, sigma0=30 for image representation
omega0 = 20  # Frequency of sinusoid (if using non linearity = 'siren')
sigma0 = 30  # Sigma of Gaussian (if using non linearity = 'gaussian')
parallelProcessingCount = 1 # NOTE: Change this according to available GPU memory
# Network parameters
hiddenLayers = 4   # Number of Hidden Layers in the MLP
hiddenFeatures = 512   # Number of perceptron units per Hidden Layer
# Batch size and LR need to be calculated for images using functions found in utils_local.

# Settings for reproducibility
torch.backends.cudnn.deterministic = True 
torch.backends.cudnn.benchmark = False 
torch.set_float32_matmul_precision('highest')
pixelsPerEpoch = 2578987  # number of pixels seen per epoch, 30% of pixels of largest image

# Set metrics generation hyperparameters
errPlotInterval = 4    # Plot error bars for MSE every 4 epochs.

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
        modelDir = reconstructionDir = DBDir = metricsDir = utils_local.getFilePath(DATASETTYPE, visualizer=True, stage="INR")
        imageData = myGenerator.trainArr    # By default, all sample INRs are generated only from the training dataset.
        if mode == "test" or mode == "val":
            print("Note: You can only run sample INRs on training images. If you have turned on the visualizer, please ensure that the mode selected is train.")
            exit(1)
    else:
        metricsDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="metrics")
        DBDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="DB")  # All arrays go here
        if mode in ["train", "test", "val"]:
            modelDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="DB", splitType=mode, DBsub="models")
            reconstructionDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="DB", splitType=mode, DBsub="rec")
        else:
            print("Invalid mode - please try again.")
            exit(1)
    return modelDir, reconstructionDir, DBDir, metricsDir   


# 2d Load the saved databases - fixed for training
# _, _, DBDir, _ = getDirs("train")
# with open(os.path.join(DBDir, "trainarrSave_ALLIMAGES_low.pkl"), "rb") as f:
#     myGenerator.trainArr = pickle.load(f)
# with open(os.path.join(DBDir, "testarrSave_ALLIMAGES_Low.pkl"), "rb") as f:
#     myGenerator.testArr = pickle.load(f)
# with open(os.path.join(DBDir, "valarrSave_ALLIMAGES_low.pkl"), "rb") as f:
#     myGenerator.valArr = pickle.load(f)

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

#------------------------------------------------------------------------------- UPDATED LOGIC USING PARALLEL PROCESSING BELOW -----------------------------------
def processImageINR(imagePath:str|list[str], index:int, mode:str, synchronous:bool=False, batchImages:bool=False) ->None:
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
    14. Image Index
    15. mode: train/test/val
    16. Uncropped resolution tuple
    17. Cropped resolution tuple
    If the INR training is NOT successful, the following data are instead sent:
    1. An exception string
    2. Image Path
    3. Image Index
    4. mode: train/test/val
    In both cases, run is returned immediately. The GPU is pipelined for maximum throughput, so no blocking or synchronous operations are scheduled on it.
    If synchronous training is enabled, the data above is also returned to the calling function for normal processing.
    """
    # Step 1. Initiate stopwatch
    start = time.time()

    try: # Wrap whole loop in exception handling to handle unexpected inconsistencies in the dataset.
        # Step 2. Produce and Crop Images
        # Representation invariant: if batchImages = True, then imagePath is a list[str]. If batchImages is false, then imagePath is a singe string path.
        if not batchImages:        
            uncropped = transforms.ToTensor()(Image.open(imagePath))      # Save the image in a variable.
            uC, uH, uW = uncropped.shape
            # Only crop the images if they are larger than 512 ** 2
            if (uH > 512) & (uW > 512):
                cropped = utils_local.cropBorders(uncropped).to(device)
                C, H, W = cropped.shape
                # See mar 16th research log book comment - we're incrementing epochs to 200 for final push with smaller images
                maxEpochs = 100
            else:
                cropped = uncropped.to(device)
                C, H, W = uncropped.shape
                maxEpochs = 200
        else:
            # Read image paths and determine the lowest resolution
            minRes = float("inf")
            minH = 0
            minW = 0
            for thisImagePath in imagePath:
                _, thisH, thisW = utils_local.cropBorders(transforms.ToTensor()(Image.open(thisImagePath))).to(device).shape
                if thisH * thisW < minRes: 
                    minRes = thisH * thisW
                    minH = thisH
                    minW = thisW
            # All images have to be the same resolution: Determine a tensor transform to operate on the images
            batchTransform = transforms.Compose([
                    transforms.ToTensor(),
                    utils_local.CropBorders(),
                    transforms.Resize((minH, minW)), # Resize to the lowest resolution
                ])
            allImages = []
            # Load, transform, and store all images
            for thisImagePath in imagePath:
                allImages.append(batchTransform(Image.open(thisImagePath)))
            cropped = torch.stack(allImages, dim=0).to(device)
            T, C, H, W = cropped.shape
            uH = "variable"
            uW = "variable"

        # Step 3: Instantiate a model for each image and move it to the device
        model = models.get_INR(
                nonlin=nonLinearity,
                in_features=2,
                out_features=3,
                hidden_features=hiddenFeatures,
                hidden_layers=hiddenLayers,
                first_omega_0=omega0,
                hidden_omega_0=omega0,
                scale=sigma0,
                pos_encode=False,
                sidelength=H,
                usePrior=True
            )
        model.to(device)
        # model = torch.compile(model) DO NOT ENABLE THIS - THREADS CONFLICT WITH EACH OTHER AND COMPILING FAILS

        # Step 4: Setup optimization
        learningRate = utils_local.LRfunction(H, W, pixelsPerEpoch, 'singularity')
        maxPoints = utils_local.getBatchSize(H, W)
        optim = torch.optim.Adam(lr=learningRate * min(1, maxPoints / (H * W)), params=model.parameters())
        scheduler = LambdaLR(optim, lambda x: 0.1 ** min(x / maxEpochs, 1))

        # Step 5: Generate INR targets and coordinates
        # CONTINUE FROM HERE - add on batch dimension
        fullCoords = genCoordinates(W, H)                            # Shape: (1, H * W, 2)
        if batchImages:
            # Construct ground truth out of all images
            groundTruth = cropped.permute(0, 2, 3, 1).reshape(T, H * W, C) # Shape (T, H * W, 3)
        else:
            groundTruth = cropped.permute(1, 2, 0).reshape(1, H * W, C)  # Shape: (1, H * W, 3)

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
        # Step 7: TRAINING LOOP
        for epoch in range(maxEpochs):
            # For loop for epochs runs till maximum permitted, but early stopping might kill training before it hits this value. 
            # Step 7a: Generate the full set of indices to be trained on in this epoch. 
            # If there are fewer pixels in image than sampling count, look at all the pixels per epoch.
            if (H * W) <= pixelsPerEpoch:
                indices = torch.randperm(H * W, device=device)
                # indices = torch.randint(0, H * W, (pixelsPerEpoch, ), device=device) # SAMPLE WITH REPLACEMENT - PERFORMANCE GAINS
            else:
                indices = torch.randperm(H * W, device=device)[:pixelsPerEpoch]  # Only look at sampleCount pixels
                # indices = torch.randint(0, H * W, (pixelsPerEpoch,), device=device)

            # Step 7b: Generate random permutations of co-ordinates from 0 to (H * W) - 1 split into batches
            for thisBatch in range(0, pixelsPerEpoch, maxPoints):
                batchIndices = indices[thisBatch:min(H * W, thisBatch + maxPoints)]
                batchX = fullCoords[:, batchIndices, ...]  # Input to INR: co-ordinates of that batch
                batchY = groundTruth[:, batchIndices, ...]  # Output of INR: signal values of that batch    

                # 7b(i) FORWARD PROPAGATE
                # Affine operator + SIREN
                batchYhat = model(batchX)
                with torch.no_grad():
                    activeReconstruction[:, batchIndices, ...] = batchYhat    # Store the predicted values in the reconstruction for this batch.
                
                # 7(b)(ii) BACKWARD PROPAGATE
                # Compute Loss and Gradient Descent
                batchLoss = (batchYhat - batchY).pow(2).mean()    # MSE
                optim.zero_grad(set_to_none=True)
                batchLoss.backward()
                optim.step()
            # End Step 7b: for loop for batch. Back to whole epoch now.

            # Step 7c: Save the current epoch's MSE values after all batches have been complete. 
            with torch.no_grad():
                    # At the end of each epoch, save the MSE and PSNR
                    MSEHistory[epoch] = ((groundTruth - activeReconstruction) ** 2).mean().item()
                    PSNRHistory[epoch] = 10 * torch.log10(1/MSEHistory[epoch])
            # Arrays have been preserved because we may want to plot loss curves for INR fitting later
            
            # Step 7d: LR Scheduler
            scheduler.step()

            # Step 7e: Update high score (best) records
            if MSEHistory[epoch] < bestMSE:
                bestModel = {k: v.clone() for k, v in model.state_dict().items()}
                bestMSE = MSEHistory[epoch]
                bestPSNR = PSNRHistory[epoch]
                bestReconstruction = activeReconstruction.clone()
            
            # Step 7f: Early stopping (considered after minEpochs)
            # Percentage decrease in MSE going back epsilonESWindow epochs
            assert epsilonESWindow < minEpochs  # Otherwise will run out of epochs when calculating relative change
            if (epoch + 1) >= minEpochs:
                relativeChange = abs(MSEHistory[epoch] - MSEHistory[epoch - epsilonESWindow])/MSEHistory[epoch - epsilonESWindow]
                if relativeChange < epsilon:
                    # stop training
                    thisEpochs = epoch + 1
                    break
        # End Step 7: Epochs over, back to main function (per image) body 
        # Step 8: Compute fitting time
        fittingTime = time.time() - start

        # Step 9: Compute the final inference, its PSNR, and MSE
        model.eval()
        output_chunks = []
        limit = 200000
        with torch.no_grad():
            for k in range(0, fullCoords.shape[1], limit):
                chunk = fullCoords[:, k:k+limit, :]
                output_chunks.append(model(chunk))
        finalYHat = torch.cat(output_chunks, dim=1)
        finalMSE = ((groundTruth - finalYHat) ** 2).mean()
        finalPSNR= 10 * torch.log10(1 / finalMSE)
        model.train() 
        
        # Step 10: Enqueue for saving on logging thread
        torch.cuda.synchronize() # Prevent CPU from reading garbage GPU VRAM data
        # 10(a) Prepare tensors to be stored by moving them to the CPU using the non-blocking operator
        with torch.no_grad():
            # Reshape and move the reconstructions
            bestReconstruction = activeReconstruction.reshape(H, W, C).to("cpu", non_blocking=True)
            finalYHat = finalYHat.reshape(H, W, C).to("cpu", non_blocking=True)  # Remains asynchronous - GPU doesn't wait for data to move through PcIe bus.
            # Model state dict also has to be moved to GPU to prevent VRAM explosions, if saving takes too long and by then next set of images need it.
            stateDictSave = {k: v.to('cpu', non_blocking=True) for k, v in bestModel.items()}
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
                        (uW, uH), 
                        (W, H), 
                        maxPoints))

        # Step 11: return IMMEDIATELY (so all tensors are cleared for the next image to occupy VRAM)
        torch.cuda.empty_cache() # https://stackoverflow.com/questions/59129812/how-to-avoid-cuda-out-of-memory-in-pytorch (results in fragmentation and watchdog kills CUDA process after several thousand images being fit perfectly)
        # For synchronous training (using processINRs from outside the script), return metrics in a blocking fashion to be read normally
        if synchronous: 
            return bestReconstruction, finalYHat, stateDictSave, MSEHistory[:thisEpochs],bestMSE, finalMSE, PSNRHistory[:thisEpochs], bestPSNR, finalPSNR, fittingTime, thisEpochs, learningRate, imagePath, index, mode,(uW, uH), (W, H), maxPoints
    except Exception as e: 
        # Step 1: Push the exception, image Path, index, to the queue for logging
        saveQueue.put(item=(
            e, 
            imagePath, 
            index, 
            mode)
        )
        torch.cuda.empty_cache()
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Wrapper of above parallelizable function that produces and saves an INR for a single image.
# Logger function for queue that runs on the CPU thread
def logINRs(verbose=False):
    while True:
        # Attempt to receive data from queue
        INRImageDump = saveQueue.get()
        if INRImageDump is None:
            break    # Exit, activated during thread
        else:
            # Generate Paths (DBDir is not read here since only the picke files are dumped there from the driver function.
            if len(INRImageDump) == 4:
                _, _, _, metricsDir = getDirs("train")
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
                bestReconstruction, finalYHat, stateDictSave, _, bestMSE, finalMSE, _, bestPSNR, finalPSNR, fittingTime, thisEpochs, learningRate, imagePath, index, mode, uncroppedRes, croppedRes, batchSize = INRImageDump
                modelDir, reconstructionDir, _, metricsDir = getDirs(mode)
                # Save the data
                # REMOVE LINE 501
                index = filemap[index]
                os.chdir(modelDir)
                torch.save(stateDictSave, f"{index}_model.pth")
                os.chdir(reconstructionDir)
                plt.imsave(f"{index}_inference.png", np.clip(finalYHat.numpy(), 0, 1))
                plt.imsave(f"{index}_reconstruction.png", np.clip(bestReconstruction.numpy(), 0, 1))
                os.chdir(metricsDir)
                logString = f"{mode.upper()} IMAGE {index}: {imagePath} | MSE: best: {bestMSE} | MSE: final: {finalMSE} | PSNR: best: {bestPSNR} | PSNR: final: {finalPSNR} | Time: {fittingTime} | Epochs: {thisEpochs} | Learning Rate: {learningRate} | Batch Size: {batchSize} | Resolution: {uncroppedRes} -> {croppedRes}.\n"
                with open(f"{mode}INRmetrics.txt", "a") as f:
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
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------         
# FINAL WORKFLOW - MAIN FUNCTION
def main(startIdx, endIdx, batchImages:bool=False): 
    # Step 0: Dump the arrays into the database
    _, _, _, metricsDir = getDirs("train") # Randomly specify the mode here, only the rec and models are separated by directory, not the DB and metrics.
    # os.chdir(DBDir)
    # with open("trainarrSave_ALLIMAGES_low.pkl", "wb") as f:
    #     pickle.dump(myGenerator.trainArr, f)
    # if saveTest:
    #     with open("testarrSave_ALLIMAGES_Low.pkl", "wb") as f:
    #         pickle.dump(myGenerator.testArr, f)
    # if saveVal:
    #     with open("valarrSave_ALLIMAGES_low.pkl", "wb") as f:
    #         pickle.dump(myGenerator.valArr, f)
    # SKIPPED - THEY ARE BEING LOADED FROM MEMORY DIRECTLY

    # WIPE PREVIOUS LOGS
    os.chdir(metricsDir)
    open("trainINRmetrics.txt", "w").close()
    if saveTest:
        open("testINRmetrics.txt", "w").close()
    if saveVal:
        open("valINRmetrics.txt", "w").close()
    # Index corresponds to prefix of number on the model.

    # Step 1: Launch the background thread
    # We set daemon=True so this thread automatically dies when your main program finishes
    logger_thread = threading.Thread(
        target=logINRs, 
        kwargs={'verbose': True},
        daemon=True
        )
    logger_thread.start()
    # Threading will ensure that the logger can wait for the GPU to empty metrics and INR fits into the queue. get() is non-blocking.
    # Step 2: Initialize the preprocessor pool to run 4 instances of processINR on the entire dataset
    # Step 3: Run processINR
    print(f"Launching {parallelProcessingCount} GPU instances.")
    # Create one giant dataset
    # FILTER BY BAD INRs - UNDO THE SLICING HERE❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗❗
    # 1. TRAIN: Extract directly using the bad indices
    imagePaths = list(path for path, _ in myGenerator.trainArr)
    modes = ["train" for _ in myGenerator.trainArr]
    indices = list(range(len(myGenerator.trainArr)))  # Wrapped in list() to safely clone it so += doesn't alter the original

    # 2. TEST: Append the test indices if saveTest is True
    if saveTest:
        imagePaths = list(path for path, _ in myGenerator.testArr)
        modes = ["test" for _ in myGenerator.testArr]
        indices = list(range(len(myGenerator.testArr)))  # Wrapped in list() to safely clone it so += doesn't alter the original


    # 3. VAL: Append the bad val indices if saveVal is True
    if saveVal:
        imagePaths = list(path for path, _ in myGenerator.valArr)
        modes = ["val" for _ in myGenerator.valArr]
        indices = list(range(len(myGenerator.valArr)))  # Wrapped in list() to safely clone it so += doesn't alter the original

    
    # Sharding logic for distributed training between 5090 and 6000
    if endIdx is None:
        endIdx = len(imagePaths) # No distribution of training
    
    imagePaths = imagePaths[startIdx: endIdx]
    modes = modes[startIdx:endIdx]
    indices = indices[startIdx:endIdx]
    print(len(myGenerator.trainArr), len(myGenerator.testArr), len(myGenerator.valArr))

    print(f"Machine assigned to process images {startIdx} through {endIdx - 1} (Total: {len(imagePaths)} images).")

    with concurrent.futures.ThreadPoolExecutor(max_workers=parallelProcessingCount) as executor:
        # Jobs list for all images
        # If batching is false, submit them to the executor one-by-one. Otherwise submit together.
        if batchImages:
            futures = [executor.submit(processImageINR, imagePaths, 0, "train", batchImages=True)]
        else:
            futures = [
                executor.submit(processImageINR, thisImagePath, thisIndex, thisMode) for thisImagePath, thisIndex, thisMode in zip(imagePaths, indices, modes)
            ]
        # If a GPU thread crashes, we need to be able to find out if it was OOM/some other error.
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result() # Will throw an error if the function crashes for an image
            except Exception as e:
                print(f"FATAL! GPU Thread has crashed. Please inspect and correct the error: {e}")
        
        # Put "None" in the queue so the logger thread is finally terminated after exiting the while loop
        saveQueue.put(None)

        # IMPORTANT: Finish writing remaining images before finishin main, otherwise the daemon will kill the logger and any images being written to in that process will be lost :(
        logger_thread.join()
        print("All training and logging complete!")

    # Step 4: Save average metrics to file
    os.chdir(metricsDir)
    if trainDict['numImages'] > 0:
        with open("trainINRmetrics.txt", "a") as f:
            f.write(f"SUMMARY METRICS for TRAIN Dataset\n")
            f.write(f"-------------------------------------\n")
            f.write(f"Pixels per epoch: {pixelsPerEpoch}\n")
            f.write(f"Number of images: {trainDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction MSE: {trainDict['recMSEsum']/trainDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction PSNR: {trainDict['recPSNRsum']/trainDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction MSE: {trainDict['finalMSEsum']/trainDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction PSNR: {trainDict['finalPSNRsum']/trainDict['numImages']}\n")
            f.write(f"Mean INR fitting time: {trainDict['timesSum']/trainDict['numImages']}\n")
            f.write(f"Mean number of epochs trained for: {trainDict['epochsSum']/trainDict['numImages']}\n")

    if saveTest and testDict["numImages"] > 0:
        with open("testINRmetrics.txt", "a") as f:
            f.write(f"SUMMARY METRICS for TEST Dataset\n")
            f.write(f"-------------------------------------\n")
            f.write(f"Pixels per epoch: {pixelsPerEpoch}\n")
            f.write(f"Number of images: {testDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction MSE: {testDict['recMSEsum']/testDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction PSNR: {testDict['recPSNRsum']/testDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction MSE: {testDict['finalMSEsum']/testDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction PSNR: {testDict['finalPSNRsum']/testDict['numImages']}\n")
            f.write(f"Mean INR fitting time: {testDict['timesSum']/testDict['numImages']}\n")
            f.write(f"Mean number of epochs trained for: {testDict['epochsSum']/testDict['numImages']}\n")
    
    if saveVal and valDict['numImages'] > 0:
        with open("valINRmetrics.txt", "a") as f:
            f.write(f"SUMMARY METRICS for VAL Dataset\n")
            f.write(f"-------------------------------------\n")
            f.write(f"Pixels per epoch: {pixelsPerEpoch}\n")
            f.write(f"Number of images: {valDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction MSE: {valDict['recMSEsum']/valDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction PSNR: {valDict['recPSNRsum']/valDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction MSE: {valDict['finalMSEsum']/valDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction PSNR: {valDict['finalPSNRsum']/valDict['numImages']}\n")
            f.write(f"Mean INR fitting time: {valDict['timesSum']/valDict['numImages']}\n")
            f.write(f"Mean number of epochs trained for: {valDict['epochsSum']/valDict['numImages']}\n")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------      

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run INR Training on a specific chunk of data.")
    parser.add_argument("--start_idx", type=int, default=0, help="Starting index")
    parser.add_argument("--end_idx", type=int, default=None, help="Ending index")
    args = parser.parse_args()
    start = datetime.now()
    # print(f"\n\n-----------------------------------------------------------\nFILE: {sys.argv[0]} \nExperiment/Trial Name: {sys.argv[1]}")
    # print(f"Short description of purpose: {sys.argv[2]}")
    # print(f"START DATE AND TIME: {start}")
    main(startIdx=args.start_idx, endIdx=args.end_idx, batchImages=False)  # Start and end index have been passed in for distributed INR fitting
    # OUTPUT LOGGING
    end = datetime.now()
    print(f"END DATE AND TIME: {end}")
    print(f"EXECUTION TIME: {end - start}")
    print("END OF LOG")