# Stage 2: Cataract vs Healthy Binary Classifier

"""
This file implements the class INR for implementing stage 2 of the INR UROP Project.
"""
# Auxiliary Imports
import os
import tiffile
from fontTools.misc.bezierTools import epsilon
import numpy as np
import matplotlib
import random
import traceback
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

# Device being trained on for directory specifications: "gl" (greatlakes) or "local"
nodeType = "local"

# Declare visualizer mode. In this environment, the INRs and reconstructions are saved to a different folder ("sample_visualizer/INR") and the state of previous INRs, reconstructions, and the arrays is not altered.
visualizer = True
if visualizer:
    print("Warning! Visualizer mode is on - previous INRs, Reconstructions, and Databases will not be altered.")
# Choose whether to process the test and validation datasets for further pipelining. Set these to false if using visualizer mode.
saveTest = True
saveVal = True
# Generic INR generation - multiple images
DATASETTYPE = "low"
rootPath = utils_local.getFilePath(DATASETTYPE, purpose="root", stage="inr", nodeType=nodeType) # directs to the main storage db
numClasses = 6 # CHANGE THIS as needed
pixelsPerEpoch = 2578987 # Only for high resolution images, otherwise equals their resolution.
# TODO: TODO: Might have to re-do the dynamic learning rate for high_res images. For low_res images, it is fine.

#----PART OF EXPERIMENT TO DETERMINE FEASIBLE ARCHITECTURE---DO NOT UNCOMMENT, IT WILL RESET THE TRAIN ARRAY#
# Short the validation part for highest resolution images: COMMENT THIS OUT
# with open("CONCLUDED EXPERIMENTS/dataInspection/top5dataArr_ascending.pkl", "rb") as f:
#     expImageData = pickle.load(f)
# myGenerator.trainArr = expImageData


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
firstOmega0 = 40 # Frequency of sinusoid (if using non linearity = 'siren')
lastOmega0 = 40
sigma0 = 30  # Sigma of Gaussian (if using non linearity = 'gaussian')
parallelProcessingCount = 1 # NOTE: Change this according to available GPU memory
# Network parameters
hiddenLayers = 15   # Number of Hidden Layers in the MLP
hiddenFeatures = 128   # Number of perceptron units per Hidden Layer
# Batch size and LR need to be calculated for images using functions found in utils_local.

# Settings for reproducibility
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision('highest')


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
        modelDir = reconstructionDir = imageTensorDir = DBDir = metricsDir = utils_local.getFilePath(DATASETTYPE, visualizer=True, stage="INR", nodeType=nodeType)
        # TODO: Should be allowed to run without this restriction. Revamp over the weekend
        if mode == "test" or mode == "val":
            print("Note: With visualizer enabled, all files will be saved to the same directory without distinguishing between train, test, and cross-validation. Ensure your filenames are unique.")
    else:
        metricsDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="metrics", nodeType=nodeType)
        DBDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="DB", nodeType=nodeType)  # The pickle database is sourced from here
        if mode in ["train", "test", "val"]:
            modelDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="DB", splitType=mode, DBsub="models", nodeType=nodeType)
            reconstructionDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="DB", splitType=mode, DBsub="rec", nodeType=nodeType)
            imageTensorDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="DB", splitType=mode, DBsub="imageTensors", nodeType=nodeType)
        else:
            print("Invalid mode - please try again.")
            exit(1)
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

#------------------------------------------------------------------------------- UPDATED LOGIC USING PARALLEL PROCESSING BELOW -----------------------------------
def processImageINR(imagePath:str|list[str], index:int, mode:str, synchronous:bool=False, batchImages:bool=False) -> None:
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
        # Step 2. Produce and Crop Images
        # Representation invariant: if batchImages = True, then imagePath is a list[str]. If batchImages is false, then imagePath is a singe string path.
        if not batchImages:
            original = np.array(Image.open(imagePath), dtype=np.uint8) # Loads one image into a numpy array
            uH, uW, uC = original.shape
            # Only crop the images if they are larger than 512 ** 2
            if (uH > 512) and (uW > 512):
                cropped: torch.Tensor = utils_local.cropBorders(original).to(device) # cropBorders permutes to C, H, W automatically.
                cropped = cropped.float()/255.0 # NORMALIZE to prevent gradient explosion
                C, H, W = cropped.shape
                # See mar 16th research log book comment - we're incrementing epochs to 200 for final push with smaller images
                maxEpochs = 100
            else:
                # No cropping needed, convert directly to a tensor and scale.
                cropped = torch.from_numpy(original).to(device).permute(2, 0, 1)/255.0
                # Need to convert the array into C, H, W format manually.
                C, H, W = cropped.shape
                maxEpochs = 4000
        else:
            # Batch processing
            # Read image paths and determine the lowest resolution
            # Not needed for low resolution images: they are fixed in size
            if DATASETTYPE == "high":
                minRes = float("inf")
                minH = 0
                minW = 0
                allImagesCroppedTensors = []
                for thisImagePath in imagePath:
                    thisImagePillow = Image.open(thisImagePath)
                    # Need to crop it and store the tensor
                    thisImageCroppedTensor = utils_local.cropBorders(np.array(thisImagePillow, dtype=np.uint8))
                    allImagesCroppedTensors.append(thisImageCroppedTensor)
                    # Returns a uint8 C, H, W torch.Tensor type.
                    _, thisH, thisW = thisImageCroppedTensor.shape
                    if thisH * thisW < minRes:
                        minRes = thisH * thisW
                        minH = thisH
                        minW = thisW
                # All images have to be the same resolution: Determine a tensor transform to operate on the images
                batchTransform = transforms.Resize((minH, minW)) # Lowest resolution
                processedTensors = [batchTransform(thisTensor)/255.0 for thisTensor in allImagesCroppedTensors]
                cropped = torch.stack(processedTensors, dim=0).to(device)
                T, C, H, W = cropped.shape
                uH = "variable"
                uW = "variable"
            else:
                # Low res batching of images
                allImages = []
                for thisImagePath in imagePath:
                    image_numpy = np.array(Image.open(thisImagePath), dtype=np.uint8)
                    imageTensor = torch.from_numpy(image_numpy).to(device).permute(2, 0, 1)/255.0
                    allImages.append(imageTensor)
                cropped = torch.stack(allImages, dim=0)
                T, C, H, W = cropped.shape
                uH = 224
                uW = 224
            maxEpochs = 20   # Avoid landing in a valley for prior init.
            # Loading configured into normalized float32 image.
            
        # Step 3: Instantiate a model for each image and move it to the device
        model = models.get_INR(
                nonlin=nonLinearity,
                in_features=2,
                out_features=3,
                hidden_features=hiddenFeatures,
                hidden_layers=hiddenLayers,
                first_omega_0=firstOmega0,
                last_omega_0=lastOmega0,
                scale=sigma0,
                pos_encode=False,
                sidelength=H,
                prior_path= "/home/hayagjey/Desktop/INR_CFPs/INR_main/pyscripts/modules/priorWeights/low_res_128_4.pth",
                omega0_trainable=False
            )
        model.to(device)
        # model = torch.compile(model) DO NOT ENABLE THIS - THREADS CONFLICT WITH EACH OTHER AND COMPILING FAILS

        # Step 4: Setup optimization
        pixelsPerEpoch = 2578987  if H * W > 2578987 else (H * W) # number of pixels seen per epoch, 30% of pixels of median image given that the image is large enough.
        # If there are fewer pixels in image than sampling count, look at all the pixels per epoch.
        # learningRate = utils_local.LRfunction(H, W, pixelsPerEpoch, 'singularity')
        learningRate = 1e-8
        # TODO: TODO: Look for a page in the notebook titled "ISSUE WITH ZEROED OUT GRADIENTS: FAILURE MODE" and take the steps there to review and correct the issue.
        # TODO: Replace the learningRate fetch command with the new function when done. With low_res, I've used 5e-3 because it worked in Reyansh's case.
        maxPoints = utils_local.getBatchSize(H, W)
        optim = torch.optim.Adam(lr=learningRate * min(1, maxPoints / (H * W)), params=model.parameters())
        # scheduler = LambdaLR(optim, lambda x: 0.1 ** min(x / maxEpochs, 1))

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
            # 1D tensor of size (HW - 1) eg: (50175, ) for a 224 x 224 image.
            indices = torch.randperm(H * W, device=device)[:pixelsPerEpoch]
            # indices = torch.randint(0, H * W, (pixelsPerEpoch, ), device=device) # SAMPLE WITH REPLACEMENT - PERFORMANCE GAINS

            # Step 7b: Generate random permutations of co-ordinates from 0 to (H * W) - 1 split into batches
            for thisBatch in range(0, pixelsPerEpoch, maxPoints):
                batchIndices = indices[thisBatch:thisBatch + maxPoints] # Sample an entire batch of indices.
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
            # scheduler.step()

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
        limit = 200000 # Cannot process the entire H * W tensor in memory at once.
        with torch.no_grad():
            for k in range(0, fullCoords.shape[1], limit):
                chunk = fullCoords[:, k:k+limit, :]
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
        if device == "cuda":
            torch.cuda.empty_cache() # https://stackoverflow.com/questions/59129812/how-to-avoid-cuda-out-of-memory-in-pytorch (results in fragmentation and watchdog kills CUDA process after several thousand images being fit perfectly)
        # For synchronous training (using processINRs from outside the script), return metrics in a blocking fashion to be read normally
        if synchronous: 
            return bestReconstruction, finalYHat, stateDictSave, MSEHistory[:thisEpochs],bestMSE, finalMSE, PSNRHistory[:thisEpochs], bestPSNR, finalPSNR, fittingTime, thisEpochs, learningRate, imagePath, index, mode,(uW, uH), (W, H), maxPoints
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
            # Generate Paths (DBDir is not read here since only the pickle files are dumped there from the driver function.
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
                bestReconstruction, finalYHat, stateDictSave, _, bestMSE, finalMSE, _, bestPSNR, finalPSNR, fittingTime, thisEpochs, learningRate, imagePath, index, mode, uncroppedRes, croppedRes, batchSize = INRImageDump
                modelDir, reconstructionDir, imageTensorDir, _, metricsDir = getDirs(mode)
                # Save the data
                os.chdir(modelDir)
                torch.save(stateDictSave, f"{index}_model.pth")
                os.chdir(imageTensorDir)
                # Images are received as float32 tensors of shape (H, W, C), unclipped (i.e., values can be slightly outside [0, 1]).
                # File 1: Save the unclipped, float32 image tensors
                torch.save(bestReconstruction, f"{index}_rec_tensor_unclipped.pt")
                torch.save(finalYHat, f"{index}_inference_tensor_unclipped.pt")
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
                logString = f"{mode.upper()} IMAGE {index}: {imagePath} | MSE: best: {bestMSE} | MSE: final: {finalMSE} | PSNR: best: {bestPSNR} | PSNR: final: {finalPSNR} | Time: {fittingTime} | Epochs: {thisEpochs} | Learning Rate: {learningRate} | Batch Size: {batchSize} | Resolution: {uncroppedRes} -> {croppedRes}.\n"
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
                splitCountAlias = getattr(INRDBObject, f"num{mode.capitalize()}")

                for allImageTuples in splitArrAlias:
                    if allImageTuples[1] == imagePath:
                        allImageTuples[3] = True
                        setattr(INRDBObject, f"num{mode.capitalize()}", splitCountAlias + 1)
                    break
                # Re-save the database after exception occurs
                # INRDBObject.to_pkl(visualizer) # TODO: figure out why it isn't working
                



#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------         
# FINAL WORKFLOW - MAIN FUNCTION
def main(startIdx, endIdx, nodeNumber, batchImages:bool=False): 
    # Step 0: Dump the arrays into the database
    _, _, _, _, metricsDir = getDirs("train") # Randomly specify the mode here, only the rec and models and tensors are separated by mode, not the DB and metrics.

    os.chdir(metricsDir)
    # Initialize the metrics file
    with open(f"trainINRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
        f.write("\n\n" + "-" * 12 + "INR FITTING RUN TRAINING SPLIT METRICS LOG" + "-" * 12)
        f.write(f"\nNode Type: {nodeType}\nNode Number: {nodeNumber}\nPooled Start Index: {startIdx}\nPooled End Index: {endIdx}\n{'-' * 65}")
    
    with open(f"testINRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
        f.write("\n\n" + "-" * 12 + "INR FITTING RUN TESTING SPLIT METRICS LOG" + "-" * 12)
        f.write(f"\nNode Type: {nodeType}\nNode Number: {nodeNumber}\nPooled Start Index: {startIdx}\nPooled End Index: {endIdx}\n{'-' * 65}")

    with open(f"valINRmetrics_{nodeType}node{nodeNumber}.txt", "a") as f:
        f.write("\n\n" + "-" * 12 + "INR FITTING RUN VALIDATION SPLIT METRICS LOG" + "-" * 12)
        f.write(f"\nNode Type: {nodeType}\nNode Number: {nodeNumber}\nPooled Start Index: {startIdx}\nPooled End Index: {endIdx}\n{'-' * 65}")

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
    # allImagePaths = ['/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39687_right.png',
    #                  '/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39391_left.png',
    #                  '/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39457_right.png',
    #                  '/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/38882_right.png',
    #                  '/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/38375_right.png',
    #                  '/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/4185_left.png',
    #                  '/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39370_left.png',
    #                  '/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/40049_left.png']
    # allIndices = [1773, 1337, 923, 357, 795, 1963, 404, 1128]
    # allModes = ['test'] * 8

    allImagePaths = ['/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39687_right.png']
    allIndices = [1773]
    allModes = ['test']

    # # Image paths of all images
    # allImagePaths = [
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39744_left.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39457_right.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/38408_left.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39145_left.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39834_left.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39577_right.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39033_left.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/41311_left.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/41845_right.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/37947_left.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39744_right.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/IDRiD_060.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/41845_left.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/41076_right.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/38714_left.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39033_right.png",
    #     "/home/hayagjey/Desktop/INR_CFPs/INR_storage/low_res_data/test/dr/39051_right.png"
    # ]
    #
    # allIndices = [
    #     1033, 923, 1769, 666, 1478, 343, 202, 1744, 2141, 456, 125, 1951,
    #     1132, 1351, 610, 189, 1269
    # ]
    # allModes = ['test'] * 17

    # Sharding logic for distributed training between 5090 and 6000 and on greatlakes nodes.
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


    with concurrent.futures.ThreadPoolExecutor(max_workers=parallelProcessingCount) as executor:
        # Jobs list for all images
        # If batching is false, submit them to the executor one-by-one. Otherwise, submit the first image alone as a list of images.
        if batchImages:
            futures = [executor.submit(processImageINR, random.sample(allImagePaths, 10), 0, "train", batchImages=batchImages)]
        else:
            futures = [
                executor.submit(processImageINR, thisImagePath, thisIndex, thisMode) for thisImagePath, thisIndex, thisMode in zip(allImagePaths, allIndices, allModes)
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
            f.write(f"Pixels per epoch (for images large enough, else equals their resolution): {pixelsPerEpoch}\n")
            f.write(f"Number of images: {trainDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction MSE: {trainDict['recMSEsum']/trainDict['numImages']}\n")
            f.write(f"Mean Best Reconstruction PSNR: {trainDict['recPSNRsum']/trainDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction MSE: {trainDict['finalMSEsum']/trainDict['numImages']}\n")
            f.write(f"Mean Final Reconstruction PSNR: {trainDict['finalPSNRsum']/trainDict['numImages']}\n")
            f.write(f"Mean INR fitting time: {trainDict['timesSum']/trainDict['numImages']}\n")
            f.write(f"Mean number of epochs trained for: {trainDict['epochsSum']/trainDict['numImages']}\n")

    if saveTest and testDict["numImages"] > 0:
        with open(f"testINRmetrics.txt_{nodeType}node{nodeNumber}", "a") as f:
            f.write(f"SUMMARY METRICS for TEST Dataset\n")
            f.write(f"-------------------------------------\n")
            f.write(f"Pixels per epoch (for images large enough, else equals their resolution): {pixelsPerEpoch}\n")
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
            f.write(f"Pixels per epoch (for images large enough, else equals their resolution): {pixelsPerEpoch}\n")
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