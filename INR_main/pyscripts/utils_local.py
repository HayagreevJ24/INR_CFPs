# Helper Utilities that are meant to be run locally (NOT on the cluster).
import math
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import pickle as pkl
import os
import numpy as np
from pathlib import Path
import torch
import torchmetrics
from cpuinfo import cpuinfo
from PIL import Image
import cv2
import torchvision
from torchmetrics.classification import MulticlassAUROC
from torchmetrics.functional.classification import multiclass_auroc
from tqdm import tqdm
import pickle

mountedPath = os.path.join(os.getcwd(), '..', 'INR_storage') # PLATFORM DEPENDENT - this should contain the path to the main directory with INR DBs and the datasets as subdirectories.

def compareINRs(dataset:str, index:int, classDescriptions:list[str]) -> None:
    # Args[0]: the dataset of the image and its reconstruction (train, test, val)
    # Args[1]: the index number of the image reconstruction
    # Output: plots both the original image, the reconstruction, and the PSNR of the reconstruction. The details of the original image are also displayed on the plot for further review.
    os.chdir(os.path.join(mountedPath, "low_res_INR_db"))
    with open(f"{dataset}arrSave.pkl", "rb") as f:
        database = pkl.load(f)

    imgSourcePath = database[index][0]
    targetLabel = np.array(database[index][1], dtype=np.int32)
    targetClass = np.argmax(targetLabel)
    className = classDescriptions[targetClass] # Based on the way 'dataset_generator.py' is implemented, this line will always return the correct class name. eg: if in a binary classifier system, we have [0, 1], it must be a class2 image if the class names are [class1, class2].
    rec = plt.imread(os.path.join(mountedPath, f"low_res_INR_db/{dataset}_INR_rec/{index}_reconstruction.png"))[:, :, :3]
    imgMountedPath = os.path.join(mountedPath, f"low_res_data/{imgSourcePath.split('/')[-3]}/{imgSourcePath.split('/')[-2]}/{imgSourcePath.split('/')[-1]}")
    orig = plt.imread(imgMountedPath)
    print(rec.shape, orig.shape)
    psnr = 10 * np.log10(1/np.mean((rec - orig)**2))

    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(9, 6))
    axes[0].imshow(rec)
    axes[0].set_title(f"Reconstruction Image ({index}_reconstruction.png)")
    axes[0].axis('off')
    axes[1].imshow(orig)
    axes[1].set_title(f"Original Image ({imgSourcePath.split('/')[-1]})")
    axes[1].axis('off')
    fig.text(0.5, 0.01, f"Set: {dataset} | Class: {className} | PSNR: {psnr}", ha='center', va='bottom', fontsize=13)
    plt.subplots_adjust(bottom=0.2)
    plt.savefig("test.png")
    plt.show()
# example imgSourcePath = "/nfs/turbo/umms-wilms1/eye_data/low_res_data/train/amd/6.png"

# eg" ["normal", "amd", "myopia"] indices 0, 1, 2
# example function signature compareINRs('test', 13, ["normal", "myopia"])


def setDevice(device:str, deviceUnavailFail:bool, verbose=True) -> torch.device:
    # Sets the PyTorch device for hardware acceleration and returns it to the calling program.
    # User warnings and messages below. If you do not want this, set verbose to false.
    is_main_process = multiprocessing.current_process().name == 'MainProcess'
    if verbose:
        print("Configuring hardware acceleration...please wait.")
        if deviceUnavailFail:
             print(f"\n\nThe script will exit if the chosen hardware acceleration device ({device}) is not available. If you do not want this behaviour, please set \'deviceUnavailFail\' to False.")
        else:
            print(f"The script will default to CPU if you chosen device ({device}) is not available. Please do not execute this in shell from a throttled login node.")
    match device:
        case 'cuda':
            if torch.cuda.is_available():
                if is_main_process:
                    print(f"Using GPU: {torch.cuda.get_device_name(device)}")
            else:
                if deviceUnavailFail:
                    print("Error: GPU is not available. Exiting...")
                    exit(1)
                else:
                    device = 'cpu'
                    if is_main_process:
                        print(f"Using CPU: {cpuinfo.get_cpu_info()['brand_raw']}")
        case 'mps':
            if torch.mps.is_available():
                if is_main_process:
                    print(f"Using MPS.")
            else:
                if deviceUnavailFail:
                    print("Error: GPU is not available. Exiting...")
                    exit(1)
                else:
                    device = torch.device('cpu')
                    if is_main_process:
                        print(f"Using CPU: {cpuinfo.get_cpu_info()['brand_raw']}")
        case 'cpu':
            print(f"Using CPU: {cpuinfo.get_cpu_info()['brand_raw']}")
        case _:
            print("Invalid device name. Possible choices are \'cuda\', \'mps\' and \'cpu\'.")
            exit(1)
    return device


def getFilePath(datasetType, visualizer, stage, purpose, splitType, DBsub, nodeType='local') -> Path:
    # Abstracts away the directory structure logic from the main program. This function is called with the appropriate parameters, and it returns the relevant path.
    """
    dataset: high or low (resolution)
    visualizer: whether the model is running full-fledged experiments (false) or sample demonstrations (true)
    stage: either baselineUpsampled, baselineDownsampled, classifier, or INR
    purpose: can be one of
        1. root - root path to the data
        2. DB - path to the INR models with the appropriate configuration
            dbSub can be one of: models, rec, tensors, and pickle.
        3. metrics - path to the assets with the appropriate configuration
        4. hyperparams - path to the hyperparam optimization directory
        ... more options will be added and control flows configured as the need arises in the program.
    """
    codebaseMasterPath = Path(__file__).resolve().parent.parent
    if nodeType == "local":
        dataMasterPath = Path(__file__).resolve().parent.parent.parent / "INR_storage"
    elif nodeType == "gl":
        dataMasterPath = Path("/nfs/turbo/umms-wilms1/INR_CFPs/INR_storage")
    else:
        raise ValueError(f"Invalid node type: {nodeType}. Chose one from 'local' or 'gl'.")

    # If visualizer is enabled, everything is stored in one directory. Return this directory right away without further checks.
    if visualizer:
        # NOTE: Visualizers are one-time, and it is expected that the user moves any demonstrations he/she wants to save outside the two folders below.
        # The folders will be overwritten as new experiments are run.
        (visualizerRoot := codebaseMasterPath / "sample_visualizer").mkdir(exist_ok=True)
        match stage:
            case "INR" | "classifier" | "baselineDownsampled" | "baselineUpsampled":
                (visualizerStage := visualizerRoot / stage).mkdir(exist_ok=True)
                return visualizerStage
            case _:
                # Illegal stage
                raise ValueError(f"Illegal stage: {stage}, expected one from INR, classifier, baselineDownsampled, and baselineUpsampled.")
    else:
        # Need to look into the specifics - purpose, splitType, and DBSub.
        match purpose:
            case "root":
                # Return the path to the top-level dataset folder containing all the images
                match datasetType:
                    case "high" | "low" | "imagenette2" | "drsubset":
                        (dataRoot := dataMasterPath/ f"{datasetType}_res_data").mkdir(exist_ok=True)
                        return dataRoot
                    case _:
                        # Illegal dataset type
                        raise ValueError(f"Illegal dataset type. Expected one from 'high', 'low', or imagenette2, got {datasetType} instead.")
            case "DB":
                # First, form dbRoot using same dataset type checks
                match datasetType:
                    case "high" | "low" | "imagenette2" | "drsubset":
                        (dbRoot := dataMasterPath / f"{datasetType}_res_INR_db").mkdir(exist_ok=True)
                    case _:
                        # Illegal dataset type
                        raise ValueError(f"Illegal dataset type. Expected one from 'high', 'low', or 'imagenette2', got {datasetType} instead.")

                match DBsub:
                    case "models" | "rec" | "tensors":
                        # The subset depends on the split here
                        assert splitType in ["train", "test", "val"], f"Illegal split type encountered when fetching db sub path: {splitType}. Must be one of 'train', 'test', 'val'."
                        (dbSub := dbRoot / f"{splitType}_INR_{DBsub}").mkdir(exist_ok=True)
                        return dbSub
                    case "pickle":
                        (dbSub := dbRoot / "active_config_db").mkdir(exist_ok=True)
                        return dbSub
                    case None:
                        return dbRoot
                    case _: raise ValueError(f"Illegal database sub type: expected one of 'models', 'rec', 'tensors', or 'pickle', got {DBsub} instead.")

            case "metrics":
                match stage:
                    case "baselineDownsampled" | "baselineUpsampled":
                        (metricsDir := codebaseMasterPath / f"{stage}_classifier_assets").mkdir(exist_ok=True)
                        return metricsDir
                        # The metrics are independent of the dataset type, since the stage implies the resolution of the data being dealt with.
                    case "INR" | "classifier":
                        # INR: for INR fitting metrics
                        # classifier: for pipelineType == 'INR' i.e., INR classifier, please don't confuse pipelineType with the INR stage.
                        # INR in pipelineType means the downstream INR classifier, which is encoded as 'classifier' in stage. INR in stage means INR fitting metrics.
                        # Need to check dataset once again
                        match datasetType:
                            case "high" | "low" | "imagenette2" | "drsubset":
                                (assetsRoot := codebaseMasterPath / f"{datasetType}_res_assets").mkdir(exist_ok=True)
                                (metricsDir := assetsRoot / f"{stage}_assets").mkdir(exist_ok=True)
                                return metricsDir
                            case _:
                                # Illegal dataset type
                                raise ValueError(
                                    f"Illegal dataset type. Expected one from 'high', 'low', or 'imagenette2', got {datasetType} instead.")
                    case _:
                        raise ValueError(
                            f"Illegal stage: {stage}, expected one from INR, classifier, baselineDownsampled, and baselineUpsampled.")
            case "hyperparams":
                match datasetType:
                    case "high" | "low" | "imagenette2" | "drsubset":
                        (assetsRoot := codebaseMasterPath / f"{datasetType}_res_assets").mkdir(exist_ok=True)
                        (metricsDir := assetsRoot / f"hyperparam_optim_assets").mkdir(exist_ok=True)
                        return metricsDir
                    case _:
                        # Illegal dataset type
                        raise ValueError(
                            f"Illegal dataset type. Expected one from 'high', 'low', or 'imagenette2', got {datasetType} instead.")
            case _:
                raise ValueError(f"Illegal purpose: expected one of 'root', 'db', 'metrics', 'hyperparams', got {stage} instead.")

def cropBorders(imageNP: np.ndarray, threshold=10, padding=10) -> torch.Tensor:
    """
    Input: numpy array of the image, (H, W, C), (R, G, B), uint8.
    Output: torch Tensor of the cropped image.

    Robust crop using OpenCV to find the largest connected object (the eye).
    Handles isolated noise by ignoring small contours.
    """
    # 1. Convert the numpy (H, W, C) --> Grayscale (H, W)
    # Input is (H, W, C) uint8
    # Result of conversion is (H, W) grayscale still in uint8


    img_gray = (imageNP.mean(axis=2)).astype(np.uint8)

    # 2. Threshold to create a binary mask
    # specialized thresholding that handles noise better than simple > 0
    _, mask = cv2.threshold(img_gray, threshold, 255, cv2.THRESH_BINARY)

    # 3. Find Contours (distinct shapes/blobs in the image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 4. Pick the LARGEST contour (The Eye)
    # This automatically ignores "isolated activations" (noise specks)
    largest_contour = max(contours, key=cv2.contourArea)

    # 5. Get Bounding Box of the largest contour
    x, y, w, h = cv2.boundingRect(largest_contour)

    # 6. Apply Padding safely
    H, W = img_gray.shape
    
    # y is H_min, y+h is H_max
    # x is W_min, x+w is W_max
    H_min = max(0, y - padding)
    H_max = min(H, y + h + padding)
    W_min = max(0, x - padding)
    W_max = min(W, x + w + padding)

    # 7. Crop the original Tensor using these coordinates
    return torch.from_numpy(imageNP[H_min:H_max, W_min:W_max, :]).permute(2, 0, 1)
    # Shape of returned tensor is (C, H, W), dtype is uint8

class CropBorders(object):
    def __call__(self, inImage: np.ndarray) -> torch.Tensor:
        # Class wrapper for PyTorch composition
        # Accepts np.ndarray of shape (uH, uW, uC) and returns cropped tensor of shape (C, H, W)
        return cropBorders(inImage)

# Dataset Query Function
"""
Used to query the dataset. Arguments: 
    (a) type (high/low) 
    (b) subset (train/test/val)
    (c) N: int (number of entries to dump to the file) 
    (d) key:str, either fileSize or pixels or cropsize to sort by.
"""

def getImageData(path, crop=None):
    # Returns the dimensions (both cropped and uncropped) of an image given the path.
    data = []
    try:
        with Image.open(path) as imgFile:
            widthNC, heightNC = imgFile.size
            data.append(widthNC)
            data.append(heightNC)
            if crop:
                _, heightC, widthC = cropBorders(torchvision.transforms.ToTensor()(imgFile)).shape
                data.append(widthC)
                data.append(heightC)
    except Exception as e:
        print(f"Unable to open {path}: {e}")
    return data # [widthNC, heightNC, widthC, heightC]
            


def query(type:str, subset:str, N:int,  key:str, mode:str="descending"):
    rootPath = getFilePath(type, purpose="root")
    os.chdir(os.path.join(rootPath, subset))
    # Initialize arrays to store images
    listOfPaths = np.empty(N, dtype=object)
    listOfLabels = np.empty(N, dtype=int)
    listOfSizes = np.empty(N, dtype=float)
    listOfPixels = np.empty(N, dtype=tuple)
    listOfCroppedPixels = np.empty(N, dtype=tuple)
    # Strategy to sort: fill the first N, and  then for the remaining, if you find a higher/lower value of the key than the lowest/highest element in the array , remove lowest/highest, replace it with the key element.
    for c, thisClass in enumerate(os.listdir()):
        os.chdir(thisClass)
        print(f"Class: {c}")
        for i, thisFile in enumerate(tqdm(list(map(lambda x: os.path.abspath(x), os.listdir())))):
            if c == 0 and i < N:
                # Directly write the first N
                listOfPaths[i] = os.path.abspath(thisFile)
                listOfSizes[i] = os.path.getsize(thisFile) // 1024
                imageData = getImageData(thisFile, crop=True)
                listOfPixels[i] = tuple(imageData[:2])
                listOfCroppedPixels[i] = tuple(imageData[2:])
                listOfLabels[i] = c
            else:
                # For the remaining images
                imageData = getImageData(thisFile, crop=True)
                qualify = False
                minIndex, maxIndex = None, None
                match key:
                    case "pixels":
                        if mode == "descending":
                            minIndex = np.argmin([np.prod(t) for t in listOfPixels])
                            qualify = imageData[0] * imageData[1] > np.prod(listOfPixels[minIndex])
                        elif mode == "ascending":
                            maxIndex = np.argmax([np.prod(t) for t in listOfPixels])
                            qualify = imageData[0] * imageData[1] < np.prod(listOfPixels[maxIndex])
                    case "cropSize":
                        if mode == "descending":
                            minIndex = np.argmin([np.prod(t) for t in listOfCroppedPixels])
                            qualify = imageData[2] * imageData[3] > np.prod(listOfCroppedPixels[minIndex])
                        elif mode == "ascending":
                            maxIndex = np.argmax([np.prod(t) for t in listOfCroppedPixels])
                            qualify = imageData[2] * imageData[3] < np.prod(listOfCroppedPixels[maxIndex])
                    case "fileSize":
                        if mode == "descending":
                            minIndex = np.argmin(listOfSizes)
                            qualify =  os.path.getsize(thisFile) // 1024 > listOfSizes[minIndex]
                        elif mode == "ascending":
                            maxIndex = np.argmax(listOfSizes)
                            qualify = os.path.getsize(thisFile) // 1024 < listOfSizes[maxIndex]
                if qualify:
                    idx = minIndex if mode == "descending" else maxIndex
                    # Replace that index with the correct data
                    listOfPaths[idx] = os.path.abspath(thisFile)
                    listOfSizes[idx] = os.path.getsize(thisFile) // 1024
                    listOfPixels[idx] = tuple(imageData[:2])
                    listOfCroppedPixels[idx] = tuple(imageData[2:])
                    listOfLabels[idx] = c
        os.chdir('..') # Go back to parent class directory
    # Once all data is recorded, write to a file (query_mode.out) in the format
    # RANK | FILENAME | SIZE | RESOLUTION | CROPPED RESOLUTION
        # ----- ORDER RESULTS BY KEY -----
    match key:
        case "pixels":
            sortValues = np.array([w * h for (w, h) in listOfPixels])
        case "cropSize":
            sortValues = np.array([w * h for (w, h) in listOfCroppedPixels])
        case "fileSize":
            sortValues = listOfSizes
        case _:
            raise ValueError(f"Invalid key: {key}")

    if mode == "descending":
        # Sort in descending order (largest first)
        sortedIndices = np.argsort(sortValues)[::-1]
    else:
        sortedIndices = np.argsort(sortValues)

    listOfPaths = listOfPaths[sortedIndices]
    listOfLabels = listOfLabels[sortedIndices]
    listOfSizes = listOfSizes[sortedIndices]
    listOfPixels = listOfPixels[sortedIndices]
    listOfCroppedPixels = listOfCroppedPixels[sortedIndices]

    # ----- PRINT RESULTS -----
    print(f"\nTop {N} results sorted by '{key}' ({mode}):\n")
    print(f"{'RANK':<6} {'LABEL':<6} {'SIZE(KB)':<10} {'RESOLUTION':<15} {'CROPPED':<15} PATH")

    for rank in range(N):
        print(
            f"{rank+1:<6} "
            f"{listOfLabels[rank]:<6} "
            f"{listOfSizes[rank]:<10} "
            f"{listOfPixels[rank][0]}x{listOfPixels[rank][1]:<10} "
            f"{listOfCroppedPixels[rank][0]}x{listOfCroppedPixels[rank][1]:<10} "
            f"{listOfPaths[rank]}"
        )
    # ----- WRITE TO FILE -----
    with open(f"query_{mode}.out", "w") as f:
        f.write(f"Top {N} results sorted by '{key}' (descending):\n\n")
        f.write(f"{'RANK':<6} {'LABEL':<6} {'SIZE(KB)':<10} {'RESOLUTION':<15} {'CROPPED':<15} PATH\n")

        for rank in range(N):
            f.write(
                f"{rank+1:<6} "
                f"{listOfLabels[rank]:<6} "
                f"{listOfSizes[rank]:<10} "
                f"{listOfPixels[rank][0]}x{listOfPixels[rank][1]:<10} "
                f"{listOfCroppedPixels[rank][0]}x{listOfCroppedPixels[rank][1]:<10} "
                f"{listOfPaths[rank]}\n"
            )
        f.write("\nWarning! Label order is not the same as what is used in the classifier. os.listdir() sorts files arbitrarily. Please see file path.")

    # ----- CREATE PICKLE FILE -----
    topDataArr = [
        (listOfPaths[i], listOfLabels[i])
        for i in range(N)
    ]

    with open(f"top{N}dataArr_{mode}.pkl", "wb") as pklFile:
        pickle.dump(topDataArr, pklFile)
    print("\nWarning! Label order is not the same as what is used in the classifier. os.listdir() sorts files arbitrarily. Please see file path.")
    print(f"\nResults written to 'query_{mode}.out'")
    print(f"Pickle file saved as 'top{N}dataArr.pkl'")

def LRFunction(size: int) -> float:
    """
    Uses the line of best fit constructed for log_10(res) vs log_10(LR) to smoothly interpolate between max LRs of the measured resolution buckets.
    """
    # resBuckets = np.array([206.0, 326.0, 480.0, 592.0, 640.0, 732.0, 890.0, 904.0, 1052.0, 1196.0, 1230.0, 1396.0, 1408.0, 1560.0, 1662.0, 1700.0, 1860.0, 1906.0, 2008.0, 2104.0, 2258.0, 2312.0, 2458.0, 2558.0, 2676.0, 2730.0, 2894.0, 2990.0, 3024.0, 3190.0, 3222.0, 3360.0, 3422.0, 3546.0, 3620.0, 3714.0, 3806.0, 3954.0, 4050.0, 4148.0, 4258.0])
    # logLRs = np.array([-3.3, -2.9, -3.1, -2.7, -3.0, -2.9, -2.9, -2.9, -2.8, -2.8, -2.7, -2.9, -2.8, -2.9, -2.7, -2.9, -2.8, -2.6, -2.9, -2.7, -2.9, -3.0, -2.8, -2.7, -2.8, -3.0, -2.8, -2.8, -2.8, -2.6, -2.6, -2.7, -2.7, -2.6, -2.7, -2.8, -2.6, -3.0, -2.6, -2.6, -2.8])
    # model: log_10(maxLR) = slope * log_10(res) + intercept
    slope, intercept = 0.290543123721196, -3.755055357982855
    return 10 ** (slope * math.log10(size) + intercept)


def getBatchSize(H:int, W:int):
    """
    Returns the batch size for an image with a given resolution. 
    The batch size is FIXED at 512 and we have instead chosen to tune the LR function as seen above.
    However, the training cannot proceed if the image itself is smaller than the batch size.
    This function will return a FIXED lower batch size of 128^2 for all smaller images.
    """

    return 128**2 if (H * W) <= 512**2 else 512**2

# Parse the metrics text file to reveal the percentage of each class in the train, test, or val split.
def getSplit(mode:str):
    os.chdir('high_res_assets/INR_assets')
    classCounts = {
        "amd": 0, 
        "cataracts": 0, 
        "dr": 0, 
        "glaucoma": 0, 
        "myopia": 0, 
        "normal": 0
    }
    with open(f"{mode}INRmetrics.txt") as f:
        while True:
            line = f.readline()
            if not line: 
                break 
            classCounts[line.split()[3].split('/')[-2]] += 1
    print(classCounts)


# Learning rate warm-up and cool down function for retFound
def retFoundLRLambda(thisStep):
    """Returns the normalized multiplicative modifier used to schedule retFound's learning rate"""
    if thisStep <= 40:
        # Learning rate grows linearly from 0 to 5e-4 for the first 40 epochs
        return (thisStep / 40)
    else:
        # Decays from 5e-4 to 1e-6 using cosine annealing over the last 10 epochs
        # See cosine annealing formula for explanation; divide by max LR in the end to normalize
        return (1e-6 + 0.5 * (5e-4 - 1e-6) * (1 + np.cos((50 - thisStep) * np.pi / 10))) / 5e-4

# Rewrite the pickle files for binary classification
# REQUIRES: inPkl is a valid pickle database path containing tuples of the form (filepath, one-hot class array), and positiveIndex is a number from 0 to 4.
# MODIFIES: None
# EFFECTS: Creates a new file, binaryDatabase.pkl. This retains the same file paths as inPkl, but the one-hot
# encoded labels of length 6 are changed into length 2 such that the first index is activated if positiveIndex
# was activated in the original target, else the second index representing the all-inclusive negative class is
# activated instead.
""" For example, inPkl[0][1] = [0, 1, 0, 0, 0, 0] (DR image)
when positiveIndex = 4 (Myopia), outPkl[0][1] = [0, 1]
when positiveIndex = 1 (Glaucoma), outPkl[0][1] = [1, 0]
"""
# POSITIVE INDICES:
"""
0: AMD
1: DR
2: Glaucoma
3: Cataracts
4: Myopia
5: Normal
"""
def softmaxToBinary(inPkl: str, positiveIndex:int) -> list:
    # Read the original pickle file
    with open(inPkl, "rb") as f:
        oldDB = pkl.load(f)
    newDB = []
    # Alter the tuples inside the DB according to positive index
    for thisImage in oldDB:
        newDB.append((thisImage[0], [1, 0] if thisImage[1][positiveIndex] == 1 else [0, 1]))
    assert len(oldDB) == len(newDB)
    return newDB

#-----------------------------------------------------------------------------------------------------------------------
def AUCBootstrapTest(modelLogits: torch.Tensor, baselineLogits: torch.Tensor, gt: torch.Tensor, signifiance=0.05, n_it=1000):
    """
    Function calculates a confidence% CI for the difference AUC_model - AUC_baseline using bootstrapping.
    Inputs: logits of the model and the baseline in that order, followed by the one-sided significance level for the test, and the number of bootstrap iterations.
    Method:
    1. Resample the test set with replacement
    2. Evaluate the statistic AUC_model - AUC_baseline for this resample.
    3. Repeat n_it times to build a bootstrapped distribution of AUC differences.
    4. Compute the left-hand significance'th percentile eg: 1st percentile. This will be the left end of a 1 - 2*significance bootstrap CI.
    5. If this percentile is strictly greater than 0, it means the p value < significance level, so we have significant evidence for AUC_model - AUC_baseline > 0.
    """

    # Generate bootstrap indices from the gt: vectorize (n_it, num_samples) times
    num_samples = len(gt)
    bootstrapIndices = torch.randint(
        low=0,
        high=num_samples,
        size=(n_it, num_samples),
        device=gt.device
    )
    # Resample gt and the logits
    gt_bootstrap = gt[bootstrapIndices]
    baselineLogits_bootstrap = baselineLogits[bootstrapIndices]
    modelLogits_bootstrap = modelLogits[bootstrapIndices]

    def getAUCs(logits, gt):
        aucs = torch.zeros(gt.shape[0])
        for i in range(gt.shape[0]):
            aucs[i] = multiclass_auroc(logits[i], gt[i], num_classes=logits.shape[-1], average='macro').item()
        return aucs

    modelAUCs = getAUCs(modelLogits_bootstrap, gt_bootstrap)
    baselineAUCs = getAUCs(baselineLogits_bootstrap, gt_bootstrap)
    diff = (modelAUCs - baselineAUCs)

    # The p value is the number of bootstrapped AUC differences in null hyp (<= 0) divided by n_it
    pValue = (diff <= 0).float().mean().item()
    decision = "reject" if pValue < signifiance else "do not reject"
    CI = torch.quantile(diff, torch.tensor([signifiance, 1 - signifiance])) # 1 - 2*sig CI
    print(f"Results of AUROC Bootstrap test"
          f"\np value: {pValue}"
          f"\nDecision under {signifiance} threshold: {decision}"
          f"\n{(1 - 2 * signifiance) * 100}% CI for AUC ROC diff (model - baseline): {(CI.tolist())}")

def AUROC_test():
    highResLogits = torch.load("/home/hayagjey/Desktop/INR_CFPs/INR_main/baselineUpsampled_classifier_assets/checkpoint/bilinear_eval/test_checkpoint_ordered_logits.pt", map_location="cpu")
    lowResLogits = torch.load(
        "/home/hayagjey/Desktop/INR_CFPs/INR_main/baselineDownsampled_classifier_assets/resNet_18 (imagenet pretrained)/binary_classification/DR vs Normal/checkpoint/test_checkpoint_ordered_logits.pt", map_location="cpu")
    lowResLabels = torch.load(
        "/home/hayagjey/Desktop/INR_CFPs/INR_main/baselineDownsampled_classifier_assets/resNet_18 (imagenet pretrained)/binary_classification/DR vs Normal/checkpoint/test_checkpoint_ordered_labels.pt", map_location="cpu")
    highResLabels = torch.load("/home/hayagjey/Desktop/INR_CFPs/INR_main/baselineUpsampled_classifier_assets/checkpoint/bilinear_eval/test_checkpoint_ordered_labels.pt", map_location="cpu")
    with open(
            "/home/hayagjey/Desktop/INR_CFPs/INR_main/baselineDownsampled_classifier_assets/resNet_18 (imagenet pretrained)/binary_classification/DR vs Normal/checkpoint/test_checkpoint_ordered_filePaths.pt", "rb") as f:
        lowResFilePaths = pkl.load(f)

    with open("/home/hayagjey/Desktop/INR_CFPs/INR_main/baselineUpsampled_classifier_assets/checkpoint/bilinear_eval/test_checkpoint_ordered_filePaths.pt", "rb") as f:
        highResFilePaths = pkl.load(f)

    highResFilePaths = np.array(highResFilePaths)
    lowResFilePaths = np.array(lowResFilePaths)

    fPathsTofNames = np.vectorize(lambda path: Path(path).stem)

    # Realign all file paths using one naming scheme
    highResFileNames = fPathsTofNames(highResFilePaths)
    lowResFileNames = fPathsTofNames(lowResFilePaths)
    highResSortIndices = np.argsort(highResFileNames)
    lowResSortIndices = np.argsort(lowResFileNames)


    # Sort all the file paths and logits and corresponding ground truth
    h_filePaths = highResFilePaths[highResSortIndices]
    l_filePaths = lowResFilePaths[lowResSortIndices]
    h_logits = highResLogits[highResSortIndices]
    l_logits = lowResLogits[lowResSortIndices]
    gt = highResLabels[highResSortIndices]
    assert (gt == lowResLabels[lowResSortIndices]).sum().item() == len(gt) # the low and high-res labels should match


    # Filter the images by severity level
    def severityFilter(path) -> bool:
        """Keep just severity 1 and severity 2 images, alongside normal images."""
        path = Path(path)
        fname = path.stem
        if "normal" in fname:
            return True
        else:
            if "severity" not in fname:
                return False
            else:
                severitylevel = int(fname.split("_")[-1][-1])
                return severitylevel <= 2

    severityMask = np.vectorize(severityFilter)(h_filePaths) # same indices as l_filePaths, since they are already canonicalized on the file name.
    h_filePaths = h_filePaths[severityMask]
    h_logits = h_logits[severityMask]
    l_filePaths = l_filePaths[severityMask]
    l_logits = l_logits[severityMask]
    gt = gt[severityMask]

    resolutions = np.vectorize(lambda x: Image.open(x).size[0])(h_filePaths)
    minRes = np.min(resolutions)
    maxRes = np.max(resolutions)
    resBuckets = [minRes, 1000, 1500, 2000, 2500, 3000, 3500, maxRes + 1]

    for i in range(len(resBuckets) - 1):
        thisBucketLow = resBuckets[i]
        thisBucketHigh = resBuckets[i + 1]

        # Obtain the corresponding logits and gt
        resMask = (resolutions >= thisBucketLow) & (resolutions < thisBucketHigh)
        h_logits_bucket = h_logits[resMask]
        l_logits_bucket = l_logits[resMask]
        gt_bucket = gt[resMask]

        # Print the AUC metrics just in case
        bucketAUCDiff = MulticlassAUROC(num_classes=h_logits_bucket.size()[-1])(h_logits_bucket, gt_bucket) - MulticlassAUROC(num_classes=l_logits_bucket.size()[-1])(l_logits_bucket, gt_bucket)
        print(f"\n\nBUCKET {i + 1}: From {thisBucketLow} to {thisBucketHigh} | Number of Images: {len(h_logits_bucket)} | Delta: {bucketAUCDiff}")

        # Dispatch to the bootstrap test fn
        AUCBootstrapTest(h_logits_bucket, l_logits_bucket, gt_bucket)
    # OVERALL
    print(f"-----------------------------------------------------------------")
    print(f"OVERALL DELTA = {MulticlassAUROC(num_classes=h_logits.shape[-1])(h_logits, gt)} - {MulticlassAUROC(num_classes=l_logits.shape[-1])(l_logits, gt)} = {MulticlassAUROC(num_classes=h_logits.shape[-1])(h_logits, gt) - MulticlassAUROC(num_classes=l_logits.shape[-1])(l_logits, gt)}")
    AUCBootstrapTest(h_logits, l_logits, gt)


    # TO BE CONTINUED - AUROC TEST

# AUROC_test()
#----------------------------------------------------------------------------------------------------------------------

def splitSeverityByResolution(resBuckets=4) -> dict:
    import re
    """
    Takes a metrics file containing the predictions and ground truth labels, and splits into resolution regimes.
    For each resolution regime, the class-wise and macro sensitivity are evaluated and printed.
    }
    """

    for bucket in [1, 2, 3, 4, "ungraded"]:
        metricsFileName = f"/home/hayagjey/Desktop/INR_CFPs/INR_main/high_res_assets/classifier_assets/cohorts/severity_{bucket}test_cohort_severityMetrics.txt"
        with open(metricsFileName, "r") as f:
            allLines = f.readlines()[35:] # Ignore the first 35 lines
        allLines = np.array(list(map(lambda line: [item for item in re.split(r"\s*\|\s*", line.strip())], allLines)))
        # array format: index | filepath | pred | gt

        # Split the array into resBuckets buckets.
        # First, convert all the file paths in col 1 into resolutions
        fpathToRes = np.vectorize(lambda filePath: Image.open(filePath.replace("low", "high")).size[0])
        resolutions = fpathToRes(allLines[:, 1])
        # Sort both arrays by resolution
        sortIndices = np.argsort(resolutions)
        resolutions = resolutions[sortIndices]
        allLines = allLines[sortIndices]

        # Generate buckets
        bucketStartIndices = np.linspace(0, len(resolutions), resBuckets + 1, endpoint=True, dtype=np.int32)

        # [0, 2, 4, 6, 8, 10]
        for i in range(resBuckets):
            startIndex = bucketStartIndices[i]
            endIndex = bucketStartIndices[i + 1]
            minRes, maxRes = np.min(resolutions[startIndex:endIndex]), np.max(resolutions[startIndex:endIndex])
            preds = allLines[startIndex:endIndex][:, 2]
            gts = allLines[startIndex:endIndex][:, 3]
            # structure: pred | gt
            TP = ((preds == "DR") & (gts == "DR")).sum()
            FN = ((preds == "Normal") & (gts == "DR")).sum()
            FP = ((preds == "DR") & (gts == "Normal")).sum()
            TN = ((preds == "Normal") & (gts == "Normal")).sum()

            dr_F1 = (2 * TP)/(2 * TP + FP + FN)
            normal_F1 = (2 * TN)/(2 * TN + FN + FP)
            macro_F1 = (dr_F1 + normal_F1) / 2

            print(
                f"\n\n\nSEVERITY BUCKET {bucket} MIN RES: {minRes} MAX RES: {maxRes} total images: {len(preds)}\n TP: {TP} FN : {FN}\nFP: {FP} TN: {TN}\nDR recall: {TP / (TP + FN)} Normal recall: {TN / (TN + FP)} macro recall: {(TP / (TP + FN) + TN / (TN + FP)) / 2} macro F1: {macro_F1}")

# splitSeverityByResolution()

#----------------------------------------------------------------------------------------------------------------------------------------------------

def analyzeResolutionQuantiles(assetsDir, quantiles, split, checkpoint, restrictSeverity, logFilePrefix):
    """
    Breaks down the test set into custom resolution quantiles and evaluates each quantile separately.
    Parameters:
        1. assetsDir: The string path of the experiment's metrics dump containing the checkpoint, cohorts, and final folders.
        Within the folder determined by parameter checkpoint, these three files must be present:
            (a) *_ordered_filePaths.pt
            (b) *_ordered_labels.pt
            (c) *_ordered_logits.pt
            Please note: the INR indices were NOT saved. This function does not call logMetrics() like the experiments.
        2. quantiles: list[int] containing resolutions that serve as cutoffs for quantiles. Each quantile is inclusive of the lower bound.
            You do not have to factor the minimum and maximum resolutions. That is already done for you below.
            For example: [a, b, c, d]. REQUIRES that a >= minRes and d <= maxRes; script behavior is not defined outside these bounds.
            - After SORTING the list, the quantiles formed will be [minRes, a), [a, b), [b, c), [c, d), [d, maxRes]
        3. split: str: train, test, or val
        4. checkpoint: bool: whether the metrics belong to a checkpoint or final model. true for checkpoint, false for final model.
        5. restrictSeverity: if true, any DR images greater than severity 2 will be dropped.
        6. logFilePrefix: prefix applied to log file
           Full file name: logFilePrefix_split_resolutionQuantiles.txt
    """

    def severityFilter(path) -> bool:
        """Keep just severity 1 and severity 2 images, alongside normal images."""
        path = Path(path)
        fname = path.stem
        if "normal" in fname:
            return True
        else:
            if "severity" not in fname:
                return False
            else:
                severitylevel = int(fname.split("_")[-1][-1])
                return severitylevel <= 2

    metricsDir = Path(assetsDir) / f"{"checkpoint" if checkpoint else "final"}"
    (saveDir := Path(assetsDir)/"cohorts").mkdir(exist_ok=True)
    metricsFilePrefix = f"{split}_{"checkpoint" if checkpoint else "final"}_ordered_" # suffix: filepaths.pt, labels.pt, logits.pt

    allData = {}
    severityQuantiles = []
    MINRES = 206
    MAXRES = 4280
    """
    severityQuantiles: list of dicts for each quantile.
    each quantile dict: {low (inclusive): ..., high: ...}
    """

    # Load the filepaths, labels, and logits, populating allData.
    with open(metricsDir / f"{metricsFilePrefix}filePaths.pt", "rb") as f:
        allData["filePaths"] = np.array(pkl.load(f), dtype=object)
    allData["labels"] = torch.load(f"{metricsDir}/{metricsFilePrefix}labels.pt", map_location="cpu")
    allData["logits"] = torch.load(f"{metricsDir}/{metricsFilePrefix}logits.pt", map_location="cpu")


    print(f"Preparing data for resolution quantile inspection:"
          f"\nLabels: found {allData["labels"].size()}"
          f"\n Logits: found {allData["logits"].size()}")
    assert len(allData["labels"]) == len(allData["logits"])  # consistent #examples

    # Convert all low res images into high-res (to extract original resolution)
    for i in range(len(allData["filePaths"])):
        allData["filePaths"][i] = allData["filePaths"][i].replace("low", "high")

    # Logic to restrict severity
    if restrictSeverity:
        severityMask = np.vectorize(severityFilter)(allData["filePaths"])
        print(f"Restricting Severity: Found {np.sum(severityMask)} images with severity 1, 2, along with normal images, out of {len(allData["labels"])} images.")
        allData["filePaths"] = allData["filePaths"][severityMask]
        allData["labels"] = allData["labels"][severityMask]
        allData["logits"] = allData["logits"][severityMask]

    def getRes(path):
        return Image.open(path).size[0]

    # Open and read the resolutions of all the images
    with ThreadPoolExecutor(max_workers=16) as executor:
        results = tqdm(executor.map(getRes, allData["filePaths"]), unit='images', desc='reading image resolutions', total=len(allData["filePaths"]))
    results = list(results)
    allData["res"] = np.array(results)

    # Determine quantiles (low and high) and write them to the dictionary
    quantiles = sorted(quantiles)
    for i in range(len(quantiles)):
        if i == 0:
            # First quantile
            severityQuantiles.append({"low": MINRES, "high": quantiles[0]})
        else:
            severityQuantiles.append({"low": quantiles[i - 1], "high": quantiles[i]})
    # Last quantile up to maxRes. Since all quantiles are inclusive of their lower bound only, need to increase MAXRES by epsilon to ensure the highest res image is covered.
    severityQuantiles.append({"low": quantiles[-1], "high": MAXRES + 1}) # epsilon = 1

    # Now, severity quantiles has dicts containing "low" and "high". For each quantile, obtain the logits,
    AUCMetric = torchmetrics.classification.MulticlassAUROC(num_classes=allData["logits"].size()[-1], average=None)
    F1Metric = torchmetrics.classification.F1Score(task="multiclass", num_classes=allData["logits"].size()[-1], average=None)

    writeFile = ""

    for thisQuantileDict in severityQuantiles:
        low = thisQuantileDict["low"]
        high = thisQuantileDict["high"]

        mask = (allData["res"] >= low) & (allData["res"] < high)

        thisQuantileLogits = allData["logits"][mask]
        thisQuantileGT = allData["labels"][mask]
        thisQuantileAUC = AUCMetric(thisQuantileLogits, thisQuantileGT)
        thisQuantileF1 = F1Metric(thisQuantileLogits, thisQuantileGT)
        AUCMetric.reset()
        F1Metric.reset()

        print(f"RESOLUTION LOW: {low} | RESOLUTION HIGH: {high} | AUC: {thisQuantileAUC.mean()} | F1: {thisQuantileF1.mean()} | Number of images: {len(allData["logits"][mask])}")
        writeFile += ("\n" + f"RESOLUTION LOW: {low} | RESOLUTION HIGH: {high} | AUC: {thisQuantileAUC.mean()} | F1: {thisQuantileF1.mean()} | Number of images: {len(allData["logits"][mask])}")

    writeFile += (f"\nSUMMARY: Resolution Quantile Analysis"
                  f"\nSplit: {split}"
                  f"\nNumber of Images: {len(allData["filePaths"])}"
                  f"\nSeverity Restricted: {restrictSeverity}"
                  f"\nCohort minimum resolution: {np.min(allData["res"])}"
                  f"\nCohort maximum resolution: {np.max(allData["res"])}")

    with open(f"{assetsDir}/cohorts/{logFilePrefix}_{split}_resolutionQuantiles.txt", "w") as f:
        f.write(writeFile)

# analyzeResolutionQuantiles("/home/hayagjey/Desktop/INR_CFPs/INR_main/baselineDownsampled_classifier_assets", [1000, 1500, 2000, 2500, 3000, 3500], "test", True, True, "RestrictedSeverities_checkpoint")
#



