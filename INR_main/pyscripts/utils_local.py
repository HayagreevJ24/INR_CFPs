# Helper Utilities that are meant to be run locally (NOT on the cluster).

import matplotlib.pyplot as plt
import pickle as pkl
import os
import numpy as np
import torch
from cpuinfo import cpuinfo
from PIL import Image
import cv2
import torchvision
from safetensors import numpy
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
    if verbose:
        print("Configuring hardware acceleration...please wait.")
        if deviceUnavailFail:
             print(f"\n\nThe script will exit if the chosen hardware acceleration device ({device}) is not available. If you do not want this behaviour, please set \'deviceUnavailFail\' to False.")
        else:
            print(f"The script will default to CPU if you chosen device ({device}) is not available. Please do not execute this in shell from a throttled login node.")
    match device:
        case 'cuda':
            if torch.cuda.is_available():
                print(f"Using GPU: {torch.cuda.get_device_name(device)}")
            else:
                if deviceUnavailFail:
                    print("Error: GPU is not available. Exiting...")
                    exit(1)
                else:
                    device = 'cpu'
                    print(f"Using CPU: {cpuinfo.get_cpu_info()['brand_raw']}")
        case 'mps':
            if torch.mps.is_available():
                print(f"Using MPS.")
            else:
                if deviceUnavailFail:
                    print("Error: GPU is not available. Exiting...")
                    exit(1)
                else:
                    device = torch.device('cpu')
                    print(f"Using CPU: {cpuinfo.get_cpu_info()['brand_raw']}")
        case 'cpu':
            print(f"Using CPU: {cpuinfo.get_cpu_info()['brand_raw']}")
        case _:
            print("Invalid device name. Possible choices are \'cuda\', \'mps\' and \'cpu\'.")
            exit(1)
    return device

def getFilePath(dataset, visualizer=None, stage=None, purpose=None, splitType=None, DBsub=None, nodeType="local") -> str: 
    # Abstracts away the directory structure logic from the main program. This function is called with the appropriate parameters, and it returns the relevant path.
    # REQUIRES: VALID PARAMETER OPTIONS. THIS FUNCTION DOES NOT VALIDATE THEM, AND INVALID PARAMETERS WILL CAUSE EXCEPTIONS IN THE SCRIPT.
    """
    dataset: high or low (resolution)
    visualizer: whether the model is running full-fledged experiments (false) or sample demonstrations (true)
    stage: either baseline, classifier, or INR
    purpose: can be one of
        1. root - root path to the data
        2. DB - path to the INR models with the appropriate configuration
        3. metrics - path to the assets with the appropriate configuration
        4. hyperparams - path to the hyperparam optimization directory
        ... more options will be added and control flows configured as the need arises in the program. 
    """

    # Assign root path depending on node type
    if nodeType == "local":
        masterPath = os.path.join(os.path.dirname(__file__), '..', '..', "INR_storage")
    elif nodeType == "gl":
        masterPath = "/nfs/turbo/umms-wilms1/INR_CFPs/INR_storage"
    else:
        raise ValueError(f"Invalid argument for nodeType. Expected one of \"local\" or \"gl\", instead got {nodeType}.")


    # TODO: The directory structure is enforced by DatasetDB, getFilePath can be cleaned up.
    if visualizer:
        # NOTE: Visualizers are one-time, and it is expected that the user moves any demonstrations he/she wants to save outside the two folders below. 
        # The folders will be overwritten as new experiments are run. 
        if stage.lower() == "classifier":
            return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', "sample_visualizer", "classifier")
        elif stage.lower() == "inr": 
            return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', "sample_visualizer", "INR")
        elif stage.lower() == "baseline":
            return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', "sample_visualizer", "baseline")

    match purpose:
        case "root": 
            # This returns the path to the top-level folder of the dataset containing all the train, test, and val subfolders. 
            if dataset.lower() == "high":
                return os.path.join(masterPath, "high_res_data")
            elif dataset.lower() == "low":
                return os.path.join(masterPath, "low_res_data")
        case "DB":
            # Returns the database (and related model and rec subdirectories, by means of positional arguments)
            if stage.lower() == "inr":
                baseDbDir = os.path.join(masterPath, f"{dataset.lower()}_res_INR_db")
                if  DBsub == None:
                    # The user only wants the base DB directory with the arrays, not the models or recs subdirectories.
                    return baseDbDir
                else:
                    # DBsub contains whether they want the model path or the (rec)construction path, splitType has the train/test/val split.
                    return os.path.join(baseDbDir, f"{splitType}_INR_{DBsub}")
            if stage.lower() == "baseline":
                baseDbDir = os.path.join(masterPath, "INR_storage", "baseline_db")
                return baseDbDir
                # Database only exists for INR and baseline which store pickle files to the same images (but high and low respectively), not for the classifier or baselines. 
                # In the INR file, it is called DBDir/modelDir/recDir depending on DBsub. In the classifier script, the models folder is named DBDir. 
        case "metrics":
            # Returns the directory to store the metrics of the given dataset and stage. 
            if stage.lower() == "classifier":
                return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', f"{dataset.lower()}_res_assets", "classifier_assets")
            elif stage.lower() == "inr":
                return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', f"{dataset.lower()}_res_assets", "INR_assets")
            elif stage.lower() == "baseline":
                return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', "baseline_classifier_assets")
        case "hyperparams":
            # This returns the path to the hyperparameter optimization assets folder, with the results of hyperparameter testing and images.
            return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', f"{dataset.lower()}_res_assets", "hyperparameter_optim_assets")
        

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

def LRfunction(H:int, W:int, N:int, model='singularity'):
    """
    Returns the learning rate for the fixed epoch sampling model, with N determined as 30% of the largest image's resolution.
    Params:
    1. Height and Width of the image
    2. Function model
    Two models have been provided for use. The inverse-power law  (not recommended) and the singularity model. 
    The singularity model is more appropriate because the LR continues to decrease sharply with increasing
    coverage even past case 1(b) for M < N tested in concluded experiments.
    This suggests that gradient variance explodes to infinity, requiring LR to steeply decrease. 
    A singularity model is appropriate for this kind of behaviour. 
    """
    # DO NOT CHANGE
    # IPL MODEL
    δ = 8.246171137e-3
    ε = -1.024799744
    # SINGULARITY MODEL
    α = 0.0352614532
    γ = 0.7101511214
    ρmax = 1.0327318728
    # LOG MODEL for very low res images (subsumed in singularity) where batch size needs to switch and LR returned is higher than what gives Max PSNR out of considerations of sharpness.
    a = 2.081836676342898
    # Calculation of coverage for both rho = 1 and rho < 1
    ρ = min(H * W, N)/(H * W)
    match model:
        case "ipl": return δ * (ρ ** ε)
        case "singularity": 
            # As long as we're working with 512 * 512 batches, the singularity model does not need to be modified.
            if (H * W) > 512**2:
                return  α * (ρmax - ρ)**(γ)
            else:
                # refer to cases 2(b) and 2(c) -- batch size is being stepped down to 128 ** 2, changing dynamics.
                # There are only 2 classes, when res = 512^2 and 224^2
                if H == 512 and W == 512:
                    return 2.55625e-4
                else:
                    # This flow is only supposed to deal with 224^2, but in case we missed some intermediates, an underestimate of the learning rate is better than an overestimate provided by the singularity model
                    return 7.5e-6
        case _: raise ValueError("Please ensure that the model is either inverse power law (ipl) or singularity.")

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



