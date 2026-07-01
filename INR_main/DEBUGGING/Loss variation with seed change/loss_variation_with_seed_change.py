# Debugging step 2: Kernel seed change and initial (untrained) loss study

# Imports
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..', "pyscripts")))
import pickle
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")    # Headless Anti-Grain Rendering to save high-quality pixel data to buffer, HPC does not have GUI backend.
import matplotlib.pyplot as plt
import seaborn as sns
from model_architectures import FCClassifier, Encoder
import cpuinfo
import numpy as np

# Configure matplotlib settings
plt.gray()

# PyTorch Main Libraries
import torch
import torch.nn, torch.optim
from torch.utils.data import DataLoader, Dataset
#------------------------------------------------------------------------------------------------------------
# Set PyTorch Device for Hardware Acceleration - This has been planned out with redundancy on the HPC cluster.
device = 'cuda'                 # 'cpu', 'cuda', 'xla', or 'mps'.
deviceUnavailFail = False
if deviceUnavailFail:
    print(f"\n\nThe script will exit if the chosen hardware acceleration device ({device}) is not available. If you do not want this behaviour, please set \'deviceUnavailFail\' to False.")
else:
    print(f"The script will default to CPU if you chosen device ({device}) is not available. Please do not execute this in shell from the login node.")
print("Setting device...")
match device:
    case 'cuda':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"Using GPU: {torch.cuda.get_device_name(device)}")
        else:
            if deviceUnavailFail:
                print("Error: GPU is not available. Exiting...")
                exit(1)
            else:
                device = torch.device('cpu')
                print(f"Using CPU: {cpuinfo.get_cpu_info()['brand_raw']}")
    case 'mps':
        if torch.mps.is_available():
            device = torch.device('mps')
            print(f"Using MPS.")
        else:
            if deviceUnavailFail:
                print("Error: GPU is not available. Exiting...")
                exit(1)
            else:
                torch.device('cpu')
                print(f"Using CPU: {cpuinfo.get_cpu_info()['brand_raw']}")
    case 'cpu':
        torch.device('cpu')
        print(f"Using CPU: {cpuinfo.get_cpu_info()['brand_raw']}")
    case _:
        print("Invalid device name. Possible choices are \'cuda\', \'mps\' and \'cpu\'.")
        exit(1)
#------------------------------------------------------------------------------------------------------------
# STEP 1: Hyperparameters
numClasses = 6
INRDims = 256
batchSize = 16
EncoderHiddenDims = [256, 512, 1024]
EmbeddingDims = 512
ClassifierHiddenDims = [EmbeddingDims, 256, 128]
weights = torch.tensor([15845/(427 * 6), 15845/(341 * 6), 15845/(8578 * 6), 15845/(3223 * 6), 15845/(314 * 6), 15845/(2962 * 6)], dtype=torch.float32).to(device)
criterion = torch.nn.CrossEntropyLoss(weight=weights)
unweightedCriterion = torch.nn.CrossEntropyLoss()  
#------------------------------------------------------------------------------------------------------------
# STEP 2: Helper function to load data
class EncClassDataset(Dataset):
    def __init__(self, xTensor, yTensor, transform=None):
        self.xTensor = xTensor    # x is already a tensor: model state dict
        self.yTensor = yTensor 
        self.transform = transform

    def __len__(self):
        return len(self.xTensor)

    def __getitem__(self, index):
        thisX = self.xTensor[index]
        thisY = self.yTensor[index]
        return thisX, thisY
def processDatasetEncClass(mode:str) -> DataLoader:
    # 2(a) Set appropriate directories depending on mode/visualizer.
    # 2(b) Load output labels (y) for dataset                    
    os.chdir("/nfs/turbo/umms-wilms1/eye_data/low_res_INR_db")    # in normal mode, the pickle binaries are in the main turbo low_res_INR_db directory.
    with open(f"{mode}arrSave.pkl", "rb") as f:
        pathsAndLabels = pickle.load(f)
    if len(pathsAndLabels[0][1]) != numClasses:
        print("\033[Number of classes is inconsistent.\033[0m")
        exit(1)
    else:
        y = [torch.argmax(torch.tensor(label), dim=0).item() for _, label in pathsAndLabels]
        y = torch.tensor(y, dtype=torch.int64) 

    # 2(c) Load INR States (x): Corresponding order as index of y array. eg: y[k] corresponds to the label for the model "{k}_model.pth"
    os.chdir(f"/nfs/turbo/umms-wilms1/eye_data/low_res_INR_db/{mode}_INR_models")
    allModels = os.listdir(os.getcwd())
    allModels = list(filter(lambda f: f.endswith(".pth"), allModels))    # Remove hidden files, and in the case of isVisualizer, the other components Sample INR Demos will be removed which are not state dictionaries.
    xFilePaths = sorted(
        allModels,
        key=lambda x: int(x.split('_')[0])  # extract number before '_'
    )

    # 2(d) Produce Matrix Embedding (INR Tensor) from
    x = []
    for thisModel in xFilePaths:
        state_dict = torch.load(thisModel, map_location=device)
        # Collect all linear layers
        linear_layer_names = []
        for name in state_dict:
            if "linear" in name:
                layer_name = name.rsplit(".", 1)[0]
                linear_layer_names.append(layer_name)
        linear_layer_names = sorted(set(linear_layer_names))

        if len(linear_layer_names) > 2:
            hidden_layer_names = linear_layer_names[1:]
        else:
            hidden_layer_names = linear_layer_names

        layer_matrices = []
        for lname in hidden_layer_names:
            W = state_dict[f"{lname}.weight"].float()  # shape: [d, d]
            b = state_dict[f"{lname}.bias"].float().unsqueeze(0)  # shape: [1, d]
            M = torch.cat([W, b], dim=0)  # [d+1, d]
            layer_matrices.append(M)

        # Stack to form [L-1, d+1, d]
        inr_tensor = torch.stack(layer_matrices, dim=0)
        x.append(inr_tensor)

    nums = [int(f.split('_')[0]) for f in xFilePaths] # Check which models are missing
    valid = torch.tensor(sorted(set(range(len(y))) & set(nums)), dtype=torch.long)
    y = y[valid] # Keep only valid indices
    
    dataset = EncClassDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=batchSize, shuffle=True)
    return dataloader
#------------------------------------------------------------------------------------------------------------
# STEP 3: Core debugging logic - kernel change, model setup, and loss initialization
def debugLossRandomness() -> tuple:
    seedValues = np.arange(0, 100, 1)
    trainLossWeighted = np.zeros(len(seedValues))
    trainLossUnweighted = np.zeros(len(seedValues))
    valLossWeighted = np.zeros(len(seedValues))
    valLossUnweighted = np.zeros(len(seedValues))

    trainDataLoader = processDatasetEncClass("train")
    valDataLoader = processDatasetEncClass("val")
    for i, thisSeed in enumerate(seedValues):
        torch.manual_seed(thisSeed)
        torch.cuda.manual_seed(thisSeed)
        np.random.seed(thisSeed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        encoder = Encoder(inputDim=INRDims, hiddenDims=EncoderHiddenDims, outputDim=EmbeddingDims).to(device)
        classifier = FCClassifier(hiddenDims=ClassifierHiddenDims, numClasses=numClasses).to(device) 
        encoder.eval()
        classifier.eval()
        # Compute weighted and unweighted training loss
        for XTrain, YTrain in trainDataLoader:
            XTrain = XTrain.to(device)
            B, L, D1, D2 = XTrain.shape
            XTrain = XTrain.view(B, L * D1, D2)
            with torch.no_grad(): 
                YHatTrain = classifier(encoder(XTrain))
            YTrain = YTrain.to(device)
            trainLossWeighted[i] += criterion(YHatTrain, YTrain)
            trainLossUnweighted[i] += unweightedCriterion(YHatTrain, YTrain)
        for XVal, YVal in valDataLoader: 
            XVal = XVal.to(device)
            B, L, D1, D2 = XVal.shape
            XVal = XVal.view(B, L * D1, D2)
            with torch.no_grad():
                YHatVal = classifier(encoder(XVal))
            YVal = YVal.to(device)
            valLossWeighted[i] += criterion(YHatVal, YVal)
            valLossUnweighted[i] += unweightedCriterion(YHatVal, YVal)
        trainLossUnweighted /= len(trainDataLoader)
        trainLossWeighted /= len(trainDataLoader)
        valLossUnweighted /= len(valDataLoader)
        valLossWeighted /= len(valDataLoader)

    return seedValues, trainLossWeighted, trainLossUnweighted, valLossWeighted, valLossUnweighted
#------------------------------------------------------------------------------------------------------------
# STEP 4: Main function, which includes plotting of the kernel data
def main():
    # Run the debugger function
    seedValues, trainLossWeighted, trainLossUnweighted, valLossWeighted, valLossUnweighted = debugLossRandomness()
    # Plot the output and save it
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5))
    axes[0].scatter(seedValues, trainLossWeighted, marker='x', color="blue", label="Weighted Training Loss")
    axes[0].scatter(seedValues, trainLossUnweighted, marker='x', color="red", label="Unweighted Training Loss")
    axes[0].set_title("Training Set Loss vs. Seed Value")
    axes[0].set_xlabel("Seed Value")
    axes[0].set_ylabel("Loss")
    axes[0].legend(loc='best')
    axes[0].grid(True)
    axes[1].plot(seedValues, valLossWeighted, color="purple", label="Weighted Validation Loss")
    axes[1].plot(seedValues, valLossUnweighted, color="green", label="Unweighted Validation Loss")
    axes[1].set_title("Validation Set Loss vs. Seed Value")
    axes[1].set_xlabel("Seed Value")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc='best')
    axes[1].grid(True)
    os.chdir(os.path.abspath(os.path.dirname(__file__)))
    plt.savefig("SeedLoss.png", dpi=300, bbox_inches='tight')
    with open("SeedLoss.txt", "a") as f:
        f.write("SEED                   | Train Loss Weighted   | Train Loss Unweighted | Val Loss Weighted    | Val Loss Unweighted   |")
        for thisSeed, TTLW, TTLUW, TVLW, TVLUW in zip(seedValues, trainLossWeighted, trainLossUnweighted, valLossWeighted, valLossUnweighted):
            f.write(f"{thisSeed}       | {TTLW}       | {TTLUW}      | {TVLW}      | {TVLUW}        |\n")       
main()