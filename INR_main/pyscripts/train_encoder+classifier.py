# Stage 3: Multi-Class Classifier

"""
This file implements the class INR for implementing stage 3 of the INR UROP Project.
This file also implements baseline classifier architecutres, because much of the code here is reusable.
"""

# Auxiliary Imports
import os
import pickle

import numpy.random
from networkx.algorithms.shortest_paths import weighted
from sympy import true
from tqdm import tqdm
import matplotlib


from model_architectures import ProbeClassifier

matplotlib.use("Agg")    # Headless Anti-Grain Rendering to save high-quality pixel data to buffer, HPC does not have GUI backend.
import matplotlib.pyplot as plt
import seaborn as sns
from model_architectures import FCClassifier, Encoder, DeepSetEncoder
import utils_local
import numpy as np
from datetime import datetime
from PIL import Image
import copy 

# Configure matplotlib settings
plt.gray()

# PyTorch Main Libraries
import torch
import torch.nn, torch.optim
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset
# For retFound fine-tuning
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR

# For RetFound
import timm
from huggingface_hub import hf_hub_download
from huggingface_hub import login 


#-------------------------------------------------------------------
# Set PyTorch Device for Hardware Acceleration
# Set PyTorch Device for Hardware Acceleration - This has been planned out with redundancy on the HPC cluster.
device = 'cuda'                 # 'cpu', 'cuda', 'xla', or 'mps'.
deviceUnavailFail = False
device = utils_local.setDevice(device, deviceUnavailFail)
torch.device(device)

# STEP 1: Data Loading and Hyperparameters
DATASETTYPE = "high"
baselines = False
checkpoint = True
baselineType = "retFound"
numClasses = 2
# classNames = ["AMD", "Diabetic Retinopathy", "Glaucoma", "Cataracts", "Myopia", "Normal"]
# For binary classifier ablation study
classNames = ["Cataracts", "Not Cataracts"]
# Hyperparameters

if not baselines:
    # Set global variables with hyperparameters
    batchSize = 32
    epochs = 500
    # TODO: Learning rate scheduling + focal tuning parameter to learn hard to classify examples
    # Possible explanation: took a massive step, attention saturated and is outputting collapsed probability for all images.
    lr = 1e-5
    weightDecay = 1e-3
else:
    match baselineType:
            case "efficientNet_b0":
                batchSize = 32
                epochs = 27
                lr = 1e-5
                weightDecay = 1e-5
            case "retFound":
                # Exactly the same as the hyperparameters used by Zhou et al. in the original RetFound paper
                batchSize = 16
                epochs = 50
                lr = 5e-4
                weightDecay = 1e-4


# Hyperparameters for encoder + classifier suite alone
type = "SIREN_weighted"
INRnumberOfNeurons = 512
INRnumHidden = 4
branchedPath = [512]
intermEmbedDim = 512
fusedPath = [512, 512]
embedDims = 512
ClassifierHiddenDims = [embedDims, 256, 128]

numpy.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)

isVisualizer = False
if isVisualizer:
    print("Warning! You have enabled visualizer mode, which will not alter any of the original metrics or models in /Assets. It will instead save all files to /Assets (Sample). \033[91mThe data is loaded from \"Sample INR Demos\". Please make sure that the INR is first run in visualizer mode.\033[0m")
# Input x: The INR Models; Output y: Predictions
# Inputs are stored in the "train_INR_models", "test_INR_models", and "val_INR_models" folder, according to the mode.
# Outputs of the form (path, label) are stored in trainarrSave_ALLIMAGES_low.pkl, testarrSave_ALLIMAGES_Low.pkl, and valarrSave_ALLIMAGES_low.pkl, according to the mode.
#-------------------------------------------------------------------
# Implement Data loading for memory optimization
class EncClassDataset(Dataset):
    def __init__(self, xTensor:torch.Tensor, yTensor:torch.Tensor, imagePaths:list[str], INRimageKey:list[int], transform=None):
        self.xTensor = xTensor    # x is already a tensor: model state dict
        self.yTensor = yTensor 
        self.imagePaths = imagePaths
        self.INRimageKey = INRimageKey
        self.transform = transform

    def __len__(self):
        return len(self.xTensor)

    def __getitem__(self, index):
        thisX = self.xTensor[index]
        thisY = self.yTensor[index]
        thisPath = self.imagePaths[index]
        thisImageKey = self.INRimageKey[index]
        return thisX, thisY, thisPath, thisImageKey
# Baseline Classifier Dataset
baselineTransform = transforms.Compose([
                    transforms.Lambda(lambda path: Image.open(path).convert('RGB')),
                    transforms.ToTensor(),
                    transforms.Resize((224, 224))
                ])
class BaselineDataset(Dataset):
    """
    Returns the cropped, downscaled, 224 x 224 image, along with the label, the path to the image, and the corresponding INR image key.
    This is used exclusively to train the baseline classifiers directly in image space.
    Unlike the INR EncClassDataset, this Dataset classes only accepts the pickle db and not the raw image tensors to allow for lazy loading. 
    """
    def __init__(self, pklDB:str):
        # Process the pickle file
        with open(pklDB, "rb") as f:
            self.pathsAndLabels = pickle.load(f)
        # Separate the paths and labels into two separate files
        self.imagePaths = list(thisTuple[0] for thisTuple in self.pathsAndLabels)
        y = [torch.argmax(torch.tensor(label), dim=0).item() for _, label in self.pathsAndLabels]
        self.yTensor = torch.tensor(y, dtype=torch.int64) # yTensor has integers from 0 to numClasses
        self.INRimageKey = [i for i in range(len(self.pathsAndLabels))] # key is the index of the INR in the pkl db

    def __len__(self):
        # Number of elements in the dataset
        return len(self.pathsAndLabels) 
    
    def __getitem__(self, index):
        # Step 1: Load the image into memory after cropping and resizing
        thisX = baselineTransform(self.imagePaths[index]) # (3, 224, 224)
        thisY = self.yTensor[index]
        thisPath = self.imagePaths[index]
        thisImageKey = self.INRimageKey[index]
        return thisX, thisY, thisPath, thisImageKey
    # Dataset complete
#------------------------------------------------------------------------------------------------------------
# STEP 1: Create a helper function which, for either train, test, or val:
# 1. Sets appropriate directories
# 2. Loads the Data in raw form from the pickle binaries (file path, label)
# 3. Accesses the Tensors and stacks them.
# 4. Returns the dataloader based on EncDataset for x, y, with lazy loading and shuffling enabled.
def processDatasetEncClass(mode:str, isVisualizer:bool, specialPermute:None|list["str"]=None) -> tuple[DataLoader, str]:
    # 1(a) Set appropriate directories depending on mode/visualizer.
    if isVisualizer:
        DBDir = utils_local.getFilePath(DATASETTYPE, visualizer=True, stage="INR", purpose="DB")
        if baselines:
            assetsDir = utils_local.getFilePath(DATASETTYPE, visualizer=True, stage="baseline", purpose="metrics")
            pickleDir = DBDir = assetsDir
        else:
            assetsDir = utils_local.getFilePath(DATASETTYPE, visualizer=True, stage="classifier", purpose="metrics")
    else:
        if mode in ["train", "test", "val"]:
            DBDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="DB", splitType=mode, DBsub="models")
            if baselines:
                assetsDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="baseline", purpose="metrics")
                pickleDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="baseline", purpose="DB")
            else:
                pickleDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="INR", purpose="DB")
                assetsDir = utils_local.getFilePath(DATASETTYPE, visualizer=False, stage="classifier", purpose="metrics")
        else:
            print(f"Invalid mode: {mode}, please try again.")

    # 1(b) Load output labels (y) for dataset
    if isVisualizer:
        os.chdir(DBDir)                                               # in visualizer mode, the pickle binaries are saved with the rec/models in INR_db_visualizer (which is DBDir)
    else:
        os.chdir(pickleDir)    # in normal mode, the pickle binaries are in the main turbo low_res_INR_db directory.
    with open(f"{mode}arrSave.pkl", "rb") as f:
        pathsAndLabels = pickle.load(f)
    if len(pathsAndLabels[0][1]) != numClasses:
        print("\033[Number of classes is inconsistent.\033[0m")
        exit(1)
    elif baselines:
        # For the baseline dataloader, we just need to pass in the pickle file after the number of classes check. The dataset handles loading, cropping, etc., for us.
        dataset = BaselineDataset(os.path.join(pickleDir, f"{mode}arrSave.pkl"))
        dataloader = DataLoader(dataset, batch_size=batchSize, num_workers=8, prefetch_factor=2, pin_memory=True, shuffle=True)
        return dataloader, assetsDir
    else:
        y = [torch.argmax(torch.tensor(label), dim=0).item() for _, label in pathsAndLabels]
        y = torch.tensor(y, dtype=torch.int64) 
        filePaths = np.array([thisPath for thisPath, _ in pathsAndLabels]) # Also return the file path, because we need to investigate exact misclassified images.
        if specialPermute is not None:
            # To account for swapped order of labels if evaluating on a pre-trained model
            # This model has order ["AMD"::0, "Cataracts", "Diabetic Retinopathy", "Glaucoma", "Myopia", "Normal"::5]
            remap = lambda reloadOrder, pickleOrder: [reloadOrder.index(i) for i in pickleOrder]
            map = remap(specialPermute, classNames)
            y = torch.tensor([map[c.item()] for c in y], dtype=torch.int64)

    # 1(c) Load INR States (x): Corresponding order as index of y array. eg: y[k] corresponds to the label for the model "{k}_model.pth"
    os.chdir(DBDir)
    allModels = os.listdir(os.getcwd())
    allModels = list(filter(lambda f: f.endswith(".pth"), allModels))    # Remove hidden files, and in the case of isVisualizer, the other components Sample INR Demos will be removed which are not state dictionaries.
    xFilePaths = sorted(
        allModels,
        key=lambda x: int(x.split('_')[0])  # extract number before '_'
    )

    # 1(d) Produce Matrix Embedding (INR Tensor) from
    x = []
    for thisModel in xFilePaths:
        state_dict = torch.load(thisModel, map_location=device)
        # state_dict = utils_local.canonicalizeWeights(state_dict)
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
            b = state_dict[f"{lname}.bias"].float().unsqueeze(1)  # shape: [d,1]
            M = torch.cat([W, b], dim=1)  # [d, d+1] 
            layer_matrices.append(M)

        # Stack to form [L, d, d+1]
        inr_tensor = torch.stack(layer_matrices, dim=0)
        x.append(inr_tensor)

    nums = [int(f.split('_')[0]) for f in xFilePaths] # Check which models are missing
    valid = torch.tensor(sorted(set(range(len(y))) & set(nums)), dtype=torch.long)
    y = y[valid] # Keep only valid indices
    filePaths = list(filePaths[valid])
    
    dataset = EncClassDataset(x, y, filePaths, valid)
    dataloader = DataLoader(dataset, batch_size=batchSize, shuffle=True)
    return dataloader, assetsDir

#------------------------------------------------------------------------------------------------------------

# STEP 2: Model Setup
# Cross Entropy focal loss to downweight easily classified examples
class CrossEntropyFocalLoss(nn.Module):
    """
    Weighted, tuned focal loss for multi-class classification problems. 
    params:
    alpha: tensor of size (c, ) where c is the number of classes, representing class weightings.
    gamma: tuning parameter, float
    c: number of classes
    """
    def __init__(self, alpha: torch.Tensor, gammaMin: float, gammaMax: float, c:int, reduction:str='mean'):
        assert alpha.shape[0] == c # Representation invariant
        super(CrossEntropyFocalLoss, self).__init__()
        self.alpha = alpha.to(device)
        self.gammaMin = gammaMin
        self.gammaMax = gammaMax
        self.classes = c
        self.reduction = reduction
        self.baseCriterion = torch.nn.CrossEntropyLoss(reduction='none')
    
    def forward(self, logits: torch.Tensor, gt: torch.Tensor, epoch: int):
        # This wrapper expects gt as a tensor of long64 labels, NOT one-hot encoded.
        # logits: (B, classes) gt: (B, )
        # Compute the non-reduced cross entropy loss
        nonReduced = self.baseCriterion(logits, gt) # shape (B, ) containing -log(p_t) for the ground truth class of each image
        p_t = torch.exp(-nonReduced) # (B, ) logit for the ground truth class
        # FIX 2 to Focal Loss: lets the attention mechanism warm up first, and then see edge cases later through linear scheduling of focusing parameter.
        thisEpochGamma = self.gammaMin + ((self.gammaMax - self.gammaMin)/epochs * epoch)
        focalWeights = (1 - p_t) ** thisEpochGamma
        alphaWeights = self.alpha[gt]
        focalLoss = alphaWeights * focalWeights * nonReduced
        # shape (B, )
        # each example is weighted by alpha_class * (1 - probability of ground truth)^gamma, p_gt = exp(- crossentropyloss)
        if self.reduction == 'mean':
            # For reduction = mean, don't divide by the batch size. Divide by the sum of class weights for each image's gt label.
            return focalLoss.sum() / alphaWeights.sum()
        elif self.reduction == 'sum':
            return focalLoss.sum()
        else:
            return focalLoss

if baselines:
    if baselineType == "efficientNet_b0":
        baselineModel = models.efficientnet_b0(weights="DEFAULT")
        for weight in baselineModel.parameters():
            weight.requires_grad = False
        # Unfreeze the top layers
        for name, weight in baselineModel.named_parameters():
            if "features.7" in name or "features.8" in name:
                weight.requires_grad = True
        # Set num_classes to what we need 
        baselineModel.classifier[1] = nn.Linear(baselineModel.classifier[1].in_features, numClasses)
        # Define and unfreeze layers in model here
        baselineModel = baselineModel.to(device)
        optimizer = torch.optim.AdamW(list(baselineModel.parameters()), lr=lr, weight_decay=weightDecay)
    elif baselineType == "retFound":
        login(token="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") # hf access token
        print("Downloading/Loading RETFound weights from HuggingFace...")
        # 2. Automatically download the weights from the official repository
        retfound_weights_path = hf_hub_download(
            repo_id="YukunZhou/RETFound_mae_natureCFP", 
            filename="RETFound_mae_natureCFP.pth"
        )
        
        # 3. Load the weights into the timm model
        checkpoint = torch.load(retfound_weights_path, map_location=device, weights_only=False)
        if 'model' in checkpoint:
            checkpoint = checkpoint['model']
        baselineModel = timm.create_model('vit_large_patch16_224', pretrained=False, num_classes=numClasses)
        baselineModel.load_state_dict(checkpoint, strict=False)
        print("Successfully loaded RETFound Foundation Weights!")

        # LINEAR PROBE: Freeze the entire ViT backbone
        for param in baselineModel.parameters():
            param.requires_grad = False

        # 5. Unfreeze ONLY the new classification head
        for param in baselineModel.head.parameters():
            param.requires_grad = True

        baselineModel = baselineModel.to(device)
        # Optimizer operates according to custom lambda for retFound
        optimizer = torch.optim.AdamW(baselineModel.head.parameters(), lr=lr, weight_decay=weightDecay)
        scheduler = LambdaLR(optimizer, utils_local.retFoundLRLambda)
else:
    encoder = DeepSetEncoder(INRnumberOfNeurons, INRnumHidden, branchedPath, intermEmbedDim, fusedPath, embedDims, pool="Attention", bias=True, batchNorm=True).to(device)
    # encoder = Encoder(inputDim=INRDims, hiddenDims=EncoderHiddenDims, outputDim=EmbeddingDims).to(device)
    # classifier = FCClassifier(hiddenDims=ClassifierHiddenDims, numClasses=numClasses).to(device)    # Modify Output Logits Param if needed. USED
    classifier = ProbeClassifier(hiddenDims=[embedDims, 256, 128], numClasses=numClasses).to(device)
    # CLASS ORDER: AMD, DR, GLAUCOMA, CATARACTS, MYOPIA, NORMAL 
    optimizer = torch.optim.Adam(list(classifier.parameters()) + list(encoder.parameters()), lr=lr, weight_decay=weightDecay)

# criterion = torch.nn.CrossEntropyLoss() # A weighted loss is not required any more, because the dataset is balanced. Use unweighted loss.
weights = torch.tensor([2430/(2 * 339), 2430/(2 * 2091)])
# TODO: Change the weight tensor for the focal loss when working with different classifier configurations
# AMD against all: torch.tensor([2430/(2 * 427), 2430/(2 * 2003)])
# DR, Glaucoma, or Normal against all: torch.tensor([2430/(2 * 450), 2430/(2 * 1980)])
# Cataracts against all: torch.tensor([2430/(2 * 339), 2430/(2 * 2091)])
# Myopia against all: torch.tensor([2430/(2 * 314), 2430/(3 * 2116)])
# Softmax multiclass: torch.tensor([2430/(6 * 427), 2430/(6 * 450), 2430/(6 * 450), 2430/(6 * 339), 2430/(6 * 314), 2430/(6 * 450)])
criterion = CrossEntropyFocalLoss(weights, 0, 0, numClasses)
#---------------------------------------------------------------------------------------------------------------------------------------
# STEP 3: TRAINING LOOP
def train(trainDataLoader:DataLoader, assetsDir, evaluateVal=False, valDataLoader=None, plotLossEMAS=False, smoothing=1.00) -> tuple[FCClassifier, Encoder]:
    trainLossArr = []

    if plotLossEMAS:
        trainLossEMAArr = []

    print("Starting Training Process....")
    if evaluateVal:
        print("Validation loss evaluation is enabled.\n\n")
        valLossArr = []
        if plotLossEMAS:
            valLossEMAArr = []

    # Define training parameters here to avoid if (baseline)... inside the loop.
    epochArr = [i for i in range(epochs)]
    trainModel = [baselineModel] if baselines else [encoder, classifier]

    # Early stopping Mechanism for Encoder & Classifier (not for baseline)
    # Checkpointing metric: Validation AUC
    if checkpoint and not baselines:
        bestEncoder = None
        bestclassifier = None
        bestEpoch = 0
        bestAUC = float("-inf")


    for epoch in tqdm(range(epochs), desc="Training Epochs"):
        for thisModel in trainModel:
            thisModel.train()
        totalTrainLoss = 0
        # Backpropagation on training set
        for thisX, thisY, _, _ in trainDataLoader:
            # The shapes below are for INR, not baselines.
            thisX = thisX.to(device) # (b, 4, 512, 513)
            # B, L, D1, D2 = thisX.shape # [b, 4, 512, 513]
            # thisX = thisX.permute(0, 2, 1, 3).reshape(B, D1, L * D2)# NOT view(B, L * D1, D2), shape = (b, 512, 2052)
            thisY = thisY.to(device)
            optimizer.zero_grad()
            if baselines:
                thisYHat = baselineModel(thisX)
            else:
                thisYHat = classifier(encoder(thisX))
            trainLoss = criterion(thisYHat, thisY, epoch) # foward is operator() for criterion functor
            trainLoss.backward()
            optimizer.step()
            totalTrainLoss += trainLoss.item()
        avgLoss = totalTrainLoss / len(trainDataLoader)
        trainLossArr.append(avgLoss)
        if plotLossEMAS:
            if epoch == 0:
                trainLossEMAArr.append(avgLoss)
            else:
                trainLossEMAArr.append(avgLoss * smoothing + trainLossEMAArr[-1] * (1 - smoothing))
        # TODO: Remove print model's predictions after each epoch of training
        thisYHatProbs = torch.exp(thisYHat)/torch.exp(thisYHat).sum(dim=1).unsqueeze(-1)
        print(f"\nTRAINING SET EPOCH {epoch} | Last Batch image {0} | preds {thisYHatProbs[0].numpy(force=True)} | gt {thisY[0]}")
        # If a scheduler is available for the given global model setting, use it here.
        if baselines and baselineType == "retFound":
            scheduler.step()
        # Forward propagation and loss computation validation set
        # Compute the validation loss over the ENTIRE VALIDATION SET
        totalValLoss = 0
        if evaluateVal:
            for thisModel in trainModel:
                thisModel.eval()
            for valX, valY, _, _ in valDataLoader:
                valX = valX.to(device)
                valY = valY.to(device)
                with torch.no_grad():
                    # B, L, D1, D2 = valX.shape
                    # valX = valX.permute(0, 2, 1, 3).reshape(B, D1, L * D2) # RESHAPE AS (16, 512, 2052)
                    if baselines:
                        valYHat = baselineModel(valX)
                    else:
                        valYHat = classifier(encoder(valX))
                    valLoss = criterion(valYHat, valY, epochs) # MOVING GOALPOSTS: Lock the validation loss baseline, use the largest gamma every time so the curve is comparable between epochs and early stopping works.
                    totalValLoss += valLoss.item()
            valYHatProbs = torch.exp(valYHat)/torch.exp(valYHat).sum(dim=1).unsqueeze(1)
            print(f"VALIDATION SET EPOCH {epoch} | first image of last batch {valYHatProbs[0]} | gt {valY[0]} ")
            avgValLoss = totalValLoss/len(valDataLoader)
            valLossArr.append(avgValLoss)
            if plotLossEMAS:
                if epoch == 0:
                    valLossEMAArr.append(avgValLoss)
                else:
                    valLossEMAArr.append(avgValLoss * smoothing + valLossEMAArr[-1] * (1 - smoothing))

        # Checkpointing logic for encoder + classifier (not baseline)
        if checkpoint and not baselines:
            _, _, _, _, _, _, _, epochMacroMetrics, _ = eval([encoder, classifier], valDataLoader, device)
            if epochMacroMetrics["auc"] > bestAUC:
                bestAUC = epochMacroMetrics["auc"]
                bestEncoder = copy.deepcopy(encoder.state_dict())
                bestclassifier = copy.deepcopy(classifier.state_dict())
                bestEpoch = epoch
            

    # Display and save loss trend.
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5))
    axes[0].plot(epochArr, trainLossArr, color="blue", label="Training Loss")
    axes[0].plot(epochArr, valLossArr, color="red", label="Validation Loss")
    axes[0].legend(loc="best")
    axes[0].set_title("Binary Cross Entropy Training and Validation Loss vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True)
    if plotLossEMAS:
        axes[1].plot(epochArr, trainLossEMAArr, color="green", label="Training Loss (EMA)")
        axes[1].plot(epochArr, valLossEMAArr, color="purple", label="Validation Loss (EMA)")
        axes[1].legend(loc="best")
        axes[1].set_title(f"Binary Cross Entropy Training and Validation Loss (EMA smoothing = {smoothing})")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss (EMA)")
        axes[1].grid(True)
    os.chdir(assetsDir)
    plt.savefig("BCELossTrend.png", dpi=300, bbox_inches='tight')
    
    # Save the models
    if baselines:
        torch.save(baselineModel.state_dict(), f"baseline.pth")
        return baselineModel
    else:
        if checkpoint:
            torch.save(bestclassifier, f"classifier_{bestEpoch}.pth")
            torch.save(bestEncoder, f"encoder_{bestEpoch}.pth")
            # Overwrite the models with the best dictionaries
            encoder.load_state_dict(bestEncoder)
            classifier.load_state_dict(bestclassifier)
        else:
            torch.save(classifier, "classifier.pth")
            torch.save(encoder, "encoder.pth")
        return classifier, encoder
#------------------------------------------------------------------------------------------------------------
# STEP 4: Evaluate
def eval(model, dataLoader, device):
    """
    mode: list[nn.module]|nn.module: the model(s) to evaluate the dataset on
    dataLoader: dataLoader object containing data points wth ground truth
    device: cpu/cuda
    """
    # The following metrics are computed for all C classes:
    # Per class accuracy
    # Per class sensitivity
    # Per class specificity
    # Per class F-1 Scores

    allPreds = [] # integers from 0 to numClasses - 1
    allLabels = [] # integers from 0 to numClasses - 1
    allLogits = [] # (len(dataLoader) * batchSize, numClasses) # logits to produce AUC-ROC score
    allPaths = []  # for debugging the model's predictions
    allImageKeys = [] # for debugging the model's predictions
    classTPs = torch.zeros(numClasses, dtype=torch.int32)
    classFPs = torch.zeros(numClasses, dtype=torch.int32)
    classFNs = torch.zeros(numClasses, dtype=torch.int32)
    classTNs = torch.zeros(numClasses, dtype=torch.int32)
    totalLoss = 0
    for thisModel in model:
        thisModel.eval() # Convert all of them to eval 

    criterion = torch.nn.CrossEntropyLoss() 

    with torch.no_grad():
        for thisX, thisY, thisImagePath, thisImageKey in dataLoader:
            thisX = thisX.to(device)
            thisY = thisY.to(device)
            allPaths.extend(thisImagePath) # thisImagePath is a tuple, append all the elements to allPaths individually
            allImageKeys.extend(thisImageKey)
            # B, L, D1, D2 = thisX.shape
            # thisX = thisX.permute(0, 2, 1, 3).reshape(B, D1, L * D2)
            
            if len(model) == 1: # raw output -> run the loss function on this. shape (batchSize, classes)
                batchlogits = model[0](thisX)
            else:
                classifier = model[1]
                encoder = model[0]
                batchlogits = classifier(encoder(thisX))
            batchLoss = criterion(batchlogits, thisY)
            totalLoss += batchLoss.item()
            allLogits.append(batchlogits)
            batchPredsInt = torch.argmax(torch.nn.functional.softmax(batchlogits, dim=1), dim=1)
            allPreds.append(batchPredsInt.cpu())
            allLabels.append(thisY.cpu())

    averageLoss = totalLoss / len(dataLoader)
    allPreds = torch.cat(allPreds)  # convert them into rank 1 tensors of size (datasetSize). Remove the batch dimension. # (N, )
    allLabels = torch.cat(allLabels) # (N, )
    allLogits = torch.cat(allLogits, dim=0) # (N, C)
    # allImageKeys and allPaths have aleady been concatenated into a single rank-1 array
    confusionMatrix = torch.zeros((numClasses, numClasses), dtype=torch.int32) # dim0 actual dim1 predicted
    # Compute evaluation metrics
    for c in range(numClasses):
        for x, y in zip(allPreds, allLabels):
            # if y = c, x = c, TP
            # if y !=c, x = c, FP
            # if y = c, x !=c, FN
            # if y !=c, x !=c, TN
            if y == c and x == c:
                classTPs[c] += 1
            elif y != c and x == c:
                classFPs[c] += 1
            elif y == c and x != c:
                classFNs[c] += 1
            elif y != c and x != c:
                classTNs[c] += 1

    # Compute accuracy, sensitivity, specificity, and F1 score for the whole multi-class problem.
    # Micro-metrics: Sum raw TPs, FNs, FPs, TNs across classes. 
    # Macro-metrics: Unweighted average of binary classification metircs per class.
    # accuracy = (TPs + TNs)/(total images)
    # sensitivity = TPs/(TPs + FNs)
    # specificity = TNs/(TNs + FPs)
    # F1 = (2 * sensitivity * specificity)/(sensitivity + specificity)

    from torchmetrics.classification import MulticlassAUROC
    metric = MulticlassAUROC(num_classes=numClasses, average='none')
    auc = metric(allLogits, allLabels.cuda())

    perClassMetrics = {
        "accuracy": (classTPs + classTNs)/(classTPs + classFNs + classFPs + classTNs),
        "sensitivity": (classTPs / (classTPs + classFNs)),
        "specificity": (classTNs / (classTNs + classFPs)),
        "f1": ((2 * classTPs) / (2 * classTPs + classFPs + classFNs)),
        "auc": auc
    }

    overallMicroMetrics = {
        "accuracy": (allPreds == allLabels).float().mean(),
        "sensitivity": classTPs.sum()/(classTPs.sum() + classFNs.sum()),
        "specificity": classTNs.sum()/(classTNs.sum() + classFPs.sum()),
        "f1": (2 * classTPs.sum())/(2 * classTPs.sum() + classFPs.sum() + classFNs.sum())
    }

    overallMacroMetrics = {
        "accuracy": perClassMetrics["accuracy"].mean(),
        "sensitivity": perClassMetrics["sensitivity"].mean(),
        "specificity": perClassMetrics["specificity"].mean(),
        "f1": perClassMetrics["f1"].mean(),
        "auc": perClassMetrics["auc"].mean()
    }

    # Compute Confusion matrix
    # Confusion matrix is a heat map spanning predicted class on one and actual class along another. The values are the number of images of the actual class with the given predicted class. 
    # classNames = ["AMD", "Cataract", "Diabetic Retinopathy", "Glaucoma", "Myopia", "Normal"]
    for x, y in zip(allPreds, allLabels):
        confusionMatrix[y][x] += 1

    return averageLoss, allPreds, allLabels, allPaths, allImageKeys, perClassMetrics, overallMicroMetrics, overallMacroMetrics, confusionMatrix
#------------------------------------------------------------------------------------------------------------
# Step 6: Log and Save Metrics
def log_metrics(metrics_tuple, dataset_name, assetsDir, specialPermute:None|list[str]=None):
    # Extract the data from the metrics tuple
    averageLoss, allPreds, allLabels, allPaths, allImageKeys, perClassMetrics, overallMicroMetrics, overallMacroMetrics, confusionMatrix = metrics_tuple

    # Build the formatted string
    metrics_string = f"""
    ---{dataset_name}--- Binary Classification Metrics:\n
    Average Loss: {averageLoss:.4f}
    Total Samples: {len(allPreds)}
    ----------------------------------------------------
    Classes: {classNames if specialPermute is None else specialPermute}
    Class accuracies: {perClassMetrics["accuracy"]}
    Class sensitivities: {perClassMetrics["sensitivity"]}
    Class specificities: {perClassMetrics["specificity"]}
    Class F1 scores: {perClassMetrics["f1"]}
    Class AUC-ROC: {perClassMetrics["auc"]}
    ----------------------------------------------------
    Micro-weighted metrics:\n
    Accuracy: {overallMicroMetrics['accuracy']:.4f}
    Sensitivity: {overallMicroMetrics['sensitivity']:.4f}
    Specificity: {overallMicroMetrics['specificity']:.4f}
    F1 score: {overallMicroMetrics['f1']:.4f}
    ----------------------------------------------------
    Macro-weighted metrics:\n
    Accuracy: {overallMacroMetrics['accuracy']:.4f}
    Sensitivity: {overallMacroMetrics['sensitivity']:.4f}
    Specificity: {overallMacroMetrics['specificity']:.4f}
    F1 score: {overallMacroMetrics['f1']:.4f}
    AUC: {overallMacroMetrics['auc']:.4f}
    """

    # Print to console
    print(metrics_string)

    # Write to file
    file_path = os.path.join(assetsDir, f"{dataset_name.lower()}Metrics.txt")
    try:
        with open(file_path, "w") as f:
            f.write(metrics_string.strip())  # Use .strip() to remove leading/trailing whitespace
            # Now, write the individual predictions of the model, the labels, image paths, and INR keys
            f.write("\n----------------------------------------------------\n")
            f.write("Individual Prediction Data:\n") 
            f.write(f"{'INR Dataset Key':<15} | {'File Path':<105} | {'Prediction':<25} | {'Ground Truth':<25}\n")
            f.write("-" * 174 + "\n")
            for (thisPred, thisLabel, thisPath, thisKey) in zip(allPreds, allLabels, allPaths, allImageKeys):
                pred_name = classNames[int(thisPred)]
                true_name = classNames[int(thisLabel)]
                f.write(f"{int(thisKey):<15} | {str(thisPath):<105} | {pred_name:<25} | {true_name:<25}\n")
    except Exception as e:
        print(f"Error saving {dataset_name} metrics to file: {e}\n")
    else:
        print(f"Successfully saved {dataset_name} metrics to {file_path}\n")

    # Save the confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusionMatrix.detach().cpu().numpy(), annot=True, fmt='d', xticklabels=classNames if specialPermute is None else specialPermute, yticklabels=classNames if specialPermute is None else specialPermute, cmap="Blues")
    plt.title(f"Multi-class Row-Normalized Confusion Matrix ({dataset_name.capitalize()} set)")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()
    image_path = os.path.join(assetsDir, f"{dataset_name.lower()}ConfusionMatrix.png")
    try:
        plt.savefig(image_path, dpi=300) 
    except Exception as e:
        print(f"Error saving {dataset_name} confusion matrix to file: {e}\n")
    else:
        print(f"Successfully saved {dataset_name} confusion matrix to {image_path}\n")  
# ------------------------------------------------------------------------------------------------------------
# Step 7: Visualizing the Latent Space using dimensionality reduction techniques

import pandas as pd
import plotly.express as px


def plotLatent(encoderModel, dataLoader, nBatches, outputDims, assetsDir, method="UMAP"):
    """
    This function passes the input weights of dimension (samples, hidden layers, hidden neurons, hidden neurons + bias) into the encoder,
    generates (nBatches * batchSize, embeddingDim) outputs, and applies a dimensionality reduction technique on them for visualization.
    """
    # First produce the latent embeddings on the trained encoder
    latentEmbeddings = []
    groundTruth = []
    dataLoader = iter(dataLoader)
    for i in range(nBatches):
        with torch.no_grad():
            thisX, thisY = next(dataLoader)
            thisLatent = encoderModel(thisX.to(device))
            for i in range(batchSize):
                latentEmbeddings.append(thisLatent[i, :])  # Append (512, ) vector to latentEmbeddings
            groundTruth += thisY
    # Convert into tensor and perform low rank PCA
    embedTensor = torch.stack(latentEmbeddings, dim=0)  # (nBatches * batchSize, 512)
    U, S, V = torch.pca_lowrank(embedTensor, center=true)
    reducedEmbeds = torch.matmul(embedTensor, V[:, :outputDims]).detach().cpu().numpy()  # (samples, outputDims 2 or 3)
    df = pd.DataFrame(reducedEmbeds, columns=[f"PC{x + 1}" for x in range(outputDims)])
    print(latentEmbeddings, groundTruth)
    df['gt'] = [classNames[i.item()] for i in groundTruth]
    # DF: PC1 | PC2 | ... | gt
    # Now plot
    fig = px.scatter_3d(df, x='PC1', y='PC2', z='PC3', color='gt', title='Layer-wise hierarchical encoder PCA',
                        opacity=0.7)
    fig.show()
    os.chdir(assetsDir)
    fig.write_image("PCA.png")

# STEP 8: Main function

def main():
    # OUTPUT LOGGING (please run the program only from terminal)
    start = datetime.now()
    # print(f"\n\n-----------------------------------------------------------\nFILE: {sys.argv[0]} \nExperiment/Trial Name: {sys.argv[1]}")
    # print(f"Short description of purpose: {sys.argv[2]}")
    # print(f"START DATE AND TIME: {start}")

    trainDataloader, assetsDir = processDatasetEncClass("train", isVisualizer)
    valDataLoader, _ = processDatasetEncClass("val", isVisualizer)
    testDataLoader, _ = processDatasetEncClass("test", isVisualizer)

    # TODO: Uncomment these lines if you want to train the model. Comment them if you want to use the saved model in assetsDir
    if baselines:
        baselineModel = train(trainDataloader, assetsDir, evaluateVal=True, valDataLoader=valDataLoader, plotLossEMAS=True, smoothing=0.1)
    else:
        classifier, encoder = train(trainDataloader, assetsDir, evaluateVal=True, valDataLoader=valDataLoader, plotLossEMAS=True, smoothing=0.1)
    
    # # TODO: Comment these lines out if you want to train the model, otherise it will use the saved model.
    # if baselines:
    #     if baselineType == "efficientNet_b0":
    #         os.chdir(os.path.join(assetsDir, "efficientNet_b0"))
    #     elif baselineType == "retFound":
    #         os.chdir(os.path.join(assetsDir, "retFound"))
    #     baselineDict = torch.load("baseline.pth")
    #     baselineModel.load_state_dict(baselineDict)
    # else:
    #     encoderDict = torch.load("encoder.pth")
    #     encoder.load_state_dict(encoderDict)
    #     classifierDict = torch.load("classifier.pth")
    #     classifier.load_state_dict(classifierDict)
    # # TODO: stop commenting here
    
    if baselines:
        evalSuite = [baselineModel]
    else:
        evalSuite = [encoder, classifier]
    trainMetrics = eval(evalSuite, trainDataloader, device)
    testMetrics = eval(evalSuite, testDataLoader, device)
    valMetrics = eval(evalSuite, valDataLoader, device)

    log_metrics(trainMetrics, "train", assetsDir)
    log_metrics(testMetrics, "test", assetsDir)
    log_metrics(valMetrics, "val", assetsDir)

    # # Dimensionality reduction for encoder starts here
    # assetsDir = utils_local.getFilePath(DATASETTYPE, visualizer=isVisualizer, stage="classifier", purpose="metrics")
    # os.chdir(assetsDir) # Encoder model lives here
    # encoderDict = torch.load("encoder.pth", map_location=device)
    # encoder.load_state_dict(encoderDict)
    # plotLatent(encoder, testDataLoader, 5, 3, assetsDir, "PCA")

    # OUTPUT LOGGING
    end = datetime.now()
    print(f"END DATE AND TIME: {end}")
    print(f"EXECUTION TIME: {end - start}")
    print("END OF LOG")

if __name__ == "__main__":
    main()

#----------------------------------------------------------------------------------------------------
# ON REYANSH'S TRAINED MODEL

# def recreate():
    # specialPermute = ["Normal", "Cataract", "AMD", "Diabetic Retinopathy", "Glaucoma", "Myopia"]
    # trainDataloaderReyansh, assetsDir = processDatasetEncClass("train", isVisualizer, specialPermute=specialPermute)
    # testDataloaderReyansh, _ = processDatasetEncClass("test", isVisualizer, specialPermute=specialPermute)
    # valDataloaderReyansh, _ = processDatasetEncClass("val", isVisualizer, specialPermute=specialPermute)


    # # encoder_orig = Encoder(inputDim=INRDims, hiddenDims=EncoderHiddenDims, outputDim=EmbeddingDims).to(device)
    # classifier_orig = FCClassifier(hiddenDims=ClassifierHiddenDims, numClasses=numClasses).to(device)

    # model_path = os.path.abspath(
    #     os.path.join(os.path.dirname(__file__), "..", "low_res_assets", "reyansh_assets", "model_epoch_221.pth")
    # )


    # state_dict = torch.load(model_path, map_location=device)
    # print(state_dict.keys())
    # encoder_orig.load_state_dict(state_dict["encoder_state_dict"])
    # classifier_orig.load_state_dict(state_dict["classifier_state_dict"])


    # trainReyansh = eval(encoder_orig, classifier_orig, trainDataloaderReyansh, device)
    # log_metrics(trainReyansh, "trainREYANSH", assetsDir, specialPermute=specialPermute)

    # testReyansh = eval(encoder_orig, classifier_orig, testDataloaderReyansh, device)
    # log_metrics(testReyansh, "testREYANSH", assetsDir, specialPermute=specialPermute)

    # valReyansh = eval(encoder_orig, classifier_orig, valDataloaderReyansh, device)
    # log_metrics(valReyansh, "valREYANSH", assetsDir, specialPermute=specialPermute)

# recreate()
#----------------------------------------------------------------------------------------------------------------------












