# Stage 3: Multi-Class Classifier

"""
This file implements the class INR for implementing stage 3 of the INR UROP Project.
This file also implements baseline classifier architecutres, because much of the code here is reusable.
"""

# Auxiliary Imports
import os
import pickle
from pathlib import Path
from sched import scheduler

import numpy.random
from networkx.algorithms.shortest_paths import weighted
from plotly.graph_objs.layout import scene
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
import copy 

# Configure matplotlib settings
plt.gray()

# PyTorch Main Libraries
import torch
import torch.nn, torch.optim
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset
# For retFound fine-tuning
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR

# For RetFound
import timm
from huggingface_hub import hf_hub_download
from huggingface_hub import login 

# Dataset API
from dataset_generator import DatasetDB

#-------------------------------------------------------------------
# Set PyTorch Device for Hardware Acceleration
# Set PyTorch Device for Hardware Acceleration - This has been planned out with redundancy on the HPC cluster.
device = 'cuda'                 # 'cpu', 'cuda', 'xla', or 'mps'.
deviceUnavailFail = False
device = utils_local.setDevice(device, deviceUnavailFail)
torch.device(device)

# STEP 1: Data Loading check and Hyperparameters
DATASETTYPE = "low"
# Dataset configurations
baselines = True
baselineOption = "images" # One from images, reconstructions, inference, recTensors, infrTensors
nonBaselineOption = "weights" # One from weights, activations.

checkpoint = True
baselineType = "efficientNet_b0"
numClasses = 2
# classNames = ["AMD", "Diabetic Retinopathy", "Glaucoma", "Cataracts", "Myopia", "Normal"]
# For binary classifier ablation study
classNames = ["Diabetic Retinopathy", "Normal"]
# Hyperparameters

if not baselines:
    # Set global variables with hyperparameters
    batchSize = 32
    epochs = 500
    # TODO: Learning rate scheduling + focal tuning parameter to learn hard to classify examples
    # Possible explanation: took a massive step, attention saturated and is outputting collapsed probability for all images.
    lr = 1e-4
    weightDecay = 1e-4
else:
    match baselineType:
            case "efficientNet_b0":
                batchSize = 32
                epochs = 60
                lr = 1e-4
                weightDecay = 1e-5
            case "retFound":
                # Exactly the same as the hyperparameters used by Zhou et al. in the original RetFound paper
                batchSize = 16
                epochs = 50
                lr = 5e-4
                weightDecay = 1e-4
                weightDecay = 1e-4


# Hyperparameters for encoder + classifier suite alone
type = "SIREN_weighted"
INRnumberOfNeurons = 128
INRnumHidden = 4
branchedPath = [128, 256]
intermEmbedDim = 512
fusedPath = [512, 512]
embedDims = 512
ClassifierHiddenDims = [256, 128, 64]

numpy.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)

isVisualizer = False
if isVisualizer:
    print("Warning! You have enabled visualizer mode, which will not alter any of the original metrics or models in /Assets. It will instead save all files to /Assets (Sample). \033[91mThe data is loaded from \"Sample INR Demos\". Please make sure that the INR is first run in visualizer mode.\033[0m")
# Input x: The INR Models; Output y: Predictions
# Inputs are stored in the "train_INR_models", "test_INR_models", and "val_INR_models" folder, according to the mode.
#------------------------------------------------------------------------------------------------------------
# STEP 1: Create a helper function, which for either train, test, or val:
# 1. Sets appropriate directories to load config pkl, fetch weights, etc.,
# 2. Invokes the active configuration configDB.pkl file
# 3. Specifies any transforms and delegates dataloader generation. The algorithm to stack weights is in dataset_generator.py.
# to the DatasetDB API from dataset_generator.py
# 4. Returns the obtained train, test, and validation dataloaders to the caller.


def processDatasets() -> tuple:
    """
    Processes and returns dataloaders for train, test, and val, given global flags
    like isVisualizer and baselines.
    """

    # Metrics
    assetsDir = utils_local.getFilePath(DATASETTYPE, visualizer=isVisualizer,
                                        stage="baseline" if baselines else "classifier", purpose="metrics")

    # To locate the pickle file: either in low_res_INR_db, high_res_INR_db, or sample_visualizer/INR
    pickleDir = Path(utils_local.getFilePath(DATASETTYPE, visualizer=isVisualizer, stage="INR", purpose="DB"))/"active_config_db/dbConfig.pkl"


    # Load DB and Sanity checks: compare datasetType and number of classes with the db.
    datasetDBObject = DatasetDB.from_pkl(str(pickleDir))

    assert numClasses == datasetDBObject.numClasses, f"Inconsistency in number of classes. Expected {numClasses} ({classNames}) as defined in script, but got {datasetDBObject.numClasses} ({datasetDBObject.classNames}) from active config DB."
    assert DATASETTYPE.lower() == datasetDBObject.datasetType, f"Inconsistency in dataset type. Expected {DATASETTYPE} as defined in script, but got {datasetDBObject.datasetType} from active config DB."

    print(f"\n\n{"_" * 25}\nDataset Information: {datasetDBObject}\n{"_" * 25}")

    dataloaders = datasetDBObject.getDataLoaders(baselines,
                                                 batchSize,
                                                 device,
                                                 nonBaselineOption=nonBaselineOption,
                                                 baselineOption=baselineOption)

    return *dataloaders, assetsDir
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

def setupModel():
    if baselines:
        if baselineType == "efficientNet_b0":
            model = models.efficientnet_b0(weights="DEFAULT")
            for weight in model.parameters():
                weight.requires_grad = False
            # Unfreeze the top layers
            for name, weight in model.named_parameters():
                if "features.7" in name or "features.8" in name:
                    weight.requires_grad = True
            # Set num_classes to what we need
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, numClasses)
            # Define and unfreeze layers in model here
            model = [model.to(device)]
            optimizer = torch.optim.AdamW(list(model[0].parameters()), lr=lr, weight_decay=weightDecay)
            LRScheduler = None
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
            model = timm.create_model('vit_large_patch16_224', pretrained=False, num_classes=numClasses)
            model.load_state_dict(checkpoint, strict=False)
            print("Successfully loaded RETFound Foundation Weights!")

            # LINEAR PROBE: Freeze the entire ViT backbone
            for param in model.parameters():
                param.requires_grad = False

            # 5. Unfreeze ONLY the new classification head
            for param in model.head.parameters():
                param.requires_grad = True

            model = [model.to(device)]
            # Optimizer operates according to custom lambda for retFound
            optimizer = torch.optim.AdamW(model[0].head.parameters(), lr=lr, weight_decay=weightDecay)
            LRScheduler = LambdaLR(optimizer, utils_local.retFoundLRLambda)
    else:
        encoder = DeepSetEncoder(INRnumberOfNeurons, INRnumHidden, branchedPath, intermEmbedDim, fusedPath, embedDims, pool="Attention", bias=True, batchNorm=True).to(device)
        # encoder = Encoder(inputDim=INRDims, hiddenDims=EncoderHiddenDims, outputDim=EmbeddingDims).to(device)
        # classifier = FCClassifier(hiddenDims=ClassifierHiddenDims, numClasses=numClasses).to(device)    # Modify Output Logits Param if needed. USED
        classifier = ProbeClassifier(hiddenDims=[embedDims, 256, 128], numClasses=numClasses).to(device)
        model = [encoder, classifier]
        # CLASS ORDER: AMD, DR, GLAUCOMA, CATARACTS, MYOPIA, NORMAL
        optimizer = torch.optim.Adam(list(classifier.parameters()) + list(encoder.parameters()), lr=lr, weight_decay=weightDecay)
        LRScheduler = None # TODO: Implement later

    weights = torch.tensor([2430/(2 * 8578), 2430/(2 * 2962)])
    # TODO: Change the weight tensor for the focal loss when working with different classifier configurations
    # AMD against normal: torch.tensor([2430/(2 * 427), 2430/(2 * 2962)])
    # DR against normal: torch.tensor([2430/(2 * 8578), 2430/(2 * 2962)])
    # Glaucoma against normal: torch.tensor([2430/(2 * 3223), 2430/(2 * 2962)])
    # Cataracts against normal: torch.tensor([2430/(2 * 341), 2430/(2 * 2962)])
    # Myopia against normal: torch.tensor([2430/(2 * 314), 2430/(3 * 2962)])
    # Softmax multiclass with undersampling: torch.tensor([2430/(6 * 427), 2430/(6 * 450), 2430/(6 * 450), 2430/(6 * 339), 2430/(6 * 314), 2430/(6 * 450)])
    # Softmax multiclass with all images: torch.tensor([15845/(6 * 427), 15845/(6 * 8578), 15845/(6 * 3223), 15845/(6 * 341), 15845/(6 * 314), 15845/(6 * 2962)])
    criterion = CrossEntropyFocalLoss(weights, 0, 0, numClasses)

    # Return the setup
    return model, optimizer, LRScheduler, criterion
#---------------------------------------------------------------------------------------------------------------------------------------
# STEP 3: TRAINING LOOP
def train(trainModel, optimizer, LRScheduler, criterion, trainDataLoader:DataLoader, assetsDir, evaluateVal=False, valDataLoader=None, plotLossEMAS=False, smoothing=1.00) -> tuple[FCClassifier, Encoder]:
    print("Starting Training Process....")
    # Initialize the training loss array(s)
    trainLossArr = []
    if plotLossEMAS:
        trainLossEMAArr = []

    # evaluateVal automatically enables validation loss tracking and recall tracking. Change the tracking metric below.
    # Initialize the validation loss and metric arrays.

    if evaluateVal:
        trackingMetric = "sensitivity" # TODO: Make the tracking metric a global variable.
        print("Validation evaluation is enabled: loss and metric of choice (specified in the training loop) will be tracked.")
        valLossArr = []
        valPerClassMetricArr = []
        valMacroMetricArr = []
        if plotLossEMAS:
            valLossEMAArr = []
            valPerClassMetricEMAArr = []
            valMacroMetricEMAArr = []

    # Define training parameters here to avoid if (baseline)... inside the loop.
    epochArr = [i for i in range(epochs)]
    if baselines:
        baselineModel = trainModel[0]
    else:
        encoder = trainModel[0]
        classifier = trainModel[1]

    # Early stopping Mechanism for Encoder & Classifier (not for baseline)
    # Checkpointing metric: Validation Accuracy (must be changed here manually, no global variable)
    if checkpoint and not baselines:
        checkpointMetric = "accuracy" # TODO: Change this into a global variable later
        print(f"Validation checkpoint for INR classifier on {checkpointMetric} is enabled.")
        bestEncoder = None
        bestClassifier = None
        bestEpoch = 0
        bestCheckpointMetric = float("-inf")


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

        # If a scheduler is available for the given global model setting, use it here.
        if LRScheduler is not None:
            LRScheduler.step()

        # Validation set evaluation
        if evaluateVal:
            avgValLoss, _, _, _, _, valPerClassMetrics, _, valMacroMetrics, _ = eval(trainModel, valDataLoader, device)

            # Store the validation loss
            valLossArr.append(avgValLoss)
            if plotLossEMAS:
                if epoch == 0:
                    valLossEMAArr.append(avgValLoss)
                else:
                    valLossEMAArr.append(avgValLoss * smoothing + valLossEMAArr[-1] * (1 - smoothing))

            # Store the metric of choice
            valPerClassMetricArr.append(valPerClassMetrics[trackingMetric])
            valMacroMetricArr.append(valMacroMetrics[trackingMetric])
            if plotLossEMAS:
                # First epoch: no smoothing to apply
                if epoch == 0:
                    valPerClassMetricEMAArr.append(valPerClassMetrics[trackingMetric])
                    valMacroMetricEMAArr.append(valMacroMetrics[trackingMetric])
                else:
                    # Calculate the EMAs for per class metrics
                    perClassEMAs = valPerClassMetrics[trackingMetric] * smoothing + valPerClassMetricEMAArr[-1] * (1 - smoothing)
                    valPerClassMetricEMAArr.append(perClassEMAs)
                    # Smoothed macro metric
                    macroEMA = valMacroMetrics[trackingMetric] * smoothing + valMacroMetricEMAArr[-1] * (1 - smoothing)
                    valMacroMetricEMAArr.append(macroEMA)


        # Checkpointing logic for encoder + classifier (not baseline)
        if checkpoint and not baselines:
            if valMacroMetrics[checkpointMetric] > bestCheckpointMetric:
                bestCheckpointMetric = valMacroMetrics[checkpointMetric]
                bestEncoder = copy.deepcopy(encoder.state_dict())
                bestClassifier = copy.deepcopy(classifier.state_dict())
                bestEpoch = epoch
            

    # Display and save loss trend.
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5))
    axes[0].plot(epochArr, trainLossArr, color="blue", label="Training Loss")
    axes[0].plot(epochArr, valLossArr, color="red", label="Validation Loss")
    axes[0].legend(loc="best")
    axes[0].set_title("Cross Entropy Training and Validation Loss vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True)
    if plotLossEMAS:
        axes[1].plot(epochArr, trainLossEMAArr, color="green", label="Training Loss (EMA)")
        axes[1].plot(epochArr, valLossEMAArr, color="purple", label="Validation Loss (EMA)")
        axes[1].legend(loc="best")
        axes[1].set_title(f"Cross Entropy Training and Validation Loss (EMA smoothing = {smoothing})")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss (EMA)")
        axes[1].grid(True)
    os.chdir(assetsDir)
    plt.savefig("CELossTrend.png", dpi=300, bbox_inches='tight')

    # Display and save the tracked metric
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(14, 10))
    # [0, 0]: per class, non EMA
    # [0, 1]: per class, EMA
    # [1, 0]: macro, non EMA
    # [1, 1]: macro, EMA

    # [0, 0]
    for j in range(numClasses):
        axes[0, 0].plot(epochArr, list(thisEpochMetric[j] for thisEpochMetric in valPerClassMetricArr), label=classNames[j])
    axes[0, 0].legend(loc="best")
    axes[0, 0].set_title(f"Per-class validation {trackingMetric} vs. Epoch")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel(f"{trackingMetric}")
    axes[0, 0].grid(True)

    # [0, 1]
    for j in range(numClasses):
        axes[0, 1].plot(epochArr, list(thisEpochMetric[j] for thisEpochMetric in valPerClassMetricEMAArr), label=classNames[j])
    axes[0, 1].legend(loc="best")
    axes[0, 1].set_title(f"Per-class validation {trackingMetric} vs. Epoch (EMA smoothing = {smoothing})")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel(f"{trackingMetric} (EMA)")
    axes[0, 1].grid(True)

    # [1, 0]
    axes[1, 0].plot(epochArr, valMacroMetricArr, color="purple")
    axes[1, 0].set_title(f"Macro validation {trackingMetric} vs Epoch.")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel(f"{trackingMetric}")
    axes[1, 0].grid(True)

    # [1, 1]
    axes[1, 1].plot(epochArr, valMacroMetricEMAArr, color="green")
    axes[1, 1].set_title(f"Macro validation {trackingMetric} vs. Epoch (EMA smoothing = {smoothing})")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel(f"{trackingMetric} (EMA)")
    axes[1, 1].grid(True)

    os.chdir(assetsDir)
    plt.savefig("TrackedMetricsTrend.png", dpi=300, bbox_inches='tight')

    # Save the models
    if baselines:
        torch.save(baselineModel.state_dict(), f"baseline.pth")
        return baselineModel
    else:
        if checkpoint:
            torch.save(bestClassifier, f"classifier_{bestEpoch}.pth")
            torch.save(bestEncoder, f"encoder_{bestEpoch}.pth")
            # Overwrite the models with the best dictionaries for final evaluation.
            encoder.load_state_dict(bestEncoder)
            classifier.load_state_dict(bestClassifier)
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
                batchlogits = classifier(encoder(thisX)) # shape (batchSize, numClasses)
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
    # Add precision and interpretation to this metric

    perClassMetrics = {
        "accuracy": (classTPs + classTNs)/(classTPs + classFNs + classFPs + classTNs),
        "sensitivity": (classTPs / (classTPs + classFNs)),
        "precision": (classTPs/(classTPs + classFPs)),
        "specificity": (classTNs / (classTNs + classFPs)),
        "f1": ((2 * classTPs) / (2 * classTPs + classFPs + classFNs)),
        "auc": auc
    }

    overallMicroMetrics = {
        "accuracy": (allPreds == allLabels).float().mean(),
        "sensitivity": classTPs.sum()/(classTPs.sum() + classFNs.sum()),
        "precision": classTPs.sum()/(classTPs.sum() + classFPs.sum()), # this is mathematically the same as micro TPR as sum of FNs = sum of FPs, every misclassification counts as an FP and an FN across the dataset. INVARIANT.
        "specificity": classTNs.sum()/(classTNs.sum() + classFPs.sum()),
        "f1": (2 * classTPs.sum())/(2 * classTPs.sum() + classFPs.sum() + classFNs.sum())
    }

    overallMacroMetrics = {
        "accuracy": perClassMetrics["accuracy"].mean(),
        "sensitivity": perClassMetrics["sensitivity"].mean(),
        "precision": perClassMetrics["precision"].mean(),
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
    ---{dataset_name}--- INR Classification Metrics:\n
    Model: {"baselines" if baselines else "INR classifier"}
    Data Modality for Evaluation: {baselineOption if baselines else nonBaselineOption}
    Average Loss: {averageLoss:.4f}
    Total Samples: {len(allPreds)}
    ----------------------------------------------------
    Classes: {classNames if specialPermute is None else specialPermute}
    Class accuracies: {perClassMetrics["accuracy"]}
    Class sensitivities (TPR): {perClassMetrics["sensitivity"]}
    Class precisions (PPV): {perClassMetrics["precision"]}
    Class specificities: {perClassMetrics["specificity"]}
    Class F1 scores: {perClassMetrics["f1"]}
    Class AUC-ROC: {perClassMetrics["auc"]}
    ----------------------------------------------------
    Micro-weighted metrics:\n
    Accuracy: {overallMicroMetrics['accuracy']:.4f}
    Sensitivity: {overallMicroMetrics['sensitivity']:.4f}
    Precision: {overallMicroMetrics['precision']:.4f}
    Specificity: {overallMicroMetrics['specificity']:.4f}
    F1 score: {overallMicroMetrics['f1']:.4f}
    ----------------------------------------------------
    Macro-weighted metrics:\n
    Accuracy: {overallMacroMetrics['accuracy']:.4f}
    Sensitivity: {overallMacroMetrics['sensitivity']:.4f}
    Precision: {overallMacroMetrics['precision']:.4f}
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
    start = datetime.now()

    # Process the data
    trainDataloader, testDataLoader, valDataLoader, assetsDir = processDatasets()

    # Set up the model
    trainModel, optimizer, LRScheduler, criterion = setupModel()

    # TODO: Uncomment these lines if you want to train the model. Comment them if you want to use the saved model in assetsDir
    if baselines:
        baselineModel = train(trainModel, optimizer, LRScheduler, criterion, trainDataloader, assetsDir, evaluateVal=True, valDataLoader=valDataLoader, plotLossEMAS=True, smoothing=0.1)
        trainModel = [baselineModel]
    else:
        classifier, encoder = train(trainModel, optimizer, LRScheduler, criterion, trainDataloader, assetsDir, evaluateVal=True, valDataLoader=valDataLoader, plotLossEMAS=True, smoothing=0.1)
        trainModel = [encoder, classifier]
    # TODO: Stop uncommenting here

    # # # # TODO: Comment these lines out if you want to train the model, otherise it will use the saved model.
    # if baselines:
    #     if baselineType == "efficientNet_b0":
    #         os.chdir(os.path.join(assetsDir, "efficientNet_b0"))
    #     elif baselineType == "retFound":
    #         os.chdir(os.path.join(assetsDir, "retFound"))
    #     baselineDict = torch.load("baseline.pth", map_location=device)
    #     trainModel[0].load_state_dict(baselineDict) # Just one model in the model suite
    # else:
    #     os.chdir(assetsDir)
    #     encoderDict = torch.load("encoder_499.pth", map_location=device)
    #     trainModel[0].load_state_dict(encoderDict)
    #     classifierDict = torch.load("classifier_499.pth", map_location=device)
    #     trainModel[1].load_state_dict(classifierDict)
    # # # # TODO: stop commenting here

    trainMetrics = eval(trainModel, trainDataloader, device)
    testMetrics = eval(trainModel, testDataLoader, device)
    valMetrics = eval(trainModel, valDataLoader, device)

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












