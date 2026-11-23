# Stage 3: Multi-Class Classifier

"""
This file implements the class INR for implementing stage 3 of the INR UROP Project.
This file also implements baseline classifier architecutres, because much of the code here is reusable.
"""
import math
# Auxiliary Imports
import os
import pickle as pkl
import shutil
from argparse import ArgumentError

import numpy as np
import numpy.random
import torchvision.models
from sympy import true
from tqdm import tqdm
import matplotlib
from INR import genCoordinates

matplotlib.use("Agg")    # Headless Anti-Grain Rendering to save high-quality pixel data to buffer, HPC does not have GUI backend.
import matplotlib.pyplot as plt
import seaborn as sns
from model_architectures import FCClassifier, Encoder, DeepSetEncoder, ProbeClassifier, DownstreamModel
from modules import ICN as ICN
import utils_local
from datetime import datetime
import copy

# Configure matplotlib settings
plt.gray()

# PyTorch Main Libraries
import torch
import torch.nn, torch.optim
import torch.nn as nn
import torchvision.models as models
from torch.func import vmap, functional_call
from torch.utils.data import DataLoader
import torch.multiprocessing as mp
# For retFound fine-tuning
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, LRScheduler

# For RetFound
import timm
from huggingface_hub import hf_hub_download
from huggingface_hub import login

# Dataset API
from dataset_generator import DatasetDB

# Early stopping class from INR
from INR import INREarlyStopping as EarlyStopping
#-------------------------------------------------------------------
# Set PyTorch Device for Hardware Acceleration - This has been planned out with redundancy on the HPC cluster.
device = 'cuda'                 # 'cpu', 'cuda', 'xla', or 'mps'.
deviceUnavailFail = False
device = utils_local.setDevice(device, deviceUnavailFail, False)

# Argparser to parametrize file functionality (b/w imagenette and retinal)
import argparse
parser = argparse.ArgumentParser(description="Run Downstream Classifier")
parser.add_argument("--dataset", type=str, default="retinal", help="Choose 'retinal' or 'imagenette2' or 'drsubset'")
args = parser.parse_args()

if args.dataset not in ["imagenette2", "retinal", "drsubset"]:
    raise ValueError("Invalid dataset type. Please choose from 'imagenette2', 'retinal'.")

# STEP 1: Data Loading check and Hyperparameters
if args.dataset == "imagenette2":
    DATASETTYPE = "imagenette2"
elif args.dataset == "retinal":
    DATASETTYPE = "high"
elif args.dataset == "drsubset":
    DATASETTYPE = "drsubset"
# Pipeline configuration core parameters: pipelineType, modality, and modelType
# 1. pipelineType: The broad category of the downstream pipeline - choose from "INR", "baselineDownsampled", "baselineUpsampled"
# 2. modality: The type of input entering the pipeline.
# ... when pipelineType == INR, choose from "weights", "activations", "weights_gridLocalized", "weights_dynamicLocalized"
# ... when pipelineType == baselineDownsampled or baselineUpsampled, choose from "images", "reconstructions", "recTensors", "infrTensors"
# 3. activationType: (ONLY applicable when pipelineType == INR) choose from "wire", "siren".
# 3. modelType (ONLY applicable when pipelineType != INR): the architecture of the model, eg: efficientNet_b0, efficientNet_b0_scratch, resNet_18, retFound
# 4. Additional parameter when pipelineType != INR: whether to use a pre-trained model or not.
# 5. Additional parameter for pipelineType == "baselineUpsampled": the type of upsampling, which is an independent variable for our experiments.

pipelineConfig = {
    "pipelineType": "INR",
    "modality": "weights_gridLocalized",
    "activationType": "wire",
    "modelType": "resNet_18",
    "upsamplingType": "INR",
    "pretrained": False
}

if args.dataset == "imagenette2":
    checkpoint = False
    numClasses = 10
    classNames = ['cathedral', 'dog', 'fish', 'fuel', 'golf', 'handsaw', 'parachute', 'radio', 'truck', 'trumpet']
elif args.dataset == "retinal":
    checkpoint = True
    numClasses = 2
    classNames = ["Myopia", "Normal"]
elif args.dataset == "drsubset":
    checkpoint = True
    numClasses = 2
    classNames = ["DR (dense grid)", "Normal"]
earlyStopping = True



# Optimization Hyperparameters
minEpochs = 10
match pipelineConfig["pipelineType"]:
    case "INR":
        match pipelineConfig["modality"]:
            case "weights_gridLocalized":
                batchSize = 128
            case "weights" | "activations":
                batchSize = 64
        effBatchSize = batchSize
        epochs = 500
        lr = 1e-4
        weightDecay = 1e-4
        labelSmoothing = 0
    case "baselineDownsampled":
        match pipelineConfig["pretrained"]:
            case True:
                match pipelineConfig["modelType"]:
                    case "efficientNet_b0":
                        batchSize = 64
                        effBatchSize = batchSize
                        epochs = 50
                        lr = 1e-4
                        weightDecay = 1e-5
                        labelSmoothing = 0
                    case "retFound":
                        # Exactly the same as the hyperparameters used by Zhou et al. in the original RetFound paper
                        batchSize = 16
                        effBatchSize = batchSize
                        epochs = 50
                        lr = 5e-4
                        weightDecay = 1e-4
                        labelSmoothing = 0
                    case "resNet_18":
                        batchSize = 512
                        effBatchSize = batchSize
                        epochs = 50
                        lr = 1e-3
                        weightDecay = 1e-3
                        labelSmoothing = 0
                    case _: raise ValueError(f"Only three types of pretrained models are available: efficientNet_b0, retFound, and resNet_18. {pipelineConfig['modelType']} is not a valid option.")
            case False:
                match pipelineConfig["modelType"]:
                    case "efficientNet_b0":
                        batchSize = 512
                        effBatchSize = batchSize
                        epochs = 350
                        lr = 5e-4  # Original authors use LR = 0.256 for a batch size of 4096. This is downscaled accordingly
                        weightDecay = 1e-4
                        labelSmoothing = 0
                    case "resNet_18":
                        batchSize = 512
                        effBatchSize = batchSize
                        epochs = 350
                        lr = 1e-4
                        weightDecay = 1e-4
                        labelSmoothing = 0
                    case _: raise ValueError(f"When training from scratch, model type can be either efficientNet_b0 or resNet_18. {pipelineConfig['modelType']} is not a valid option.")
            case _: raise ValueError(f"Expected pretrained to be of type bool, got {pipelineConfig["pretrained"]} instead.")

    case "baselineUpsampled":
        match pipelineConfig["modelType"]:
            case "resNet_18":
                batchSize = 1
                effBatchSize = 256
                epochs = 250
                lr = 5e-4
                weightDecay = 1e-4
                labelSmoothing = 0
            case "efficientNet_b0":
                batchSize = 2 # Can afford larger batchsize due to lesser activation overhead
                effBatchSize = 64
                epochs = 50
                lr = 1e-4
                weightDecay = 1e-5
                labelSmoothing = 0


seed = 42
# Architectural hyperparameters
match pipelineConfig["pipelineType"]:
    case "INR":
        match pipelineConfig["modality"]:
            case "weights":
                INRFeatures = 192
                INRRows = 384
                INRCols = 192 + 1 # weights + bias
                INRLayers = 4
                branchedPath = [192, 128]
                preEmbedDims = 256
                fusedPath = [128, 128]  # NOT USED unless staggered compression is enabled for the encoder
                embedDims = 50
                ClassifierHiddenDims = [embedDims]  # Multiply by 2 for mean and std pooling
            case "activations":
                INRFeatures = 192
                INRRows = 16384  # K
                probeGridWidth = INRRows
                probeGridHeight = 1
                for i in range(math.isqrt(INRRows), 0, -1):
                    if INRRows % i == 0:
                        probeGridWidth = i
                        probeGridHeight = INRRows // i
                        break
                INRCols = 192  # Add two if posEncode is enabled
                INRLayers = 4
                branchedPath = [192, 128]
                preEmbedDims = 256
                fusedPath = [128, 128]  # NOT USED unless staggered compression is enabled for the encoder
                embedDims = 50
                ClassifierHiddenDims = [embedDims]  # Multiply by 2 for mean and std pooling
            case "weights_gridLocalized":
                INRFeatures = 384 # no need of rows/cols, just total number of neurons
                INRLayers = 5
                embedDims = 256 # TODO: Change this to desired value after finalizing architecture
                ClassifierHiddenDims = [embedDims] # convnet configuration
    case "baselineUpsampled":
        embedDims = 256
        classifierHiddenDims = [embedDims, 128, 64]
        pool = "globalAverage"

numpy.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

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
    assetsDir = utils_local.getFilePath(
        datasetType=DATASETTYPE, 
        visualizer=isVisualizer, 
        stage= "classifier" if pipelineConfig["pipelineType"] == "INR" else pipelineConfig["pipelineType"], # baselineUpsampled or baselineDownsampled
        purpose="metrics", 
        splitType=None, 
        DBsub=None, # not relevant here
    )

    # To locate the pickle file: either in low_res_INR_db, high_res_INR_db, or sample_visualizer/INR
    pickleDir = utils_local.getFilePath(
        datasetType=DATASETTYPE, 
        visualizer=isVisualizer, 
        stage="INR", 
        purpose="DB", 
        splitType=None, 
        DBsub="pickle"
    )

    # Load DB and Sanity checks: compare datasetType and number of classes with the db.
    datasetDBObject = DatasetDB.from_pkl(str(pickleDir / "dbConfig.pkl"))

    assert numClasses == datasetDBObject.numClasses, f"Inconsistency in number of classes. Expected {numClasses} ({classNames}) as defined in script, but got {datasetDBObject.numClasses} ({datasetDBObject.classNames}) from active config DB."
    assert DATASETTYPE.lower() == datasetDBObject.datasetType, f"Inconsistency in dataset type. Expected {DATASETTYPE} as defined in script, but got {datasetDBObject.datasetType} from active config DB."

    print(f"\n\n{"_" * 25}\nDataset Information: {datasetDBObject}\n{"_" * 25}")

    dataloaders = datasetDBObject.getDataLoaders(pipelineConfig, batchSize, device)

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
    def __init__(self, alpha: torch.Tensor, gammaMin: float, gammaMax: float, c:int, labelSmoothing: float,  reduction:str='mean'):
        assert alpha.shape[0] == c # Representation invariant
        super(CrossEntropyFocalLoss, self).__init__()
        self.alpha = alpha.to(device)
        self.gammaMin = gammaMin
        self.gammaMax = gammaMax
        self.classes = c
        self.reduction = reduction
        self.baseCriterion = torch.nn.CrossEntropyLoss(reduction='none', label_smoothing=labelSmoothing)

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
#-------------------------------------------------------------------------------------------------------------------
class FineTuningOptimizer:
    """
    Optimizer class for fine-tuning image space on domain shifted CFP data.
    Functionality:
    - Can hold and step through multiple optimizers at different learning rates for the early and deep convolutional blocks.
    - Can automatically freeze and unfreeze layers at specified epochs. (important for EffNet B0)
    """

    def __init__(self, modelRef, baseLR, baseWeightDecay, epochUnfreezeThreshold=10, scaleFactor=10):
        """
        baseLR: LR used for the classifier head as well as the last 2 convolutional blocks after epochUnfreezeThreshold.
        baseWeightDecay: weight decay used for the classifier head
        epochUnfreezeThreshold: number of epochs after which the earlier conv blocks are updated (except the batchnorm)
        scaleFactor: is used in computing shallow conv LR and weight decay
                - LR_shallow = baseLR/scaleFactor
                - weightDecay_shallow = baseWeightDecay * scaleFactor
                default value for scaleFactor is 10
        """

        # Early and Deep Conv blocks/linear head have different attribute names depending on type of model used
        if isinstance(modelRef, torchvision.models.ResNet):
            self.earlyAttrs = ["conv1", "layer1", "layer2", "layer3"]
            self.deepAttrs = ["layer4"]
            self.headAttr = ["fc"]
        else:
            # effnet
            self.earlyAttrs = [f"features.{i}" for i in range(7)] # features.0 through features.6
            self.deepAttrs = ["features.7", "features.8"]
            self.headAttr = ["classifier"]

        self.baseLR = baseLR
        self.baseWeightDecay = baseWeightDecay
        self.epochUnfreezeThreshold = epochUnfreezeThreshold
        self.scaleFactor = scaleFactor
        self.model = modelRef # shallow alias for baseline model to perform weight freezing and unfreezing functions
        self.currentEpoch = 0
        # Now, initialize the individual optimizers
        # Now, initialize the individual optimizers
        classifierHeadP = [refP for nameP, refP in self.model.named_parameters() if
                           any(nameP.startswith(attr) for attr in self.headAttr)]
        deepConvBlocksP = [refP for nameP, refP in self.model.named_parameters() if
                           any(nameP.startswith(attr) for attr in self.deepAttrs)]
        earlyConvBlocksP = [refP for nameP, refP in self.model.named_parameters() if
                            any(nameP.startswith(attr) for attr in self.earlyAttrs)]
        self.classifierOpt = torch.optim.AdamW(classifierHeadP, lr=baseLR, weight_decay=baseWeightDecay)
        self.deepConvOpt = torch.optim.AdamW(deepConvBlocksP, lr=baseLR, weight_decay=baseWeightDecay)
        self.shallowConvOpt = torch.optim.AdamW(earlyConvBlocksP, lr=baseLR/scaleFactor, weight_decay=baseWeightDecay * scaleFactor)

        # Warmup phase: freeze the entire model, and unfreeze only the classifier
        for param in self.model.parameters():
            param.requires_grad = False # prevents gradients from being tracked
        # we don't need to call eval() because we're controlling how the parameters are being adjusted using multiple optimizers
        # Only track gradients for the classifier
        for param in classifierHeadP:
            param.requires_grad = True


    def onEpochStart(self, epoch):
        """Called at the beginning of each epoch to change which features are trainable and which ones aren't, according to our fine-tuning strategy."""
        self.currentEpoch = epoch
        if epoch < self.epochUnfreezeThreshold:
            # PHASE 1: Warmup classification head only
            # Freeze all feature extractor parameters
            for name, param in self.model.named_parameters():
                if not any(name.startswith(prefix) for prefix in self.headAttr):
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            # Put the feature extractors in eval mode: DO NOT alter BN statistics (running mean, var) for first few epochs.
            self.model.train()
            for module in self.model.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
        else:
            # PHASE 2: Differential Unfreezing (inclusive of epoch = thresholdUnfreezeEpoch)
            # Unfreeze everything
            for param in self.model.parameters():
                param.requires_grad = True

            # Switch everything back to train mode so BN layers update to 64-batch data.
            self.model.train()

    def zero_grad(self):
        self.classifierOpt.zero_grad()
        self.shallowConvOpt.zero_grad()
        self.deepConvOpt.zero_grad()


    def step(self):
        # Only update the classifier's weights
        self.classifierOpt.step()
        if self.currentEpoch >= self.epochUnfreezeThreshold:
            self.shallowConvOpt.step()
            self.deepConvOpt.step()
#---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class EfficientNetScratchScheduler:
    """
    Custom LR scheduler to train efficientNet from scratch
    - for the first warmupEpochs: linear increase up to maxLR to prevent batchNorm destabilization
    - for the rest of the epochs, CosineAnnealing LR decay so it begins at maxLR for warmupEpochs and ends at minLR for maxEpochs
    """
    def __init__(self, warmupEpochs, maxEpochs, maxLR, minLR):
        self.warmupEpochs = warmupEpochs
        self.maxEpochs = maxEpochs
        self.maxLR = maxLR
        self.minLR = minLR
        self.minFrac = minLR/maxLR
    def getFrac(self, epoch):
        if epoch < self.warmupEpochs:
            if self.warmupEpochs == 0:
                return 1
            else:
                return self.minFrac + ((1 - self.minFrac)/ self.warmupEpochs) * epoch
        else:
            return (self.minLR + 0.5 * (self.maxLR - self.minLR) * (1 + math.cos(((epoch - self.warmupEpochs) * math.pi) / (self.maxEpochs - self.warmupEpochs)))) / self.maxLR
#---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def setupModel():
    if pipelineConfig["pipelineType"] == "baselineDownsampled":
        # Initialize the model that uses downsampled (224 ** 2) images.
        if pipelineConfig["modelType"] == "efficientNet_b0":
            if pipelineConfig["pretrained"]:
                model = models.efficientnet_b0(weights="DEFAULT")
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, numClasses)
                print("Successfully loaded EfficientNet B0 weights!")
                model = model.to(device)
                optimizer = FineTuningOptimizer(model, lr, weightDecay)
                LRScheduler = None  # Fine-tuning does not require an LR scheduler
            else:
                model = models.efficientnet_b0(weights=None)  # Do not load imageNet weights right now
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, numClasses)
                print("Successfully loaded EfficientNet backbone (without ImageNet 1K weights)")
                model = model.to(device)
                # Set up optimizer and scheduler
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weightDecay)
                LRScheduler = LambdaLR(optimizer, EfficientNetScratchScheduler(5, epochs, lr, 1e-5).getFrac)
        elif pipelineConfig["modelType"] == "retFound":
            assert pipelineConfig["pretrained"], "Model retFound cannot be trained from scratch."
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

            model = model.to(device)
            # Optimizer operates according to custom lambda for retFound
            optimizer = torch.optim.AdamW(list(model.head.parameters()), lr=lr, weight_decay=weightDecay)
            LRScheduler = LambdaLR(optimizer, utils_local.retFoundLRLambda)
        elif pipelineConfig["modelType"] == "resNet_18":
            if pipelineConfig["pretrained"]:
                model = torchvision.models.resnet18(weights="DEFAULT")
                model.fc = nn.Linear(model.fc.in_features, numClasses)
                model = model.to(device)
                optimizer = FineTuningOptimizer(model, lr, weightDecay)
                LRScheduler = None
            else:
                model = torchvision.models.resnet18()
                model.fc = nn.Linear(model.fc.in_features, numClasses)
                model = model.to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weightDecay)
                LRScheduler = LambdaLR(optimizer, EfficientNetScratchScheduler(10, epochs, lr, 1e-5).getFrac)
    elif pipelineConfig["pipelineType"] == "baselineUpsampled":
        # Initialize the model that uses the upsampled images (2464 ** 2)
        if pipelineConfig["pipelineType"] == "preTrained":
            assert pipelineConfig["modelType"] == "efficientNet_b0"
            # Pretrained EfficientNet implementation for quick prototyping of upsampled baseline
            model = models.efficientnet_b0(weights="DEFAULT")
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, numClasses)
            model = model.to(device)
            for name, param in model.named_parameters():
                if "classifier" not in name:
                    param.requires_grad = False
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_Decay=weightDecay)
            LRScheduler = None
        else:
            # TODO: Implement LRScheduler for ResNet + upsampled model for efficientNet later as well, focus on just resnet for now
            assert pipelineConfig["modelType"] == "resNet_18"

            # OPTION 1: Multiple instance learning (batch size = 16 or 32)
            # featureExtractor = torchvision.models.resnet18()
            # model = mil.MILModel(embedDims, pool, classifierHiddenDims, numClasses, featureExtractor).to(device)
            # optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weightDecay)
            # LRScheduler = None

            # OPTION 2: Single instance gradient accumulation
            model = torchvision.models.resnet18()
            model.fc = nn.Linear(model.fc.in_features, numClasses)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weightDecay)
            LRScheduler = LambdaLR(optimizer, EfficientNetScratchScheduler(10, epochs, lr, 1e-5).getFrac)

            # For either options 1 or 2, need to replace batchnorm with group norm. EMAs will destabilize training with small batch sizes.
            # Recursively replace all BatchNorm2d layers with GroupNorm
            def replace_bn_with_gn(module):
                for name, child in module.named_children():
                    if isinstance(child, nn.BatchNorm2d):
                        # 32 groups is the standard replacement for ResNet: https://arxiv.org/abs/1803.08494
                        setattr(module, name, nn.GroupNorm(32, child.num_features))
                    else:
                        # Recursive case
                        replace_bn_with_gn(child)

            replace_bn_with_gn(model)
            model = model.to(device)
            model = torch.compile(model)
    else:
        if pipelineConfig["modality"] == "weights" or pipelineConfig['modality'] == "activations":
            # INR encoder and classifier for weight and activation space
            encoder = DeepSetEncoder(
                hiddenRows=INRRows,
                hiddenColumns=INRCols,
                hiddenLayers=INRLayers,
                branchHiddenDims=branchedPath,
                embeddingDims=embedDims,
                pool=("globalMax", "globalMax"),  # We recommend using globalMax for both stages for rapid convergence.
                compression="one-shot",
                preEmbedDim=preEmbedDims,
                fusedPath=fusedPath,
                normType="none"
            ).to(device)
        elif pipelineConfig['modality'] == "weights_gridLocalized":
            encoder = ICN.ICN(INRFeatures, INRLayers, embedDims, True, pipelineConfig["activationType"]).to(device)

            # Disable pretraining, we've shown that it doesn't help.

            # if args.dataset != "imagenette2":
            #     # PRETRAINING SETUP
            #     pretrained_state_dict = torch.load("/home/hayagjey/Desktop/INR_CFPs/INR_main/imagenette2_res_assets/classifier_assets/debugging/trainModel_save_5.pth", map_location="cuda")
            #     encoder.load_state_dict(pretrained_state_dict["encoderWeights"])
            #     print(f"Line 563: Loaded imagenette encoder weights from state dict")
        else:
            raise ValueError(f"Unknown modality for pipeline type INR: {pipelineConfig["modality"]}")

        classifier = FCClassifier(hiddenDims=ClassifierHiddenDims, numClasses=numClasses).to(
            device)  # Modify Output Logits Param if needed. USED
        model = DownstreamModel(encoderModel=encoder, classifierModel=classifier)

        # if pipelineConfig['modality'] == "weights_gridLocalized" and args.dataset != "imagenette2":
        #     print(f"Line 572: IMAGENETTE PRETRAINING: Setting up different param groups for encoder and classifier...")
        #     optimizer = torch.optim.Adam(list(classifier.parameters()), lr=lr,
        #                              weight_decay=weightDecay)
        #     optimizer.add_param_group({
        #         'params': list(encoder.parameters()), 
        #         'lr': lr/10, 
        #         'weight_decay': weightDecay
        #     })
        # else:
        
        optimizer = torch.optim.Adam(list(classifier.named_parameters()) + list(encoder.named_parameters()), lr=lr, weight_decay=weightDecay)
        
        LRScheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    # See EncClassDataset.__init__() and __getitem__(), line 780 onwards.
    # Weights are stacked WITHIN the dataset. Activations are computed in the training loop for the encoder and classifier.
    # The training loop requires a persistent INR model for this.
    if pipelineConfig["pipelineType"] == "INR" and pipelineConfig["modality"] == "activations":
        from modules import models as INRFactory
        persistentINRModel = INRFactory.get_INR(
            "wire",
            in_features=2,
            out_features=3,
            hidden_features=192,
            hidden_layers=4,
            outermost_linear=True,
            RBFKernelSetup={
                "use": False,
                "W": -1,
                "H": -1,
                "anisotropic": True,
                "trainable": True
            },
            bias=True,
            complex=False,
            rngSeed=42,
            w_0=10,
            s_0=30,
            hyperparameters_trainable=False,
            prior_path=None
        ).to(device)
    else:
        persistentINRModel = None

    # Loss function weights redefined for v3 dataset image counts.
    # TODO: Change the weight tensor for the focal loss when working with different classifier configurations
    # AMD against normal: torch.tensor([3112/(2 * 485), 3112/(2 * 2627)])
    # DR against normal: torch.tensor([20370/(2 * 17743), 20370/(2 * 2627)])
    # Glaucoma against normal: torch.tensor([5663/(2 * 3036), 5663/(2 * 2627)])
    # Cataracts against normal: torch.tensor([3068/(2 * 441), 3068/(2 * 2627)])
    # Myopia against normal: torch.tensor([3155/(2 * 528), 3155/(2 * 2627)])
    # imagenette2 pretraining/standalone classification: torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    # Softmax multiclass with all images: torch.tensor([24860/(6 * 485), 24860/(6 * 17743), 24860/(6 * 3036), 24860/(6 * 441), 24860/(6 * 528), 24860/(6 * 2627)])
    # v3 undersampling not undertaken yet
    if args.dataset == "imagenette2":
        weights = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    elif args.dataset == "drsubset":
        weights = torch.tensor([3155/(2 * 528), 3155/(2 * 2627)]) # balanced dataset of dr/normal for grid testing
    else:
        weights = torch.tensor([1, 1]) # For training the dr subset images on 384^2 INRs.
        # weights = torch.tensor([5663/(2 * 3036), 5663/(2 * 2627)]) # DR vs normal, modify as needed

    criterion = CrossEntropyFocalLoss(weights, 0, 0, numClasses, labelSmoothing)

    print(f"Number of parameters = {sum(p.numel() for p in model.parameters())}")
    # Return the setup
    return model, persistentINRModel, optimizer, LRScheduler, criterion
#---------------------------------------------------------------------------------------------------------------------------------------
# State-less model class that can probe a base INR model
class INRProber(nn.Module):
    def __init__(self, baseModel, posEncode: bool, useInputLayerActivations: bool):
        super().__init__()
        self.baseModel = baseModel
        self.posEncode = posEncode
        self.startLayerIdx = 0 if useInputLayerActivations else 1
        self.endLayerIdx = baseModel.hidden_layers + 1

    def forward(self, probeCoords: torch.Tensor) -> torch.Tensor:
        layerWiseAct = []
        layerInput = probeCoords
        for i, thisLayer in enumerate(self.baseModel.net):
            with torch.no_grad():
                layerInput = thisLayer(layerInput)
            if self.startLayerIdx <= i < self.endLayerIdx:
                if self.posEncode:
                    layerWiseAct.append(torch.cat([layerInput, probeCoords], dim=2))
                else:
                    layerWiseAct.append(layerInput)
        # Stack across the layer dimension; shape (INRLayers, INRRows, INRCols)
        activations = torch.cat(layerWiseAct, dim=0)
        return activations

def processBatchActivations(persistentINRModel,
                            stackedWeightDict: dict[str, torch.Tensor],
                            probeCoords: torch.Tensor,
                            reshuffleCoords:bool = False,
                            augmentBatch: bool = False, 
                            labels: torch.Tensor | None = None,
                            useInputLayerActivations: bool = False,
                            posEncode: bool = False) -> torch.Tensor:
    """
    Helper function that computes activations for a persistent INR model in the training loop.
    params:
    1. persistentINRModel: Reference to the INR model used to compute the activations. This model is preserved through the training loop to avoid model init overhead.
    2. batchINRWeights: the stacked weight dictionary containing key value pairs where keys are all the keys in each INR's weight dict and values are the stacked tensors from each image's INR weights.
    3. probeCoords: Reference to the normalized coordinate tensor generated in the training loop
    4. reshuffleCoords: Whether to reshuffle probe coords locally for each batch or not (overfitting measure)
    5. augmentBatch: Whether to apply data augmentation by applying affine transforms to the coordinates
    6. labels: required if augmentBatch is enabled (to match the augmented training examples to their right gt class)
    7. useInputLayerActivations: bool - whether to use input layer activations (which have the same dims as those of the hidden layers) or not
    8. posEncode: If enabled, the coordinate meshgrid will be stacked at the end of the activation hidden features.
    output:
        INRTensor: Output tensor of size (batchSize (or batchSize + augmentedSize if augmentBatch is enabled),
                                          INRLayers (or INRLayers + 1 if useInputLayerActivations is enabled),
                                          K (globals['INRRows']),
                                          INRCols (or INRCols + 2) if useInputLayer) representing INR activations
    """

    # Sanity checks
    assert (not augmentBatch or labels), f"If augment batch is enabled, labels need to be passed in."

    # As long as augment is not implemented
    if augmentBatch:
        raise NotImplementedError(f"Data augmentation for activations is pending implementation.")


    # Step 1: Reshuffle the probe coords if needed
    if reshuffleCoords:
        # Shape is (1, INRRows, 2). Reshuffle in place
        permutation = torch.randperm(INRRows)
        probeCoords = probeCoords[:, permutation, :]


    # Step 2: Wrap the base model in the probing class
    prober = INRProber(persistentINRModel, posEncode, useInputLayerActivations)

    # Step 3: use vmap and torch.func to process all batchsize forward passes in parallel
    def probeFunction(batchedParams, coords):
        return functional_call(prober, batchedParams, args=(coords, ))
    batchedProbe = vmap(probeFunction, in_dims=(0, None)) # broadcast coords across batchsize
    # Execute
    batchTensor = batchedProbe(stackedWeightDict, probeCoords)

    return batchTensor

#---------------------------------------------------------------------------------------------------------------------------------------
# STEP 3: TRAINING LOOP
def train(trainModel, persistentINRModel, optimizer, LRScheduler, criterion, trainDataLoader:DataLoader, assetsDir, evaluateVal=False, valDataLoader=None, testDataLoader=None, plotLossEMAS=False, smoothing=1.00):

    print("Starting Training Process....")
    # Initialize the training loss array(s)
    trainLossArr = []
    if plotLossEMAS:
        trainLossEMAArr = []

    # Sanity check the persistentINR model to ensure the INR factory returned it correctly
    if pipelineConfig["pipelineType"] == "INR" and pipelineConfig["modality"] == "activations":
        assert persistentINRModel is not None
        # Generate probe coordinates
        probeCoords = genCoordinates(probeGridWidth, probeGridHeight).to(device)  # (1, INRRows, 2)
        print(f"Persistent INR initialization successful. Activations will be computed during training.")

    # Since efficientNet's special optimizer has the on_epoch_start() function that isn't present in other optimizers, we need to figure out if this attribute is present
    # If it is not, then default to a lambda that takes the epoch and does nothing with it
    onEpochStart = getattr(optimizer, "onEpochStart", lambda thisEpoch: None)

    # evaluateVal automatically enables validation loss tracking and recall tracking. Change the tracking metric below.
    # Initialize the validation loss and metric arrays.

    if evaluateVal:
        trackingMetric = "auc" # TODO: Make the tracking metric a global variable.
        print(f"Validation evaluation is enabled: loss and metric of choice ({trackingMetric}) will be tracked.")
        valLossArr = []
        valPerClassMetricArr = []
        valMacroMetricArr = []
        if plotLossEMAS:
            valLossEMAArr = []
            valPerClassMetricEMAArr = []
            valMacroMetricEMAArr = []

    # Define training parameters here to avoid if (baseline)... inside the loop.
    epochArr = [i for i in range(epochs)]

    # Early stopping Mechanism: re-engineered to be compatible with baseline as well
    esObject = EarlyStopping(minEpochs, 35, 0.3, slopeEpsilon=1e-4)

    # Checkpointing metric: Validation Accuracy (must be changed here manually, no global variable)
    if checkpoint:
        checkpointMetric = "auc" # TODO: Change this into a global variable later
        print(f"Validation checkpoint for INR classifier on {checkpointMetric} is enabled.")
        bestModel_stateDict = None
        bestEpoch = 0
        bestCheckpointMetric = float("-inf")

    # Save the progress of the model at the end of each epoch
    previousModelPath: str | None = None

    # Buffers to hold test set AUCs, micro accuracies for test set pseudo checkpointing - Imagenette
    if args.dataset == "imagenette2":
        testMicroAccuracies = []
        testAUCs = []


    epochPBar = tqdm(range(epochs), desc="Training Epochs")
    for epoch in epochPBar:
        # Set models to update batch norm and use dropout depending on the configuration and pretraining.
        onEpochStart(epoch)  # For pretrained efficientNet
        if pipelineConfig["pipelineType"] == "INR" or not pipelineConfig["pretrained"]:
            trainModel.train()
            # Update BN and use dropout for Encoder + Classifier and models that are not being pretrained
            # Eg: EfficientNet scratch or ResNet 18 scratch
        totalTrainLoss = 0

        # Configure gradient accumulation (gradient accumulation)
        assert batchSize <= effBatchSize, f"Cannot accumulate gradients in less than one forward pass (actual batch size is more than simulated)"
        updateFrequency = effBatchSize // batchSize
        # eg: images = 2000, batchsize = 5, effbatchsize = 20: need to backprop every 4 batches

        # Backpropagation on training set
        for batchIdx, (thisX, thisY, _, _) in enumerate(trainDataLoader):
            if pipelineConfig["pipelineType"] == "INR" and pipelineConfig["modality"] == "activations":
                # Need to generate the activations within the training loop
                thisX = processBatchActivations(
                    persistentINRModel,
                    {
                        k: v[thisX].to(device, non_blocking=True)
                        for k, v in trainDataLoader.dataset.stackedINRWeightDict.items()
                    },
                    probeCoords,
                    reshuffleCoords=True,
                    augmentBatch=False,
                    labels=thisY,
                    useInputLayerActivations=False,
                    posEncode=False
                )
            else:
                # The shapes below are for INR, not baselines.
                thisX = thisX.to(device, non_blocking=True) # (b, 4, 512, 513)
            thisY = thisY.to(device, non_blocking=True) # The dataloaders are either __init__'ing everything on CUDA or pinned memory depending on nonBaselineOption, so this is safe in all cases.
            thisYHat = trainModel(thisX)

            # Calculate the loss for the micro batch
            microBatchLoss = criterion(thisYHat, thisY, epoch)
            # Scale it down from the minibatch to the microbatch level to average gradients
            microBatchLoss /= updateFrequency
            microBatchLoss.backward()
            totalTrainLoss += microBatchLoss.item()

            # Carry out backprop once every updateFrequency steps
            if (batchIdx + 1) % updateFrequency == 0 or batchIdx == len(trainDataLoader) - 1:
                optimizer.step()
                optimizer.zero_grad() # Reset the gradients

            epochPBar.set_postfix(training_batch_num=batchIdx, training_batches=len(trainDataLoader))

        avgLoss = totalTrainLoss * updateFrequency / len(trainDataLoader)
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
            # Do not update running mean and variance
            trainModel.eval()
            avgValLoss, _, _, _, _, _, valPerClassMetrics, _, valMacroMetrics, _ = eval(trainModel, persistentINRModel, valDataLoader, device)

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
            # print(f"Macro {trackingMetric} at epoch {epoch} = {valMacroMetrics[trackingMetric]} | Validation loss: {avgValLoss}")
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
            epochPBar.set_postfix(training_loss=avgLoss, validation_loss=avgValLoss, validation_macro_metric=valMacroMetrics[trackingMetric])

        # Update the progress bar with the latest losses and metrics
        epochPBar.set_postfix(training_loss=avgLoss)
        # Checkpointing logic
        if checkpoint:
            if valMacroMetrics[checkpointMetric] > bestCheckpointMetric:
                bestCheckpointMetric = valMacroMetrics[checkpointMetric]
                bestModel_stateDict = copy.deepcopy(trainModel.state_dict())
                bestEpoch = epoch

                # Save this model right away to be able to restart training if it ends abruptly
                if previousModelPath is not None:
                    os.remove(previousModelPath)
                previousModelPath: str = f"{assetsDir}/trainModel_checkpoint_{bestEpoch}.pth"
                torch.save(bestModel_stateDict, previousModelPath)


        # Compute test metrics at each epoch and store
        if args.dataset == "imagenette2":
            trainModel.eval()
            avgTestLoss, _, _, _, _, _, testPerClassMetrics, testMicroMetrics, testMacroMetrics, _ = eval(trainModel, persistentINRModel, testDataLoader, device)
            testMicroAccuracies.append(testMicroMetrics["accuracy"])
            testAUCs.append(testMacroMetrics["auc"])


            os.chdir(assetsDir)
            with open("imagenette_2_pseudocheckpointing.txt", "a") as f:
                f.write(f"\n EPOCH {epoch} | Test Loss: {avgTestLoss} | Test Micro Accuracy: {testMicroMetrics["accuracy"]} | Test Macro AUC: {testMacroMetrics["auc"]}")
            # Save the model's state dictionary
            torch.save(trainModel.state_dict(), f"{assetsDir}/debugging/trainModel_save_{epoch}.pth")

        # Early stopping logic
        verdict = esObject.update(avgLoss)
        if verdict:
            trainedFor = epoch + 1
            epochArr = epochArr[:epoch + 1]
            break
        trainedFor = epochs


    # Plot test set pseudo-checkpointing metrics
    if args.dataset == "imagenette2":
        idx_maxAUC = float(np.argmax(np.array(testAUCs)))
        idx_maxMicroAccuracy = float(np.argmax(np.array(testMicroAccuracies)))
        plt.plot(epochArr, testMicroAccuracies, color="blue", label="Test Micro Accuracies")
        plt.plot(epochArr, testAUCs, color="red", label="Test Macro AUCs")
        plt.title("Imagenette2 Pseudo-checkpointing on test set")
        plt.xlabel("Epoch")
        plt.ylabel("Metric")
        plt.axvline(x=idx_maxAUC, color="red")
        plt.axvline(x=idx_maxMicroAccuracy, color="blue")
        plt.legend(loc='best')
        plt.savefig(f"{assetsDir}/testSet_pseudocheckpointing.png")
        with open("imagenette_2_pseudocheckpointing.txt", "a") as f:
            f.write(f"Micro accuracy checkpoint: {idx_maxMicroAccuracy} | AUC checkpoint: {idx_maxAUC}")


    # ------------------------------------------------------------------------------------------------------------------
    # PLOTTING the loss and metrics
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(14, 10))

    axes[0, 0].plot(epochArr, trainLossArr, color="blue")
    axes[0, 0].set_title("Cross Entropy Training Loss vs. Epoch")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Training Loss")
    axes[0, 0].grid(True)
    if evaluateVal:
        axes[0, 1].plot(epochArr, valLossArr, color="red")
        axes[0, 1].set_title("Cross Entropy Validation Loss vs. Epoch")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Validation Loss")
        axes[0, 1].grid(True)
    if plotLossEMAS:
        axes[1, 0].plot(epochArr, trainLossEMAArr, color="green")
        axes[1, 0].set_title(f"Cross Entropy Training Loss vs. Epoch (EMA smoothing = {smoothing})")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Training Loss (EMA)")
        axes[1, 0].grid(True)
        if evaluateVal:
            axes[1, 1].plot(epochArr, valLossEMAArr, color="purple")
            axes[1, 1].set_title(f"Cross Entropy Validation Loss vs. Epoch (EMA smoothing = {smoothing})")
            axes[1, 1].set_xlabel("Epoch")
            axes[1, 1].set_ylabel("Validation Loss (EMA)")
            axes[1, 1].grid(True)

    os.chdir(assetsDir)
    plt.savefig("CELossTrend.png", dpi=300, bbox_inches='tight')

    # Display and save the tracked metric on the validation set.
    if evaluateVal:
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

    # Save the models: best (for checkpointing) and final
    if checkpoint:
        torch.save(bestModel_stateDict, f"{assetsDir}/checkpoint/trainModel_checkpoint_{bestEpoch}.pth")
    torch.save(trainModel.state_dict(), f"{assetsDir}/final/trainModel_final_{trainedFor}.pth")

    # Save training hyperparameters
    (trainInformationDict := {
        "lr": lr,
        "lrScheduler": type(LRScheduler),
        "batchSize": batchSize,
        "maxEpochs": epochs,
        "weightDecay": weightDecay,
        "validationTracking": evaluateVal,
        "trackedMetric": trackingMetric if evaluateVal else None,
        "checkpoint": checkpoint,
        "checkpointMetric": checkpointMetric if checkpoint else None,
        "checkpointEpoch": bestEpoch if checkpoint else None,
        "trainedFor": trainedFor,
        "seed": seed
    }).update(pipelineConfig)

    if pipelineConfig["pipelineType"] in ["baselineUpsampled", "baselineDownsampled"]:
        trainInformationDict["trainableParams"] = [thisName for thisName, thisParam in trainModel.named_parameters() if thisParam.requires_grad]
    else:
        trainInformationDict["INRLayers"] = INRLayers
        trainInformationDict["INRFeatures"] = INRFeatures
        trainInformationDict["encoderType"] = type(trainModel.encoderModel)
        trainInformationDict["classifierType"] = type(trainModel.classifierModel)
        if pipelineConfig["modality"] == "weights" or pipelineConfig["modality"] == "activations":
            trainInformationDict["encoderBranchedPath"] = branchedPath
        trainInformationDict["embedDims"] = embedDims
        trainInformationDict["classifierHiddenDims"] = ClassifierHiddenDims

    with open("trainInformation.pkl", "wb") as f:
        pkl.dump(trainInformationDict, f)


    # Returning from function: Return the final model (trainModel), and instantiate another model and populate it with bestModel_stateDict
    if checkpoint:
        bestModel, _, _,  _, _ = setupModel()
        bestModel.load_state_dict(bestModel_stateDict)
    else:
        bestModel = None

    return trainModel, bestModel # Final model, best model

#------------------------------------------------------------------------------------------------------------
# STEP 4: Evaluate
def eval(model, persistentINRModel, dataLoader, device, specialPCA=False, specialPCAMSEWeight=0):
    """
    model: list[nn.module]|nn.module: the model(s) to evaluate the dataset on
    persistentINRModel: The INR model to generate activations on the fly
    dataLoader: dataLoader object containing data points wth ground truth
    device: cpu/cuda
    specialPCA: If the callee is PCA encoder with two output branches (latent, rec), the eval() function is adapted accordingly.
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
    if specialPCA:
        model[0].eval()
        model[1].eval()
    else:
        model.eval()
    criterion = torch.nn.CrossEntropyLoss() # Unweighted Cross Entropy loss

    # Set up for probing
    if pipelineConfig["pipelineType"] == "INR" and pipelineConfig["modality"] == "activations":
        probeCoords = genCoordinates(probeGridWidth, probeGridHeight).to(device)  # (1, INRRows, 2)
    with torch.no_grad():
        for thisX, thisY, thisImagePath, thisImageKey in dataLoader:
            if pipelineConfig["pipelineType"] == "INR" and pipelineConfig["modality"] == "activations":
                # Need to generate the activations within the training loop
                thisX = processBatchActivations(
                    persistentINRModel,
                    {
                        k: v[thisX].to(device, non_blocking=True)
                        for k, v in dataLoader.dataset.stackedINRWeightDict.items()
                    },
                    probeCoords,
                    reshuffleCoords=False,
                    augmentBatch=False,
                    labels=thisY,
                    useInputLayerActivations=False,
                    posEncode=False
                )
            else:
                # The shapes below are for INR, not baselines.
                thisX = thisX.to(device, non_blocking=True) # (b, 4, 512, 513)
            thisY = thisY.to(device, non_blocking=True)
            allPaths.extend(thisImagePath) # thisImagePath is a tuple, append all the elements to allPaths individually
            allImageKeys.extend(thisImageKey)
            # B, L, D1, D2 = thisX.shape
            # thisX = thisX.permute(0, 2, 1, 3).reshape(B, D1, L * D2)
            if specialPCA:
                PCAEncoder, PCAClassifier = model[0], model[1]
                batchLatent, batchRec = PCAEncoder(thisX)
                batchlogits = PCAClassifier(batchLatent)
                batchLoss = criterion(batchlogits, thisY) + specialPCAMSEWeight * torch.norm(batchRec - thisX, dim=1, keepdim=False).mean()
            else:
                batchlogits = model(thisX) # (batchSize, numClasses)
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
    metric = MulticlassAUROC(num_classes=numClasses, average='none').to(device)
    auc = metric(allLogits, allLabels.cuda())


    perClassMetrics = {
        "accuracy": (classTPs + classTNs)/(classTPs + classFNs + classFPs + classTNs),
        "sensitivity": (classTPs / (classTPs + classFNs)),
        "precision": (classTPs/(classTPs + classFPs)),
        "specificity": (classTNs / (classTNs + classFPs)),
        "f1": ((2 * classTPs) / (2 * classTPs + classFPs + classFNs)),
        "auc": auc.cpu().numpy()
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

    return averageLoss, allPreds, allLabels, allPaths, allImageKeys, allLogits, perClassMetrics, overallMicroMetrics, overallMacroMetrics, confusionMatrix
#------------------------------------------------------------------------------------------------------------
# Step 6: Log and Save Metrics
def log_metrics(metrics_tuple, dataset_name, assetsDir, specialPermute:None|list[str]=None, filePrefix=""):
    # Extract the data from the metrics tuple
    averageLoss, allPreds, allLabels, allPaths, allImageKeys, allLogits, perClassMetrics, overallMicroMetrics, overallMacroMetrics, confusionMatrix = metrics_tuple

    # Build the formatted string
    metrics_string = f"""
    ---{dataset_name}--- INR Classification Metrics:\n
    Pipeline type: {pipelineConfig["pipelineType"]}
    Data Modality for Evaluation: {pipelineConfig["modality"]}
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
    file_path = os.path.join(assetsDir, f"{filePrefix}{dataset_name.lower()}Metrics.txt")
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
                f.write(f"{int(thisKey):<15} | {str(thisPath):<135} | {pred_name:<25} | {true_name:<25}\n")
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
    image_path = os.path.join(assetsDir, f"{filePrefix}{dataset_name.lower()}ConfusionMatrix.png")
    try:
        plt.savefig(image_path, dpi=300)
    except Exception as e:
        print(f"Error saving {dataset_name} confusion matrix to file: {e}\n")
    else:
        print(f"Successfully saved {dataset_name} confusion matrix to {image_path}\n")

    os.chdir(assetsDir)
    # TODO: For AUROC significance test - uncomment when you don't need to save preds and logits
    # Canonicalize the preds and logits according to their INR key
    indices = torch.argsort(torch.tensor(allImageKeys))
    torch.save(allLabels[indices], f"{filePrefix}{dataset_name.lower()}_ordered_labels.pt")
    torch.save(allLogits[indices], f"{filePrefix}{dataset_name.lower()}_ordered_logits.pt")
    with open(f"{filePrefix}{dataset_name.lower()}_ordered_filePaths.pt", "wb") as f:
        pkl.dump(np.array(allPaths)[indices].tolist(), f)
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
    trainModel, persistentINRModel, optimizer, LRScheduler, criterion = setupModel()

    # TODO: Uncomment these lines if you want to train the model. Comment them if you want to use the saved model in assetsDir
    finalModel, checkpointModel = train(trainModel, persistentINRModel, optimizer, LRScheduler, criterion, trainDataloader, assetsDir, evaluateVal=False if args.dataset == "imagenette2" else True, valDataLoader=valDataLoader, testDataLoader=testDataLoader if args.dataset == "imagenette2" else None, plotLossEMAS=True, smoothing=0.1)
    # TODO: Stop uncommenting here

    # # # # # TODO: Comment these lines out if you want to train the model, otherise it will use the saved model.
    # modelFPath = "/home/hayagjey/Desktop/INR_CFPs/INR_main/baselineUpsampled_classifier_assets/resNet_18 (Scratch)/Bilinear Upsampled - DR vs. Normal/checkpoint/trainModel_checkpoint_52.pth"  # SPECIFY
    # if modelFPath is None:
    #     raise AssertionError("Please specify the model you want to load for standalone evaluation.")
    # stateDict = torch.load(modelFPath, map_location=device)
    # trainModel.load_state_dict(stateDict)
    # checkpointModel = trainModel
    # finalModel = trainModel
    # # # # # TODO: stop commenting here

    # Final evaluation and save
    if checkpoint:
        trainMetrics = eval(checkpointModel, persistentINRModel, trainDataloader, device)
        log_metrics(trainMetrics, "train_checkpoint", f"{assetsDir}/checkpoint")
        testMetrics = eval(checkpointModel, persistentINRModel, testDataLoader, device)
        log_metrics(testMetrics, "test_checkpoint", f"{assetsDir}/checkpoint")
        if args.dataset != "imagenette2":
            valMetrics = eval(checkpointModel, persistentINRModel, valDataLoader, device)
            log_metrics(valMetrics, "val_checkpoint", f"{assetsDir}/checkpoint")

    # Save the final model regardless. If checkpointing is enabled both are saved in their own subdirectories.
    # TODO: Remove the comments here when re-training downstream task.
    trainMetrics = eval(finalModel, persistentINRModel, trainDataloader, device)
    log_metrics(trainMetrics, "train_final", f"{assetsDir}/final")
    testMetrics = eval(finalModel, persistentINRModel, testDataLoader, device)
    log_metrics(testMetrics, "test_final", f"{assetsDir}/final")
    if args.dataset != "imagenette2":
        valMetrics = eval(finalModel, persistentINRModel, valDataLoader, device)
        log_metrics(valMetrics, "val_final", f"{assetsDir}/final")

    # # EVALUATE ACROSS RESOLUTION COHORTS
    # pickleDir = utils_local.getFilePath(
    #         datasetType=DATASETTYPE,
    #         visualizer=isVisualizer,
    #         stage="INR",
    #         purpose="DB",
    #         splitType=None,
    #         DBsub="pickle"
    #     ) / "dbConfig.pkl"
    # datasetObject: DatasetDB = DatasetDB.from_pkl(pickleDir)
    # testLoaders_res = datasetObject.getSplitDataLoaders("test", "resolution", 4, batchSize, device, pipelineConfig)
    # for i, thisLoader in enumerate(testLoaders_res):
    #     minRes = thisLoader.minRes
    #     maxRes = thisLoader.maxRes
    #     prefix = f"({i}, {minRes}, {maxRes})"
    #     metrics = eval(checkpointModel, persistentINRModel, thisLoader, device)
    #     log_metrics(metrics, f"test_cohort_resolution", f"{assetsDir}/cohorts", filePrefix=prefix)

    # # EVALUATE ACROSS SEVERITY COHORTS
    # pickleDir = utils_local.getFilePath(
    #         datasetType=DATASETTYPE,
    #         visualizer=isVisualizer,
    #         stage="INR",
    #         purpose="DB",
    #         splitType=None,
    #         DBsub="pickle"
    #     ) / "dbConfig.pkl"
    # datasetObject: DatasetDB = DatasetDB.from_pkl(pickleDir)
    # testLoaders_severity = datasetObject.getSplitDataLoaders("test", "severity", 5, batchSize, device, pipelineConfig)
    # for i, thisLoader in enumerate(testLoaders_severity):
    #     prefix = f"severity_{thisLoader.severity}"
    #     metrics = eval(checkpointModel, persistentINRModel, thisLoader, device)
    #     log_metrics(metrics, f"test_cohort_severity", f"{assetsDir}/cohorts", filePrefix=prefix)

    # # Dimensionality reduction for encoder starts here
    # assetsDir = utils_local.getFilePath(
    #         datasetType=DATASETTYPE,
    #         visualizer=isVisualizer,
    #         stage="classifier",
    #         purpose="metrics",
    #         splitType=None,
    #         DBsub=None
    #     )
    # os.chdir(str(assetsDir)) # Encoder model lives here
    # encoderDict = torch.load("encoder.pth", map_location=device)
    # encoder.load_state_dict(encoderDict)
    # plotLatent(encoder, testDataLoader, 5, 3, assetsDir, "PCA")

    # OUTPUT LOGGING
    end = datetime.now()
    print(f"END DATE AND TIME: {end}")
    print(f"EXECUTION TIME: {end - start}")
    print("END OF LOG")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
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












