"""
PCA Implementation for INR weight space classification

"""
import torchmetrics

print("Starting PCA classification...")
# Import important libraries
from dataset_generator import DatasetDB
import utils_local
import sklearn
import matplotlib.pyplot as plt
import numpy as np

from torch.utils.data import Dataset, DataLoader
from train_encoder_classifier import CrossEntropyFocalLoss, eval, log_metrics
from tqdm import tqdm
import torch
import torch.nn as nn
import contrastive_subspace_final

encoderType = "contrastive_pca" # pca or contrastive_pca or mlp
classifierType = "mlp" # lreg (logistic regression) or mlp

#----------------------------------------------------------------------------------------------------------------------
# PyTorch setup for MLP classifier on PCA features
# Dataset order: x, y, file path, INR image key
numClasses = 2
classNames = ["DR", "Normal"]
class PCADataset(Dataset):
    def __init__(self, features, labels, paths, keys):
        self.features = features
        self.labels = labels
        self.paths = paths
        self.keys = keys

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.paths[idx], self.keys[idx]


# PCA analog: encoder MLP that transforms the high dimensional feature vectors into a latent space
class FeatureEncoder(nn.Module):
    """
    PCA analog feature encoder. Neural network weights --> latent space.
    Instead of maximizing the variance along those latent dimensions, the model is trained end to end w the "classifier" i.e. classifier.
    """
    @staticmethod
    def activation_factory(act_fn: str) -> nn.Module:
        if act_fn == "relu":
            return nn.ReLU()
        else:
            # linear activation: don't do anything after the affine projection
            return nn.Identity()

    @torch.no_grad()
    def init_weights(self, Wtr, hiddenFeatures):
        # Initialize the weights of the first linear layer with the PCA eigenvectors
        # Starts off with the weights optimized for the PCA objective and representing an affine rotation/reflection into the lower dim subspace.

        if len(hiddenFeatures) == 0:
            W_0 = self.net.weight
        else:
            W_0 = self.net[0].weight

        eigenvector_n_components = W_0.shape[0] # output features of first layer; in features is data features
        # Wtr (m, featureDim) --> eigenvectors (featureDim, eigenvector_n_components) --> transpose and set to the weight

        _, _, _, eigenvectors = dual_pca(Wtr, {}, eigenvector_n_components)
        # Copy the transposed eigenvectors into the weight matrix
        W_0.copy_(eigenvectors.T, non_blocking=False)

    def __init__(self, Wtr, featureDim, hiddenFeatures, latentDim, activation='linear', batchNorm=False):
        """
        featureDim (int): Length of vectorized neural network weights.
        hiddenFeatures (list[int]): Hidden dimensions of encoder
        latentDim (int): output dimension, analogous to n_components of PCA.
        """
        assert activation in ['linear', 'relu'], f"Invalid activation option: {activation}"
        super().__init__()
        if len(hiddenFeatures) == 0:
            self.net = nn.Linear(featureDim, latentDim)
        else:
            # Input layer
            net = [
                nn.Linear(featureDim, hiddenFeatures[0], bias=False),
                self.activation_factory(activation)
            ]
            # Hidden layers
            for i in range(len(hiddenFeatures) - 1):
                net.extend([
                    nn.Linear(hiddenFeatures[i], hiddenFeatures[i + 1], bias=False),
                    self.activation_factory(activation),
                    nn.BatchNorm1d(hiddenFeatures[i + 1]) if batchNorm else nn.Identity()
                ])
            # Output layer
            net.append(nn.Linear(hiddenFeatures[-1], latentDim, bias=False))
            self.net = nn.Sequential(*net)

        # Initialize the weights with the eigenvectors
        self.init_weights(Wtr, hiddenFeatures)

    def forward(self, featureVector: torch.Tensor) -> torch.Tensor:
        # center data along feature dimension
        featureVector = featureVector - featureVector.mean(dim=0)
        return self.net(featureVector)


# Classifier MLP
class FeatureClassifier(nn.Module):
    def __init__(self, inputDim, hiddenFeatures, classes):
        super().__init__()
        # Input layer
        net = [
            nn.Linear(inputDim, hiddenFeatures[0]),
            nn.ReLU()
        ]
        # Hidden layers
        for i in range(len(hiddenFeatures) - 1):
            net.extend(
                [
                    nn.Linear(hiddenFeatures[i], hiddenFeatures[i + 1]),
                    nn.ReLU()
                ]
            )
        # Output layer
        net.append(nn.Linear(hiddenFeatures[-1], classes))
        self.net = nn.Sequential(*net)
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)

# Hyperparameters
lr = 1e-4
batchSize = 128
epochs = 200
encoderHiddenDims = [] # so MLP encoder goes from (n_features to n_components) directly if len(encoderHiddenDims) == 0
n_components = 50
classifierHiddenDims = [2]
weights = torch.tensor([20370/(2 * 17743), 20370/(2 * 2627)])
#----------------------------------------------------------------------------------------------------------------------
# Evaluate method for non-dataloader method = lreg or anything else that uses sklearn's native libraries
def evaluate(dataset_name, preds, gt, probs, dirToWrite):
    # expect them to have the same shape
    TP = ((preds == gt) & (preds == 0)).sum()
    FP = ((preds == 0) & (gt == 1)).sum()
    TN = ((preds == gt) & (gt == 1)).sum()
    FN = ((preds == 1) & (gt == 0)).sum()

    macroAcc = (TP + TN)/(TP + FP + TN + FN) # same for normal and DR
    microAcc = (preds == gt).mean()

    drRecall = TP/(TP + FN)
    normalRecall = TN/(TN + FP)
    macroRecall = (drRecall + normalRecall) / 2

    drPPV = TP / (TP + FP)
    normalPPV = TN / (TN + FN)
    macroPPV = (drPPV + normalPPV) / 2

    macroF1 = (2 * macroRecall * macroPPV)/(macroRecall + macroPPV)

    AUC = sklearn.metrics.roc_auc_score((gt == 0), probs[:, 0])
    # Invert the gt array so 0s in the original array become 1

    print("\nConfusion Matrix:")
    print(f"\n{'':<18} | {'Pred DR (0)':<15} | {'Pred Normal (1)':<15}\n")
    print("-" * 56)
    print(f"\n{'Actual DR (0)':<18} | {TP:<15} | {FN:<15}")
    print(f"\n{'Actual Normal (1)':<18} | {FP:<15} | {TN:<15}")
    print("-" * 56)

    print(f"\n--- {dataset_name} Evaluation Metrics ---")
    print(f"\nMicro Accuracy:  {microAcc:.4f}")
    print(f"\nMacro Accuracy: {macroAcc:.4f}")
    print(f"\nDR Recall (TPR): {drRecall:.4f}")
    print(f"\nNormal Recall:   {normalRecall:.4f}")
    print(f"\nMacro Recall:    {macroRecall:.4f}")
    print(f"\nDR PPV (Prec):   {drPPV:.4f}")
    print(f"\nNormal PPV:      {normalPPV:.4f}")
    print(f"\nMacro PPV:       {macroPPV:.4f}")
    print(f"\nMacro F1 Score:  {macroF1:.4f}")
    print(f"\nAUROC:           {AUC:.4f}")
    print("-" * 36)

    with open(f"{dirToWrite}/{dataset_name}_PCA_metrics.txt", "w") as f:
        f.write(f"PCA metrics (using sklearn):")
        f.write(f"Encoder type: {encoderType}")
        f.write(f"Classifier type: {classifierType}")
        f.write("\nConfusion Matrix:")
        f.write("\nConfusion Matrix:")
        f.write(f"\n{'':<18} | {'Pred DR (0)':<15} | {'Pred Normal (1)':<15}\n")
        f.write("-" * 56)
        f.write(f"\n{'Actual DR (0)':<18} | {TP:<15} | {FN:<15}")
        f.write(f"\n{'Actual Normal (1)':<18} | {FP:<15} | {TN:<15}")
        f.write("-" * 56)
    
        f.write(f"\n--- {dataset_name} Evaluation Metrics ---")
        f.write(f"\nMicro Accuracy:  {microAcc:.4f}")
        f.write(f"\nMacro Accuracy: {macroAcc:.4f}")
        f.write(f"\nDR Recall (TPR): {drRecall:.4f}")
        f.write(f"\nNormal Recall:   {normalRecall:.4f}")
        f.write(f"\nMacro Recall:    {macroRecall:.4f}")
        f.write(f"\nDR PPV (Prec):   {drPPV:.4f}")
        f.write(f"\nNormal PPV:      {normalPPV:.4f}")
        f.write(f"\nMacro PPV:       {macroPPV:.4f}")
        f.write(f"\nMacro F1 Score:  {macroF1:.4f}")
        f.write(f"\nAUROC:           {AUC:.4f}")
        f.write("-" * 36)
#----------------------------------------------------------------------------------------------------------------------
# Dataset and directory setup
pickleDir = utils_local.getFilePath("high", False, "INR", "DB", None, "pickle", "local")
metricsDir = "/home/hayagjey/Desktop/INR_CFPs/INR_main/PCA_assets"
datasetObject = DatasetDB.from_pkl(str(pickleDir / "dbConfig.pkl"))
print(datasetObject)

# Use the API to get INR feature vectors for train, and test.
dataloaderDict = datasetObject.getDataLoaders(
    pipelineConfig={
        "pipelineType": "INR",
        "modality": "featureVectors",
        "activationType": "wire",
        "modelType": None,
        "upsamplingType": None,
        "pretrained": None
    },
    batchSize=16,
    device="cpu"
)

def dual_pca(Wtr, Wheld, n_components): # PCA via the dual Gram (avoids the D x D cov)
    mu = Wtr.mean(0); Xtr = Wtr - mu
    ev, U = torch.linalg.eigh(Xtr @ Xtr.T)
    ev, U = torch.clip(ev.flip(-1), 0, None), U.flip(-1)
    A = U / torch.sqrt(ev + 1e-12)
    V = (Xtr.T @ A[:, :n_components])

    scores_tr = U[:, :n_components] * torch.sqrt(ev[:n_components] + 1e-12)
    scores_held = {
        c: (Wheld[c] - mu) @ V[:, :n_components] for c in Wheld
    }

    explained_var_prop = (ev[:n_components] * 100)/ev.sum()

    return explained_var_prop, scores_tr, scores_held, V, mu


torch.manual_seed(42)
trainFeatures, trainY, trainPaths, trainKeys = dataloaderDict["train"].values()
testFeatures, testY, testPaths, testKeys = dataloaderDict["test"].values()
valFeatures, valY, valPaths, valKeys = dataloaderDict["val"].values()

# Transpose the feature vectors and move them to GPU to fit PCA
trainFeatures = torch.from_numpy(trainFeatures.T).to("cuda") # (m_train, n_features)
testFeatures = torch.from_numpy(testFeatures.T) # (m_test, n_features)
valFeatures = torch.from_numpy(valFeatures.T) # (m_test, n_features)
#-------------------------------------------------------------------------------------------------------------------------------------------------------

# Initialize encoder type
if encoderType == "pca":
    # Fit the PCA to the training set
    explainedVariance, trainFeatures_proj, heldFeatures_proj, _ = dual_pca(trainFeatures.cuda(), {"test": testFeatures.cuda(), "val": valFeatures.cuda()}, n_components)
    testFeatures_proj = heldFeatures_proj["test"]
    valFeatures_proj = heldFeatures_proj["val"]

    plt.plot(np.arange(1, n_components + 1), explainedVariance.cpu().numpy())
    plt.xlabel("Principal components")
    plt.ylabel("Explained variance ratio")
    plt.savefig(f"{metricsDir}/screeplot.png")
    print(f"EXPLAINED VARIANCE PERCENTAGES for first {n_components} components: {explainedVariance} (total prop. of explained variance is {explainedVariance.sum()})")
elif encoderType == "contrastive_pca":
    trainFeatures_proj, heldFeatures_proj = contrastive_subspace_final.contrastive_pca_main(trainFeatures, torch.from_numpy(trainY).to("cuda"), {"test": testFeatures, "val": valFeatures}, {"test": testY, "val": valY}, n_components)
    testFeatures_proj = heldFeatures_proj["test"]
    valFeatures_proj = heldFeatures_proj["val"]
else:
    # encoder is an MLP
    # initialize the MLP
    encoderModel = FeatureEncoder(trainFeatures.cuda(), trainFeatures.shape[1], encoderHiddenDims, n_components, activation='linear', batchNorm=False).to("cuda")
#-------------------------------------------------------------------------------------------------------------------------------------------------------
# Downstream model architecture is conditioned on upstream encoder
if encoderType == "pca" or encoderType == "contrastive_pca":
    if classifierType == "lreg":
        # model runs on the cpu
        trainFeatures_proj = trainFeatures_proj.cpu().numpy()
        testFeatures_proj = testFeatures_proj.cpu().numpy()
        # Instantiate the logistic regression head
        model = sklearn.linear_model.LogisticRegression(class_weight='balanced', max_iter=1000)
        clf = model.fit(trainFeatures_proj, trainY)
        # Obtain predictions on the training and testing set
        # Obtain predictions on the training and testing set
        trainPreds = model.predict(trainFeatures_proj)
        testPreds = model.predict(testFeatures_proj)
        trainProbs = model.predict_proba(trainFeatures_proj)
        testProbs = model.predict_proba(testFeatures_proj)
        # testPreds and testY are (m_test, )
        # trainPreds and trainY are (m_train, )
        evaluate("train", trainPreds, trainY, trainProbs, metricsDir)
        evaluate("test", testPreds, testY, testProbs, metricsDir)
    elif classifierType == "mlp":
        # Instantiate the model

        # With random noise floor estimation, you cannot guarantee n_components features. Inspect the data to view the subspace dimension.
        n_components = trainFeatures_proj.shape[1]

        model = FeatureClassifier(n_components, classifierHiddenDims, numClasses).to("cuda")

        # Instantiate the dataset and dataloaders
        train_dataset = PCADataset(trainFeatures_proj.cuda(), torch.from_numpy(trainY).to("cuda"), trainPaths, trainKeys)
        train_dataloader = DataLoader(train_dataset, batch_size=batchSize, shuffle=True)
        test_dataset = PCADataset(testFeatures_proj.cuda(), torch.from_numpy(testY).to("cuda"), testPaths, testKeys)
        test_dataloader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=True)
        val_dataset = PCADataset(valFeatures_proj.cuda(), torch.from_numpy(valY).to("cuda"), valPaths, valKeys)
        val_dataloader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=True)

        # Loss fn + optimizer
        criterion = CrossEntropyFocalLoss(weights, 0, 0, numClasses, 0)
        optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)


        # Begin training
        trainLosses = []
        valLosses = []
        valAUCs = []
        epochPBar = tqdm(range(epochs), unit='epochs', desc='Fitting MLP to projected PCA features')
        AUCMetric = torchmetrics.classification.MulticlassAUROC(num_classes=numClasses).to("cuda")
        for epoch in epochPBar:
            epochTrainLoss = 0
            for thisX, thisY, _, _ in train_dataloader:
                thisYHat = model(thisX) # (B, numClasses)
                loss = criterion(thisYHat, thisY, epoch)
                epochTrainLoss += loss.item() / len(train_dataloader)
                optim.zero_grad()
                loss.backward()
                optim.step()
            epochPBar.set_postfix(training_loss=f"{epochTrainLoss}")
            # Append loss fn to history
            trainLosses.append(epochTrainLoss)
            # Prediction on dev set

            with torch.no_grad():
                for thisX, thisY, _, _ in val_dataloader:
                    thisYHat = model(thisX)
                    epochValAUC = AUCMetric(thisYHat, thisY).item()
                    epochValLoss = torch.nn.CrossEntropyLoss()(thisYHat, thisY).item()
                    valAUCs.append(epochValAUC)
                    valLosses.append(epochValLoss)
                # dataloader has only one batch

        # Finished training, evaluate
        trainMetrics = eval(model, None, train_dataloader, "cuda")
        testMetrics = eval(model, None, test_dataloader, "cuda")
        valMetrics = eval(model, None, val_dataloader, "cuda")

        log_metrics(trainMetrics, f"trainFeatureVectors_{encoderType}_{classifierType}", metricsDir)
        log_metrics(testMetrics, f"testFeatureVectors_{encoderType}_{classifierType}", metricsDir)
        log_metrics(valMetrics, f"valFeatureVectors_{encoderType}_{classifierType}", metricsDir)

        # Plot the loss curves
        plt.clf()
        plt.plot(np.arange(1, epochs + 1), trainLosses, label="Training loss curve")
        plt.plot(np.arange(1, epochs + 1), valLosses, label="Validation loss curve")
        plt.legend(loc='best')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("PCA cross entropy loss progression - MLP")
        plt.savefig(f"{metricsDir}/CELossTreng.png")
        plt.clf()
        plt.plot(np.arange(1, epochs + 1), valAUCs)
        plt.xlabel("Epoch")
        plt.ylabel("AUC")
        plt.title("Feature vectors validation set AUC - PCA + MLP")
        plt.savefig(f"{metricsDir}/AUCTrend.png")
        plt.clf()
else:
    # When encoderType is MLP, we need end to end training, so both the encoder and classifier must have type MLP.
    assert classifierType == "mlp"
    # encoder instantiated above, get the classifier
    classifierModel = FeatureClassifier(n_components, classifierHiddenDims, numClasses).to("cuda")
    model = nn.Sequential(encoderModel, classifierModel)
    train_dataset = PCADataset(trainFeatures.cuda(), torch.from_numpy(trainY).to("cuda"), trainPaths, trainKeys)
    train_dataloader = DataLoader(train_dataset, batch_size=batchSize, shuffle=True)
    test_dataset = PCADataset(testFeatures.cuda(), torch.from_numpy(testY).to("cuda"), testPaths, testKeys)
    test_dataloader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=True)
    val_dataset = PCADataset(valFeatures.cuda(), torch.from_numpy(valY).to("cuda"), valPaths, valKeys)
    val_dataloader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=True)

    # Loss fn + optimizer
    criterion = CrossEntropyFocalLoss(weights, 0, 0, numClasses, 0)
    optim_encoder = torch.optim.Adam(encoderModel.parameters(), lr=lr/100, weight_decay=0)
    optim_classifier = torch.optim.Adam(classifierModel.parameters(), lr=lr, weight_decay=0)

    # Begin training
    trainLosses = []
    valLosses = []
    valAUCs = []
    epochPBar = tqdm(range(epochs), unit='epochs', desc='Fitting end-to-end encoder + classifier model')
    AUCMetric = torchmetrics.classification.MulticlassAUROC(num_classes=numClasses).to("cuda")
    for epoch in epochPBar:
        epochTrainLoss = 0
        for thisX, thisY, _, _ in train_dataloader:
            thisYHat = model(thisX) # (B, num_features) --> (B, n_components) --> (B, numClasses)
            loss = criterion(thisYHat, thisY, epoch)
            epochTrainLoss += loss.item() / len(train_dataloader)
            optim_encoder.zero_grad()
            optim_classifier.zero_grad()
            loss.backward()
            optim_encoder.step()
            optim_classifier.step()
        epochPBar.set_postfix(training_loss=f"{epochTrainLoss}")
        # Append loss fn to history
        trainLosses.append(epochTrainLoss)
        # Prediction on dev set

        with torch.no_grad():
            for thisX, thisY, _, _ in val_dataloader:
                thisYHat = model(thisX)
                epochValAUC = AUCMetric(thisYHat, thisY).item()
                epochValLoss = torch.nn.CrossEntropyLoss()(thisYHat, thisY).item()
                valAUCs.append(epochValAUC)
                valLosses.append(epochValLoss)
            # dataloader has only one batch

    # Finished training, evaluate
    trainMetrics = eval(model, None, train_dataloader, "cuda")
    testMetrics = eval(model, None, test_dataloader, "cuda")
    valMetrics = eval(model, None, val_dataloader, "cuda")

    log_metrics(trainMetrics, f"train_featureVectors_{encoderType}_{classifierType}", metricsDir)
    log_metrics(testMetrics, f"test_featureVectors_{encoderType}_{classifierType}", metricsDir)
    log_metrics(valMetrics, f"val_featureVectors_{encoderType}_{classifierType}", metricsDir)

    # Plot the loss curves
    plt.clf()
    plt.plot(np.arange(1, epochs + 1), trainLosses, label="Training loss curve")
    plt.plot(np.arange(1, epochs + 1), valLosses, label="Validation loss curve")
    plt.legend(loc='best')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Feature vectors cross entropy loss progression - {encoderType} + {classifierType}")
    plt.savefig(f"{metricsDir}/CELossTreng.png")
    plt.clf()
    plt.plot(np.arange(1, epochs + 1), valAUCs)
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.title(f"Feature vectors validation set AUC - {encoderType} + {classifierType}")
    plt.savefig(f"{metricsDir}/AUCTrend.png")
    plt.clf()