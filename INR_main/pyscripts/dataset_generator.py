# Stage 1: Generating the INR Dataset

"""
This file implements the class GenerateDataset for implementing stage 1 of the INR Project. Tasks addressed:
Task 1: Sample from the desired dataset (low resolution or high resolution). Save and synthesize the INR-Dataset link DB whose details are below
Task 2: Add metadata, such as the number of images, dataset, and a custom note specifying the configuration of the file.
Task 3: Shuffle the generated file paths at random so they match new INR keys. Can be deterministic if seed is specified.
The generateDataset class will be called in the main file.

Additionaly, the functionality of this module is extended by connecting it directly with PyTorch's API.
The following dataloader generation capabilities are provided for the class:
1) INR DataLoader
2) Encoder + Classifier
3) Baseline classifier

"""
# Important Imports
import warnings
from pathlib import Path
import random
from typing import MutableSequence
import pickle as pkl

# PyTorch API
import torch
from torch.utils.data import DataLoader, Dataset, dataloader


# _______________________________________________________________________________________________

# PART 1: Implement the DatasetDB Class with PyTorch API
class DatasetDB:
    """
    Image dataset-INR db management system for retinal CFPs INR implementation. Compatible with custom training regimes and PyTorch's dataloader.
    Use help(DatasetDB) to view documentation.

    Database contents: For each of train (mandatory), test (optional), validation (optional), specifies in tuples:
        (a) INR Image Key: int (primary key of INR db)
        (b) File path: str (primary key of dataset db)
        (c) Ground Truth: list[int] (target label, inferred from file path and directory structure; only included to speed up training)
        (d) INR fitted: bool (this is false by default unless retroactive synthesis constructor is used, indicates to the classifier whether the corresponding INR has been fitted)
        (...i.e., the classifier will ignore entries where this column is false)

    The top-level system is supplemented by some metadata:
        (a) numTrain, numTest, and numVal (number of images per dataset)
        (b) trainFitted, testFitted, valFitted (number of images per dataset for which the INRs have been trained)
        (c) numClasses and classNames (indexed order)
        (d) masterPath (absolute path to INR_storage)
        (e) dataset type (high or low)

    Expected and Enforced filesystem structure:
    1. Dataset:
        masterPath/<datasetType>_res_data:
            - train/
                - class 0
                - class 1
                - ...
            - test/
                - class 0
                - class 1
                - ...
            - val/
                - class 0
                - class 1
                - ...
    2. INR DB:
        masterPath/<datasetType>res_INR_db
            - <mode>_INR_models (.pth weights)
            - <mode>_INR_rec (.png reconstruction and inference files)

    𝐈𝐦𝐩𝐨𝐫𝐭𝐚𝐧𝐭: The DatabaseDB linker does not enforce where the .pkl objects of this class are stored.
    They should be stored in locations where downstream tasks expect them.
    """

    def __init__(self, masterPath: str, datasetType: str, numClasses: int, classNames: list[str]):
        # Args
        self.masterPath = Path(masterPath) # Absolute path to INR storage
        self.datasetType = datasetType.lower() # high or low
        self.numClasses =  numClasses
        self.classNames = classNames
        # Representation invariants
        assert(self.masterPath.is_dir())
        assert self.datasetType == "high" or self.datasetType == "low"
        assert(len(self.classNames) == self.numClasses)
        # Number of images
        self.numTrain = 0
        self.numTest = 0
        self.numVal = 0
        # Number of images to which INRs have been fit
        self.trainFitted = 0
        self.testFitted = 0
        self.valFitted = 0
        # Array templates
        self.trainArr: list[tuple] = []
        self.testArr: list[tuple] = []
        self.valArr: list[tuple] = []

    # Helper
    def produceOneHot(self, classNumber):
        return [1 if i == classNumber else 0 for i in range(self.numClasses)]


    # Retroactive differential synthesis from existing database
    @classmethod
    def differential(cls, pathToLoad:str):
        """
        This is a niche method without many use cases. Please consult the description properly if you deem the method appropriate for your use.
        In machine learning, we often use a sample of the available dataset for initial supervised training, or due to computational constraints.
        This is especially true with INRs due to computational constraints. Fitting INRs for all 19,000 images would take a week on state-of-the-art GPUs.
        If you have already used self.generateDataset and to_pkl on a limited portion of the dataset and assigned INR indices to them, then you can synthesize the remainder of the dataset using this function.
        The dataset is generated using "all" args for all classes in the pathToLoad pickle file, but with two key rules:
            1. the INR Fitted column is retained for all existing files in pathToLoad
            2. The new images that were retroactively synthesized are explicitly marked as False for INR fitted.
        This way, when INR fitting dataloaders are produced for the false images, only the new ones (and any untrained ones in the old DB) are included. Please see the RME on lines 102 onwards.
        """
        # REQUIRES: pathToLoad points to .pkl database-DB file produced by cls.to_pkl()
        # MODIFIES: none
        # EFFECTS: Generates a new database of train, test, and val images for all images across all classes in pathToLoad, and then marks the ones added in newly as False for INR fitted.
        # The INR fitted value for older images is not touched. You may pass a db with partially or completely untrained INRs, and this function will retain those flags.
        # The count attributes trainFitted, testFitted, valFitted, numTrain, numTest, numVal of the new DB will be adjusted accordingly.
        # THe function will output a warning when untrained INR images are found in the old DB.

        # Step 1: Produce a DatasetDB object from pathToLoad
        oldDB = cls.from_pkl(pathToLoad) # working reminder (INR_index, filePath, gt, fitted)

        # Step 2: Warn the user of untrained images in oldDb
        if (oldDB.numTrain - oldDB.trainFitted) > 0 or (oldDB.numTest - oldDB.testFitted) > 0 or (oldDB.numVal - oldDB.valFitted) > 0:
            warnings.warn(f"Untrained images detected in database written to {pathToLoad}. The INR fitted field will not be modified.")

        # Step 3: synthesize a new DB of all images for the classes in oldDB
        newDB = cls(str(oldDB.masterPath), oldDB.datasetType, oldDB.numClasses, oldDB.classNames)
        newDB.generateDataset(*((className, "all", "all", "all") for className in newDB.classNames))

        # Step 4: Process train, test, and valArrays to get the difference arrays and append them onto oldDB
        print("Processing discrepancies in training set...")
        trainDiff = []
        for nImage in newDB.trainArr:
            # Check for the image path: the INR key will be different in the loaded instance
            for oImage in oldDB.trainArr:
                if (oImage[1] == nImage[1]) and (oImage[2] == nImage[2]): # image is covered already
                    break
            else: # Not present in oldDB.trainArr
                trainDiff.append(nImage)
        newDB.trainArr = oldDB.trainArr + trainDiff
        cls.shuffleAndRestore(newDB.trainArr, shuffle=False)

        print("Processing discrepancies in testing set...")
        testDiff = []
        for nImage in newDB.testArr:
            # Check for the image path: the INR key will be different in the loaded instance
            for oImage in oldDB.testArr:
                if oImage[1] == nImage[1]: # image is covered already
                    break
            else: # Not present in oldDB.testArr
                testDiff.append(nImage)
        newDB.testArr = oldDB.testArr + testDiff
        cls.shuffleAndRestore(newDB.testArr, shuffle=False)

        print("Processing discrepancies in validation set...")
        valDiff = []
        for nImage in newDB.valArr:
            # Check for the image path: the INR key will be different in the loaded instance
            for oImage in oldDB.valArr:
                if oImage[1] == nImage[1]: # image is covered already
                    break
            else: # Not present in oldDB.valArr
                valDiff.append(nImage)
        newDB.valArr = oldDB.valArr + valDiff
        cls.shuffleAndRestore(newDB.valArr, shuffle=False)

        print("All done!")

        # (b) modify fitted attributes in new db (the new images are already false)
        newDB.trainFitted = oldDB.trainFitted
        newDB.testFitted = oldDB.testFitted
        newDB.valFitted = oldDB.valFitted

        return newDB

    # Softmax to binary database converter
    @classmethod
    def softmaxToBinary(cls, softmaxDB:DatasetDB, positiveClassName:str):
        """
        Converts a softmaxDB into a new DatasetDB containing the images of a positive class and the normal images.
        REQUIRES: softmaxDB is an alias for a healthy DatasetDB object. Normal and stated disease class must be present in softmaxDB.
        MODIFIES: None
        EFFECTS: creates and returns a new DB containing only the positiveClassName images, identified as gt = [1, 0], and healthy images, identified as gt = [0, 1]
        """
        # Check if REQUIRES pre-requisites are met
        assert ("normal" in softmaxDB.classNames and positiveClassName.lower() in softmaxDB.classNames), f"Unable to find required classes in softmaxDB argument."

        # Collate array for binary DB; need to recalculate counts from scratch.
        newTrain = []
        for trainImage in softmaxDB.trainArr:
            if trainImage[2] == softmaxDB.produceOneHot(softmaxDB.classNames.index(positiveClassName.lower())):
                # The gt in trainImage is the positive disease class, include this in newTrain with gt [1, 0]
                newTrain.append((trainImage[0], trainImage[1], [1, 0], trainImage[3]))
            elif trainImage[2] == softmaxDB.produceOneHot(softmaxDB.numClasses - 1):
                # Healthy class
                # argument to produce one hot is numClasses - 1 because it takes the index strictly.
                newTrain.append((trainImage[0], trainImage[1], [0, 1], trainImage[3]))
        newNumTrain = len(newTrain)
        newTrainFitted = sum(1 for image in newTrain if image[3]) # genexpr counts up everything that was fitted

        newTest = []
        for testImage in softmaxDB.testArr:
            if testImage[2] == softmaxDB.produceOneHot(softmaxDB.classNames.index(positiveClassName.lower())):
                # The gt in testImage is the positive disease class, include this in newTest with gt [1, 0]
                newTest.append((testImage[0], testImage[1], [1, 0], testImage[3]))
            elif testImage[2] == softmaxDB.produceOneHot(softmaxDB.numClasses - 1):
                # Healthy class
                # argument to produce one hot is numClasses - 1 because it takes the index strictly.
                newTest.append((testImage[0], testImage[1], [0, 1], testImage[3]))
        newNumTest = len(newTest)
        newTestFitted = sum(1 for image in newTest if image[3])  # genexpr counts up everything that was fitted

        newVal = []
        for valImage in softmaxDB.valArr:
            if valImage[2] == softmaxDB.produceOneHot(softmaxDB.classNames.index(positiveClassName.lower())):
                # The gt in valImage is the positive disease class, include this in newVal with gt [1, 0]
                newVal.append((valImage[0], valImage[1], [1, 0], valImage[3]))
            elif valImage[2] == softmaxDB.produceOneHot(softmaxDB.numClasses - 1):
                # Healthy class
                # argument to produce one hot is numClasses - 1 because it takes the index strictly.
                newVal.append((valImage[0], valImage[1], [0, 1], valImage[3]))
        newNumVal = len(newVal)
        newValFitted = sum(1 for image in newVal if image[3])  # genexpr counts up everything that was fitted

        # Construct a new DB
        binaryDB = cls(str(softmaxDB.masterPath), softmaxDB.datasetType, 2, [positiveClassName.lower(), "normal"])
        # Fill in the rest of the parameters manually
        binaryDB.trainArr = newTrain
        binaryDB.numTrain = newNumTrain
        binaryDB.trainFitted = newTrainFitted
        binaryDB.testArr = newTest
        binaryDB.numTest = newNumTest
        binaryDB.testFitted = newTestFitted
        binaryDB.valArr = newVal
        binaryDB.numVal = newNumVal
        binaryDB.valFitted = newValFitted
        return binaryDB

    # Print information about the database
    def __str__(self):
       return (f"\nDATASET SUMMARY:"
         f"\nDataset type {self.datasetType}\n" 
               f"Total Number of Images: {self.numTrain + self.numTest + self.numVal}\n"
               f"    - Train: {self.numTrain}\n"
               f"    - Test: {self.numTest}\n"
               f"    - Cross-Validation: {self.numVal}\n"
         f"Classes (labelled in indexed order): {', '.join(list(map(lambda x: x.capitalize(), self.classNames)))}\n"
         f"Number of images to which INRs have been fitted: {self.trainFitted + self.testFitted + self.valFitted}\n"
               f"    - Train: {self.trainFitted}\n"
               f"    - Test: {self.testFitted}\n"
               f"    - Cross-Validation: {self.valFitted}\n"
         f"Preview of training examples: {random.sample(self.trainArr, 5)}\n"
         f"Preview of testing examples: {random.sample(self.testArr, 5)}\n"
         f"Preview of validation examples: {random.sample(self.valArr, 5)}\n")

    def head(self, mode, count):
        """Prints out the first <count> elements from the mode array."""
        match mode.lower():
            case "train": print(f"First {count} training examples: {self.trainArr[:count]}")
            case "test": print(f"First {count} test examples: {self.testArr[:count]}")
            case "validation": print(f"First {count} cross-validation examples: {self.valArr[:count]}")
            case _: print(f"Invalid input to head(): {mode}. Please chose from \"train\", \"test\", and \"validation\".")

    # Alternate ctor load from dict
    @classmethod
    # You DO NOT have to instantiate the object: this function will do it entirely from the pkl object
    # REQUIRES: path holds a valid pickle file generated using cls.to_pkl
    def from_pkl(cls, loadPath: str):
        # Check if the file exists
        assert Path(loadPath).is_file()
        # Load dict into a local variable
        with open(loadPath, "rb") as f:
            loadDict = pkl.load(f)
        # Check if the master directory is still valid
        assert Path(loadDict['masterPath']).is_dir(), "Unable to load pkl dataset DB: master path of dataset has expired."
        # Instantiate an object
        # ... this command could throw a key error, it is the user's responsibility to ensure filePath satisfies REQUIRES.
        tempDBObj = cls(loadDict['masterPath'], loadDict['datasetType'], len(loadDict['classNames']), loadDict['classNames'])
        # Populate the number of images
        tempDBObj.numTrain, tempDBObj.numTest, tempDBObj.numVal = loadDict['numImages']
        tempDBObj.trainFitted, tempDBObj.testFitted, tempDBObj.valFitted = loadDict['numFitted']
        tempDBObj.trainArr.extend(loadDict['trainArr'])
        tempDBObj.testArr.extend(loadDict['testArr'])
        tempDBObj.valArr.extend(loadDict['valArr'])
        return tempDBObj

    # Save to dict
    def to_pkl(self, visualizer):
        if visualizer:
            dumpPath = self.masterPath / ".." / "INR_main" / "sample_visualizer" / "INR" / "active_config_db" / "dbConfig_afterTraining.pkl"
        else:
            dumpPath = self.masterPath / f'{self.datasetType}_res_INR_db/active_config_db/dbConfig_afterTraining.pkl'
        print(f"Writing database to {str(dumpPath)}.")
        # Build a dictionary of the important instance attributes that cannot be reconstructed without reinstantiation commands
        saveDict = {
            "masterPath": self.masterPath,
            "datasetType": self.datasetType,
            "classNames": self.classNames,
            "numImages": [self.numTrain, self.numTest, self.numVal],
            "numFitted": [self.trainFitted, self.testFitted, self.valFitted],
            "trainArr": self.trainArr,
            "testArr": self.testArr,
            "valArr": self.valArr
        }
        # TODO: Make sure that INR is reading from the active config directory
        with open(dumpPath, "wb") as f:
            pkl.dump(saveDict, f)

    # Static Method: Restore ordering
    @staticmethod
    def shuffleAndRestore(imageArr: MutableSequence[tuple], shuffle=True):
        """
        Takes an image array with tuples of the form (INRIndex, imagePath, label, fitted) and does two things:
        1. Shuffles the entire array once
        2. Restores index ordering
        """
        # REQUIRES: imageArr is a valid mutable sequence of the same form as self.trainArr, self.testArr, and self.valArr.
        if shuffle: random.shuffle(imageArr)
        for i, thisItem in enumerate(imageArr):
            imageArr[i] = (i, *(imageArr[i][1: ]))

    # Used by the INR interface to mark images as trained
    def fit(self, mode:str, start:int, stop:int):
        """
        Updates the status of INR images in dataset <mode>, between INR indices start and stop to "INR fitted" from "INR not fitted". Ignores if INR has already been fitted.
        Inclusive of start and exclusive of stop index. Entering -1 for both will trigger change for all images. Any non-allowed or out of bound indices are not handled.
        """

        match mode:
            case "train":
                modify = self.trainArr
                if start == stop == -1:
                    self.trainFitted = len(self.trainArr)
                else:
                    self.trainFitted = stop - start
            case "test":
                modify = self.testArr
                if start == stop == -1:
                    self.testFitted = len(self.testArr)
                else:
                    self.testFitted = stop - start
            case "val":
                modify = self.valArr
                if start == stop == -1:
                    self.valFitted = len(self.valArr)
                else:
                    self.valFitted = stop - start
            case _: raise ValueError(f"Invalid mode: {mode}. Choose from train, test, val.")

        assert (start <= stop <= len(modify))
        if start == stop == -1:
            # Set everything to true
            modify[:] = [(*image[0:3], True) for image in modify] # modify the adjudicated array in-place here.
        else:
            # change the slice of the array within range
            for i in range(start, stop):
                modify[i] = (*modify[i][0:3], True)

    # Generator
    def generateDataset(self, *args, shuffleSeed=None):
        """
        Samples from the dataset and shuffles according to user requirement.
        args:
            number of train, test, and val images for each class specified in individual tuples.
            For example: args = [("amd", 250, 300, 100), ("cataracts", 120, "all", "all")] will do the following:
                - For class amd, sample 250 train, 300 test, 100 validation images
                - For class cataracts, sample 120 train, all test, all validation images
            REQUIRES: len(args) == self.numClasses (otherwise, the program will raise an exception)
            Assumptions:
                - If the number of images is more than what is available, then the number of images will default to "all"
                arguments outside REQUIRES are not validated. Invalid arguments will cause exceptions.

        shuffleSeed: Set a custom seed here if you want the shuffling to be deterministic

        By default, the label indices are those used during class instantiation (i.e., in self.classNames)
        For example: the default class order is ["AMD", "DR", "Glaucoma", "Cataracts", "Myopia", "Normal"]. Regardless of the order of arguments,
        c = 0 will be AMD, c = 1 will be DR, and so on. This order cannot be changed using generateDataset()
        """

        # Check if len(args) == numClasses
        if len(args) != self.numClasses:
            raise ValueError(f"Expected {self.numClasses} image specifications for {', '.join(self.classNames)}, but got {len(args)} class specifications.")

        # self.classNames is the ultimate indexing. Nothing else matters for indexing.
        # Dataset directories are in lowercase so convert class names into lowercase
        self.classNames = list(map(lambda x: x.lower(), self.classNames))

        if shuffleSeed is not None:
            random.seed(shuffleSeed)
        # Now go through each class in the args, look for the position in classNames and populate arrays
        for i, argClass in enumerate(args):
            # Find the class index
            try:
                argspecIndex = self.classNames.index(argClass[0].lower())
            except ValueError:
                # The class specified in the argument was not in the original db instance.
                print(f"Error: {argClass} not found in original DB instance. Your args list must contain specifications from {", ".join(self.classNames)}.")
            else:
                # Train
                trainImagesDir = self.masterPath / f"{self.datasetType}_res_data/train/{self.classNames[argspecIndex]}"
                trainImagePaths = sorted([p.resolve() for p in trainImagesDir.iterdir() if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
                if args[i][1] != "all":
                    # Sample a subset
                    trainImagePaths = random.sample(trainImagePaths, args[i][1])
                    self.numTrain += args[i][1]
                else:
                    self.numTrain += len(trainImagePaths)
                # Generate tuples and append them to trainArr
                for j, thisImage in enumerate(trainImagePaths):
                    self.trainArr.append((j, str(thisImage.name), self.produceOneHot(argspecIndex), False))

                # Test
                testImagesDir = self.masterPath / f"{self.datasetType}_res_data/test/{self.classNames[argspecIndex]}"
                testImagePaths = sorted([p.resolve() for p in testImagesDir.iterdir() if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
                if args[i][2] != "all":
                    testImagePaths = random.sample(testImagePaths, args[argspecIndex][2])
                    self.numTest += args[argspecIndex][2]
                else:
                    self.numTest += len(testImagePaths)
                for j, thisImage in enumerate(testImagePaths):
                    self.testArr.append((j, str(thisImage.name), self.produceOneHot(argspecIndex), False))

                # Cross-validation
                valImagesDir = self.masterPath / f"{self.datasetType}_res_data/val/{self.classNames[argspecIndex]}"
                valImagePaths = sorted([p.resolve() for p in valImagesDir.iterdir() if
                                     p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
                if args[i][3] != "all":
                    valImagePaths = random.sample(valImagePaths, args[argspecIndex][3])
                    self.numVal += args[argspecIndex][3]
                else:
                    self.numVal += len(valImagePaths)
                for j, thisImage in enumerate(valImagePaths):
                    self.valArr.append((j, str(thisImage.name), self.produceOneHot(argspecIndex), False))
        # Shuffle and Restore all the arrays
        self.shuffleAndRestore(self.trainArr)
        self.shuffleAndRestore(self.testArr)
        self.shuffleAndRestore(self.valArr)

    def getAbsolutePaths(self, relativePaths: list[str], mode: str, classIndices: torch.Tensor) -> list[str]:
        """
        Takes in a list of file names along with their long64 labels and returns absolute paths to that name.
        eg: 1123_right.png -> /home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/train/cataracts/1123_right.png
        """
        absolutePaths = []
        for thisFileName, thisClassIndex in zip(relativePaths, classIndices):
            absolutePaths.append(str(self.masterPath/f"{self.datasetType}_res_data/{mode}/{self.classNames[thisClassIndex]}/{thisFileName}"))

        return absolutePaths

    def processWeights(self, INRIndices: list[int], device, mode: str) -> torch.Tensor:
        """
        Processes INR weights for all images.
        Input: INR Index, mode (train/test/val)
        Output: 4D stacked INR tensor, loaded onto GPU.
        NOTE: When using all images, they will not fit on the GPU. Need to use CUDA multiprocessing and lazy loading.
        """
        allTensors = []

        for thisINRIndex in INRIndices:
            stateDictPath = self.masterPath / f"{self.datasetType}_res_INR_db/{mode}_INR_models/{thisINRIndex}_model.pth"
            state_dict = torch.load(stateDictPath, map_location=device)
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
            # Append to list of all INR tensors
            allTensors.append(inr_tensor)
        return torch.stack(allTensors, dim=0) # [n, L, d, d + 1]

     # Torch API Interface: Dataset and dataloader production
    def getDataLoaders(self, baselines: bool,  batchSize:int, device, baselineTransform=None, useINRRecs=False) -> tuple[DataLoader, DataLoader, DataLoader]:
        if baselines and not baselineTransform:
            raise ValueError("A baseline transform to load images and resize them is mandatory when baseline DataLoaders need to be generated.")

        # Train: unpack the tuples, retaining all images where INRs have been fit
        train_INRIndices = list(imageTuple[0] for imageTuple in self.trainArr if imageTuple[3])
        train_fileNames = list(imageTuple[1] for imageTuple in self.trainArr if imageTuple[3])
        train_classIndices1Hot = torch.tensor([imageTuple[2] for imageTuple in self.trainArr if imageTuple[3]])
        train_classIndicesFinal = torch.tensor([torch.argmax(thisOneHot, dim=0) for thisOneHot in train_classIndices1Hot], dtype=torch.int64) # Convert labels into int64
        train_absoluteFileNames = self.getAbsolutePaths(train_fileNames, "train", train_classIndicesFinal)
        train_recFileNames = list(str(self.masterPath/f"{self.datasetType}_res_INR_db/train_INR_rec/{thisIndex}_reconstruction.png") for thisIndex in train_INRIndices)

        # Test:
        # Test: unpack the tuples, retaining all images where INRs have been fit
        test_INRIndices = list(imageTuple[0] for imageTuple in self.testArr if imageTuple[3])
        test_fileNames = list(imageTuple[1] for imageTuple in self.testArr if imageTuple[3])
        test_classIndices1Hot = torch.tensor([imageTuple[2] for imageTuple in self.testArr if imageTuple[3]])
        test_classIndicesFinal = torch.tensor([torch.argmax(thisOneHot, dim=0) for thisOneHot in test_classIndices1Hot],
                                              dtype=torch.int64)  # Convert labels into int64
        test_absoluteFileNames = self.getAbsolutePaths(test_fileNames, "test", test_classIndicesFinal)
        test_recFileNames = list(
            str(self.masterPath / f"{self.datasetType}_res_INR_db/test_INR_rec/{thisIndex}_reconstruction.png") for
            thisIndex in test_INRIndices)

        # Val:
        # Val: unpack the tuples, retaining all images where INRs have been fit
        val_INRIndices = list(imageTuple[0] for imageTuple in self.valArr if imageTuple[3])
        val_fileNames = list(imageTuple[1] for imageTuple in self.valArr if imageTuple[3])
        val_classIndices1Hot = torch.tensor([imageTuple[2] for imageTuple in self.valArr if imageTuple[3]])
        val_classIndicesFinal = torch.tensor([torch.argmax(thisOneHot, dim=0) for thisOneHot in val_classIndices1Hot],
                                             dtype=torch.int64)  # Convert labels into int64
        val_absoluteFileNames = self.getAbsolutePaths(val_fileNames, "val", val_classIndicesFinal)
        val_recFileNames = list(
            str(self.masterPath / f"{self.datasetType}_res_INR_db/val_INR_rec/{thisIndex}_reconstruction.png") for
            thisIndex in val_INRIndices)

        if baselines:
            # Produce dataloader for baseline training
            # Train
            if useINRRecs:
                trainDataset = INRRecBaselineDataset(
                    imagePathArr=train_absoluteFileNames,
                    recPathArr=train_recFileNames,
                    yTensor=train_classIndicesFinal,
                    keyArr=train_INRIndices,
                    transforms=baselineTransform
                )
            else:
                trainDataset = BaselineDataset(
                    imagePathArr=train_absoluteFileNames,
                    yTensor=train_classIndicesFinal,
                    keyArr=train_INRIndices,
                    transforms=baselineTransform
                )

            # Test
            if useINRRecs:
                testDataset = INRRecBaselineDataset(
                    imagePathArr=test_absoluteFileNames,
                    recPathArr = test_recFileNames,
                    yTensor=test_classIndicesFinal,
                    keyArr=test_INRIndices,
                    transforms=baselineTransform
                )
            else:
                testDataset = BaselineDataset(
                    imagePathArr=test_absoluteFileNames,
                    yTensor=test_classIndicesFinal,
                    keyArr=test_INRIndices,
                    transforms=baselineTransform
                )

            # Val
            if useINRRecs:
                valDataset = INRRecBaselineDataset(
                    imagePathArr=val_absoluteFileNames,
                    recPathArr = val_recFileNames,
                    yTensor=val_classIndicesFinal,
                    keyArr=val_INRIndices,
                    transforms=baselineTransform
                )
            else:
                valDataset = BaselineDataset(
                    imagePathArr=val_absoluteFileNames,
                    yTensor=val_classIndicesFinal,
                    keyArr=val_INRIndices,
                    transforms=baselineTransform
                )


        else:
            trainDataset = EncClassDataset(
                xTensor=self.processWeights(train_INRIndices, device, "train"),
                yTensor=train_classIndicesFinal,
                imagePaths=train_absoluteFileNames,
                INRImageKeys=train_INRIndices
            )

            # Test
            testDataset = EncClassDataset(
                xTensor=self.processWeights(test_INRIndices, device, "test"),
                yTensor=test_classIndicesFinal,
                imagePaths=test_absoluteFileNames,
                INRImageKeys=test_INRIndices
            )

            # Val
            valDataset = EncClassDataset(
                xTensor=self.processWeights(val_INRIndices, device, "val"),
                yTensor=val_classIndicesFinal,
                imagePaths=val_absoluteFileNames,
                INRImageKeys=val_INRIndices
            )

        trainDataLoader = DataLoader(trainDataset, batch_size=batchSize, shuffle=True, num_workers=0, pin_memory=False,
                                         prefetch_factor=None)
        testDataLoader = DataLoader(testDataset, batch_size=batchSize, shuffle=True, num_workers=0, pin_memory=False,
                                        prefetch_factor=None)
        valDataLoader = DataLoader(valDataset, batch_size=batchSize, shuffle=True, num_workers=0, pin_memory=False,
                                       prefetch_factor=None)

        return trainDataLoader, testDataLoader, valDataLoader

# _______________________________________________________________________________________________
# Part 2a: Implement the INR data loader.


# _______________________________________________________________________________________________
# Part 2b: Implement the Encoder + Classifier data loader.
class EncClassDataset(Dataset):
    def __init__(self, xTensor: torch.Tensor, yTensor:torch.Tensor, imagePaths:list[str], INRImageKeys:list[int], transform=None):
        """
        Holds the INR state dictionaries, corresponding ground truth labels, absolute image paths, INR keys, and any transforms.
        Can only be accessed by the DatasetDB class: do not access externally.

        While one may argue that the DB Object is not necessary here, the method to process weights with correct filepaths resides in that object.
        """
        self.xTensor = xTensor # INR state dicts preloaded onto CPU.
        self.yTensor = yTensor
        self.imagePaths = imagePaths
        self.INRImageKeys: list[int] = INRImageKeys
        self.transform = transform


    def __len__(self):
        return len(self.yTensor)

    def __getitem__(self, index: int):
        thisX = self.xTensor[index]
        thisY = self.yTensor[index]
        thisPath = self.imagePaths[index]
        thisImageKey = self.INRImageKeys[index]
        return thisX, thisY, thisPath, thisImageKey
# _______________________________________________________________________________________________
# Part 2c: Implement the Baselines data loader.
class BaselineDataset(Dataset):
    """
    Output from dataset object indexing:
    1) x: image (using transforms from filePath),
    2) y: ground truth label
    3) filePath: image file path
    4) ImageKey: INR image key
    """
    def __init__(self, imagePathArr: list[str], yTensor: torch.Tensor, keyArr: list[int], transforms):
        # Note: transforms needs to contain a transform that opens up the images, so no default argument is included.
        self.imagePaths = imagePathArr
        self.yTensor = yTensor
        self.INRImageKeys = keyArr
        self.transforms = transforms

    def __len__(self):
        return len(self.imagePaths)

    def __getitem__(self, index):
        thisX = self.transforms(self.imagePaths[index])
        thisY = self.yTensor[index]
        thisFilePath = self.imagePaths[index]
        thisImageKey = self.INRImageKeys[index]
        return thisX, thisY, thisFilePath, thisImageKey
# _______________________________________________________________________________________________
# Part 2d: Implement the INR reconstruction-classifier Baselines data loader.
class INRRecBaselineDataset(BaselineDataset):
    """
    Output from dataset object indexing:
    1) r: INR reconstruction (using transforms from file path)
    3) y: ground truth label
    4) filePath: image file path
    5) ImageKey: INR image key
    """

    def __init__(self, imagePathArr: list[str], recPathArr: list[str], yTensor: torch.Tensor, keyArr: list[int], transforms):
        # Transforms argument is compulsory
        self.recPaths = recPathArr
        super().__init__(imagePathArr, yTensor, keyArr, transforms)

    def __getitem__(self, index):
        thisR = self.transforms(self.recPaths[index])
        thisY =  self.yTensor[index]
        thisFilePath = f"Reconstruction: {self.recPaths[index]} | Original: {self.imagePaths[index]}"
        thisImageKey = self.INRImageKeys[index]
        return thisR, thisY, thisFilePath, thisImageKey

