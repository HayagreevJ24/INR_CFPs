#! /usr/bin/env /home/hayagjey/Desktop/INR_CFPs/INR_main/venv/bin/python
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
import math
# Important Imports
import warnings
from pathlib import Path
import random
from typing import MutableSequence
import pickle as pkl

import numpy as np
import torchvision
from PIL import Image
# PyTorch API
import torch
from tqdm import tqdm

from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
import concurrent.futures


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
        # Representation invariant
        assert(self.masterPath.is_dir())
        assert self.datasetType == "high" or self.datasetType == "low" or self.datasetType == "imagenette2"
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
    def softmaxToBinary(cls, softmaxDB, positiveClassName:str):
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
       print()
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
         f"Preview of training examples: {random.sample(self.trainArr, 5) if len(self.trainArr) > 5 else self.trainArr}\n"
         f"Preview of testing examples: {random.sample(self.testArr, 5) if len(self.testArr) > 5 else self.testArr}\n"
         f"Preview of validation examples: {random.sample(self.valArr, 5) if len(self.valArr) > 5 else self.valArr}\n")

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
    def to_pkl(self, visualizer, verbose=False):
        if visualizer:
            dumpPath = self.masterPath / ".." / "INR_main" / "sample_visualizer" / "INR" / "active_config_db" / "dbConfig_afterTraining.pkl"
        else:
            dumpPath = self.masterPath / f'{self.datasetType}_res_INR_db/active_config_db/dbConfig_afterTraining.pkl'
        if verbose:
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
                    testImagePaths = random.sample(testImagePaths, args[i][2])
                    self.numTest += args[i][2]
                else:
                    self.numTest += len(testImagePaths)
                for j, thisImage in enumerate(testImagePaths):
                    self.testArr.append((j, str(thisImage.name), self.produceOneHot(argspecIndex), False))

                # Cross-validation
                valImagesDir = self.masterPath / f"{self.datasetType}_res_data/val/{self.classNames[argspecIndex]}"
                valImagePaths = sorted([p.resolve() for p in valImagesDir.iterdir() if
                                     p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
                if args[i][3] != "all":
                    valImagePaths = random.sample(valImagePaths, args[i][3])
                    self.numVal += args[i][3]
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

    def extendedGetAbsolutePaths(self, thisINRIndex: int, splitType, modality) -> str:
        """
        Processes a list of INR Indices, providing the absolute file paths of the following
        1. INR weights (model)
        2. Reconstruction PNG
        3. Inference PNG
        4. Reconstruction float32 image tensor
        5. Inference float32 image tensor
        """

        if modality == "recImageFileNames":
            return f"{str(self.masterPath)}/{self.datasetType}_res_INR_db/{splitType}_INR_rec/{thisINRIndex}_reconstruction.png"
        elif modality == "InfImageFileNames":
            return f"{str(self.masterPath)}/{self.datasetType}_res_INR_db/{splitType}_INR_rec/{thisINRIndex}_inference.png"
        elif modality == "recTensors":
            return f"{str(self.masterPath)}/{self.datasetType}_res_INR_db/{splitType}_INR_imageTensors/{thisINRIndex}_rec_tensor_unclipped.pt"
        elif modality == "InfTensors":
            return f"{str(self.masterPath)}/{self.datasetType}_res_INR_db/{splitType}_INR_imageTensors/{thisINRIndex}_inference_tensor_unclipped.pt"
        elif modality == "modelPaths":
            return f"{str(self.masterPath)}/{self.datasetType}_res_INR_db/{splitType}_INR_models/{thisINRIndex}_model.pth"
        else:
            # Impossible Condition, the modality is being checked within getDataLoaders
            raise AssertionError(f"Unexpected failure - getDataLoaders() modality validation bypassed, unsupported modality for file path: {modality}")

    def getUpsampledPaths(self, INRIndices: list[int], splitType: str):
        """
        Processes a list of INR indices. For a given split type (train, test, or val), returns a dict containing:
        {(upsamplingMethod: upsampledImageArr)} for all the upsampling methods within high_res_data_resampled, eg:

        When splitType = "train":
        {
            bilinear: bilinear/train_resampled/*
            INR: INR/train_resampled/*
        }
        """

        resampledMaster = self.masterPath / "high_res_data_resampled"
        upsamplingMethodDirs = {
            methodDir.name: methodDir.resolve() for methodDir in resampledMaster.iterdir() if methodDir.is_dir()
        }
        # upsamplingMethodDirs contains eg: {bilinear: /path/to/bilinear, INR: /path/to/INR, ...}
        returnDict = {}
        for thisMethod in upsamplingMethodDirs:
            splitDir = upsamplingMethodDirs[thisMethod] / f"{splitType}_resampled"
            assert splitDir.is_dir(), f"Unable to locate {splitType}_resampled for method {thisMethod} inside of {upsamplingMethodDirs[thisMethod]}."
            splitArr = [splitDir / f"{thisINRIndex}_{thisMethod}_resampled.png" for thisINRIndex in INRIndices]

            returnDict[thisMethod] = splitArr
        return returnDict



    # Torch API Interface: Dataset and dataloader production
    # TODO: Fill this in when working on dataset_generator.py
    def getDataLoaders(self, pipelineConfig: dict, batchSize: int, device) -> tuple[DataLoader, DataLoader, DataLoader]:
        """
        Generates dataloaders for the dataset object instance to fit INR weights/activations/upsampled baselines/downsampled baselines to.
        Inputs: pipelineConfig dictionary, containing keys ["pipelineType", "modality", "activationType", "modelType", "upsamplingType", "pretrained"]
        Outputs: Train, test, and val dataloaders.
        """
        # Note: We have found that loading all the weights and images onto the GPU at the start is most feasible for our hardware setup.
        # If you do not have enough VRAM, consider setting pin_memory to True in the dataloaders below and ensure that device is set to CPU in dataset's __init__ method.

        # Train, Test, and Validation splits: unpack the tuples
        splits = {
            "train": self.trainArr,
            "test": self.testArr,
            "val": self.valArr
        }

        processedData = {
            "train": {},
            "test": {},
            "val": {}
        }
        # Nested Dict:
        """
        Example: {
        "train": {INRINdices: [...], ...}
        "test": ...
        "val": ...
        """

        for splitType in splits:
            # Do not process an empty split
            if not splits[splitType]:
                break
            processedData[splitType]["INRIndices"] = list(imageTuple[0] for imageTuple in splits[splitType])
            processedData[splitType]["classIndices"] = torch.argmax(torch.tensor([imageTuple[2] for imageTuple in splits[splitType]]), dim=1)
            processedData[splitType]["ImageFileNames"] = self.getAbsolutePaths(list(imageTuple[1] for imageTuple in splits[splitType]), splitType, processedData[splitType]["classIndices"])
            processedData[splitType]["recImageFileNames"] = list(self.extendedGetAbsolutePaths(thisINRIndex, splitType, "recImageFileNames") for thisINRIndex in processedData[splitType]["INRIndices"])
            processedData[splitType]["InfImageFileNames"] = list(self.extendedGetAbsolutePaths(thisINRIndex, splitType, "InfImageFileNames") for thisINRIndex in processedData[splitType]["INRIndices"])
            processedData[splitType]["recTensors"] = list(self.extendedGetAbsolutePaths(thisINRIndex, splitType, "recTensors") for thisINRIndex in processedData[splitType]["INRIndices"])
            processedData[splitType]["InfTensors"] = list(self.extendedGetAbsolutePaths(thisINRIndex, splitType, "InfTensors") for thisINRIndex in processedData[splitType]["INRIndices"])
            processedData[splitType]["modelPaths"] = list(self.extendedGetAbsolutePaths(thisINRIndex, splitType, "modelPaths") for thisINRIndex in processedData[splitType]["INRIndices"])
            processedData[splitType]["upsampledPaths"] = self.getUpsampledPaths(processedData[splitType]["INRIndices"], splitType)


        datasetObjects = {}

        # Instantiate Dataset objects
        for splitType in processedData:
            # Do not process an empty split
            if not splits[splitType]:
                break  # datasetObjects will skip that key entirely
            if pipelineConfig["pipelineType"] == "baselineDownsampled":
                datasetObjects[splitType] = BaselineDownsampledDataset(
                    imagePathArr=processedData[splitType]["ImageFileNames"],
                    recImagePathArr=processedData[splitType]["recImageFileNames"],
                    InfImagePathArr=processedData[splitType]["InfImageFileNames"],
                    recTensorPathArr=processedData[splitType]["recTensors"],
                    InfTensorPathArr=processedData[splitType]["InfTensors"],
                    yTensor=processedData[splitType]["classIndices"],
                    keyArr=processedData[splitType]["INRIndices"],
                    device=device,
                    baselineOption=pipelineConfig["modality"]
                )
            elif pipelineConfig["pipelineType"] == "baselineUpsampled":
                datasetObjects[splitType] = BaselineUpsampledDataset(
                    upsampledPathDict=processedData[splitType]["upsampledPaths"],
                    upsamplingMethod=pipelineConfig["upsamplingType"],
                    yTensor=processedData[splitType]["classIndices"],
                    INRKeys=processedData[splitType]["INRIndices"],
                    imagePaths=processedData[splitType]["ImageFileNames"],
                    device=device
                )
            else:
                # INR EncClass Dataset
                datasetObjects[splitType] = EncClassDataset(
                    INRWeightPathArr=processedData[splitType]["modelPaths"],
                    yTensor=processedData[splitType]["classIndices"],
                    imagePaths=processedData[splitType]["ImageFileNames"],
                    INRImageKeys=processedData[splitType]["INRIndices"],
                    device=device,
                    nonBaselineOption=pipelineConfig["modality"],
                    activation=pipelineConfig["activationType"],
                    transform=None
                )

        # For PCA featureVectors, do not instantiate dataloaders and waste memory. There are no "dataLoaders" in this context, just return the feature vectors.
        if pipelineConfig["pipelineType"] == "INR" and pipelineConfig["modality"] == "featureVectors":
            dataloader = {} # nested dict containing train, test, val, and within each, another dict contains the feature vectors (x), yTensor, imagePaths, INRImageKeys
            for thisSplit in ["train", "test", "val"]:
                if not splits[thisSplit]:
                    break
                dataloader[thisSplit] = {}
                dataloader[thisSplit]["x"] = datasetObjects[thisSplit].INRFeatureVectors
                dataloader[thisSplit]["y"] = datasetObjects[thisSplit].yTensor.numpy()
                dataloader[thisSplit]["imagePaths"] = datasetObjects[thisSplit].imagePaths
                dataloader[thisSplit]["keys"] = datasetObjects[thisSplit].INRImageKeys
            return dataloader

        # Use this for weight or activation space

        if pipelineConfig["pipelineType"] == "INR":
            if pipelineConfig["modality"] == "weights" or pipelineConfig["modality"] == "activations":
                trainDataLoader = DataLoader(datasetObjects["train"], batch_size=batchSize, shuffle=True, num_workers=0, pin_memory=False,
                                                 prefetch_factor=None) if splits["train"] else None
                testDataLoader = DataLoader(datasetObjects["test"], batch_size=batchSize, shuffle=True, num_workers=0, pin_memory=False,
                                                prefetch_factor=None) if splits["test"] else None
                valDataLoader = DataLoader(datasetObjects["val"], batch_size=batchSize, shuffle=True, num_workers=0, pin_memory=False,
                                               prefetch_factor=None) if splits["val"] else None
            elif pipelineConfig["modality"] == "weights_gridLocalized":
                trainDataLoader = DataLoader(datasetObjects["train"], batch_size=batchSize, shuffle=True, num_workers=12, pin_memory=True,
                                                 prefetch_factor=8) if splits["train"] else None
                testDataLoader = DataLoader(datasetObjects["test"], batch_size=batchSize, shuffle=False, num_workers=4, pin_memory=True,
                                                prefetch_factor=8) if splits["test"] else None
                valDataLoader = DataLoader(datasetObjects["val"], batch_size=batchSize, shuffle=False, num_workers=12, pin_memory=True,
                                               prefetch_factor=8) if splits["val"] else None
        elif pipelineConfig["pipelineType"] == "baselineUpsampled":
            # Instantiate dataloader objects
            # pin_memory=True enables fast async GPU transfer for CPU tensors
            # prefetch_factor=2 caches 2 batches ahead (requires num_workers > 0, but we use 0, so we'll use a custom prefetching strategy)
            # Use this for baselineDownsampled or baselineUpsampled
            trainDataLoader = DataLoader(datasetObjects["train"], batch_size=batchSize, shuffle=True, num_workers=8, pin_memory=True,
                                             prefetch_factor=4) if splits["train"] else None
            testDataLoader = DataLoader(datasetObjects["test"], batch_size=8, shuffle=True, num_workers=8, pin_memory=True,
                                            prefetch_factor=4) if splits["test"] else None
            valDataLoader = DataLoader(datasetObjects["val"], batch_size=8, shuffle=True, num_workers=8, pin_memory=True,
                                           prefetch_factor=4) if splits["val"] else None
        else:
            # Downsampled images
            trainDataLoader = DataLoader(datasetObjects["train"], batch_size=batchSize, shuffle=True, num_workers=4, pin_memory=True,
                                             prefetch_factor=2) if splits["train"] else None
            testDataLoader = DataLoader(datasetObjects["test"], batch_size=batchSize, shuffle=True, num_workers=1, pin_memory=True,
                                            prefetch_factor=1) if splits["test"] else None
            valDataLoader = DataLoader(datasetObjects["val"], batch_size=batchSize, shuffle=True, num_workers=1, pin_memory=True,
                                           prefetch_factor=1) if splits["val"] else None



        return trainDataLoader, testDataLoader, valDataLoader


    # Torch API continued: Function to split test set cohort according to external parameter
    def getSplitDataLoaders(self, split:str, param:str, buckets:int, batchSize:int, device:str, pipelineConfig: dict):
        """
        Produces <buckets> dataloaders by splitting the specified cohort according to specified <param>
        Param can be one of:
        1. resolution (height or width, all images are square)
        2. severity: for classes (eg: DR or AMD) for which some part of the source data contains severity information in the filename
        Further parameters will be implemented as needed in the future.
        """

        # First, checks on external param and buckets
        assert param in ["resolution", "severity"], f"Invalid parameter: expected one from \"resolution\" and \"severity\", got {param} instead"
        assert split.lower() in ["train", "test", "val"]
        assert getattr(self, f"{split}Arr"), f"{split} set is empty."
        if param == "resolution":
            assert buckets <= len(getattr(self, f"{split.lower()}Arr")), f"Population cannot be less than number of buckets"
        # Bucket constraint for severity is a bit more nuanced, since not all filenames carry severity labels

        # Nested dictionary structure
        """
        [bucket1dict, bucket2dict, ..., bucket<buckets>dict]
        bucket<i>dict = {ImageFileNames : [...], recImageFileNames: [...], InfImageFileNames: [...], ... tensors, classIndices, INRIndices}
        """

        processedBuckets = []
        datasetObjects = []
        dataLoaderObjects = []

        # Obtain alias to the image array of the split that needs to be processed (train/test/val)
        imageTupleArray = np.array(getattr(self, f"{split.lower()}Arr"), dtype=object)

        # Generate bucket indices for this split
        if param == "resolution":
            # Convert relative paths of images to absolute paths
            absolutePaths =  self.getAbsolutePaths(
                relativePaths=[thisTuple[1] for thisTuple in imageTupleArray],
                mode=split.lower(),
                classIndices= torch.argmax(torch.tensor([thisTuple[2] for thisTuple in imageTupleArray]), dim=1)
            )
            # Read the resolutions of the images whose paths are specified above
            def getRes(absolutePath: str) -> int:
                with Image.open(absolutePath) as f:
                    return f.size[0] * f.size[1]

            resolutions = np.array(list(map(getRes , absolutePaths)))
            # Sort the imageTuples by their resolutions
            resolutions_sorted = np.sort(resolutions)

            sortIndices = np.argsort(resolutions)
            imageTupleArray = imageTupleArray[sortIndices].tolist()
            # Obtain (buckets - 1) start indices to slice the sorted imageTupleArray: each number indicates the start index of its bucket
            bucketIndices = np.linspace(0, len(imageTupleArray), buckets, endpoint=False, dtype=np.int32).tolist()
            # Add the one past the end of the array index (imaginary start index of next bucket past the end)
            bucketIndices.append(len(imageTupleArray))
        elif param == "severity":
            # The images first need to be ordered by increasing severity, and then the imageTupleArray has to be sorted according to formed indices
            # order: severity1 < severity2 < severity n < no severity
            # NOTE: number of buckets is IGNORED since the buckets must equal number of severity levels in the split + 1 more bucket for non-graded images
            # Create custom sorting function

            def getSeverity(imageTuple) -> float:
                imageName = Path(imageTuple[1]).stem
                if "severity" in imageName:
                    return int(imageName[-1])
                else:
                    if "dr" in imageName:
                        return 300  # ungraded dr images
                    else:
                        return 999  # normal images

            severityLevels = np.array([getSeverity(thisImageTuple) for thisImageTuple in imageTupleArray])
            # Order the array
            sortIndices = np.argsort(severityLevels)
            severityLevels = severityLevels[sortIndices]
            imageTupleArray = imageTupleArray[sortIndices].tolist()

            # Obtain bucket (severity grade) start indices; eg: severity levels = [1, 1, 1..., 1, 2, 2, ..., 300, 300, 300, ... 999, 999, 999] should be [0, first index of 2, first index of 3, ...]
            _, bucketIndices = np.unique(severityLevels, return_index=True)
            bucketIndices = bucketIndices.tolist()
            bucketIndices.append(len(imageTupleArray))
            buckets = len(bucketIndices) - 2 # Overwrite the argument to obtain all severity levels. If the user doesn't want non graded images for eg they can just discard that dataloader.

            # To include the 999 (normal) examples for each DR bucket.
            normalStart_inclusive = bucketIndices[-2]
            normalEnd_exclusive = bucketIndices[-1]
        else:
            raise NotImplementedError # Other params will be added as needed in the future


        # Once the bucket indices have been obtained, start creating dataset objects
        for bucketNumber in range(buckets):
            bucketStart_inclusive = bucketIndices[bucketNumber]
            bucketEnd_exclusive = bucketIndices[bucketNumber + 1]
            bucketImageTuples = imageTupleArray[bucketStart_inclusive:bucketEnd_exclusive]
            if param == "severity":
                bucketImageTuples += imageTupleArray[normalStart_inclusive:normalEnd_exclusive]

            # Create the bucketDict
            bucketDict = {
                "INRIndices": (tempIndexList := list(imageTuple[0] for imageTuple in bucketImageTuples)),
                "classIndices": (tempClassTensor := torch.argmax(torch.tensor([imageTuple[2] for imageTuple in bucketImageTuples]), dim=1)),
                "ImageFileNames": self.getAbsolutePaths(list(imageTuple[1] for imageTuple in bucketImageTuples), split, tempClassTensor),
                "recImageFileNames": list(self.extendedGetAbsolutePaths(thisINRIndex, split, "recImageFileNames") for thisINRIndex in tempIndexList),
                "InfImageFileNames": list(self.extendedGetAbsolutePaths(thisINRIndex, split, "InfImageFileNames") for thisINRIndex in tempIndexList),
                "recTensors": list(self.extendedGetAbsolutePaths(thisINRIndex, split, "recTensors") for thisINRIndex in tempIndexList),
                "InfTensors": list(self.extendedGetAbsolutePaths(thisINRIndex, split, "InfTensors") for thisINRIndex in tempIndexList),
                "modelPaths": list(self.extendedGetAbsolutePaths(thisINRIndex, split, "modelPaths") for thisINRIndex in tempIndexList),
                "upsampledPaths": self.getUpsampledPaths(tempIndexList, split)
            }
            processedBuckets.append(bucketDict)

        for i, thisBucketDict in enumerate(processedBuckets):
            if pipelineConfig["pipelineType"] == "baselineDownsampled":
                datasetObjects.append(BaselineDownsampledDataset(
                    imagePathArr=thisBucketDict["ImageFileNames"],
                    recImagePathArr=thisBucketDict["recImageFileNames"],
                    InfImagePathArr=thisBucketDict["InfImageFileNames"],
                    recTensorPathArr=thisBucketDict["recTensors"],
                    InfTensorPathArr=thisBucketDict["InfTensors"],
                    yTensor=thisBucketDict["classIndices"],
                    keyArr=thisBucketDict["INRIndices"],
                    device=device,
                    baselineOption=pipelineConfig["modality"],

                ))
            elif pipelineConfig["pipelineType"] == "baselineUpsampled":
                datasetObjects.append(BaselineUpsampledDataset(
                    upsampledPathDict=thisBucketDict["upsampledPaths"],
                    upsamplingMethod=pipelineConfig["upsamplingType"],
                    yTensor=thisBucketDict["classIndices"],
                    imagePaths=thisBucketDict["ImageFileNames"],
                    INRKeys=thisBucketDict["INRIndices"],
                    device=device
                ))
            else:
                datasetObjects.append(EncClassDataset(
                    INRWeightPathArr=thisBucketDict["modelPaths"],
                    yTensor=thisBucketDict["classIndices"],
                    imagePaths=thisBucketDict["ImageFileNames"],
                    INRImageKeys=thisBucketDict["INRIndices"],
                    device=device,
                    nonBaselineOption=pipelineConfig["modality"],
                    activation=pipelineConfig["activationType"],
                    transform=None
                ))
        # Create dataloaders
        for i, thisDataset in enumerate(datasetObjects):
            dataLoaderObjects.append(DataLoader(thisDataset, batch_size=batchSize, shuffle=True, num_workers=0, pin_memory=False, prefetch_factor=None))
            # Add additional attributes governing the split to be read in the eval loop
            dataLoaderObjects[i].splitType = split
            if param == "resolution":
                bucketStart_inclusive = bucketIndices[i]
                bucketEnd_exclusive = bucketIndices[i + 1]
                dataLoaderObjects[i].minRes = resolutions_sorted[bucketStart_inclusive]
                dataLoaderObjects[i].maxRes = resolutions_sorted[bucketEnd_exclusive - 1]
            elif param == "severity":
                dataLoaderObjects[i].severity = i + 1 if i < 4 else "ungraded"

        return dataLoaderObjects

# _______________________________________________________________________________________________
# Part 2a: Implement the Encoder + Classifier data loader.
class EncClassDataset(Dataset):


    @staticmethod
    # helper for processWeights_gridLocalized
    def genCoordinates(W, H) -> torch.Tensor:
        """
        Generates normalized coordinate tensors for initializing the kernel.
        """
        xFlat = torch.linspace(-1, 1, W) # (W, )
        yFlat = torch.linspace(-1, 1, H) # (H, )
        xMesh, yMesh = torch.meshgrid([xFlat, yFlat], indexing="xy") # (H, W), (H, W)
        # flatten them again (row major form)
        xMesh = xMesh.reshape(-1, 1) # (H * W, 1)
        yMesh = yMesh.reshape(-1, 1) # (H * W, 1)
        # Stack them into the final coordinate tensor
        coords = torch.cat((xMesh, yMesh), dim=1)[torch.newaxis, ...] # (1, W * H , 2)
        return coords

    def processWeights_gridLocalized(self, INRWeightFilePath: str) -> torch.Tensor:
        """
        Processes INR weights from the RBF setup with the grid centers and spreads provided.
        The centers of the RBF kernel must hold up under the following assumptions:
        1. The centers are initialized on a regular grid and stay with this initialization (i.e., they are not trainable)
        2. Corresponding neuron positions of all layers use the same centers. The initialization is locked between layers, so the weights from all layers can be stacked along the feature dimension.

        Output: tensor of size (n, d_h, d_w), cpu bound.
        Where n = (d + 1) * (l) * 2 if activation function is wire, else n = (d + 1) * l

        Example naming scheme for dict keys (wire):
        '_orig_mod.net.i.sineLayer.linear.weight' (d, d)
        '_orig_mod.net.i.sineLayer.linear.bias' (d, )
        '_orig_mod.net.i.gaussLayer.linear.weight', (d, d)
        '_orig_mod.net.i.gaussLayer.linear.bias', (d, )
        '_orig_mod.net.i.RBFKernel.mu', (1, 1, 2, d)
        '_orig_mod.net.i.RBFKernel.gamma' (1, 1, 2, d)
        i = 1 ... l
        """

        stateDict = torch.load(INRWeightFilePath, map_location="cpu")

        # mu (grid positions) of neurons, fixed. arbitrarily pick any layer to read it.
        mu = stateDict['_orig_mod.net.1.RBFKernel.mu'].squeeze().T # (d, 2) x and y coords
        # generate a fresh grid of coordinates to orient the neurons
        d = mu.shape[0]
        dW = d
        dH = 1
        for i in range(math.isqrt(d), 0, -1):
            if d % i == 0:
                dW = i
                dH = d // i
                break
            # eg: with d = 384, dW = 16, dH = 24

        if self.activationFunction == "wire":
            lastLayerParameterCount = 4 if "gaussLayer" in list(stateDict.keys())[-1] else 2
            nHidden = ((len(stateDict.keys()) - lastLayerParameterCount) // 6) - 1  # divide by 4 since one wire layer has 6 params: gauss w, gauss b, sine w, sine b, mu, and gamma and subtract one to exclude the first layer that maps coords to hidden states
            allFeatures = []
            # Iterate through the layers and concatenate (n, d) features
            for layerIdx in range(1, nHidden + 1):
                sineLayer_w = stateDict[f"_orig_mod.net.{layerIdx}.sineLayer.linear.weight"]  # (d, d)
                sineLayer_b = stateDict[f"_orig_mod.net.{layerIdx}.sineLayer.linear.bias"][..., torch.newaxis]  # (d, 1)
                gaussLayer_w = stateDict[f"_orig_mod.net.{layerIdx}.gaussLayer.linear.weight"]  # (d, d)
                gaussLayer_b = stateDict[f"_orig_mod.net.{layerIdx}.gaussLayer.linear.bias"][..., torch.newaxis]  # (d, 1)
                layerFeatures = torch.cat([sineLayer_w, sineLayer_b, gaussLayer_w, gaussLayer_b], dim=1) # (d, 2d + 1)
                allFeatures.append(layerFeatures)

            layerTensor = torch.cat(allFeatures, dim=1).T # (n, d)
            # permute to align with the grid, then can reshape
            layerTensor = layerTensor.reshape(layerTensor.shape[0], dH, dW)
            # (n, dH, dW)
            return layerTensor
        elif self.activationFunction == "siren":
            raise NotImplementedError
        else:
            raise ValueError(f"Unrecognized activation function passed to INR dataset class: {self.activationFunction}. Expected one of 'siren', 'wire'.")

    def stackWeights(self, INRWeightFilePaths: list[str]) -> dict[str, torch.Tensor]:
        """
        Processes INR weights for a batch of images.
        Weights and biases of corresponding layers are stacked along a batch dimension to pass into torch.vmap and torch.func.
        Inputs:
            1. List of INR Weight file paths
        Outputs:
            INRTensorStackedDict: A dictionary containing tensors stacked along the weight dimension.
        """

        allWeightDicts = []

        for path in tqdm(INRWeightFilePaths, unit="weight dicts", desc="Stacking INR weight dictionaries for activation probing"):
            rawDict = torch.load(path, map_location=self.device)
            # Clean the compile prefix and prepend the wrapper's attribute name
            weightDict = {f"baseModel.{k.replace('_orig_mod.', '')}": v for k, v in rawDict.items()}
            allWeightDicts.append(weightDict)

        # Stack the weight dictionary at corresponding key positions
        stackedWeightDictionary = {k: torch.stack([d[k] for d in allWeightDicts], dim=0) for k in allWeightDicts[0].keys()}

        return stackedWeightDictionary


    def processWeights(self, INRWeightFilePath: str) -> torch.Tensor:
        """
        Processes INR weights for one image.
        Input: INR file Path.
        Output: INR tensor on CPU with pinned memory (will be moved to GPU in batches during training).
        NOTE: Loading on CPU first avoids GPU memory fragmentation from individual transfers.
        """
        # Load to CPU first (map_location='cpu') instead of directly to GPU
        state_dict = torch.load(INRWeightFilePath, map_location=self.device)
        # state_dict = utils_local.canonicalizeWeights(state_dict)
        # Collect all linear layers
        """
        Example wire layer naming sequence: _orig_mod.net.0.sineLayer.linear.weight, _orig_mod.net.0.sineLayer.linear.bias, ..., _orig_mod.net.(l+1).gaussLayer.linear.weight, _orig_mod.net.(l + 1).gaussLayer.linear.bias
        """

        # Generate hidden layer parameter IDs for processing
        layerTensors = []
        # layer ID becomes (_orig_mod.)net.l.sineLayer.linear or (_orig_mod.)net.l.gaussLayer.linear, etc.

        if self.activationFunction == "wire":
            # Filter out hidden layers from state_dict_keys
            # First compute nHidden

            lastLayerParameterCount = 4 if "gaussLayer" in list(state_dict.keys())[-1] else 2
            nHidden = ((len(state_dict.keys()) - lastLayerParameterCount) // 4) - 1 # divide by 4 since one wire layer has 4 params: gauss w, gauss b, sine w, sine b, and subtract one to exclude the first layer that maps coords to hidden states

            # Traverse the state dict keys and extract the hidden gauss, sine weights and biases:
            for layerIdx in range(1, nHidden + 1):
                sineLayer_w = state_dict[f"_orig_mod.net.{layerIdx}.sineLayer.linear.weight"] # (d, d)
                sineLayer_b = state_dict[f"_orig_mod.net.{layerIdx}.sineLayer.linear.bias"][..., torch.newaxis] # (d, 1)
                sineLayer_concat = torch.cat([sineLayer_w, sineLayer_b], dim=1) # (d, d + 1)

                gaussLayer_w = state_dict[f"_orig_mod.net.{layerIdx}.gaussLayer.linear.weight"]  # (d, d)
                gaussLayer_b = state_dict[f"_orig_mod.net.{layerIdx}.gaussLayer.linear.bias"][..., torch.newaxis]  # (d, 1)
                gaussLayer_concat = torch.cat([gaussLayer_w, gaussLayer_b], dim=1)  # (d, d + 1)

                # METHOD 1: Concatenate and process them as separate hidden layers
                # layerTensors.extend([sineLayer_concat, gaussLayer_concat])
                # METHOD 2: Concatenate them row-wise and process them as though they are one hidden layer
                combined = torch.cat([sineLayer_concat, gaussLayer_concat], dim=0) # (2d, d + 1)
                layerTensors.append(combined)
        elif self.activationFunction == "siren":
            ...
        else:
            raise ValueError(f"Unrecognized activation function passed to INR dataset class: {self.activationFunction}. Expected one of 'siren', 'wire'.")


        # Stack to form [L, d (or 2d), d+1]
        inr_tensor = torch.stack(layerTensors, dim=0)

        # Pin memory for faster GPU transfer during training loop batching
        # inr_tensor = inr_tensor.pin_memory()

        return inr_tensor

    def weights_to_featureVectors(self, INRWeightFilePath: str, onlyHidden:bool=True) -> np.ndarray:
        """
        Converts the INR weights into a 1-dimensional feature vector containing all the weights.
        Parameters: INRWeightFilePath: path to the state dict
        onlyHidden: if true, the input and output layer parameters will be excluded.

        Output: A single 1D column vector of shape (n, 1), where n is the number of features. For the WIRE activation function, n is computed as:
        When onlyHidden = True: n = 2dl(d + 1)
        When onlyHidden = False: n = 2dl(d + 1) + 9d + 3
        """

        state_dict = torch.load(INRWeightFilePath, map_location="cpu")
        layerFeatures = []
        # Calculate the hidden layer index

        if self.activationFunction == "wire":
            # Gauss and sine layers are separated
            lastLayerParameterCount = 4 if "gaussLayer" in list(state_dict.keys())[-1] else 2 # last layer can either be WIRELayer or Linear layer
            nHidden = ((len(state_dict.keys()) - lastLayerParameterCount) // 4) - 1  # divide by 4 since one wire layer has 4 params: gauss w, gauss b, sine w, sine b, and subtract one to exclude the first layer that maps coords to hidden states

            startHidden_idx = 1
            endHidden_idx = nHidden + 1

            def processWire(layerIdx):
                # Worker to concatenate the weights and biases to the feature vector
                sineLayer_w = state_dict[f"_orig_mod.net.{layerIdx}.sineLayer.linear.weight"]  # (d, d)
                sineLayer_b = state_dict[f"_orig_mod.net.{layerIdx}.sineLayer.linear.bias"][..., torch.newaxis]  # (d, 1)
                gaussLayer_w = state_dict[f"_orig_mod.net.{layerIdx}.gaussLayer.linear.weight"]  # (d, d)
                gaussLayer_b = state_dict[f"_orig_mod.net.{layerIdx}.gaussLayer.linear.bias"][..., torch.newaxis]  # (d, 1)

                all_concat = torch.cat([sineLayer_w.view(-1, 1), sineLayer_b, gaussLayer_w.view(-1, 1), gaussLayer_b], dim=0)
                # (2d(d+1), 1)
                layerFeatures.append(all_concat.numpy())

            # Input layer
            if not onlyHidden:
                processWire(0)
            # Hidden layers
            for i in range(startHidden_idx, endHidden_idx):
                processWire(i)
            # Output layer
            if not onlyHidden:
                # Check if the last layer is linear or not
                if "gaussLayer" in state_dict.keys()[-1]:
                    # Wire layer
                    processWire(endHidden_idx) # endHidden is exclusive eg: if 4 hidden layers then it is 5, so the layer at endHidden_idx is the output layer
                else:
                    output_w = state_dict[f"_orig_mod.net.{endHidden_idx}.linear.weight"].view(-1, 1) # (3d, 1)
                    output_b = state_dict[f"_orig_mod.net.{endHidden_idx}.linear.bias"][..., torch.newaxis] # (3, 1)
                    output_concat = torch.cat([output_w, output_b], dim=0)
                    layerFeatures.append(output_concat.numpy())

            # Concatenate all the features in layerFeatures along dim = 0
            featureVector: np.ndarray = np.vstack(layerFeatures, dtype=np.float32)
            return featureVector
        elif self.activationFunction == "siren":
            raise NotImplementedError
        else:
            raise ValueError(f"Invalid activation function: {self.activationFunction}, expected one from siren or wire.")

    def __init__(self, INRWeightPathArr: list[str], yTensor:torch.Tensor, imagePaths:list[str], INRImageKeys:list[int], device, nonBaselineOption="weights", activation="wire", transform=None):
        """
        Holds the INR paths, corresponding ground truth labels, absolute image paths, INR keys, and any transforms. Device is passed to correctly map processWeights
        Can only be accessed by the DatasetDB class: do not access externally.
        """
        # TODO: Finally, inside of getitem or __init__ for the Dataset, create and store xTensor(s). Two options either lazy load (which allows for num_workers/dataloader interface, just gotta change map_location everywhere to CPU and move to device in training loop), or load everything into ctor and just index inside of __getitem__.
        self.INRWeightPathArr = INRWeightPathArr
        self.yTensor = yTensor.pin_memory()
        self.imagePaths = imagePaths
        self.INRImageKeys: list[int] = INRImageKeys
        self.device = device   # You cannot fork CUDA contexts and ask dataloaders to allocate CUDA memory. Move them to CUDA in the training loop.
        # CPU is powerful enough to do whatever processing is needed.
        self.nonBaselineOption = nonBaselineOption
        self.activationFunction = activation # The layer naming scheme (sineLayer, gaussLayer, etc., depends on this)
        self.transform = transform

        # TODO: REMOVE THIS - BALANCED SUBSET OF THE DATA
        # # Find unique indices
        # uniqueIndices = torch.unique(self.yTensor)
        # classSamples = torch.tensor(list(len(torch.where(yTensor == thisVal)[0]) for thisVal in uniqueIndices))
        # n_samples = torch.min(classSamples).item()
        #
        # # Sample n_samples from each class
        # sampleIndices = []
        # for thisClass in uniqueIndices:
        #     sampleIndices.append(torch.where(yTensor == thisClass)[0][0:n_samples])
        # sampleIndices = torch.cat(sampleIndices, dim=0).numpy()
        #
        # self.INRWeightPathArr = np.array(self.INRWeightPathArr)[sampleIndices].tolist()
        # self.yTensor = self.yTensor[sampleIndices]
        # self.imagePaths = np.array(self.imagePaths)[sampleIndices].tolist()
        # self.INRImageKeys = np.array(self.INRImageKeys)[sampleIndices].tolist()
        # TODO: Stop Removing here

        # IMPORTANT: INRTensorArr Loading scheme
        # 1. softmax labels are always pinned to DMA
        # 2. INR weights are processed within the dataset eagerly
        # 3. INR activations are probed inside train_encoder+classifier.py

        if self.nonBaselineOption == "weights":
            # Eager loading
            INRTensorArr = list(map(self.processWeights, tqdm(self.INRWeightPathArr, unit="INR Tensors", desc=f"Loading and processing weights on CPU (pinned for GPU transfer)")))
            self.INRTensors = torch.stack(INRTensorArr, dim=0)
        elif self.nonBaselineOption == "weights_gridLocalized":
            # Lazy loading performed in __getitem__
            pass
        elif self.nonBaselineOption == "activations":
            # INR Tensors are generated inside the training loop, not in the dataloader or dataset.
            # The only task delegated to the dataloader is the quick stacking of weights
            self.stackedINRWeightDict = self.stackWeights(self.INRWeightPathArr)
        elif self.nonBaselineOption == "featureVectors":
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                featureVectorArr = list(tqdm(
                    executor.map(self.weights_to_featureVectors, self.INRWeightPathArr),
                    total=len(self.INRWeightPathArr),
                    unit="INR Feature Vectors",
                    desc=f"Loading and processing INR feature vectors CPU"
                ))
            self.INRFeatureVectors = np.hstack(featureVectorArr) # (n_features, m)
        else:
            raise ValueError(
                f"nonBaselineOption is not recognized: expected one of weights, activations, featureVectors. Got {self.nonBaselineOption} instead.")


    def __len__(self):
        return len(self.yTensor)

    def __getitem__(self, index: int):
        if self.nonBaselineOption == "weights":
            # Eager loading: fetch the tensor already sitting on the GPU
            thisX = self.INRTensors[index]
        elif self.nonBaselineOption == "activations":
            # Outsource probing to the training loop: Just return the INR index directly
            thisX = index
            # thisX = self.processActivations(self.INRWeightPathArr[index])
        elif self.nonBaselineOption == "weights_gridLocalized":
            thisX = self.processWeights_gridLocalized(self.INRWeightPathArr[index])
        thisY = self.yTensor[index]
        thisPath = self.imagePaths[index]
        thisImageKey = self.INRImageKeys[index]
        return thisX, thisY, thisPath, thisImageKey

# _______________________________________________________________________________________________
# Helper 2b: Define a functor class that takes a target size, and resizes and returns the pillow object corresponding to that image.
class LoadAndResizeImage:
    def __init__(self, targetSize:tuple[int, int]=(224, 224)):
        self.targetSize = targetSize

    # operator() functorObject("path/to/image")
    def __call__(self, imagePath:str):
        img = Image.open(imagePath)
        if img.size != self.targetSize:
            img = img.resize(self.targetSize)
        return img

# Helper 2c: Functor to pin the generated image tensors
class PinMemoryFunctor:
    def __init__(self):
        pass
    def __call__(self, inTensor: torch.Tensor):
        return inTensor.pin_memory()

# Part 2b: Implement the Baselines data loader.
class BaselineDownsampledDataset(Dataset):
    """
    Output from dataset object indexing:
    1) x: image or tensor depending on baselineOption,
    2) y: ground truth label
    3) filePath: image file path
    4) ImageKey: INR image key
    """
    def __init__(self, imagePathArr: list[str], recImagePathArr: list[str], InfImagePathArr: list[str], recTensorPathArr: list[str], InfTensorPathArr: list[str], yTensor: torch.Tensor, keyArr: list[int], device, baselineOption: str):
        self.imagePaths = imagePathArr             # Original dataset
        self.recImagePathArr = recImagePathArr     # Reconstructions sampled at original image resolution
        self.InfImagePathArr = InfImagePathArr     # Inference on INR weights at original image resolution
        self.recTensorPathArr = recTensorPathArr   # float32 image tensors of rec
        self.InfTensorPathArr = InfTensorPathArr   # float32 image tensors of inference
        self.yTensor = yTensor.pin_memory()        # class labels, long64
        self.INRImageKeys = keyArr                 # INR image keys
        self.device = device
        self.baselineOption = baselineOption

        # Construct the appropriate transforms depending on the data modality being used.
        # ["images", "reconstructions", "inference", "recTensors", "infrTensors"]

        if baselineOption in ["images", "reconstructions", "inference"]:
            # Transform 1: open the PNG using PIL.Image
            # Transform 2: convert it into a torch tensor (stays on CPU for pinned memory)
            # Transform 3: explicitly cast the image to float32
            # NOTE: Deliberately NOT moving to device here - will be done in batches in training loop for better memory management
            self.transforms = v2.Compose([
                LoadAndResizeImage((224, 224)),
                v2.ToImage(), # tv_Image tensor class that stays on CPU
                PinMemoryFunctor(), # pin it so it is allocated on non-pageable memory for DMA
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])] # imageNet normalization
            )

        # Eager loading
        # TODO: Change the loading scheme to lazy loading once you figure out CUDA multiprocessing.

        if self.baselineOption == "images":
            # xArr is the array of file descriptors for either images, recs, infr, recTensors, or InfrTensors.
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                xArr = list(tqdm(
                    executor.map(self.transforms, self.imagePaths),
                    total=len(self.imagePaths),
                    unit="images",
                    desc="Processing and loading images concurrently on CPU (pinned memory)"
                ))
        elif self.baselineOption == "reconstructions":
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                xArr = list(tqdm(
                    executor.map(self.transforms, self.recImagePathArr),
                    total=len(self.recImagePathArr),
                    unit="images",
                    desc="Processing and loading reconstruction images concurrently on CPU (pinned memory)"
                ))
        elif self.baselineOption == "inference":
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                xArr = list(tqdm(
                    executor.map(self.transforms, self.InfImagePathArr),
                    total=len(self.InfImagePathArr),
                    unit="images",
                    desc="Processing and loading inference images concurrently on CPU (pinned memory)"
                ))
        elif self.baselineOption == "recTensors":
             xArr = list(torch.load(thisRecTensorPath, map_location='cpu').pin_memory().permute(2, 0, 1) for thisRecTensorPath in tqdm(self.recTensorPathArr, unit="tensors", desc=f"Loading and processing reconstruction tensors on CPU (pinned for GPU transfer)"))
        elif self.baselineOption == "infrTensors":
             xArr = list(torch.load(thisInfTensorPath, map_location='cpu').pin_memory().permute(2, 0, 1) for thisInfTensorPath in
                         tqdm(self.InfTensorPathArr, unit="tensors",
                              desc=f"Loading and processing inference tensors on CPU (pinned for GPU transfer)"))
        else:
            raise ValueError(
                f"baselineOption is not recognized: expected one of images, reconstructions, inference, recTensors, infrTensors, got {self.baselineOption} instead.")
        self.xTensor = torch.stack(xArr, dim=0)


    def __len__(self):
        return len(self.imagePaths)

    def __getitem__(self, index: int):
        # if self.baselineOption == "images":
        #     thisX = self.transforms(self.imagePaths[index]).to(self.device)
        # elif self.baselineOption == "reconstructions":
        #     thisX = self.transforms(self.recImagePathArr[index]).to(self.device)
        # elif self.baselineOption == "inference":
        #     thisX = self.transforms(self.InfImagePathArr[index]).to(self.device)
        # elif self.baselineOption == "recTensors":
        #     thisX = torch.load(self.recTensorPathArr[index], map_location=self.device)
        # elif self.baselineOption == "infrTensors":
        #     thisX = torch.load(self.InfTensorPathArr[index], map_location=self.device)
        # else:
        #     raise ValueError(f"baselineOption is not recognized: expected one of images, reconstructions, inference, recTensors, infrTensors, got {self.baselineOption} instead.")

        thisX = self.xTensor[index]
        thisY = self.yTensor[index]
        thisFilePath = self.imagePaths[index]
        thisImageKey = self.INRImageKeys[index]
        return thisX, thisY, thisFilePath, thisImageKey
# ____________________________________________________________________________________________________________________________________________________________________________________
# Part 2c: Implement the Baselines upsampled Dataset
class LoadImage:
    def __call__(self, imagePath: str) -> torch.Tensor:
        return torchvision.io.read_image(imagePath, mode=torchvision.io.ImageReadMode.RGB)

class BaselineUpsampledDataset(Dataset):
    """
    Dataset that processes and returns upsampled images in batches.
    """
    def __init__(self, upsampledPathDict: dict, upsamplingMethod: str, yTensor: torch.Tensor, imagePaths: list[str], INRKeys: list[int], device):
        """
        upsampledPathDict: dict{(upsamplingType: paths)} containing ordered paths of all upsampled arrays
        upsamplingMethod: str (bilinear, INR, lanczos, or bicubic). Must be a key in the above dict.
        yTensor: class labels
        imagePaths: original dataset image paths
        INRKeys: INR database key list
        device: final device on which training takes place.
        Since these images are upsampled to 2464 ** 2, it is impossible to eager load them in float32. This dataset will load them on the fly as they are required during training.
        """
        assert upsamplingMethod in upsampledPathDict.keys()
        self.xArr = upsampledPathDict[upsamplingMethod]
        self.yTensor = yTensor
        self.imagePaths = imagePaths
        self.INRKeys = INRKeys
        self.device = device

        # Define the transforms that will be applied to each image
        self.transforms = v2.Compose([
            LoadImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]  # imageNet normalization
        )

    def __len__(self):
        return len(self.xArr)

    def __getitem__(self, index):
        thisX = self.transforms(self.xArr[index])
        thisY = self.yTensor[index]
        thisFilePath = self.imagePaths[index]
        thisImageKey = self.INRKeys[index]
        return thisX, thisY, thisFilePath, thisImageKey