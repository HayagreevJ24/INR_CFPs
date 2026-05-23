# Stage 1: Generating the INR Dataset

"""
This file implements the class GenerateDataset for implementing stage 1 of the INR Project. Tasks addressed:
Task 1: Sample from the desired dataset (low resolution or high resolution). Save and synthesize the INR-Dataset link DB whose details are below
Task 2: Add metadata, such as the number of images, dataset, and a custom note specifying the configuration of the file.
Task 3: Shuffle the generated file paths at random so they match new INR keys. Can be deterministic if seed is specified.
The generateDataset class will be called in the main file.
"""

from pathlib import Path
import random
from torch.utils.data import DataLoader, Dataset
import pickle as pkl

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
    def differential(cls, *args, **kwargs):
        pass
    # TODO

    # Softmax to binary database synthesizer
    @classmethod
    def softmaxToBinary(cls, *args, **kwargs):
        pass
    # TODO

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

    # Alternate ctor load from dict
    @classmethod
    # You DO NOT have to instantiate the object: this function will do it entirely from the pkl object =
    # REQUIRES: path holds a valid pickle file generated using cls.to_pkl
    def from_pkl(cls, loadPath: str):
        # Check if the file exists
        assert Path(loadPath).is_file()
        # Load dict into a local variable
        with open(loadPath, "rb") as f:
            loadDict = pkl.load(f)
        # Check if the master directory is still valid
        assert Path(loadDict['masterPath']).is_dir()
        # Instantiate an object
        # ... this command could throw a key error, it is the user's responsibility to ensure filePath satisfies REQUIRES.
        tempDBObj = cls(loadDict['masterPath'], loadDict['datasetType'], len(loadDict['classNames']), loadDict['classNames'])
        # CONTINUE POPULATING REST OF tempDBObj parameters and then return it TODO 
        return tempDBObj

    # Save to dict
    def to_pkl(self):
        dumpPath = self.masterPath / f'{self.datasetType}_res_INR_db/active_config_db/dbConfig.pkl'
        print(f"Writing to f{str(dumpPath)} ")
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
            random.seed(42)
        # Now go through each class and generate tuples
        for i, className in enumerate(self.classNames):
            # Find the args index containing specification for class
            argspecIndex = -1
            for j, thisSpec in enumerate(args):
                if thisSpec[0].lower() == className:
                    argspecIndex = j
                    break
            if argspecIndex == -1: raise ValueError(f"Invalid class name provided to generateDataset: {className} doesn't exist in database instance.")

            # Train
            trainImagesDir = self.masterPath / f"{self.datasetType}_res_data/train/{className}"
            trainImagePaths = sorted([p.resolve() for p in trainImagesDir.iterdir() if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
            if args[argspecIndex][1] != "all":
                # Sample a subset
                trainImagePaths = random.sample(trainImagePaths, args[argspecIndex][1])
                self.numTrain += args[argspecIndex][1]
            else:
                self.numTrain += len(trainImagePaths)
            # Append excluding INR key; set to -1 placeholder. After shuffling, add the keys from 0 to len - 1.
            for thisImage in trainImagePaths:
                self.trainArr.append((-1, str(thisImage), self.produceOneHot(i), False))

            # Test
            testImagesDir = self.masterPath / f"{self.datasetType}_res_data/test/{className}"
            testImagePaths = sorted([p.resolve() for p in testImagesDir.iterdir() if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
            if args[argspecIndex][2] != "all":
                testImagePaths = random.sample(testImagePaths, args[argspecIndex][2])
                self.numTest += args[argspecIndex][2]
            else:
                self.numTest += len(testImagePaths)
            # Append excluding INR key; set to -1 placeholder. After shuffling, add the keys from 0 to len - 1.
            for thisImage in testImagePaths:
                self.testArr.append((-1, str(thisImage), self.produceOneHot(i), False))

            # Cross-validation
            valImagesDir = self.masterPath / f"{self.datasetType}_res_data/val/{className}"
            valImagePaths = sorted([p.resolve() for p in valImagesDir.iterdir() if
                                     p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
            if args[argspecIndex][3] != "all":
                valImagePaths = random.sample(valImagePaths, args[argspecIndex][3])
                self.numVal += args[argspecIndex][3]
            else:
                self.numVal += len(valImagePaths)
            # Append excluding INR key; set to -1 placeholder. After shuffling, add the keys from 0 to len - 1.
            for thisImage in valImagePaths:
                self.valArr.append((-1, str(thisImage), self.produceOneHot(i), False))
        # Shuffle the arrays, assign indices
        random.shuffle(self.trainArr)
        random.shuffle(self.testArr)
        random.shuffle(self.valArr)
        for i in range(self.numTrain):
            self.trainArr[i] = (i, *(self.trainArr[i][1: ])) # Reassign -1 placeholder of tuple to i (index in array), rest are unchanged.
        for i in range(self.numTest):
            self.testArr[i] = (i, *(self.testArr[i][1: ]))
        for i in range(self.numVal):
            self.valArr[i] = (i, *(self.valArr[i][1: ]))







    # Produce torch dataloaders for baseline and INR here

x = DatasetDB("/home/hayagjey/Desktop/INR_CFPs/INR_storage", "high", 6, ["AMD", "DR", "Glaucoma", "Cataracts", "Myopia", "Normal"])
x.generateDataset(("amd", "all", "all", "all"), ("dr", "all", "all", "all"), ("glaucoma", "all", "all", "all"), ("cataracts", "all", "all", "all"), ("myopia", "all", "all", "all"), ("normal" , "all", "all", "all"))
print(x)


