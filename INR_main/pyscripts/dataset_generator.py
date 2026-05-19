# Stage 1: Cataract vs Healthy Binary Classifier

"""
This file implements the class GenerateDataset for implementing stage 1 of the INR UROP Project. Here are the tasks solved by this file:
Task 1: Sample from the desired dataset (low resolution or high resolution) at random. Save input images (x) and output labels (y).
Task 2: Shuffle the dataset paths for input into the model.
The generateDataset class will be called in the main file.
"""

import os
import random


class GenerateDataset:
    """
    Arguments to constructor:
        1. Root path to dataset containing the "Train", "Test" and "Cross Validation" directories. (masterPath)
        2. Number of Classes
    Arguments to generateDataset()
        3a. Permutation of C - class labels (*args): eg: "normal", "amd", "myopia" will assign c = 0 to normal, c = 1 to "amd" and c = 2 to myopia, generating one-hot vectors of corresponding order.
        3b. Number of train, test and val images for each specified class. These are combined with 3a in a tuple.
            Overall, the arguments for item 3 should look as follows: (class0name, class0train, class0test, class0val), (class1name, class1train, class1test, class1val),... and so on.

    Used attributes in final pipeline:
        1. trainArr: list of tuples (training image path, label vector)
        2. testArr: list of tuples (testing image path, label vector)
        3. valArr: list of tuples (cross validation image path, label vector)
    """

    def __init__(self, rootPath, numClasses):
        self.rootPath = rootPath
        self.trainPath = os.path.join(self.rootPath, "train")
        self.testPath = os.path.join(self.rootPath, "test")
        self.valPath = os.path.join(self.rootPath, "val")
        self.classDescriptions = []
        self.trainArr, self.testArr, self.valArr = [], [], []
        self.numClasses = numClasses
        self.genDataLog = ""

    # Helper
    def produceOneHot(self, classNumber):
        return [1 if i == classNumber else 0 for i in range(self.numClasses)]

    def __repr__(self):
        return f"----------DATASET SUMMARY----------\nTotal TRAIN: {len(self.trainArr)}\nTotal TEST: {len(self.testArr)}\nTotal VAL: {len(self.valArr)}\nTOTAL IMAGES: {len(self.trainArr) + len(self.testArr) + len(self.valArr)}\n-----------------------------------" + self.genDataLog + "\n-----------------------------------"

    def generateDataset(self, *args):
        BOLD = "\033[1m"
        RESET = "\033[0m"

        # Check if *args has the same number of classes as numClasses
        if len(args) != self.numClasses:
            print(
                "\033[31mError: Number of classes inconsistent with image requirement descriptions. Please re-check.\033[0m")
            exit(1)

        # Go through each class, obtain as many train, test, cross validation as required, and append tuples to the appropriate list.
        for i in range(self.numClasses):
            # Obtain name of the class
            thisName = args[i][0].lower()
            self.classDescriptions.append(thisName)

            # Training images
            if args[i][1] == "all":
                num_train = len(os.listdir(os.path.join(self.trainPath, thisName)))
                self.trainArr.extend([(os.path.join(self.trainPath, thisName, thisImagePath), self.produceOneHot(i))
                                      for thisImagePath in os.listdir(os.path.join(self.trainPath, thisName))])

                self.genDataLog += f"\nTRAIN | {thisName.upper()}: {BOLD}{num_train}{RESET}"
            else:
                self.trainArr.extend([(os.path.join(self.trainPath, thisName, thisImagePath), self.produceOneHot(i))
                                      for thisImagePath in
                                      random.sample(os.listdir(os.path.join(self.trainPath, thisName)), args[i][1])])
                self.genDataLog += f"\nTRAIN | {thisName.upper()}: {BOLD}{args[i][1]}{RESET}"

            # Testing Images
            if args[i][2] == "all":
                num_test = len(os.listdir(os.path.join(self.testPath, thisName)))
                self.testArr.extend([(os.path.join(self.testPath, thisName, thisImagePath), self.produceOneHot(i))
                                      for thisImagePath in os.listdir(os.path.join(self.testPath, thisName))])
                self.genDataLog += f"\nTEST | {thisName.upper()}: {BOLD}{num_test}{RESET}"
            else:
                self.testArr.extend([(os.path.join(self.testPath, thisName, thisImagePath), self.produceOneHot(i))
                                     for thisImagePath in
                                     random.sample(os.listdir(os.path.join(self.testPath, thisName)), args[i][2])])
                self.genDataLog += f"\nTEST | {thisName.upper()}: {BOLD}{args[i][2]}{RESET}"

            # Cross Validation Images
            if args[i][3] == "all":
                num_val = len(os.listdir(os.path.join(self.valPath, thisName)))
                self.valArr.extend([(os.path.join(self.valPath, thisName, thisImagePath), self.produceOneHot(i))
                                      for thisImagePath in os.listdir(os.path.join(self.valPath, thisName))])
                self.genDataLog += f"\nCROSS-VALIDATION | {thisName.upper()}: {BOLD}{num_val}{RESET}"
            else:
                self.valArr.extend([(os.path.join(self.valPath, thisName, thisImagePath), self.produceOneHot(i))
                                    for thisImagePath in
                                    random.sample(os.listdir(os.path.join(self.valPath, thisName)), args[i][3])])
                self.genDataLog += f"\nCROSS-VALIDATION | {thisName.upper()}: {BOLD}{args[i][3]}{RESET}"

        random.shuffle(self.trainArr)
        random.shuffle(self.testArr)
        random.shuffle(self.valArr)


# Eg: Signature GenerateDataset('', (normal, ., ., .), (cataracts, ., ., .))
# FUTURE WORK: Integrate this with pytorch dataset loader and avail all of its features.


