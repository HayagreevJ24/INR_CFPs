#! /usr/bin/env /home/hayagjey/Desktop/INR_CFPs/INR_main/venv/bin/python
# Builds a small, balanced DR vs normal DatasetDB for experiments that refit INRs on a subset (eg: larger RBF grid).

"""
Takes an existing dbConfig.pkl (binary dr/normal or softmax with dr and normal classes) and produces a NEW, self-contained
database under the dataset type "drsubset":

    INR_storage/drsubset_res_data/{train,test,val}/{dr,normal}/<image>      (copies of the selected high-res images)
    INR_storage/drsubset_res_INR_db/active_config_db/dbConfig.pkl          (new DB, INR keys 0..N-1, all unfitted)
    INR_storage/drsubset_res_INR_db/active_config_db/subset_manifest.csv   (new key <-> source key <-> severity)

Balancing per split:
    - Half the images are DR, half are normal.
    - The DR half is split evenly across severity grades 1-4 (ungraded ODIR/RFMID DR images are excluded by default).

The original high_res_INR_db is never touched. Point INR.py / train_encoder_classifier.py at DATASETTYPE = "drsubset" to use it.

Usage (run on the node where the data lives so the image copies stay on the same filesystem):
    python make_DR_subset_db.py --nodeType gl --train 500 --val 100 --test 200
"""

import argparse
import csv
import pickle as pkl
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import utils_local
from dataset_generator import DatasetDB

NEW_DATASET_TYPE = "drsubset"
SOURCE_DATASET_TYPE = "high"
SEVERITY_GRADES = [1, 2, 3, 4]

# ---------------------------------------------------------------------------------------------------------------------
# STEP 1: Arguments
parser = argparse.ArgumentParser(description="Create a balanced DR vs normal subset DB for INR refitting.")
parser.add_argument("--sourcePkl", type=str, default=None,
                    help="Source dbConfig .pkl. Defaults to high_res_INR_db/Classifier Configuration Databases/dbConfig_binaryDR.pkl")
parser.add_argument("--nodeType", type=str, default="local", choices=["local", "gl"])
parser.add_argument("--train", type=int, default=500, help="Total train images (half DR, half normal)")
parser.add_argument("--val", type=int, default=100, help="Total validation images (half DR, half normal)")
parser.add_argument("--test", type=int, default=200, help="Total test images (half DR, half normal)")
parser.add_argument("--includeUngraded", action="store_true",
                    help="Treat ungraded DR images (ODIR/RFMID) as an extra stratum alongside severity 1-4")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing drsubset DB and image folder")
parser.add_argument("--dryRun", action="store_true", help="Print the selection summary without copying or writing anything")
args = parser.parse_args()


# ---------------------------------------------------------------------------------------------------------------------
# STEP 2: Helpers
def getSeverity(fileName: str):
    """Returns the DR severity grade parsed from the file name, or None for ungraded images."""
    match = re.search(r"severity(\d)", fileName)
    return int(match.group(1)) if match else None


def sampleSplit(splitArr: list[tuple], drIndex: int, normalIndex: int, total: int, rng: random.Random) -> list[tuple]:
    """
    Samples a balanced subset of (INRKey, fileName, label, fitted) tuples from one split.
    Half normal, half DR, with the DR half spread evenly across the strata (severity grades, optionally ungraded).
    Leftover counts from integer division go to the lowest severity strata first.
    """
    numDR = total // 2
    numNormal = total - numDR

    normalPool = [image for image in splitArr if image[2].index(1) == normalIndex]
    drStrata = defaultdict(list)
    for image in splitArr:
        if image[2].index(1) == drIndex:
            drStrata[getSeverity(image[1])].append(image)

    strataKeys = SEVERITY_GRADES + ([None] if args.includeUngraded else [])
    perStratum = [numDR // len(strataKeys)] * len(strataKeys)
    for i in range(numDR % len(strataKeys)):
        perStratum[i] += 1

    selected = []
    for key, count in zip(strataKeys, perStratum):
        pool = sorted(drStrata[key], key=lambda image: image[1]) # sort for seed reproducibility regardless of source order
        if count > len(pool):
            raise ValueError(f"Requested {count} DR images of severity {key}, but only {len(pool)} are available in this split.")
        selected.extend(rng.sample(pool, count))

    normalPool = sorted(normalPool, key=lambda image: image[1])
    if numNormal > len(normalPool):
        raise ValueError(f"Requested {numNormal} normal images, but only {len(normalPool)} are available in this split.")
    selected.extend(rng.sample(normalPool, numNormal))
    return selected


# ---------------------------------------------------------------------------------------------------------------------
# STEP 3: Load the source DB and reduce it to binary dr/normal if needed
sourceDBDir = utils_local.getFilePath(SOURCE_DATASET_TYPE, False, "INR", "DB", None, None, args.nodeType)
sourcePkl = Path(args.sourcePkl) if args.sourcePkl else sourceDBDir / "Classifier Configuration Databases" / "dbConfig_binaryDR.pkl"
print(f"Loading source DB: {sourcePkl}")
sourceDB = DatasetDB.from_pkl(str(sourcePkl))
assert sourceDB.datasetType == SOURCE_DATASET_TYPE, f"Expected a {SOURCE_DATASET_TYPE}-res source DB, got {sourceDB.datasetType}."

if sourceDB.classNames != ["dr", "normal"]:
    print(f"Source classes are {sourceDB.classNames}; converting to binary dr vs normal.")
    sourceDB = DatasetDB.softmaxToBinary(sourceDB, "dr")
drIndex = sourceDB.classNames.index("dr")
normalIndex = sourceDB.classNames.index("normal")

# ---------------------------------------------------------------------------------------------------------------------
# STEP 4: Sample balanced splits and re-key them (INR keys 0..N-1, all unfitted)
rng = random.Random(args.seed)
requested = {"train": args.train, "test": args.test, "val": args.val}
sourceArrs = {"train": sourceDB.trainArr, "test": sourceDB.testArr, "val": sourceDB.valArr}

newArrs = {}
manifestRows = []
for split, total in requested.items():
    selected = sampleSplit(sourceArrs[split], drIndex, normalIndex, total, rng)
    rng.shuffle(selected)
    newArrs[split] = [(newKey, image[1], image[2], False) for newKey, image in enumerate(selected)]
    for newKey, image in enumerate(selected):
        manifestRows.append({
            "split": split,
            "newINRKey": newKey,
            "sourceINRKey": image[0],
            "fileName": image[1],
            "className": sourceDB.classNames[image[2].index(1)],
            "severity": getSeverity(image[1]) if image[2].index(1) == drIndex else "",
        })

# Summary
print("\nSUBSET SUMMARY")
for split in requested:
    counts = defaultdict(int)
    for row in manifestRows:
        if row["split"] == split:
            counts["normal" if row["className"] == "normal" else f"dr_sev{row['severity'] or 'ungraded'}"] += 1
    print(f"  {split}: {len(newArrs[split])} images -> {dict(sorted(counts.items()))}")
print(f"  INRs to fit in total: {sum(len(arr) for arr in newArrs.values())}")

if args.dryRun:
    print("\nDry run: nothing was copied or written.")
    exit(0)

# ---------------------------------------------------------------------------------------------------------------------
# STEP 5: Guard against overwriting an existing subset DB
newDataRoot = utils_local.getFilePath(NEW_DATASET_TYPE, False, "INR", "root", None, None, args.nodeType)
newPickleDir = utils_local.getFilePath(NEW_DATASET_TYPE, False, "INR", "DB", None, "pickle", args.nodeType)
newPicklePath = newPickleDir / "dbConfig.pkl"
if newPicklePath.exists() or any(newDataRoot.iterdir()):
    if not args.overwrite:
        raise FileExistsError(f"{newPicklePath} or {newDataRoot} already has content. Re-run with --overwrite to replace it "
                              f"(any INRs already fitted in {NEW_DATASET_TYPE}_res_INR_db will no longer match the new keys).")
    print(f"--overwrite given: clearing {newDataRoot}")
    shutil.rmtree(newDataRoot)
    newDataRoot.mkdir()

# ---------------------------------------------------------------------------------------------------------------------
# STEP 6: Copy the selected images into drsubset_res_data/{split}/{class}/ (copies, not symlinks, for HPC compatibility)
sourceDataRoot = utils_local.getFilePath(SOURCE_DATASET_TYPE, False, "INR", "root", None, None, args.nodeType)
print(f"\nCopying {len(manifestRows)} images from {sourceDataRoot} to {newDataRoot}...")
for row in manifestRows:
    sourceImage = sourceDataRoot / row["split"] / row["className"] / row["fileName"]
    (targetDir := newDataRoot / row["split"] / row["className"]).mkdir(parents=True, exist_ok=True)
    shutil.copy2(sourceImage, targetDir / row["fileName"])

# Create the empty model/rec folders INR.py expects
for split in requested:
    for sub in ["models", "rec"]:
        utils_local.getFilePath(NEW_DATASET_TYPE, False, "INR", "DB", split, sub, args.nodeType)

# ---------------------------------------------------------------------------------------------------------------------
# STEP 7: Build the new DatasetDB and save it in the same dict format as DatasetDB.to_pkl
newDB = DatasetDB(str(newDataRoot.parent), NEW_DATASET_TYPE, 2, list(sourceDB.classNames))
newDB.trainArr, newDB.testArr, newDB.valArr = newArrs["train"], newArrs["test"], newArrs["val"]
newDB.numTrain, newDB.numTest, newDB.numVal = len(newDB.trainArr), len(newDB.testArr), len(newDB.valArr)

saveDict = {
    "masterPath": newDB.masterPath,
    "datasetType": newDB.datasetType,
    "classNames": newDB.classNames,
    "numImages": [newDB.numTrain, newDB.numTest, newDB.numVal],
    "numFitted": [newDB.trainFitted, newDB.testFitted, newDB.valFitted],
    "trainArr": newDB.trainArr,
    "testArr": newDB.testArr,
    "valArr": newDB.valArr
}
with open(newPicklePath, "wb") as f:
    pkl.dump(saveDict, f)

with open(newPickleDir / "subset_manifest.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(manifestRows[0].keys()))
    writer.writeheader()
    writer.writerows(manifestRows)

# Sanity check: reload through the library and confirm every image resolves
reloadedDB = DatasetDB.from_pkl(str(newPicklePath))
for split, arr in [("train", reloadedDB.trainArr), ("test", reloadedDB.testArr), ("val", reloadedDB.valArr)]:
    for image in arr:
        assert (newDataRoot / split / reloadedDB.classNames[image[2].index(1)] / image[1]).is_file(), f"Missing image after copy: {image}"

print(f"\nWrote new DB: {newPicklePath}")
print(f"Wrote manifest: {newPickleDir / 'subset_manifest.csv'}")
print(reloadedDB)
