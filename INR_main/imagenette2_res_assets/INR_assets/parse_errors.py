import numpy as np

with open("glnodes_INRErrLog.txt", "r") as f:
    fatalErrors = f.readlines()
    fatalErrors = [x.strip() for x in fatalErrors]
    fatalErrors = np.array(fatalErrors)


with open("localnodes_INRErrLog.txt", "r") as f:
    fatalErrors2 = f.readlines()
    fatalErrors2 = [x.strip() for x in fatalErrors2]
    fatalErrors = np.append(fatalErrors, fatalErrors2)

def is_relevant_traceback(errMessage: str) -> bool:
    return 'FATAL' in errMessage

fatalErrors_mask = np.vectorize(is_relevant_traceback)(fatalErrors)

fatalErrors = fatalErrors[fatalErrors_mask]



def getInfo(errStr: str):
    imageIndex = errStr.find("image", 0, -1)
    commaIndex = errStr.find(", /", 0, -1)

    if errStr[imageIndex - 5: imageIndex - 1] == 'test':
        imageNumber = int(errStr[(imageIndex + 6):commaIndex])
        splitType = "test"
    elif errStr[imageIndex - 6: imageIndex - 1] == 'train':
        imageNumber = int(errStr[(imageIndex + 6):commaIndex])
        splitType = "train"
    return imageNumber, splitType



fatalErrored_imageInfo: np.ndarray = np.vectorize(getInfo)(fatalErrors)


allIndices = fatalErrored_imageInfo[0].tolist()
allModes = fatalErrored_imageInfo[1].tolist()

print(allIndices)
print(allModes)
print(len(allIndices))