from pathlib import Path
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

def getAspectRatio(filePath: str) -> float: 
    """
    Returns W/H for the image with path <filePath>
    """
    size = Image.open(filePath).size
    return size[0]/size[1]



if __name__ == "__main__":
    masterDir = Path(__file__).resolve().parent


    listOfImages = list(p for p in masterDir.rglob("*") if p.is_file() and p.suffix == ".JPEG")

    with ProcessPoolExecutor(max_workers=6) as executor:
        aspectRatios = list(tqdm(executor.map(getAspectRatio, listOfImages), total=len(listOfImages)))

    print(sorted(aspectRatios, reverse=True))


