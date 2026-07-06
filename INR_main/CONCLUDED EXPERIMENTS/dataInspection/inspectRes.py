import concurrent.futures
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm


def getResolution(filePath):
    """
    Helper function to be executed by the worker threads.
    Opens the image, extracts the size, and closes the file safely.
    Returns the file path along with width and height.
    """
    try:
        # Using a context manager ensures the file stream is closed immediately
        with Image.open(filePath) as img:
            return (filePath, img.size[0], img.size[1])
    except Exception:
        # If a non-image file is in the directory, ignore it gracefully
        return None


def printTable(title, dataList):
    """
    Helper function to neatly print the image resolutions in a table.
    """
    resultString = ""
    print(f"\n{title}")
    resultString += f"\n{title}"
    print(f"{'Rank':<6} | {'Resolution':<12} | {'Area':<12} | {'File Path'}")
    resultString += f"\n{'Rank':<6} | {'Resolution':<12} | {'Area':<12} | {'File Path'}"
    print("-" * 100)
    resultString += "\n" + ("-" * 100)
    for index, item in enumerate(dataList):
        area, width, height, filePath = item
        resString = f"{width}x{height}"
        print(f"{index + 1:<6} | {resString:<12} | {area:<12} | {filePath}")
        resultString += f"\n{index + 1:<6} | {resString:<12} | {area:<12} | {filePath}"
    return resultString


def main():
    masterPath = Path("/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_data/")
    allImagePaths = list(filter(lambda x: x.is_file(), masterPath.rglob("*")))

    imageDetails = []
    maxWorkers = 6
    print(f"Found {len(allImagePaths)} files. Processing {maxWorkers} at a time...")

    # Initialize the ThreadPoolExecutor with 20 workers
    with concurrent.futures.ThreadPoolExecutor(max_workers=maxWorkers) as executor:

        # Submit all tasks to the thread pool
        futures = [executor.submit(getResolution, path) for path in allImagePaths]

        # as_completed yields futures as soon as they finish, allowing tqdm to update smoothly
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            result = future.result()

            if result is not None:
                filePath, width, height = result
                area = width * height

                # Store tuple of (area, width, height, filePath) for easy sorting
                imageDetails.append((area, width, height, filePath))

    if not imageDetails:
        print("\nNo valid images were found to process.")
        return

    # Sort the list of images by area (ascending order)
    imageDetails.sort(key=lambda x: x[0])

    with open("query_all.out", "w") as f:
        f.write(printTable("All Image Resolutions", imageDetails))

    # Extract top 10 (largest) and bottom 10 (smallest)
    bottom10Images = imageDetails[:10]
    top10Images = imageDetails[-10:]

    # Reverse the top 10 list so the highest resolution appears first (Rank 1)
    top10Images.reverse()

    # Print out the results in neatly formatted tables
    with open("query_top10.out", "w") as f:
        f.write(printTable("Top 10 Files with Highest Resolution", top10Images))
    with open("query_bottom10.out", "w") as f:
        f.write(printTable("Top 10 Files with Lowest Resolution", bottom10Images))

if __name__ == "__main__":
    main()