import random
from collections import defaultdict

# Dictionary to hold buckets of images based on width // 100
buckets = defaultdict(list)

# Read the output file
with open('query_all.out', 'r') as f:
    # Skip the 3 header lines
    lines = f.readlines()[3:]

for line in lines:
    parts = [p.strip() for p in line.split('|')]
    if len(parts) < 4:
        continue

    resStr = parts[1]  # e.g., "206x206"
    filePath = parts[3]  # e.g., "/home/.../high_res_data/train/dr/..."

    try:
        width = int(resStr.split('x')[0])
        height = int(resStr.split('x')[1])

        # Determine bucket (200s -> 2, 300s -> 3, 4200s -> 42)
        bucketIdx = width // 100

        # Extract split from the file path ("train", "val", "test", "unlabelled")
        if "high_res_data/" in filePath:
            split = filePath.split("high_res_data/")[1].split("/")[0]
            # Do not include unlabelled images in the resolution buckets
            if split == "unlabelled":
                continue
        else:
            split = "unknown"

        buckets[bucketIdx].append((filePath, (width, height), split))
    except Exception:
        continue

# Randomly sample one image per bucket
imageFilePaths = []
imageResolutions = []
imageSplits = []

# Sort keys so the arrays are ordered from lowest resolution bucket to highest
for bucketIdx in sorted(buckets.keys()):
    chosenImage = random.choice(buckets[bucketIdx])
    imageFilePaths.append(chosenImage[0])
    imageResolutions.append(chosenImage[1])
    imageSplits.append(chosenImage[2])

# Print the arrays formatted as Python code so you can copy/paste it
print("imageFilePaths = [")
for p in imageFilePaths:
    print(f'    "{p}",')
print("]\n")

print("imageResolutions = [")
for r in imageResolutions:
    print(f"    {r},")
print("]\n")

print("imageSplits = [")
for s in imageSplits:
    print(f'    "{s}",')
print("]")

print(f"Number of 100-pixel-increment resolution buckets: {len(imageFilePaths)}")