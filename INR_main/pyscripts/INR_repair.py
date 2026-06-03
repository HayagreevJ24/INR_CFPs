import re
import pickle
import os
os.chdir("/home/hayagjey/Desktop/INR_main/high_res_assets/INR_assets")
files = ["priorFittingMetrics.txt", "valINRmetrics.txt", "testINRmetrics_5090.txt", "testINRmetrics_6000.txt"]
bad = {
    "priorFittingMetrics.txt": 0,
    "testINRmetrics_5090.txt": 0,
    "testINRmetrics_6000.txt": 0,
    "valINRmetrics.txt": 0
}

badArrays = {
    "priorFittingMetrics.txt": [],
    "testINRmetrics_5090.txt": [],
    "testINRmetrics_6000.txt": [],
    "valINRmetrics.txt": []
}


for filename in files:
    try:
        with open(filename, 'r') as f:
            for line in f:
                # Look for lines containing an image log and PSNR metrics
                if "IMAGE" in line and "PSNR: final:" in line:
                    psnr_match = re.search(r'PSNR: final:\s*([\d\.]+)', line)
                    # If PSNR is less than 20, it's a corrupted INR
                    if psnr_match and float(psnr_match.group(1)) < 20.0:
                        # Extract the file path just before the first " | " separator
                        with open(f"{filename}_bad_full.txt", "a") as f1:
                            f1.write(line)
                        with open(f"{filename}_bad_idx.txt", "a") as f2:
                            # Save the match object to a variable
                            data_match = re.search(r'(TRAIN|VAL|TEST)\s+IMAGE\s+(\d+):', line)

                            # If it successfully found a match...
                            if data_match:
                                # group(1) is the word (TRAIN/VAL/TEST)
                                # group(2) is the number (1402)
                                index = data_match.group(2)
                                badArrays[filename].append(int(index))
                                # Now write just the number to your file!
                                f2.write(str(index) + "\n")
                        bad[filename] += 1
    except FileNotFoundError:
        pass

with open("trainbadIDX.pkl", "wb") as f:
    pickle.dump(badArrays["priorFittingMetrics.txt"], f)

with open("testbadIDX.pkl", "wb") as f:
    pickle.dump(badArrays["testINRmetrics_5090.txt"] + badArrays["testINRmetrics_6000.txt"], f)

with open("valbadIDX.pkl", "wb") as f:
    pickle.dump(badArrays["valINRmetrics.txt"], f)



print(bad)
print(badArrays)