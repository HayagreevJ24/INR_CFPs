import os
import pickle
from PIL import Image
import numpy as np
import cv2

os.chdir("/Users/hayagreevj/Documents/Research Projects/Michigan UROP/Resolution Agnostic Deep Learning for Medical Imaging/RetinalINRClassification - Stage 1 (Healthy Cataract Binary)/TrainINRReconstructions")
recimage = cv2.imread('lowest_3.125e-3_maxPSNR_reconstruction.png', cv2.IMREAD_GRAYSCALE)

os.chdir("/Users/hayagreevj/Documents/Research Projects/Michigan UROP/Resolution Agnostic Deep Learning for Medical Imaging/RetinalINRClassification - Stage 1 (Healthy Cataract Binary)")

with open('trainArrSave.pkl', 'rb') as f:
    data = pickle.load(f)

image_path = data[0][0]
print(image_path)
img_array = np.array(Image.open(image_path).convert('L'))

laplacian_var_rec = cv2.Laplacian(recimage, cv2.CV_64F).var()
laplacian_var_orig = cv2.Laplacian(img_array, cv2.CV_64F).var()

variance_rec = np.var(recimage)
variance_orig = np.var(img_array)

print(f"Laplacian Variance of reconstruction: {laplacian_var_rec}")
print(f"Laplacian Variance of Original: {laplacian_var_orig}")
print(f"Normal Variance of reconstruction: {variance_rec}")
print(f"Normal Variance of Original: {variance_orig}")
