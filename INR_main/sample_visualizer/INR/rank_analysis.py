# Rank analysis for INR weight matrices
import numpy as np
import torch
from numpy.linalg import matrix_rank
import os


os.chdir(os.path.dirname(__file__))

INRWeights = torch.load("1773_model.pth", map_location="cpu")

print(INRWeights)

W_1 = INRWeights["net.1.linear.weight"].numpy().astype(np.float32)
b_1 = INRWeights["net.1.linear.bias"].numpy().astype(np.float32)

print(matrix_rank(W_1))

# Are these positive real-valued symmetric?

W_2 = INRWeights["net.2.linear.weight"].numpy().astype(np.float32)
print(matrix_rank(W_2))

W_3 = INRWeights["net.3.linear.weight"].numpy().astype(np.float32)
print(matrix_rank(W_3))

W_4 = INRWeights["net.4.linear.weight"].numpy().astype(np.float32)
print(matrix_rank(W_4))

sigma = np.linalg.svd(W_1, compute_uv=False)
print(np.sum(sigma ** 2)/(np.max(sigma) ** 2))
sigma = np.linalg.svd(W_2, compute_uv=False)
print(np.sum(sigma ** 2)/(np.max(sigma) ** 2))
sigma = np.linalg.svd(W_3, compute_uv=False)
print(np.sum(sigma ** 2)/(np.max(sigma) ** 2))
sigma = np.linalg.svd(W_4, compute_uv=False)
print(np.sum(sigma ** 2)/(np.max(sigma) ** 2))
# Compute the stable rank


print(sigma)
