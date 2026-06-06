# Rank analysis for INR weight matrices
import numpy as np
import torch
from numpy.linalg import matrix_rank

INRWeights = torch.load('1773_model.pth', map_location="cpu")

print(INRWeights.keys())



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

U, sigma, V = np.linalg.svd(W_1)

# Compute the stable rank
print(np.sum(sigma ** 2)/(sigma[np.argmax(sigma)] ** 2))

print(sigma)
