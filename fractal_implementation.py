import torch
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

'''The plan is to implement a Barnsley fern. Since in definition each fern is sequential, to use parallellism as per the task sheet with tensors we will run lots of ferns at once'''


# load into PyTorch tensors
x = torch.tensor(0.0, device=device)
y = torch.tensor(0.0, device=device)

xs = []
ys = []


for i in range(100000):
    r = torch.rand(1, device=device).item()

    if r < 0.01:
        xn = torch.tensor(0.0, device=device)
        yn = 0.16 * y
    elif r < 0.86:
        xn = 0.85 * x + 0.04 * y
        yn = -0.04 * x + 0.85 * y + 1.6
    elif r < 0.93:
        xn = 0.20 * x - 0.26 * y
        yn = 0.23 * x + 0.22 * y + 1.6
    else:
        xn = -0.15 * x + 0.28 * y
        yn = 0.26 * x + 0.24 * y + 0.44

    # update the state
    x, y = xn, yn

    xs.append(x.item())
    ys.append(y.item())


#plot
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(16,10))
plt.scatter(xs, ys, s=0.2)
plt.tight_layout(pad=0)
plt.show()