import torch
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

'''The plan is to implement a Barnsley fern. Since in definition each fern is sequential, to use parallellism as per the task sheet with tensors we will run lots of ferns at once'''

#paralellising the ferns in one batch, each 100 iterations
batches = 10000
iterations = 100

#tensors to hold the x and y values of the fern growth points, all starting at (0, 0)
x = torch.zeros(batches, device=device)
y = torch.zeros(batches, device=device)

#vars to store all the fern growth points
xs = []
ys = []

for i in range(iterations):
    #now instead of one rand number we generate a batch of random numbers using tensors with torch
    r = torch.rand(batches, device=device)

    #clone to avoid overwriting the original x and y values 
    xn, yn = x.clone(), y.clone()

    #applying the rules where we find the subset of random numbers that apply to each rule, then apply the rule to the corresponding x and y values
    subset = r < 0.01
    xn[subset] = 0
    yn[subset] = 0.16 * y[subset]

    subset = (r >= 0.01) & (r < 0.86)
    xn[subset] = 0.85 * x[subset] + 0.04 * y[subset]  
    yn[subset] = -0.04 * x[subset] + 0.85 * y[subset] + 1.6

    subset = (r >= 0.86) & (r < 0.93)
    xn[subset] = 0.20 * x[subset] - 0.26 * y[subset]
    yn[subset] = 0.23 * x[subset] + 0.22 * y[subset] + 1.6

    subset = r >= 0.93
    xn[subset] = -0.15 * x[subset] + 0.28 * y[subset]
    yn[subset] = 0.26 * x[subset] + 0.24 * y[subset] + 0.44

    # update the state for the next step to get the new fern growth points
    x, y = xn, yn

    #store the current fern growth points
    xs.append(x)
    ys.append(y)


#plot
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(16,10))

plt.scatter(xs, ys, s=0.02)

plt.tight_layout(pad=0)
plt.show()

