import torch
import numpy as np
def mixup_data(x, y, alpha=1.0):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).cuda()  # Ensure index is on the correct device

    # Perform mixup on inputs
    mixed_x = lam * x + (1 - lam) * x[index, :]

    # Handle mixup for dictionary-based targets, ensuring both tensors are on the same device
    mixed_y = {}
    for key in y:
        y[key] = y[key].cuda()  # Ensure y[key] is on the same device as index
        mixed_y[key] = lam * y[key] + (1 - lam) * y[key][index]

        # Unsqueeze for binary targets to ensure shape compatibility
        # if key in ['carotid_atherosclerosis', 'sex']:  # Assuming these are binary targets
        mixed_y[key] = mixed_y[key].unsqueeze(1)

    # print('shape of mixed ', mixed_y['carotid_atherosclerosis'].shape,mixed_y['sex'].shape, mixed_y['age'].shape)

    return mixed_x, mixed_y, lam




def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
