import torch
import torch.nn.functional as F

def loss_function(x, x_hat, mean, log_var):
    # Flatten the inputs and outputs to compare corresponding pixels
    x = x.view(-1, 3 * 256 * 256)  # Flatten input images to [batch_size, 3*256*256]
    x_hat = x_hat.view(-1, 3 * 256 * 256)  # Flatten reconstructed images to [batch_size, 3*256*256]

    # Reconstruction loss using Mean Squared Error
    reproduction_loss = F.mse_loss(x_hat, x, reduction='sum')

    # Kullback-Leibler divergence
    KLD = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp())

    return reproduction_loss + KLD