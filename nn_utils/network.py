import torch
import torch.nn as nn


class ImprovedVAE(nn.Module):
    def __init__(self, image_channels=3, latent_dim=32):
        super(ImprovedVAE, self).__init__()

        # Encoder part with additional convolutional layers and batch normalization
        self.encoder = nn.Sequential(
            nn.Conv2d(
                image_channels, 64, kernel_size=4, stride=2, padding=1
            ),  # Output: [64, 128, 128]
            nn.ReLU(),
            nn.Conv2d(
                64, 128, kernel_size=4, stride=2, padding=1
            ),  # Output: [128, 64, 64]
            nn.ReLU(),
            nn.Conv2d(
                128, 256, kernel_size=4, stride=2, padding=1
            ),  # Output: [256, 32, 32]
            nn.ReLU(),
        )

        # Compute the flattened size
        self.flattened_size = 256 * 32 * 32

        # Latent vectors mu and logvar
        self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
        self.fc_var = nn.Linear(self.flattened_size, latent_dim)

        # Decoder part
        self.decoder_input = nn.Linear(latent_dim, self.flattened_size)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                256, 128, kernel_size=4, stride=2, padding=1, output_padding=0
            ),  # Output: [128, 64, 64]
            nn.ReLU(),
            nn.ConvTranspose2d(
                128, 64, kernel_size=4, stride=2, padding=1, output_padding=0
            ),  # Output: [64, 128, 128]
            nn.ReLU(),
            nn.ConvTranspose2d(
                64, image_channels, kernel_size=4, stride=2, padding=1, output_padding=0
            ),  # Output: [3, 256, 256]
            nn.Sigmoid(),
        )

    def encode(self, x):
        x = self.encoder(x)
        x = torch.flatten(x, start_dim=1)
        mean = self.fc_mu(x)
        logvar = self.fc_var(x)
        return mean, logvar

    def reparameterization(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mean + epsilon * std

    def decode(self, z):
        z = self.decoder_input(z)
        z = z.view(-1, 256, 32, 32)
        return self.decoder(z)

    def forward(self, x):
        mean, logvar = self.encode(x)
        z = self.reparameterization(mean, logvar)
        x_hat = self.decode(z)
        return x_hat, mean, logvar


class VAE_DPNNET(nn.Module):
    def __init__(self, config):
        super(VAE_DPNNET, self).__init__()

        self.image_channels = 3
        self.latent_dim = config.get("latent_dim", 32)
        self.num_layers = config.get("num_layers", 3)

        # Encoder
        encoder_layers = []
        in_channels = self.image_channels
        for i in range(self.num_layers):
            out_channels = 64 * (2**i)
            encoder_layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
            )
            encoder_layers.append(nn.ReLU())
            in_channels = out_channels

        self.encoder = nn.Sequential(*encoder_layers)

        # Calculate flattened size based on image size and num_layers
        self.flattened_size = out_channels * (256 // (2**self.num_layers)) ** 2

        # Latent vectors mu and logvar
        self.fc_mu = nn.Linear(self.flattened_size, self.latent_dim)
        self.fc_var = nn.Linear(self.flattened_size, self.latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(self.latent_dim, self.flattened_size)

        decoder_layers = []
        in_channels = (
            out_channels  # Start with the output channels from the encoder's last layer
        )
        for i in range(self.num_layers - 1, -1, -1):
            out_channels = 64 * (2**i)
            decoder_layers.append(
                nn.ConvTranspose2d(
                    in_channels, out_channels, kernel_size=4, stride=2, padding=1
                )
            )
            decoder_layers.append(nn.ReLU())
            in_channels = out_channels

        decoder_layers.append(
            nn.ConvTranspose2d(
                in_channels, self.image_channels, kernel_size=4, stride=2, padding=1
            )
        )
        decoder_layers.append(nn.Sigmoid())

        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        x = self.encoder(x)
        x = torch.flatten(x, start_dim=1)
        mean = self.fc_mu(x)
        logvar = self.fc_var(x)
        return mean, logvar

    def reparameterization(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mean + epsilon * std

    def decode(self, z):
        z = self.decoder_input(z)
        # Reshape z to the correct size based on the encoder output dimensions
        H = W = 256 // (2**self.num_layers)  # Adjust based on the input size of 256
        z = z.view(-1, 64 * (2 ** (self.num_layers - 1)), H, W)
        return self.decoder(z)

    def forward(self, x):
        mean, logvar = self.encode(x)
        z = self.reparameterization(mean, logvar)
        x_hat = self.decode(z)
        return x_hat, mean, logvar
