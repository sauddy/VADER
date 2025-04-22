def validate_vae_config(config):
    input_size = 256  # Assuming fixed input image size
    num_layers = config["num_layers"]
    base_channels = config["base_channels"]
    latent_dim = config["latent_dim"]

    # Calculate spatial size at encoder output
    spatial_size = input_size // (2 ** num_layers)

    # Flattened size = C × H × W
    flattened_size = base_channels * (2 ** (num_layers - 1)) * spatial_size * spatial_size

    # Basic constraints
    if spatial_size < 1:
        raise ValueError(f"[INVALID CONFIG] num_layers={num_layers} results in zero-sized spatial dimension.")

    if flattened_size < latent_dim:
        raise ValueError(
            f"[INVALID CONFIG] latent_dim={latent_dim} is too large for flattened_size={flattened_size}."
        )

    if base_channels > 128:
        raise ValueError(f"[INVALID CONFIG] base_channels={base_channels} is too large and may cause OOM.")

    return True