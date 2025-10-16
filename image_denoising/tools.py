import torch
import matplotlib.pyplot as plt
import os


def add_gaussian_noise(
    images: torch.Tensor,
    mean: float = 0.4,
    std_dev: float = 0.7
) -> torch.Tensor:
    """
    Adds Gaussian noise N(mean, std_dev^2) to images and clips to [0, 1].

    Args:
        images (torch.Tensor): Image tensor (expected values approx [0, 1]).
        mean (float): Mean of the Gaussian noise.
        std_dev (float): Standard deviation of the Gaussian noise.

    Returns:
        torch.Tensor: Images with added noise, clipped to [0, 1].
    """
    print(f"--- Adding Gaussian Noise (Mean={mean}, StdDev={std_dev}) ---")
    if images.shape[0] == 0:
        print("Warning: Cannot add noise to empty tensor.")
        return images

    noise = torch.normal(mean, std_dev, images.shape)
    noisy_images = images + noise
    noisy_images = torch.clamp(noisy_images, 0.0, 1.0)
    print(f"Noise added to {images.shape[0]} images.")
    print("-" * 30)
    return noisy_images


def visualize_samples(
    images: torch.Tensor,
    save_dir: str = None,
    file_name: str = None,
    num_images: int = 40,
    title: str = "Sample Images",
):
    """
    Visualizes and optionally saves a grid of sample images from a tensor. Handles both grayscale and RGB images.

    Args:
        images: A PyTorch tensor of shape (N, C, H, W) containing images to visualize.
            C can be 1 (grayscale) or 3 (RGB).
        save_dir: Path to the directory where the image grid will be saved. If None, image is not saved.
        file_name: Name of the file for saving the visualized image grid. Required if save_dir is provided.
        num_images: Maximum number of images to visualize. Defaults to 40.
        title: Title displayed above the visualization grid. Defaults to "Sample Images".

    Raises:
        ValueError: If images tensor is empty or has incorrect dimensions.
        FileNotFoundError: If the specified save directory does not exist and saving is requested.
    """
    print(f"--- Visualizing Samples: {title} ---")

    if images.numel() == 0:
        print("Cannot visualize samples: Images tensor is empty.")
        print("-" * 30)
        return
    
    if len(images.shape) != 4:
        raise ValueError(f"Expected 4D tensor with shape (batch, channels, height, width), got shape {images.shape}")
    
    num_images = min(num_images, images.shape[0])
    if num_images == 0:
        print("No images to visualize.")
        print("-" * 30)
        return

    num_channels = images.shape[1]
    if num_channels not in [1, 3]:
        print(f"Warning: Unexpected number of channels: {num_channels}. Expected 1 (grayscale) or 3 (RGB).")

    ncols = 8
    nrows = 5

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.5, nrows * 1.5))
    axes = axes.flatten()

    for i in range(num_images):
        img = images[i]

        if num_channels == 1:
            img = img.squeeze()
            axes[i].imshow(img.cpu().numpy(), cmap='gray')
        else:
            img = img.permute(1, 2, 0)  # (3, H, W) -> (H, W, 3)

            img_np = img.cpu().numpy().clip(0, 1)
            axes[i].imshow(img_np)
            
        axes[i].axis('off')

    for j in range(num_images, len(axes)):
        axes[j].axis('off')

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_dir and file_name:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            print(f"Created directory: {save_dir}")
        plt.savefig(os.path.join(save_dir, file_name), dpi=300, bbox_inches='tight')
        print(f"Plot saved to {os.path.join(save_dir, file_name)}")
    
    # plt.show()
    plt.close()
    print("-" * 30)


def plot_errors(err_src, err_trg, title, save_dir, file_name):
    """
    Plots and saves reconstruction error curves for source and target domains.

    Args:
        err_src (list): List of error values for the source domain.
        err_trg (list): List of error values for the target domain.
        title (str): Title of the plot.
        save_dir (str): Directory where the plot will be saved.
        file_name (str): Name of the file for saving the plot.
    """
    epochs = range(1, len(err_src)+1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, err_src, label='Source')
    plt.plot(epochs, err_trg, label='Target')
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Error')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, file_name), dpi=300, bbox_inches='tight')
    # plt.show()
    plt.close()


def is_spd(P):
    """
    check if P is symmetric positive definite (SPD).
    Args:
        P: The P matrix

    Returns:
        Boolean: True if P is SPD, False otherwise

    """
    is_symmetric = torch.allclose(P, P.T, atol=1e-8)

    eigvals_P = torch.linalg.eigvals(P).real
    is_positive_definite = torch.all(eigvals_P > 0)

    return is_symmetric and is_positive_definite


def mapto_SPD_cone(cov, mu, beta, jitter=1e-7):
    """
    Siegel Embedding
    Args:
        cov : covariance matrices
        mu: mean vectors
        beta: a fixed integer
        jitter: a small number

    Returns:
        The P matrix (Embeddings into SPD space)
    """

    beta = torch.tensor(beta).view(1,1).to(mu.device)

    P_11 = cov + (beta * (torch.outer(mu, mu)))

    if mu.dim() == 1:
        mu = mu.unsqueeze(-1)

    top = torch.cat((P_11, mu), dim=1)

    bottom = torch.cat((mu.T, beta), dim=1)
    P = torch.cat((top, bottom), dim=0)

    P = (P + P.T) / 2.0
    P = P + torch.eye(P.size(0)).to(mu.device) * jitter

    assert is_spd(P.clone().detach()), "The P matrix is not SPD!"

    return P