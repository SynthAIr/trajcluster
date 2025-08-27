"""
This module provides utility functions for diffusion models, based on https://github.com/lucidrains/denoising-diffusion-pytorch.

Available Functions:
- linear_beta_schedule: Implements a linear progression of beta values.
- cosine_beta_schedule: Utilizes a cosine function for beta schedule.
- sigmoid_beta_schedule: Generates beta values based on a sigmoid function.
- extract: Reshapes tensors based on timestep indices, useful in diffusion processes.
- Other utility functions for normalization, conversion, and data processing.

Author: [Abdulmajid Murad]
Created: [10 May 2024]
Last Modified: [ ... ]
"""

import math
from typing import Any, Callable, Iterator, List, Tuple, Union

import torch
from PIL import Image


def linear_beta_schedule(timesteps: int) -> torch.Tensor:
    """
    Generates a linear beta schedule for a diffusion process, proposed
    in the original DDPM paper.

    Args:
    - timesteps (int): The total number of timesteps in the diffusion process.

    Returns:
    - torch.Tensor: A 1-D tensor of beta values, increasing linearly from `beta_start` to `beta_end`.

    """

    # Scale factor to adjust the range of beta values based on the number of timesteps
    scale = 1000 / timesteps

    # Define the starting and ending values for beta. These are scaled based on the total timesteps.
    beta_start = scale * 0.0001
    beta_end = scale * 0.02

    # Create and return a tensor of beta values, evenly spaced on a linear scale
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """
    Generates a cosine beta schedule for the diffusion process.

    Args:
    - timesteps (int): The number of timesteps in the diffusion process.
    - s (float): to shift the input to the cosine function. This shift changes the starting point of the cosine wave, which in turn changes the shape of the noise schedule. Default value is 0.008.

    Returns:
    - torch.Tensor: A tensor of beta values following a cosine schedule.

    Reference:
    - The cosine schedule was proposed in the paper "Improved Denoising Diffusion Probabilistic Models".
      URL: https://arxiv.org/abs/2102.09672
    """

    # number of steps= T + 1: to account for \hat{alpha}_t end cases
    steps = timesteps + 1

    # here we use linspace instead of arange because we need specific number of steps as opposed specific step size in torch.arange(0, timesteps + 1, 1)
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps

    # \hat{alpha}_t = cos^2((t/T + s) / (1 + s) * \pi / 2)
    alphas_cumprod = torch.cos((t + s) / (1 + s) * torch.pi * 0.5) ** 2

    # normalize so that the first element is 1. Another option is to use alphas_cumprod = alphas_cumprod / alphas_cumprod.max[0] to normalize to the maximum value if the cosine schedule did not start at 1 (i.e. s != 0)
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

    # \beta_t = 1 - \alpha_t  = 1 - \hat{alpha}_{t+1} / \hat{alpha}_t
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])

    # clip to avoid extreme values (0 or 1)
    return torch.clip(betas, 0.0001, 0.9999)


def sigmoid_beta_schedule(
    timesteps: int,
    start: float = -3,
    end: float = 3,
    tau: float = 1,
    clamp_min: float = 1e-5,
) -> torch.Tensor:
    """
    Generates a sigmoid beta schedule for the diffusion process.

    Args:
    - timesteps (int): The number of timesteps in the diffusion process.
    - start (float): The starting value for the sigmoid function. Default is -3.
    - end (float): The ending value for the sigmoid function. Default is 3.
    - tau (float): A scaling factor for the sigmoid function. Default is 1.
    - clamp_min (float): Minimum value for clipping beta values to avoid numerical issues. Default is 1e-5. not used in the implementation

    Returns:
    - torch.Tensor: A tensor of beta values following a sigmoid schedule.

    Reference:
    - The sigmoid schedule was proposed in "Scalable Adaptive Computation for Iterative Generation".
      URL: https://arxiv.org/abs/2212.11972 - Figure 8
    """

    # Increment the number of steps by 1 compared to timesteps
    steps = timesteps + 1

    # Create a tensor of values from 0 to 1, evenly spaced, corresponding to each timestep
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps

    # Calculate the start and end values of the sigmoid function
    v_start = torch.tensor(start / tau).sigmoid()
    v_end = torch.tensor(end / tau).sigmoid()

    # Compute the cumulative product of alphas using a sigmoid function
    alphas_cumprod = (-((t * (end - start) + start) / tau).sigmoid() + v_end) / (
        v_end - v_start
    )

    # Normalize alphas_cumprod so that its first value is 1
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

    # Calculate the beta values from alphas_cumprod
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])

    # Clip the beta values to be within [0, 0.999] to maintain numerical stability
    return torch.clip(betas, 0, 0.999)


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
    """
    Extract elements from a tensor `a` using indices in tensor `t` and reshape the output.

    This function is particularly useful in diffusion models where elements like beta values
    need to be selected according to the current timestep and then reshaped to match the dimensions
    of another tensor, typically representing a batch of data.

    Args:
    - a (torch.Tensor): A 1-D tensor from which elements are to be extracted.
      For example, it can be a tensor of beta values in a diffusion process.
    - t (torch.Tensor): A tensor containing indices for which elements are to be extracted from `a`.
      The shape of `t` usually represents the batch size.
    - x_shape (tuple): The shape of the batch data. It is used to determine the final shape of the output tensor.

    Returns:
    - torch.Tensor: The tensor with extracted values, reshaped to match the dimensions specified in x_shape.

    Example:
    - a.shape = [300] (e.g., betas in a diffusion model with 300 timesteps)
    - t.shape = [128] (a batch size of 128)
    - x_shape = [128, 1, 28, 28] (representing a batch of 128 images with 1 channel and 28x28 dimensions)
    - The function will reshape the extracted tensor to [128, 1, 1, 1] to match the first dimension of x_shape.
    """
    # Get the batch size from t's shape
    b, *_ = t.shape

    # Extract elements from `a` at indices specified by `t`
    out = a.gather(-1, t)

    # Reshape the output to match the dimensions specified in x_shape,
    # but with all dimensions except the first set to 1.
    out = out.reshape(b, *((1,) * (len(x_shape) - 1)))

    return out


def exists(x: Any) -> bool:
    """Check if the given variable is not None."""
    return x is not None


def default(val: Any, d: Union[Callable, Any]) -> Any:
    """Return the value 'val' if it exists; otherwise, return 'd'. If 'd' is callable, it's invoked."""
    if exists(val):
        return val
    return d() if callable(d) else d


def cast_tuple(t: Any, length: int = 1) -> Tuple:
    """Convert the input into a tuple of specified length. If the input is already a tuple, return it unchanged."""
    if isinstance(t, tuple):
        return t
    return (t,) * length


def divisible_by(numer: int, denom: int) -> bool:
    """Check if the first number is divisible by the second number."""
    return (numer % denom) == 0


def identity(t: Any, *args: Any, **kwargs: Any) -> Any:
    """Return the input value unchanged. Args and kwargs are ignored."""
    return t


def cycle(dl: List[Any]) -> Iterator:
    """Generate an infinite cycle of the elements in the list."""
    while True:
        for data in dl:
            yield data


def has_int_squareroot(num: int) -> bool:
    """Check if the number has an integer square root."""
    root = math.sqrt(num)
    return root.is_integer()


def num_to_groups(num: int, divisor: int) -> List[int]:
    """Divide a number into groups of 'divisor', with the last group containing the remainder if any."""
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr


def convert_image_to_fn(img_type: str, image: Image) -> Image:
    """Convert an image to the specified mode only if it's not already in that mode."""
    if image.mode != img_type:
        return image.convert(img_type)
    return image


# Normalization functions


def normalize_to_neg_one_to_one(img: Image) -> Image:
    """Normalize image pixel values to the range [-1, 1]."""
    return img * 2 - 1


def unnormalize_to_zero_to_one(t: Any) -> Any:
    """Convert values from the range [-1, 1] back to [0, 1]."""
    return (t + 1) * 0.5
