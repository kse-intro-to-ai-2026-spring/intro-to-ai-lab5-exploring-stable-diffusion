import pytest
import torch
import torch.nn as nn
import numpy as np
from types import SimpleNamespace
from PIL import Image

from grader_utils import load_notebook_functions

hw = load_notebook_functions("lab.ipynb")


# ---------------------------------------------------------------------------
# Tiny synthetic components (no real weights downloaded — CI safe)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_pipe():
    """Tiny fake SD pipeline with three nn.Module components of known sizes."""
    # Use nn.Linear to create components with known, exact parameter counts:
    #   text_encoder: Linear(10, 5)  → 10*5 (weight) + 5 (bias) = 55 params
    #   unet:         Linear(8, 4)   →  8*4 (weight) + 4 (bias) = 36 params
    #   vae:          Linear(6, 3)   →  6*3 (weight) + 3 (bias) = 21 params
    #   total:                                                     112 params
    text_encoder = nn.Linear(10, 5, bias=True)
    unet_model   = nn.Linear(8,  4, bias=True)
    vae_model    = nn.Linear(6,  3, bias=True)

    return SimpleNamespace(
        text_encoder=text_encoder,
        unet=unet_model,
        vae=vae_model,
    )


class TinyUNet(nn.Module):
    """Minimal UNet stub: accepts (sample, timestep, encoder_hidden_states) and
    returns an object with a `.sample` attribute — exactly what diffusers UNets return."""

    def __init__(self, in_channels: int = 4):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, sample, timestep, encoder_hidden_states=None, **kwargs):
        out = self.conv(sample)
        return SimpleNamespace(sample=out)


@pytest.fixture(scope="module")
def tiny_unet():
    m = TinyUNet(in_channels=4)
    m.eval()
    return m


@pytest.fixture(scope="module")
def tiny_scheduler():
    """DDIMScheduler with minimal train steps — no weight downloads needed."""
    from diffusers import DDIMScheduler
    return DDIMScheduler(num_train_timesteps=20, beta_start=0.00085, beta_end=0.012)


class MockImg2ImgPipeline:
    """Fake img2img pipeline that returns a blank PIL image (same size as input)."""

    def __call__(self, prompt, image, strength=0.75, **kwargs):
        dummy = Image.new("RGB", image.size, color=(128, 128, 128))
        return SimpleNamespace(images=[dummy])


# ---------------------------------------------------------------------------
# Task 1 — count_sd_parameters (1 point)
# ---------------------------------------------------------------------------
def test_count_sd_parameters(tiny_pipe):
    """Test for Task 1: Count SD Parameters (1 point)"""
    assert hasattr(hw, "count_sd_parameters"), "Function 'count_sd_parameters' not found in lab.ipynb"

    result = hw.count_sd_parameters(tiny_pipe)

    assert isinstance(result, dict), f"Expected dict, got {type(result).__name__}"
    for key in ("text_encoder", "unet", "vae", "total"):
        assert key in result, f"Missing key '{key}' in returned dict"

    # Known exact counts for our tiny synthetic components
    expected_te  = 10 * 5 + 5    # Linear(10, 5) with bias
    expected_un  =  8 * 4 + 4    # Linear(8,  4) with bias
    expected_vae =  6 * 3 + 3    # Linear(6,  3) with bias
    expected_tot = expected_te + expected_un + expected_vae

    assert result["text_encoder"] == expected_te, (
        f"text_encoder: expected {expected_te}, got {result['text_encoder']}"
    )
    assert result["unet"] == expected_un, (
        f"unet: expected {expected_un}, got {result['unet']}"
    )
    assert result["vae"] == expected_vae, (
        f"vae: expected {expected_vae}, got {result['vae']}"
    )
    assert result["total"] == expected_tot, (
        f"total: expected {expected_tot}, got {result['total']}"
    )


# ---------------------------------------------------------------------------
# Task 2 — run_denoising_loop (2 points)
# ---------------------------------------------------------------------------
def test_run_denoising_loop(tiny_unet, tiny_scheduler):
    """Test for Task 2: Run the Denoising Loop (2 points)"""
    assert hasattr(hw, "run_denoising_loop"), "Function 'run_denoising_loop' not found in lab.ipynb"

    # Small latent tensor (batch=1, channels=4, h=8, w=8)
    torch.manual_seed(0)
    latents = torch.randn(1, 4, 8, 8)
    # Random "text embeddings" (batch=1, seq=5, hidden=16)
    text_embeddings = torch.randn(1, 5, 16)

    result = hw.run_denoising_loop(
        tiny_unet,
        tiny_scheduler,
        latents.clone(),
        text_embeddings,
        num_inference_steps=3,
    )

    # Check return type
    assert isinstance(result, torch.Tensor), (
        f"Expected torch.Tensor, got {type(result).__name__}"
    )

    # Output shape must match input shape
    assert result.shape == latents.shape, (
        f"Shape mismatch: expected {latents.shape}, got {result.shape}"
    )

    # The loop must have modified the latents (denoising changes values)
    assert not torch.allclose(result, latents, atol=1e-6), (
        "Output latents are identical to input — denoising loop may not have run"
    )


# ---------------------------------------------------------------------------
# Task 3 — interpolate_embeddings (2 points)
# ---------------------------------------------------------------------------
def test_interpolate_embeddings():
    """Test for Task 3: Interpolate Embeddings (2 points)"""
    assert hasattr(hw, "interpolate_embeddings"), "Function 'interpolate_embeddings' not found in lab.ipynb"

    # Synthetic embeddings with known values
    torch.manual_seed(1)
    emb1 = torch.randn(1, 77, 768)
    emb2 = torch.randn(1, 77, 768)

    # --- Case 1: 5 steps ---
    result = hw.interpolate_embeddings(emb1, emb2, num_steps=5)

    assert isinstance(result, list), f"Expected list, got {type(result).__name__}"
    assert len(result) == 5, f"Expected 5 embeddings, got {len(result)}"

    for i, emb in enumerate(result):
        assert isinstance(emb, torch.Tensor), f"Item {i} must be a torch.Tensor"
        assert emb.shape == emb1.shape, (
            f"Item {i} shape mismatch: expected {emb1.shape}, got {emb.shape}"
        )

    # First element must equal emb1 (alpha=0)
    assert torch.allclose(result[0], emb1, atol=1e-5), (
        "result[0] must equal embedding1 (alpha=0)"
    )
    # Last element must equal emb2 (alpha=1)
    assert torch.allclose(result[-1], emb2, atol=1e-5), (
        "result[-1] must equal embedding2 (alpha=1)"
    )

    # Middle element (idx=2 of 5) must be the average
    expected_mid = 0.5 * emb1 + 0.5 * emb2
    assert torch.allclose(result[2], expected_mid, atol=1e-5), (
        "result[2] (middle of 5) must be the average: 0.5*emb1 + 0.5*emb2"
    )

    # Monotonic: each step should move from emb1 toward emb2
    # Check that the distance to emb1 increases monotonically
    dists_to_1 = [torch.norm(e - emb1).item() for e in result]
    assert dists_to_1 == sorted(dists_to_1), (
        "Distances to emb1 must increase monotonically (embeddings must move toward emb2)"
    )

    # --- Case 2: 2 steps — just the two endpoints ---
    result2 = hw.interpolate_embeddings(emb1, emb2, num_steps=2)
    assert len(result2) == 2
    assert torch.allclose(result2[0], emb1, atol=1e-5)
    assert torch.allclose(result2[1], emb2, atol=1e-5)


# ---------------------------------------------------------------------------
# Task 4 — edit_image (1 point)
# ---------------------------------------------------------------------------
def test_edit_image():
    """Test for Task 4: Edit an Image (1 point)"""
    assert hasattr(hw, "edit_image"), "Function 'edit_image' not found in lab.ipynb"

    mock_pipe = MockImg2ImgPipeline()
    test_image = Image.new("RGB", (64, 64), color=(200, 100, 50))
    test_prompt = "a watercolor painting of a dog"

    result = hw.edit_image(mock_pipe, test_image, test_prompt, strength=0.6)

    # Must return a PIL Image
    assert isinstance(result, Image.Image), (
        f"Expected PIL.Image.Image, got {type(result).__name__}"
    )
    # Size must match: the mock returns same size as input
    assert result.size == test_image.size, (
        f"Output image size {result.size} doesn't match input size {test_image.size}"
    )
