"""
Smoke test for the entire TabGraphSyn pipeline.
"""
import os
import sys
import subprocess
import pytest
from pathlib import Path

# Add project root to allow imports
sys.path.append(str(Path(__file__).parent.parent))

def test_full_pipeline_smoke(tmp_path):
    """
    Runs the entire pipeline on a tiny, generated dataset to ensure all
    components run without crashing.

    This test calls the main CLI script as a subprocess.

    Args:
        tmp_path (Path): A temporary directory fixture provided by pytest.
    """
    # Define output directories within the temporary test directory
    output_dir = tmp_path / "outputs"
    eval_dir = tmp_path / "eval_results"

    # --- Command to run the full pipeline ---
    command = [
        sys.executable,
        str(Path(__file__).parent.parent / "scripts" / "train.py"),
        "--stage", "all",
        "--dataset", "smoke_test",
        "--epochs", "2",  # Run for 2 epochs to test training loop
        "--batch_size", "8",
        "--latent_dim", "8",
        "--hidden_dim", "16",
        "--k_neighbors", "5",
        "--gnn_hidden_dim", "16",
        "--gnn_out_dim", "8",
        "--diffusion_timesteps", "4", # Very few timesteps for speed
        "--output_dir", str(output_dir),
        "--eval_dir", str(eval_dir)
    ]

    print(f"\nRunning command: {' '.join(command)}")

    # --- Execute the command ---
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False  # Don't fail immediately, we'll check the return code
    )

    # --- Assertions ---

    # 1. Check that the script executed successfully
    assert result.returncode == 0, \
        f"Smoke test failed with return code {result.returncode}.\n" \
        f"STDOUT:\n{result.stdout}\n" \
        f"STDERR:\n{result.stderr}"

    # 2. Check for the creation of key output files
    # VAE outputs
    assert (output_dir / "vae" / "smoke_test" / "best_model.ckpt").exists()
    assert (output_dir / "vae" / "smoke_test" / "train_latents.pt").exists()
    assert (output_dir / "vae" / "smoke_test" / "scaler.pkl").exists()

    # GNN outputs
    assert (output_dir / "gnn" / "smoke_test" / "best_model.ckpt").exists()
    assert (output_dir / "gnn" / "smoke_test" / "relational_embeddings.pt").exists()

    # Diffusion outputs
    assert (output_dir / "diffusion" / "smoke_test" / "best_model.ckpt").exists()

    # Evaluation outputs
    assert (eval_dir / "smoke_test" / "fidelity" / "correlation_heatmap.png").exists()
    assert (eval_dir / "smoke_test" / "utility" / "utility_scores.txt").exists()
    assert (eval_dir / "smoke_test" / "privacy" / "privacy_score.txt").exists()

    print("Smoke test passed successfully!")
