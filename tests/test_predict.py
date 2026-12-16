import pytest
import torch

from dpa.predict import edit_velocity, processing_size, strip_text_path


def test_processing_size():
    assert processing_size(480, 640) == (480, 640)          # multiples of 16 are kept
    assert processing_size(352, 1216) == (352, 1216)
    assert processing_size(436, 1024) == (432, 1008)        # Sintel: short side 436 -> 432, then 1014 -> 1008
    assert processing_size(1024, 436) == (1008, 432)
    with pytest.raises(ValueError):
        processing_size(8, 640)


def test_text_state_replaces_the_text_path():
    """The text-only blocks' output for a fixed prompt, fed past the removed text path, gives the full model's
    velocity."""
    from diffusers import Flux3Transformer2DModel
    from diffusers.modular_pipelines.flux3.before_denoise import Flux3TextRoPEInputsStep
    torch.manual_seed(0)
    tr = Flux3Transformer2DModel(in_channels=8, cond_in_channels=8, num_layers=2, num_single_layers=2,
                                 attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
                                 timestep_channels=32, axes_dims_rope=(4, 4, 4, 4)).eval()
    prompt = torch.randn(1, 5, 24)
    txt_ids = Flux3TextRoPEInputsStep._prepare_text_ids(prompt)
    z, ref, t = torch.randn(2, 8, 3, 4), torch.randn(2, 8, 3, 4), torch.tensor([0.3, 0.9])
    states = []
    hook = tr.txt_mode_blocks[-1].register_forward_hook(lambda m, i, o: states.append(o))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):   # as on the GPU
        full = edit_velocity(tr, z, ref, t, prompt, txt_ids)
        hook.remove()
        strip_text_path(tr)
        stripped = edit_velocity(tr, z, ref, t, states[0][:1], txt_ids)
    torch.testing.assert_close(stripped, full)
