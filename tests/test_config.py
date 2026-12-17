import pytest

from bridge import load_config


@pytest.mark.parametrize("model", ["r1", "r15", "super"])
def test_switching_models_resets_checkpoint_and_keeps_shared_runtime_settings(model):
    config = load_config(model=model)
    assert config["alpamayo"]["variant"] == model
    assert "model_id" not in config["alpamayo"]
    assert "revision" not in config["alpamayo"]
    assert config["alpamayo"]["device"] == "cuda"
    assert config["carla"]["fixed_delta"] == 0.1
    assert ("nav_text" in config["alpamayo"]) == (model == "r15")
    assert config["navigation"]["route"] is (model == "r15")
    assert config["alpamayo"]["num_traj_samples"] == 1


def test_selecting_existing_model_preserves_pinned_checkpoint():
    assert load_config(model="edge") == load_config()


def test_default_edge_drives_a_route_with_the_upstream_sampling_protocol():
    config = load_config()
    assert config["alpamayo"]["nav_text"] == "Continue straight"
    assert config["alpamayo"]["num_traj_samples"] == 6
    assert config["alpamayo"]["trajectory_selection"] == "closest_lateral"
    assert config["navigation"]["route"] is True
