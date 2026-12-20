import numpy as np
import pytest

from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler


@pytest.mark.parametrize('duration, frames', [(1, 60), (0.5, 30)])
def test_max_duration_applies_to_each_episode(duration, frames):
    buffer = ReplayBuffer.create_empty_numpy()
    for offset in (0, 100):
        buffer.add_episode({
            'robot0_gripper_width': np.full((75, 1), 0.1),
            'action': np.arange(offset, offset + 75)[:, None],
        })

    sampler = SequenceSampler(
        shape_meta={}, replay_buffer=buffer, rgb_keys=[], lowdim_keys=[],
        key_horizon={'action': 3}, key_latency_steps={'action': 0},
        key_down_sample_steps={'action': 2}, max_duration=duration)

    windows = frames - 4
    assert len(sampler) == 2 * windows
    np.testing.assert_array_equal(
        sampler.sample_sequence(windows)['action'][:, 0], [100, 102, 104])
    np.testing.assert_array_equal(
        sampler.sample_sequence(-1)['action'][:, 0],
        [100 + frames - 5, 100 + frames - 3, 100 + frames - 1])
