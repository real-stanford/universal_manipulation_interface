import pickle
import runpy
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import zarr
from click.testing import CliRunner


@pytest.mark.parametrize('missing', [0, 1, None])
def test_replay_buffer_checks_each_video(tmp_path, monkeypatch, missing):
    script = (
        Path(__file__).resolve().parents[1]
        / 'scripts_slam_pipeline'
        / '07_generate_replay_buffer.py'
    )
    # The script changes both the import path and working directory on import.
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cv2, 'setNumThreads', lambda n: None)
    main = runpy.run_path(str(script))['main']
    plan = []
    for i in range(2):
        folder = tmp_path / 'demos' / str(i)
        folder.mkdir(parents=True)
        video = folder / 'raw_video.mp4'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 64))
        if not writer.isOpened():
            pytest.skip('OpenCV has no MP4 encoder')
        writer.write(np.full((64, 64, 3), 128, dtype=np.uint8))
        writer.release()
        if i != missing:
            (folder / 'tag_detection.pkl').write_bytes(pickle.dumps([{'tag_dict': {}}]))
        plan.append(
            {
                'grippers': [
                    {
                        'tcp_pose': np.zeros((1, 6)),
                        'gripper_width': np.zeros(1),
                        'demo_start_pose': np.zeros(6),
                        'demo_end_pose': np.zeros(6),
                    }
                ],
                'cameras': [{'video_path': f'{i}/raw_video.mp4', 'video_start_end': (0, 1)}],
            }
        )
    (tmp_path / 'dataset_plan.pkl').write_bytes(pickle.dumps(plan))

    # One worker forces the first future to be collected before the second is submitted.
    output = tmp_path / 'replay.zarr.zip'
    result = CliRunner().invoke(
        main, [str(tmp_path), '-o', str(output), '-n', '1', '-or', '32,32']
    )
    if missing is None:
        assert result.exit_code == 0, result.exception
        with zarr.ZipStore(str(output), mode='r') as store:
            frames = zarr.open_group(store, mode='r')['data/camera0_rgb'][:]
            assert frames.shape == (2, 32, 32, 3)
            assert frames.any(axis=(1, 2, 3)).all()
    else:
        assert isinstance(result.exception, FileNotFoundError)
        assert 'tag_detection.pkl' in str(result.exception)
        assert not output.exists()
