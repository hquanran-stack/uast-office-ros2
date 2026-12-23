#!/usr/bin/env python3
"""Export and check the pinned author's tracking checkpoint for CPU ONNX Runtime."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / 'vendor/UAST'
COMMIT = '1fcf5e0d34fc2cb2a0b7cf66d83374f39adb61bf'


def main():
    commit = subprocess.check_output(['git', '-C', UPSTREAM, 'rev-parse', 'HEAD'], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f'Expected UAST {COMMIT}, found {commit}')
    source = UPSTREAM / 'UAST'
    sys.path.insert(0, str(source))
    from policy.uast_network import UASTNetworkTrack

    class TrackPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.track = UASTNetworkTrack()
            weights = source / 'saved/UAST_track/epoch50.pth'
            self.track.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))

        def forward(self, depth, mask, state):
            return self.track.inference(depth, mask, state.clone())

    torch.set_num_threads(2)
    torch.manual_seed(41)
    policy = TrackPolicy().eval()
    sample = (torch.rand(1, 1, 96, 160), torch.zeros(1, 1, 24, 40),
              torch.tensor([[0.5, -0.12, 0.03, 0.2, 0.0, 0.0, 3.0, -0.5, 0.2]]))
    names = ['depth', 'mask', 'state']
    model = ROOT / 'tools/office-uast.onnx'
    temporary = model.with_suffix('.tmp.onnx')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    try:
        with torch.no_grad():
            torch.onnx.export(policy, sample, temporary, opset_version=17,
                              input_names=names, output_names=['endstates', 'scores'])
            session = ort.InferenceSession(str(temporary), sess_options=options,
                                           providers=['CPUExecutionProvider'])
            for visible in (False, True):
                sample[1][0, 0, 9:15, 16:23] = float(visible)
                reference = policy(*sample)
                actual = session.run(None, dict(zip(names, (tensor.numpy() for tensor in sample))))
                for left, right in zip(actual, reference):
                    np.testing.assert_allclose(left, right.numpy(), atol=4e-5, rtol=4e-5)
            assert np.max(np.abs(previous_scores(session, sample, names) - actual[1])) > 1e-4
        temporary.replace(model)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'UAST {commit}: PyTorch/ONNX agreement with empty and visible masks; {model}')


def previous_scores(session, sample, names):
    depth, mask, state = sample
    tensors = (depth.numpy(), np.zeros_like(mask.numpy()), state.numpy())
    return session.run(['scores'], dict(zip(names, tensors)))[0]


if __name__ == '__main__':
    main()
