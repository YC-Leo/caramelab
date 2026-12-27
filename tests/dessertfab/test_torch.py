"""PyTorch: layers and the wiring read from forward, and (experimental) a recorded training loop."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

import caramelab.dessertfab as fab  # noqa: E402


def roles(F):
    return {s.name: s.role for s in F.stations if s.kind == 'object'}   # methods read from the source: not roles


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3)
        self.bn = nn.BatchNorm2d(4)
        self.act = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(4 * 3 * 3, 2)

    def forward(self, x):
        return self.fc(self.flat(self.pool(self.act(self.bn(self.conv(x))))))


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.norm(x + torch.relu(self.lin(x)))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(4, 8)
        self.block = Block(8)
        self.out = nn.Linear(8, 1)

    def forward(self, x):
        return self.out(self.block(self.inp(x)))


def train(seed=0, epochs=2):
    torch.manual_seed(seed)
    X, y = torch.randn(64, 4), torch.randn(64, 1)
    loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True)
    model, loss_fn = Net(), nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    with torch.no_grad():
        return model(X)


def test_sequential_blueprint():
    net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 1))
    F = fab.blueprint(net)
    assert [(s.name, s.role) for s in F.stations] == [('Sequential', 'pipeline'), ('0', 'layer'), ('1', 'activation'),
                                                     ('2', 'regularize'), ('3', 'layer')]
    assert F.station('Sequential').params['n_parameters'] == 8 * 16 + 16 + 16 + 1
    lin = F.station('0')
    assert lin.params['in_features'] == 8 and lin.params['out_features'] == 16 and lin.params['bias'] is True
    assert F.station('2').changed == ['p'] and len(F.belts) == 3


def test_cnn_blueprint():
    F = fab.blueprint(SmallCNN())
    assert roles(F) == {'SmallCNN': 'model', 'conv': 'layer', 'bn': 'scale', 'act': 'activation', 'pool': 'reduce',
                        'flat': 'feature', 'fc': 'layer'}
    assert F.station('SmallCNN').recognized_by == 'library:torch' and F.station('SmallCNN').family == 'neural'


@pytest.mark.recording
def test_training_loop_recorded():
    with fab.experimental.record() as rec:
        train()
    F = rec.factory
    assert rec.error is None
    r = roles(F)
    assert {k: r[k] for k in ('Net', 'inp', 'block', 'lin', 'norm', 'out', 'MSELoss', 'Adam')} == {
        'Net': 'model', 'inp': 'layer', 'block': 'layer', 'lin': 'layer', 'norm': 'scale', 'out': 'layer',
        'MSELoss': 'loss', 'Adam': 'optimizer'}
    inputs = [s.name for s in F.stations if s.role == 'input']
    assert sorted(inputs) == ['X', 'xb', 'yb']                         # 8 batches of one stream, not 8 inputs each
    assert F.station('MSELoss').calls['backward']['count'] == 8
    assert F.station('Adam').calls['step']['count'] == 8 and F.station('Adam').calls['zero_grad']['count'] == 8
    assert F.station('Net').calls['forward']['count'] == 9
    assert F.station('Adam').params['lr'] == 0.01
    ctrl = [(F.station_by_id(b.src).name, F.station_by_id(b.dst).name, b.label) for b in F.belts if b.found_by == 'control']
    assert ctrl == [('Adam', 'Net', 'updates weights')]
    assert any(e.type == 'backward' for e in F.events)


@pytest.mark.recording
def test_recording_changes_no_result():
    plain = train(seed=3)
    with fab.experimental.record():
        traced = train(seed=3)
    assert torch.equal(plain, traced)


@pytest.mark.recording
@pytest.mark.skipif(shutil.which('node') is None, reason='node is not installed')
def test_training_page_replays(tmp_path):
    with fab.experimental.record() as rec:
        train(epochs=1)
    path = tmp_path / 'torch.html'
    rec.factory.to_html(path, detail=3)
    harness = Path(__file__).with_name('page_harness.mjs')
    out = json.loads(subprocess.run([shutil.which('node'), str(harness), str(path), '2000'], capture_output=True,
                                    text=True, timeout=60, check=True).stdout)
    n = len(rec.factory.events)
    assert out['error'] is None and out['clock'].startswith(f'{n} / {n} events')
