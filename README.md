# PyTorch3D · MetaX C550

[简体中文](README.zh-CN.md) · [English](README.md) · [Evaluation](bundle/EVALUATION.md) · [MXPilot](https://github.com/MXPilot-coder/mxpilot)

**Rigid point-cloud registration using tensor ICP without the native extension**

Repeated local development checks · 2026-12-22  
The 2 required candidate runs recorded 704 element comparisons against CPU references with zero tolerance violations. Counts include repeated comparisons. Formal E2/E3 qualification and performance evaluation remain open.

> Covers tensor point clouds. Rendering was outside scope.

## Verify the saved results first

Install Git and Python 3.10+. After cloning, this step needs no network, model or GPU.

```bash
git clone https://github.com/MXPilot-coder/pytorch3d-maca.git
cd pytorch3d-maca
python3 -IB verify.py
cd bundle
python3 -IB evaluate.py --verify
```

`VERIFIED` means the manifests and recorded checks agree. Inspect the [results](bundle/results.json) and [case table](bundle/EVALUATION.md).

## Inspect the changes

The [original bundle](bundle/) contains the tests, pinned inputs, patch and measured results. The links below open the complete modified files. For a full checkout including unchanged upstream files, stay in `bundle/` and follow the next section.

- [`pytorch3d/ops/__init__.py`](adapted/pytorch3d/ops/__init__.py)
- [`pytorch3d/ops/points_alignment.py`](adapted/pytorch3d/ops/points_alignment.py)
- [`pytorch3d/ops/knn.py`](adapted/pytorch3d/ops/knn.py)

## Prepare the patched source

[BSD-3-Clause](bundle/LICENSE) · [47f40e388a0273756371c9b70838f54061d59177](https://github.com/facebookresearch/pytorch3d/tree/47f40e388a0273756371c9b70838f54061d59177) · [Patch](bundle/candidate.diff)

```bash
curl --fail --location --proto "=https" --proto-redir "=https" https://codeload.github.com/facebookresearch/pytorch3d/tar.gz/47f40e388a0273756371c9b70838f54061d59177 -o upstream.tar.gz
python3 -IB evaluate.py --check-patch --archive upstream.tar.gz
python3 -IB evaluate.py --export patched-src --archive upstream.tar.gz
```

Export writes to a new directory. The test runner uses separate temporary trees. It leaves your working checkout untouched.

## Replay on C550

The recorded setup used one MetaX C550 slice, MACA 3.10.2.6, PyTorch 2.10.0+metax3.10.2.6 and Python 3.12. Use a Linux account without root privileges on a MetaX PyTorch installation. Keep vendor packages available in a fresh virtual environment.

```bash
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements.txt
python3 -IB evaluate.py --run --archive upstream.tar.gz
```

Each successful case prints `REPLAY_OK`. The requirements list contains only extra wheels. Check [environment.json](bundle/environment.json) for the base environment.

## Compare with the original files

- [pytorch3d/ops/__init__.py](https://github.com/facebookresearch/pytorch3d/blob/47f40e388a0273756371c9b70838f54061d59177/pytorch3d/ops/__init__.py)
- [pytorch3d/ops/points_alignment.py](https://github.com/facebookresearch/pytorch3d/blob/47f40e388a0273756371c9b70838f54061d59177/pytorch3d/ops/points_alignment.py)
- [pytorch3d/ops/knn.py](https://github.com/facebookresearch/pytorch3d/blob/47f40e388a0273756371c9b70838f54061d59177/pytorch3d/ops/knn.py)

[Release checksums](release.json) · [Test scripts](bundle/tests/) · [Case records](bundle/records/)
