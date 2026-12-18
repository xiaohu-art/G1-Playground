# G1-Playground

G1-Playground runs a 50 Hz locomotion policy on the 29-DoF Unitree G1.
Simulation and hardware share the same G1Env DDS interface.

## Installation

Python 3.11 or newer is required.

```bash
cd G1-Playground
conda create -n g1-playground python=3.11 -y
conda activate g1-playground
python -m pip install -e .
python scripts/setup/install_third_party.py unitree_cpp
```

Install the architecture-specific TensorRT Python wheel on both the workstation and Jetson:

```bash
export TENSORRT_ROOT="$HOME/TensorRT"
python -m pip install "$TENSORRT_ROOT"/python/tensorrt-*-cp311-none-linux_"$(uname -m)".whl
```

The first run compiles ONNX models into `.cache/tensorrt/`; later runs reuse compatible engines. Do not copy engines
between x86_64 and aarch64 machines.

## Run in MuJoCo

Run `bash scripts/run_sim_pipeline.sh` or use two terminals.

```bash
# Terminal 1
python scripts/simulate.py

# Terminal 2
python scripts/pipeline.py deployment=sim
```

## Synchronize the G1

Run synchronization from the workstation repository root. Without `--apply`, the command is a dry run:

```bash
bash scripts/setup/sync_unitree_wifi.sh
bash scripts/setup/sync_unitree_wifi.sh --apply
```

The normal apply mode removes remote source/assets that no longer exist locally while preserving the remote Git metadata,
environment, native libraries, TensorRT cache, and logs. Use `--no-delete` only when remote-only source files must remain.

## Real G1

Read [Unitree setup](docs/unitree_setup.md) and verify the network interface before running.

```bash
python scripts/pipeline.py deployment=real env.net_if=enP8p1s0
```

## Inspect Configuration

These commands resolve Hydra configuration without starting DDS or commanding hardware:

```bash
python scripts/pipeline.py --cfg job --resolve deployment=sim
python scripts/pipeline.py --cfg job --resolve deployment=real env.net_if=enP8p1s0
```

## Replay a Recording

Pass `recording.enabled=true` to the pipeline to save recordings.

```bash
# Replay the newest logs/state_* recording
python scripts/replay.py

# Replay one recording explicitly
python scripts/replay.py logs/state_20260822-183322
```

## Development Checks

```bash
ruff check g1_playground scripts
ruff format --check g1_playground scripts
pre-commit run --all-files
```

## Safety

A learned policy can fall or command unexpected motion. Validate the exact policy, motion, gains, and transition sequence
in MuJoCo before hardware testing. Keep the robot supported, clear the workspace, and keep an independent hardware
emergency stop guarded. Escape and the Unitree remote's `A` button are software shutdown requests, not hardware stops.

## Documentation

- [Deployment architecture](docs/architecture.md)
- [Policy contract](docs/policy.md)
- [Controller mappings](docs/controller.md)
- [G1Env contract](docs/environment.md)
- [Unitree setup](docs/unitree_setup.md)

## License and Citation

The repository is distributed under the
[Creative Commons Attribution-NonCommercial 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/).

```bibtex
@misc{G1Playground,
  author = {Zihan Zhuang, Yi Dong, Peng Li},
  title = {G1-Playground: A deployment framework for the Unitree G1 29DoF},
  url = {https://github.com/xiaohu-art/G1-Playground},
  year = {2025}
}
```
