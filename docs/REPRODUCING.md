# Reproducing SHRF experiments

Run commands from the repository root. Install the project and its test
dependencies, build the native library, then run the complete test suites:

```console
python -m pip install -e ".[test]"
cargo build --release --locked --manifest-path rust/shrf-core/Cargo.toml
cargo test --locked --manifest-path rust/shrf-core/Cargo.toml
python -m pytest
python -m experiments.demo
python -m shrf.complexity
```

For a strict local parity check, set `SHRF_NATIVE_CI=1` before running the
Python tests. The CI workflow checks native test collection and skips from
the JUnit report on Linux, Windows, and macOS. It also builds and checks wheel
and source distributions outside the checkout.

## Synthetic recall and ablations

```console
python -m experiments.run_all --device cuda
python -m experiments.run_all --device cuda --seed 73 --long 512 2048 8192 128000 --output results/experiments_seed73.json
python -m experiments.ablations --device cuda
python -m experiments.probes
python -m experiments.needle_blocks --device cuda
python -m experiments.length --device cuda
python -m experiments.native_length
python -m experiments.native_length --length 1000000 --fractions 0.05 --train-decoys 1 --decoy-fraction 1 --output results/native_length_shared_vocab.json
```

`--device cpu` is available for the Python-only experiments. The Rust
million-token probe accepts `--training-device cpu` and decodes on CPU.

## Language and throughput comparisons

```console
python -m experiments.language --device cuda
python -m experiments.language --device cuda --seed 79 --output results/language_seed79.json
python -m experiments.bench_rust
python -m experiments.bench_stream
python -m experiments.summarize
```

The audit uses an optional four-layer hybrid comparator and separate timing data.

```console
python -m experiments.language --device cuda --layers 4 --width 64 --context 64 --steps 100 --eval-every 50 --batch 8 --models gqa shrf_gated local_only hybrid --output results/language_hybrid_audit.json
python -m experiments.bench_rust --output results/rust_bench_audit.json
```

The held-out corpus comes from the Python documentation bundled with the
interpreter. The result file records the interpreter version and topic
split. To retime an earlier checkout, use the same hardware and invoke
`python -m experiments.bench_stream --source PATH --label v1 --output results/prefill_v1.json`.

## README figures

```console
python -m pip install Pillow
python -m experiments.plot_readme
```

The benchmark and resident-memory figures read the checked-in JSON. See [RESULTS.md](../RESULTS.md)
for the scope and configuration of each benchmark. The architecture SVG
follows `SHRFDecoder` in `shrf/decoder.py` and `LlamaSHRFBlock` in
`shrf/integration.py`.
