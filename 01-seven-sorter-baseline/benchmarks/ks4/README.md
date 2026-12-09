# Kilosort4 on C14

The existing TorchBCI Kilosort4 implementation sorted the first 30 seconds and the full recording twice. The runs used seed 42 and the settings recorded in the [benchmark protocol](confirmed_protocol.json). The [recording manifest](../c14/dataset.json) identifies the raw input, channel map and reference spike times.

| Recording window | Run 1 accuracy | Run 2 accuracy | Repeatability |
|---|---:|---:|---:|
| First 30 seconds | 14.55% | 14.55% | 1.0000 |
| Full recording | 71.08% | 71.08% | 1.0000 |

In the short test the best group contained 86 matched and 488 extra spikes, with 17 missed spikes. On full C14 it contained 4,078 matched and 309 extra spikes, with 1,350 missed. These scores measure recovery of the paired neuron. [Short-run output](../../reports/hpc_2026-11-10/results/c14_first30s_ks4_289284/benchmark.json) · [Full-run output](../../reports/hpc_2026-11-10/results/c14_full_ks4_289506/benchmark.json) · [Independent verification](../../reports/kilosort4_c14_full_verification.json)
