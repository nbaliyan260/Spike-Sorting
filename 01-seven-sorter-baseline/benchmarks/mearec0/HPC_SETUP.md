# MEArec0 scoring check

The simulated MEArec0 recording supplied known spike times for seven neurons. The initial Kilosort4 runs used seed 42, a 32 kHz sample rate and an RTX 5000 Ada GPU. The same-node pair produced byte-identical spike times and cluster labels. With a 1 ms accuracy window, the evaluator counted 1,283 matches, 149 extra spikes and 142 missed spikes. Overall accuracy was 81.51%.

The [input manifest](dataset.json) records the data layout. The [run script](../../scripts/hpc_mearec0_smoke.py) sets up the sorter. The [scoring summary](../../reports/mearec0_evaluation_253047_253116/SUMMARY.md) and [methods](../../reports/mearec0_evaluation_253047_253116/METHODS.md) describe the comparison.
