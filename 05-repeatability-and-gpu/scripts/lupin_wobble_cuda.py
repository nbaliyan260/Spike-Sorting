"""Run one original Lupin trial with the Wobble objective computed on CUDA."""
import argparse
from importlib.metadata import version
from pathlib import Path

import torch
from spikeinterface.sortingcomponents import matching
from spikeinterface.sortingcomponents.matching import wobble
from hpc_c14_ks4_baseline import save_report
from hpc_lupin_c14 import worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=["full", "first30s"])
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if version("spikeinterface") != "0.105.4" or not torch.cuda.is_available():
        raise RuntimeError("Expected SpikeInterface 0.105.4 and an allocated CUDA device")
    original_match = matching.find_spikes_from_templates
    original_objective = wobble.compute_objective
    proof = dict(device=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
                 matching_calls=0, cuda_objective_calls=0)

    def cuda_matching(*inputs, method, method_kwargs, job_kwargs, **kwargs):
        if method != "wobble" or method_kwargs or proof["matching_calls"]:
            raise ValueError("Unexpected Lupin template-matching configuration")
        proof["matching_calls"] += 1
        return original_match(*inputs, method=method,
                              method_kwargs=dict(engine="torch", torch_device="cuda"),
                              job_kwargs=dict(job_kwargs, n_jobs=1), **kwargs)

    def checked_objective(traces, template_data, approx_rank, engine="numpy", torch_device=None):
        tensor = template_data.compressed_templates[0]
        if engine != "torch" or str(torch_device) != "cuda" or not tensor.is_cuda:
            raise RuntimeError("Wobble objective did not receive CUDA tensors")
        result = original_objective(traces, template_data, approx_rank, engine, torch_device)
        proof["cuda_objective_calls"] += 1
        if proof["cuda_objective_calls"] == 1:
            torch.cuda.synchronize()
            print("Verified first Wobble scoring operation on", tensor.device, flush=True)
            save_report(args.output / "cuda_first_chunk.json", dict(proof))
        return result

    matching.find_spikes_from_templates = cuda_matching
    wobble.compute_objective = checked_objective
    try:
        worker(args)
    finally:
        matching.find_spikes_from_templates = original_match
        wobble.compute_objective = original_objective
    if not proof["cuda_objective_calls"] or proof["matching_calls"] != 1:
        raise RuntimeError("Completed run has no verified CUDA scoring")
    proof["peak_torch_cuda_bytes"] = torch.cuda.max_memory_allocated()
    save_report(args.output / "cuda_execution.json", proof)


if __name__ == "__main__":
    main()
