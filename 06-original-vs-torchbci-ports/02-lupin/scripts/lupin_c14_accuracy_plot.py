"""Plot the independently verified full C14 Lupin results."""
import json
import statistics
import sys
from pathlib import Path

if __name__ == "__main__":
    study = Path(sys.argv[1])
    data = json.loads((study / "summary.json").read_text())
    acc = [r["accuracy_percent"] for r in data["runs"]]
    label = "Lupin with GPU template scoring" if "CUDA" in data["device"] else "Original Lupin on CPU"
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9,4.5),layout="constrained")
    ax.scatter(range(1,31), acc, color="#216b70")
    ax.errorbar([33],[statistics.mean(acc)],yerr=[statistics.stdev(acc)],fmt="D",capsize=7,color="#96395b")
    ax.set(xticks=[1,5,10,15,20,25,30,33],xticklabels=["1","5","10","15","20","25","30","Mean"],
           ylabel="Known-neuron accuracy (%)",xlabel="Run",title=f"{label} on full C14 · mean ±1 standard deviation")
    fig.savefig(study/"accuracy_with_error_bars.png",dpi=180)
