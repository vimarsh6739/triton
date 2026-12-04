"""Compare the complete Qwen decoder's every-logit JVP for each token direction."""
import csv
from collections import defaultdict
from statistics import median

from benchmark import main


def compare(case):
    main([str(case.assets["qwen_weights"]), str(case.output), "--cuda-graphs"], case=case)
    groups = defaultdict(list)
    with (case.output / "timings.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[row["source"], row["target"], row["method"], row["dispatch"]].append(float(row["ms"]) * 1000)
    for (source, target, method, dispatch), us in groups.items():
        case.record(f"Qwen3.5 {source} to {target}", f"full next-token-logit JVP, {dispatch}",
                    method, median(us), detail="Checked primal and JVP against Hugging Face and finite differences.")
