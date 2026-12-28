"""Runs the pre-specified analysis cell of notebooks/exp5_filter_in_the_loop.ipynb on data/filter_loop_results.json."""
import json, os
import numpy as np
from scipy import stats
here = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(here, "..", "notebooks", "exp5_filter_in_the_loop.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
g = {"np": np, "stats": stats, "RESULTS": json.load(open(os.path.join(here, "..", "data", "filter_loop_results.json"))),
     "EPOCHS": 4, "LR": 3e-4, "LORA_R": 16, "LORA_TARGETS": ["q_proj", "k_proj", "v_proj", "o_proj"], "PERM": 20000, "BOOT": 5000}
exec(cells[-1], g)
