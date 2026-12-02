"""Constants shared by the engines (kept free of numba / CUDA imports)."""
NUM_FINE = 2048       # fine histogram bins over [0, ub_max)
NUM_COARSE = 64       # coarse bins (32 fine bins each)
FINE_PER_COARSE = 32
HIST_SIZE = NUM_FINE + NUM_COARSE
SORT_CAPACITY = 4096  # max candidates the single-block final sort can handle (and max k)
EDGE_SLACK = 0.999999 # relative slack on bin edges to absorb float rounding in the bin assignment
BM_UNIT = 512         # bm: blocks per unit (fixed: the setting benchmarked across GPUs)
BM_UNIT_MAX = 1024    # bm: blocks per unit at most (the kernels' slot map of a unit)
BM_UNITS_MAX = 4096   # bm: units per query at most (fr_bm_usort)
