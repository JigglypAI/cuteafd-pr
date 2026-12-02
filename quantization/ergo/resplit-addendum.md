# Ergo processed-record split

Pool the pinned v3 agentic calibration and held-out records by exact rendered token sequence. Pool the original contiguous long-context windows separately, retaining their existing 2,048-token limit and qualifying tails. Record each retained record's original split and the original source trace for each window. Assign the nearest 20% of each unique component to validation by sorting the SHA-256 digest of the canonical JSON array containing the scheme name, seed 787, component and input-ID digest. Preserve source order within each assigned component. Keep EXL3 standard training-only and the original screening file untouched.

The train and validation token sequences are disjoint. All 16 long parent traces contribute windows to both sets. The screening file contains 144 records already present in the original calibration and is an auxiliary view. It is excluded from both numerical streams. The separate 64-window fidelity panel retains its original role.

Start with a new corpus identity, new transfer namespace and empty activation bank at layer zero. Use the standard ordinary K4 learned-RMS objective from revision 92331c21. Keep its K4/K6/K8 gates and fail on a quality violation. The earlier one-row exception is outside this recipe.
