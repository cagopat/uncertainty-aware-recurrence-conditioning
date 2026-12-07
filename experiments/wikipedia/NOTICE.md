# Source notes

These study modules are unchanged copies of the bounded Wikipedia comparison
(notebook 75). The portable entry point lives in `scripts/run_wikipedia.py`;
the generated runtime manifest replaces the notebook package manifest, not the
scientific implementation. The root source-provenance file records the mapping.

TGB is pinned to `3b83e5cfb2010743fd4f7a80a01b0e19dfcf78cb` and retains
[`vendor_tgb/LICENSE`](vendor_tgb/LICENSE). Its inherited local adaptations
include a non-inplace destination-ID offset for pandas copy-on-write
compatibility and optional Torch imports in the evaluator and sampler.

TGM is pinned to `0678c1310e6e2b14f147b366b76ff605a0626aa4` and retains
[`upstream/TGM_LICENSE.txt`](upstream/TGM_LICENSE.txt). The source excerpts and
their hashes are in [`upstream/SOURCE_PINS.json`](upstream/SOURCE_PINS.json).
`graphmixer_reference.py` retains the reference encoder with a lightweight
local import header; minimal package initializers are local adapters.

The research adapters in `wiki_models.py` are not claims to reproduce either
upstream project's tuned benchmark results. `wiki_models_v100.py` is retained
only as the parity reference. Native TGN uses the repaired, uncached path;
the tested optimizations for modified TGN and GraphMixer remain in place.

The dataset is not redistributed. Installed PyTorch, PyTorch Geometric and
other dependencies retain their own licenses. Project-authored code uses the
repository's MIT license; it does not replace upstream terms.
