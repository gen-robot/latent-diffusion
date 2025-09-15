from typing import List, Dict, Any
from torch.utils.data import ConcatDataset
from ..util import instantiate_from_config


def _should_keep(config: Dict[str, Any], datasets: str) -> bool:
    """Decide whether to keep a dataset config based on the requested selector.

    Selector semantics:
    - "both": keep all configs.
    - "data_pair": keep any config whose `params.data_root` DOES NOT contain
      the substring "real2sim" (treat as synthetic-style pairs). This is more
      permissive than requiring the literal path name "data_pair", enabling
      arbitrary dataset directories that share the same format.
    - "real2sim": keep configs whose `params.data_root` contains "real2sim".

    If a config doesn't have params.data_root, it is kept when selector is
    "both", and excluded otherwise.
    """
    selector = (datasets or "both").lower()
    if selector == "both":
        return True

    params = config.get("params", {})
    data_root = str(params.get("data_root", ""))
    root_l = data_root.lower()

    if selector == "data_pair":
        # Include any synthetic-style dataset (i.e. anything not marked real2sim)
        return "real2sim" not in root_l
    if selector == "real2sim":
        return "real2sim" in root_l

    # Fallback: unknown selector -> keep all
    return True

class ConcatDatasetFromConfig(ConcatDataset):
    """Concat datasets from a list of dataset configs.

    Optional selector via `datasets` lets you choose which sources to include
    without editing YAML files. Pass via CLI, for example:

    - Only data_pair:
      --data.params.train.params.datasets=data_pair \
      --data.params.validation.params.datasets=data_pair

    - Only real2sim:
      --data.params.train.params.datasets=real2sim \
      --data.params.validation.params.datasets=real2sim

    - Both (default): omit the flag or set to "both".
    """

    def __init__(self, configs: List[Dict[str, Any]], datasets: str = "both"):
        selected_cfgs = [cfg for cfg in configs if _should_keep(cfg, datasets)]
        # If selector filtered out everything, fall back to original to avoid empty dataset errors
        if len(selected_cfgs) == 0:
            selected_cfgs = configs

        ds_list = [instantiate_from_config(config) for config in selected_cfgs]
        super().__init__(ds_list)
