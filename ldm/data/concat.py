from torch.utils.data import ConcatDataset
from ..util import instantiate_from_config

class ConcatDatasetFromConfig(ConcatDataset):
    """A ConcatDataset that takes a list of dataset configurations and instantiates them."""
    def __init__(self, configs):
        datasets = [instantiate_from_config(config) for config in configs]
        super().__init__(datasets)
