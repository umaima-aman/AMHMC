from openood.utils import Config

from .base_postprocessor import BasePostprocessor
from .amhmc_postprocessor import AmhmcPostprocessor

def get_postprocessor(config: Config):
    postprocessors = {
        'msp': BasePostprocessor,
        'amhmc': AmhmcPostprocessor
    }

    return postprocessors[config.postprocessor.name](config)
