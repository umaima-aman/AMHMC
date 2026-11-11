from openood.utils import Config

from .base_recorder import BaseRecorder
from .amhmc_recorder import AmhmcRecorder


def get_recorder(config: Config):
    recorders = {
        'base': BaseRecorder,
        'amhmc': AmhmcRecorder,
    }

    return recorders[config.recorder.name](config)
