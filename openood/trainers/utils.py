from torch.utils.data import DataLoader

from openood.utils import Config

from .base_trainer import BaseTrainer
from .amhmc_trainer import AMHMCTrainer


def get_trainer(net, train_loader: DataLoader, val_loader: DataLoader,
                config: Config):
    if type(train_loader) is DataLoader:
        trainers = {
            'base': BaseTrainer,
            'amhmc': AMHMCTrainer
        }
        if config.trainer.name in ['amhmc']:
            return trainers[config.trainer.name](net, train_loader, val_loader, config)
        else:
            return trainers[config.trainer.name](net, train_loader, config)

    else:
        raise ValueError("Unsupported Trainer!")
