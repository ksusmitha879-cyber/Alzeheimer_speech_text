import torch.nn as nn


def get_classification_loss():
    """
    Binary classification loss for AD vs HC.

    AD = 1
    HC = 0
    """
    return nn.BCEWithLogitsLoss()