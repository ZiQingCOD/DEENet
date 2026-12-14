"""损失函数子包。"""

from .cod_loss import DEENetLoss, EdgeMSELoss, WeightedBCELoss, WeightedIoULoss

__all__ = ["DEENetLoss", "WeightedIoULoss", "WeightedBCELoss", "EdgeMSELoss"]
