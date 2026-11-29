"""UnLearningCELoss extracted from FedOSD. See licenses/FedOSD-MIT.txt."""

import torch
import torch.nn.functional as F


class UnLearningCELoss:
    def __init__(self, ignore_index=-100, reduction='mean'):
        self.ignore_index = ignore_index
        self.reduction = reduction

    def __call__(self, pred, target):
        class_num = int(pred.shape[1])

        ignore_indices = torch.where(target == self.ignore_index)[0]
        if len(ignore_indices) > 0:
            target[ignore_indices] = 0  
            target_enc = F.one_hot(target, class_num)
            target_enc[ignore_indices, 0] = 0  
        else:
            target_enc = F.one_hot(target, class_num)

        pred = F.softmax(pred, dim=-1)
        if self.reduction == 'none':
            loss = -torch.sum(torch.log(1.0 - pred / 2) * target_enc, dim=1)
        elif self.reduction == 'mean':
            loss = -torch.mean(torch.sum(torch.log(1.0 - pred / 2) * target_enc, dim=1))
        elif self.reduction == 'sum':
            loss = -torch.sum(torch.sum(torch.log(1.0 - pred / 2) * target_enc, dim=1))
        else:
            loss = None
        return loss
