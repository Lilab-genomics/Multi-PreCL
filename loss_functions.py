import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss_Out(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.t = temperature

    def forward(self, features, labels):
        device = features.device
        B = features.shape[0]
        features = F.normalize(features, dim=-1)
        sim = torch.matmul(features, features.T) / self.t
        mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        mask = mask - torch.eye(B, device=device)
        logits_mask = 1 - torch.eye(B, device=device)
        exp_sim = torch.exp(sim) * logits_mask
        pos_sum = torch.clamp((mask * exp_sim).sum(), min=1e-8)
        all_sum = torch.clamp(exp_sim.sum(), min=1e-8)

        loss = -torch.log(pos_sum / all_sum)
        return loss

class SupConLoss_In(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.t = temperature

    def forward(self, features, labels):
        device = features.device
        B = features.shape[0]

        features = F.normalize(features, dim=-1)

        sim = torch.matmul(features, features.T) / self.t

        mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        mask = mask - torch.eye(B, device=device)

        logits_mask = 1 - torch.eye(B, device=device)
        exp_sim = torch.exp(sim) * logits_mask

        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))
        loss = -(mask * log_prob).sum(dim=1) / mask.sum(dim=1)

        return loss.mean()


class InfoNCE(nn.Module):


    def __init__(self, temperature=0.07, positive_select="hardest"):
        super().__init__()
        self.t = temperature
        if positive_select not in ("hardest", "nearest", "random"):
            raise ValueError("positive_select must be 'hardest' / 'nearest' / 'random'")
        self.positive_select = positive_select

    def forward(self, features, labels):
        device = features.device
        B = features.shape[0]

        features = F.normalize(features, dim=-1)
        sim = torch.matmul(features, features.T) / self.t

        same_class = labels.unsqueeze(1) == labels.unsqueeze(0)
        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        pos_mask = same_class & ~self_mask

        has_pos = pos_mask.any(dim=1)
        if not has_pos.any():
            return torch.tensor(0.0, device=device, dtype=features.dtype)

        if self.positive_select == "nearest":
            pos_sim = sim.masked_fill(~pos_mask, float("-inf")).max(dim=1).values
        elif self.positive_select == "hardest":
            pos_sim = sim.masked_fill(~pos_mask, float("inf")).min(dim=1).values
        else:
            pos_sim = torch.zeros(B, device=device, dtype=features.dtype)
            for i in range(B):
                if not has_pos[i]:
                    continue
                cand = pos_mask[i].nonzero(as_tuple=False).view(-1)
                pick = cand[torch.randint(0, cand.numel(), (1,), device=device).item()]
                pos_sim[i] = sim[i, pick]

        exp_sim = torch.exp(sim) * (~self_mask).float()
        denom = exp_sim.sum(dim=1).clamp(min=1e-12)

        log_prob = pos_sim - torch.log(denom)
        loss = -log_prob[has_pos].mean()

        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=device, dtype=features.dtype)

        return loss


class SupConLoss_Euclidean(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.t = temperature

    def forward(self, features, labels):
        device = features.device
        B = features.shape[0]

        features = F.normalize(features, dim=-1)

        sq = torch.sum(features ** 2, dim=1, keepdim=True)
        dist2 = sq + sq.T - 2 * torch.matmul(features, features.T)
        dist2 = torch.clamp(dist2, min=1e-12)

        sim = -dist2 / self.t

        mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        mask = mask - torch.eye(B, device=device)

        exp_sim = torch.exp(sim)

        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))

        loss = -(mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-12)

        return loss.mean()

class TripletLossBatch(nn.Module):
    def __init__(self, margin=1.0, normalize=True):
        super().__init__()
        self.margin = margin
        self.normalize = normalize

    def forward(self, features, labels):
        if self.normalize:
            features = F.normalize(features, dim=-1)

        B = features.size(0)

        dist = torch.cdist(features, features, p=2)

        loss = 0.0
        triplet_count = 0

        for i in range(B):
            pos_mask = (labels == labels[i])
            neg_mask = (labels != labels[i])

            pos_mask[i] = False

            pos_dist = dist[i][pos_mask]
            neg_dist = dist[i][neg_mask]

            if len(pos_dist) == 0 or len(neg_dist) == 0:
                continue

            for dp in pos_dist:
                for dn in neg_dist:
                    loss += F.relu(dp - dn + self.margin)
                    triplet_count += 1

        if triplet_count == 0:
            return torch.tensor(0.0, device=features.device)

        return loss / triplet_count


class SupConLoss_woCompetition(nn.Module):
    def __init__(self, temperature=0.07, normalize=True):
        super().__init__()
        self.t = temperature
        self.normalize = normalize

    def forward(self, features, labels):
        device = features.device
        B = features.size(0)

        if self.normalize:
            features = F.normalize(features, dim=-1)

        sim = torch.matmul(features, features.T) / self.t

        loss = 0.0
        valid_count = 0

        for i in range(B):
            pos_mask = (labels == labels[i])
            neg_mask = (labels != labels[i])

            pos_mask[i] = False

            pos_idx = torch.where(pos_mask)[0]
            neg_idx = torch.where(neg_mask)[0]

            if len(pos_idx) == 0 or len(neg_idx) == 0:
                continue

            neg_sim = sim[i][neg_idx]
            exp_neg = torch.exp(neg_sim).sum()

            for p in pos_idx:
                pos_sim = sim[i, p]
                exp_pos = torch.exp(pos_sim)

                denom = exp_pos + exp_neg
                loss_i_p = -torch.log(exp_pos / denom)

                loss += loss_i_p
                valid_count += 1

        if valid_count == 0:
            return torch.tensor(0.0, device=device)

        return loss / valid_count



class SupConLoss_FocalRank(nn.Module):

    def __init__(self, temperature=1.0, gamma=2.0, tau_hard=0.05):
        super().__init__()
        self.t = temperature
        self.gamma = gamma
        self.tau_hard = tau_hard

    def forward(self, features, labels):
        device = features.device
        B = features.shape[0]

        features = F.normalize(features, dim=-1)
        sim = torch.matmul(features, features.T) / self.t

        same_class = (labels.unsqueeze(1) == labels.unsqueeze(0))
        self_mask = torch.eye(B, dtype=torch.bool, device=device)

        pos_mask = same_class & ~self_mask

        neg_mask = ~same_class
        masked_sim_for_hard = sim.clone()
        masked_sim_for_hard[~neg_mask] = float('-inf')
        masked_sim_for_hard[self_mask] = float('-inf')

        hard_weights = F.softmax(masked_sim_for_hard / self.tau_hard, dim=1)

        denom_weights = torch.ones(B, B, device=device)
        denom_weights[neg_mask] = hard_weights[neg_mask]
        denom_weights[self_mask] = 0.0

        exp_sim = torch.exp(sim)
        denominator = (denom_weights * exp_sim).sum(dim=1, keepdim=True)
        denominator = torch.clamp(denominator, min=1e-12)

        log_prob = sim - torch.log(denominator)

        prob = exp_sim / denominator
        focal_weight = (1.0 - prob).clamp(min=1e-8).pow(self.gamma)

        pos_count = pos_mask.sum(dim=1)
        valid = pos_count > 0

        if valid.sum() == 0:
            return torch.tensor(0.0, device=device, dtype=features.dtype)

        weighted_log_prob = focal_weight * log_prob
        loss_per_sample = -(pos_mask.float() * weighted_log_prob).sum(dim=1) / (pos_count + 1e-12)

        loss = loss_per_sample[valid].mean()

        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=device, dtype=features.dtype)

        return loss



class SupConLoss_SigmoidFocal(nn.Module):


    def __init__(self, temperature=0.07, gamma=1.0, neg_weight=0.5):
        super().__init__()
        self.t = temperature
        self.gamma = gamma
        self.neg_weight = neg_weight

    def forward(self, features, labels):
        device = features.device
        B = features.shape[0]
        features = F.normalize(features, dim=-1)
        sim = torch.matmul(features, features.T) / self.t

        same_class = (labels.unsqueeze(1) == labels.unsqueeze(0))
        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        pos_mask = same_class & ~self_mask
        neg_mask = ~same_class

        p = torch.sigmoid(sim)
        eps = 1e-8
        focal_pos = (1.0 - p).clamp(min=eps).pow(self.gamma) * (-F.logsigmoid(sim))
        focal_neg = p.clamp(min=eps).pow(self.gamma) * (-F.logsigmoid(-sim))

        pos_count = pos_mask.sum(dim=1)
        neg_count = neg_mask.sum(dim=1)
        valid = (pos_count > 0) & (neg_count > 0)

        if valid.sum() == 0:
            return torch.tensor(0.0, device=device, dtype=features.dtype)

        loss_pos = (focal_pos * pos_mask.float()).sum(dim=1) / (pos_count.float() + 1e-12)
        loss_neg = (focal_neg * neg_mask.float()).sum(dim=1) / (neg_count.float() + 1e-12)
        loss_per_anchor = loss_pos + self.neg_weight * loss_neg
        loss = loss_per_anchor[valid].mean()

        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=device, dtype=features.dtype)

        return loss

class SupConLoss_Sigmoid(nn.Module):

    def __init__(
        self,
        temperature=0.09,
        bias= 0.1,
    ):
        super().__init__()

        self.t = temperature
        self.bias = bias

    def forward(self, features, labels):

        device = features.device
        B = features.shape[0]

        features = F.normalize(features, dim=-1)

        sim = torch.matmul(features, features.T)

        sim = sim / self.t

        logits = sim - self.bias

        labels = labels.contiguous().view(-1, 1)

        same_class = torch.eq(labels, labels.T).to(device)

        self_mask = torch.eye(B, dtype=torch.bool, device=device)

        pos_mask = same_class & (~self_mask)

        neg_mask = (~same_class)

        prob = torch.sigmoid(logits)

        pos_loss = -torch.log(
            prob.clamp(min=1e-8)
        )

        pos_loss = pos_loss * pos_mask.float()

        neg_loss = -torch.log(
            (1.0 - prob).clamp(min=1e-8)
        )

        neg_loss = neg_loss * neg_mask.float()

        pos_count = pos_mask.sum(dim=1)

        valid = pos_count > 0

        if valid.sum() == 0:
            return torch.tensor(
                0.0,
                device=device,
                dtype=features.dtype
            )

        pos_loss = pos_loss.sum(dim=1) / (pos_count + 1e-12)

        neg_loss = neg_loss.sum(dim=1) / (
            neg_mask.sum(dim=1) + 1e-12
        )

        loss_per_sample = pos_loss + neg_loss

        loss = loss_per_sample[valid].mean()

        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(
                0.0,
                device=device,
                dtype=features.dtype
            )

        return loss