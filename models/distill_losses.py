import torch
from torch import nn
from torch.nn import functional as F

eps = 1e-6


class DistillKL(nn.Module):
    """Distilling the Knowledge in a Neural Network."""

    def __init__(self, T=5, split=True):
        super(DistillKL, self).__init__()
        self.T = T
        self.split = split

    def forward(self, pred_s, pred_t):
        if self.split:
            # split to multiple 2-class classification
            p_s = torch.sigmoid(pred_s / self.T)
            p_t = torch.sigmoid(pred_t / self.T)
            p_s = torch.clamp(p_s, eps, 1 - eps)
            p_t = torch.clamp(p_t, eps, 1 - eps)
            loss_kl = F.kl_div(torch.log(p_s), p_t, reduction='sum')
            loss_kl += F.kl_div(torch.log(1 - p_s), 1 - p_t, reduction='sum')
            loss_kl *= (self.T**2) / len(pred_s)
        else:
            # don't split but norm
            p_s = torch.sigmoid(pred_s / self.T)
            p_t = torch.sigmoid(pred_t / self.T)
            p_s = F.normalize(p_s, p=1, dim=1)
            p_t = F.normalize(p_t, p=1, dim=1)
            loss_kl = F.kl_div(torch.log(p_s + eps), p_t,
                               reduction='sum') * (self.T**2) / len(pred_s)
        return loss_kl


def cka(m_a, m_b, s_a=1, s_b=1, gaussian=False):
    h_a = hsic(m_a, m_a, s_a, s_a, gaussian=gaussian)
    h_b = hsic(m_b, m_b, s_b, s_b, gaussian=gaussian)
    h_ab = hsic(m_a, m_b, s_a, s_b, gaussian=gaussian)
    loss_sim = h_ab / torch.sqrt(h_a * h_b)
    return loss_sim.to(torch.float32)


def GaussianKernelMatrix(x, sigma=1):
    # x should be two dimensional
    # sigma is median of dis
    x_norm = torch.sum(x**2, -1, keepdim=True)
    dis_matrix = -2 * torch.mm(x, x.T) + x_norm + x_norm.T
    return torch.exp(-dis_matrix / sigma)


def hsic(m_a, m_b, s_a=1, s_b=1, gaussian=True):
    # sigma = median of dis_matrix
    n = len(m_a)
    if gaussian:
        # get gaussian kernel matrix
        k = GaussianKernelMatrix(m_a, s_a)
        q = GaussianKernelMatrix(m_b, s_b)
    else:
        # gram matrix
        k = torch.mm(m_a, m_a.T)
        q = torch.mm(m_b, m_b.T)
        # norm
        # k = F.normalize(k, p=2, dim=-1)
        # q = F.normalize(q, p=2, dim=-1)
    h = torch.eye(n, device=m_a.device) - 1 / n
    res = torch.trace(torch.mm(torch.mm(h, k), torch.mm(h, q))) / (n - 1)**2
    return res


def phi(e, eps=1e-12):
    e_square = e.pow(2).sum(dim=1)
    prod = e @ e.t()
    res = (e_square.unsqueeze(1) + e_square.unsqueeze(0) -
           2 * prod).clamp(min=eps).sqrt()
    res = res.clone()
    res[range(len(e)), range(len(e))] = 0
    return res


class HuberDist(nn.Module):

    @staticmethod
    def forward(student, teacher):
        N, C = student.shape

        with torch.no_grad():
            t_d = phi(teacher)
            mean_td = t_d[t_d > 0].mean()
            t_d = t_d / mean_td

        d = phi(student)
        mean_d = d[d > 0].mean()
        d = d / mean_d

        loss = F.smooth_l1_loss(d, t_d, reduction='sum') / N
        return loss


class ID(nn.Module):  # instance-aware label-wise embedding distillation

    def __init__(self):
        super().__init__()
        self.le_distill_criterion = HuberDist()

    def forward(self, le_student, le_teacher, targets):
        le_student = le_student.transpose(1, 2)
        le_teacher = le_teacher.transpose(1, 2)
        N, C, le_length = le_student.shape
        le_mask = targets.unsqueeze(2).repeat(1, 1, le_length)
        le_student_pos = le_student * le_mask
        le_teacher_pos = le_teacher * le_mask
        n_pos_per_instance = targets.sum(dim=1)

        loss = 0.0
        le_s_mask = ~(le_student_pos == 0).all(2)
        le_t_mask = ~(le_student_pos == 0).all(2)
        for i in torch.nonzero(n_pos_per_instance > 1):
            le_s_pos_i = le_student_pos[i][le_s_mask[i]]
            le_t_pos_i = le_teacher_pos[i][le_t_mask[i]]
            delta_loss = self.le_distill_criterion(le_s_pos_i, le_t_pos_i)
            loss += delta_loss
        return loss / N


class CD(nn.Module):  # class-aware label-wise embedding distillation

    def __init__(self):
        super().__init__()
        self.le_distill_criterion = HuberDist()

    def forward(self, le_student, le_teacher, targets):
        le_student = le_student.transpose(1, 2)
        le_teacher = le_teacher.transpose(1, 2)
        N, C, le_length = le_student.shape
        le_mask = targets.unsqueeze(2).repeat(1, 1, le_length)
        le_student_pos = le_student * le_mask
        le_teacher_pos = le_teacher * le_mask
        n_pos_per_label = targets.sum(dim=0)

        loss = 0.0
        le_s_mask = ~(le_student_pos == 0).all(2)
        le_t_mask = ~(le_student_pos == 0).all(2)
        for c in torch.nonzero(n_pos_per_label > 1):
            le_s_pos_c = le_student_pos[:, c][le_s_mask[:, c]]
            le_t_pos_c = le_teacher_pos[:, c][le_t_mask[:, c]]
            delta_loss = self.le_distill_criterion(le_s_pos_c, le_t_pos_c)
            loss += delta_loss
        return loss / N
