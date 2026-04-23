import torch
from torch import nn
from torch.autograd import Function


class _GradientReversalFunction(Function):

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.needs_input_grad[0]:
            return grad_output.neg() * ctx.alpha, None
        return None, None


def grad_reverse(x, alpha=1.0):
    if not torch.is_tensor(alpha):
        alpha = torch.tensor(alpha, device=x.device, dtype=x.dtype)
    else:
        alpha = alpha.to(device=x.device, dtype=x.dtype)
    return _GradientReversalFunction.apply(x, alpha)


class GradientReversal(nn.Module):

    def __init__(self, alpha=1.0):
        super().__init__()
        self.register_buffer('alpha',
                             torch.tensor(float(alpha), dtype=torch.float32))

    def set_alpha(self, alpha):
        self.alpha.fill_(float(alpha))

    def forward(self, x):
        return grad_reverse(x, self.alpha)

    def extra_repr(self):
        return f'alpha={self.alpha.item():.4f}'
