"""Optimization module"""
import needle as ndl
import numpy as np


class Optimizer:
    def __init__(self, params: list["Parameter"]):
        self.params = params

    def step(self):
        raise NotImplementedError()

    def reset_grad(self):
        for p in self.params:
            p.grad = None


class SGD(Optimizer):
    def __init__(self, params: list["Parameter"], lr: float = 0.01, momentum: float = 0.0, weight_decay: float = 0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.u = {}
        self.weight_decay = weight_decay

    def step(self):
        """Performs a step of "vanilla" stochastic gradient descent.
        Should modify the model parameters "in place" (eg via `param.data = ...`).
        """
        for param in self.params:
            if param.grad is None:
                continue
            grad = param.grad.detach() + self.weight_decay * param.detach()
            if id(param) not in self.u:
                self.u[id(param)] = ndl.zeros_like(param.detach())
            self.u[id(param)] = self.momentum * self.u[id(param)] + (1 - self.momentum) * grad
            param.data = param.detach() - self.lr * self.u[id(param)]
    def clip_grad_norm(self, max_norm: float = 0.25):
        """
        Clips gradient norm of parameters.
        Note: This does not need to be implemented for HW2 and can be skipped.
        """
        raise NotImplementedError()

class Adam(Optimizer):
    def __init__(
        self,
        params: list["Parameter"],
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        self.m = {}
        self.v = {}

    def step(self):
        """Performs a step of the Adam optimizer.
        Should modify the model parameters "in place" (eg via `param.data = ...`).
        Should also update the momentum and gradient-magnitude running avgs `self.m, self.v`.
        """
        self.t += 1
        for param in self.params:
            if param.grad is None:
                continue
            grad = param.grad.detach() + self.weight_decay * param.detach()
            if id(param) not in self.m:
                self.m[id(param)] = ndl.zeros_like(grad)
                self.v[id(param)] = ndl.zeros_like(grad)
            self.m[id(param)] = (self.beta1 * self.m[id(param)] + (1 - self.beta1) * grad).detach()
            self.v[id(param)] = (self.beta2 * self.v[id(param)] + (1 - self.beta2) * grad ** 2).detach()
            m_hat = self.m[id(param)] / (1 - self.beta1 ** self.t)
            v_hat = self.v[id(param)] / (1 - self.beta2 ** self.t)
            param.data = (param.data - self.lr * m_hat / (v_hat ** 0.5 + self.eps)).detach()