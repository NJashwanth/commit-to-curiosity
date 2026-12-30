"""A plain PyTorch reimplementation of the forward pipeline, used only as a
reference: dense (all pixels x all Gaussians), one global depth sort, and
torch.autograd for gradients. It shares no code with tiny_splat."""

import math

import numpy as np
import torch

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
      -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def sh_basis(d, degree):
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    out = [torch.full_like(x, C0)]
    if degree >= 1:
        out += [-C1 * y, C1 * z, -C1 * x]
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        out += [C2[0] * x * y, C2[1] * y * z, C2[2] * (2 * zz - xx - yy), C2[3] * x * z, C2[4] * (xx - yy)]
    if degree >= 3:
        out += [C3[0] * y * (3 * xx - yy), C3[1] * x * y * z, C3[2] * y * (4 * zz - xx - yy),
                C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy),
                C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)]
    return torch.stack(out, 1)


def quat_rot(q):
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def render_ref(params, cam, degree=3, bg=(1.0, 1.0, 1.0)):
    means, log_scales, quats, logits, sh = (params[k] for k in
                                            ("means", "log_scales", "quats", "opacity_logits", "sh"))
    dt = means.dtype
    Rw = torch.tensor(cam.R, dtype=dt)
    tw = torch.tensor(cam.t, dtype=dt)
    t = means @ Rw.T + tw
    tz = t[:, 2]
    front = (tz > 0.2).detach()
    z = torch.where(front, tz, torch.ones_like(tz))
    u = cam.fx * t[:, 0] / z + cam.cx
    v = cam.fy * t[:, 1] / z + cam.cy
    limx, limy = 1.3 * cam.width / (2 * cam.fx), 1.3 * cam.height / (2 * cam.fy)
    rx = torch.clamp(t[:, 0] / z, -limx, limx)
    ry = torch.clamp(t[:, 1] / z, -limy, limy)
    zero = torch.zeros_like(z)
    J = torch.stack([cam.fx / z, zero, -cam.fx * rx / z, zero, cam.fy / z, -cam.fy * ry / z], 1).reshape(-1, 2, 3)
    R = quat_rot(quats)
    S = torch.diag_embed(torch.exp(log_scales))
    Sigma = R @ S @ S.transpose(1, 2) @ R.transpose(1, 2)
    cov = J @ Rw @ Sigma @ Rw.T @ J.transpose(1, 2)
    a = cov[:, 0, 0] + 0.3
    b = cov[:, 0, 1]
    c = cov[:, 1, 1] + 0.3
    det = a * c - b * b
    ok = (front & (det > 0)).detach()
    qa, qb, qc = c / det, -b / det, a / det
    mid = 0.5 * (a + c)
    lam = mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
    radius = torch.ceil(3 * torch.sqrt(lam)).detach()
    radius = torch.where(ok, radius, torch.zeros_like(radius))

    campos = torch.tensor(-cam.R.T @ cam.t, dtype=dt)
    dvec = means - campos
    dirs = dvec / dvec.norm(dim=1, keepdim=True)
    B = sh_basis(dirs, degree)
    col = torch.einsum("nk,nkc->nc", B, sh[:, :B.shape[1]]) + 0.5
    col = torch.clamp(col, min=0.0)
    op = torch.sigmoid(logits)

    W, H = cam.width, cam.height
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    px = torch.tensor(xs.ravel() + 0.5, dtype=dt)
    py = torch.tensor(ys.ravel() + 0.5, dtype=dt)
    ptx = torch.tensor(xs.ravel() // 16)
    pty = torch.tensor(ys.ravel() // 16)
    gx, gy = math.ceil(W / 16), math.ceil(H / 16)
    with torch.no_grad():
        x0 = torch.clamp(torch.floor((u - radius) / 16), 0, gx)
        x1 = torch.clamp(torch.floor((u + radius + 15) / 16), 0, gx)
        y0 = torch.clamp(torch.floor((v - radius) / 16), 0, gy)
        y1 = torch.clamp(torch.floor((v + radius + 15) / 16), 0, gy)
        inside = ((ptx[:, None] >= x0) & (ptx[:, None] < x1) & (pty[:, None] >= y0)
                  & (pty[:, None] < y1) & ok[None, :])
    order = torch.argsort(tz.detach(), stable=True)
    dx = px[:, None] - u[None, :]
    dy = py[:, None] - v[None, :]
    power = -0.5 * (qa * dx * dx + qc * dy * dy) - qb * dx * dy
    alpha = torch.clamp(op[None, :] * torch.exp(power), max=0.99)
    with torch.no_grad():
        keep = inside & (alpha >= 1.0 / 255.0)
    alpha = torch.where(keep, alpha, torch.zeros_like(alpha))[:, order]
    with torch.no_grad():
        valid = torch.cumprod(1 - alpha, 1) >= 1e-4
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1]], 1), 1)
    w = alpha * T
    img = w @ col[order] + (T[:, -1] * (1 - alpha[:, -1]))[:, None] * torch.tensor(bg, dtype=dt)
    return img.reshape(H, W, 3)
