import math
import os
import torch
from tqdm import tqdm
from torchvision import transforms

class_num = 951

def compute_alpha(beta, t):
    """
    beta: [T]
    t: [B]
    返回 alpha_t = prod(1 - beta)
    支持 t = -1，此时 alpha = 1
    """
    beta = torch.cat([torch.zeros(1, device=beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1)
    return a.view(-1, 1, 1, 1)

def inverse_data_transform(x):
    x = (x + 1.0) / 2.0
    return torch.clamp(x, 0.0, 1.0)

def _weighted_grad(v, mask):
    """Gradient of the original frozen, directed squared differences."""
    from torch.nn.functional import pad
    dx = (v[..., 1:] - v[..., :-1]) * mask[..., :-1]
    dy = (v[..., 1:, :] - v[..., :-1, :]) * mask[..., :-1, :]
    return 2 * (pad(dx, (1, 0)) - pad(dx, (0, 1))
                + pad(dy, (0, 0, 1, 0)) - pad(dy, (0, 0, 0, 1)))

def _projected_step(v, mask, op, step):
    """One feasible descent step. Exact MP inverse assumed for the bound."""
    if not 0 <= step < 0.125:
        raise ValueError('Projected step requires 0 <= NSDSAR_LAMBDA < 0.125')
    g = _weighted_grad(v, mask)
    d = g - op.A_pinv(op.A(g.flatten(1))).reshape_as(g)
    alpha = v.new_full((v.shape[0], 1, 1, 1), step)
    return v - alpha * d, alpha

def ns_dsar_diffusion(x, model, b, eta, A_funcs, y,
                      cls_fn=None, classes=None, config=None):
    """NS-DSAR: the original projected_fixed sampler."""
    # New parameter names; legacy names remain accepted for reproducibility.
    scalar = float(os.getenv("NSDSAR_SCALE", os.getenv("MDSAR_SCALE", "0.5")))
    if not math.isfinite(scalar) or not 0 <= scalar <= 1:
        raise ValueError("NSDSAR_SCALE must be finite and in [0, 1]")
    tau = float(os.getenv('NSDSAR_TAU', os.getenv('MDSAR_TAU', '0.20')))
    gamma = float(os.getenv('NSDSAR_GAMMA', os.getenv('MDSAR_GAMMA', '15.0')))
    lambda_tv = float(os.getenv('NSDSAR_LAMBDA', os.getenv('MDSAR_LAMBDA', '0.050')))
    window_size = int(os.getenv('NSDSAR_WINDOW', os.getenv('MDSAR_WINDOW', '7')))

    if not all(math.isfinite(v) for v in (tau, gamma, lambda_tv, eta)):
        raise ValueError('Non-finite NS-DSAR parameter')
    if not (0 <= tau <= 1 and gamma > 0 and lambda_tv >= 0 and 0 <= eta <= 1):
        raise ValueError('Invalid NS-DSAR parameter range')
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError('NSDSAR_WINDOW must be a positive odd integer')
    if lambda_tv >= 0.125:
        raise ValueError('Projected step requires NSDSAR_LAMBDA < 0.125')
    if lambda_tv == 0:
        print("Warning: lambda=0 disables the regularization update.", flush=True)
    params = (tau, gamma, lambda_tv, window_size, float(eta), scalar)
    if getattr(ns_dsar_diffusion, '_last_params', None) != params:
        print(f'[NS-DSAR] reg=1 noise_mask=0 clamp=1 '
              f'tau={tau:g} gamma={gamma:g} lambda={lambda_tv:g} window={window_size} '
              f'scale={scalar:g} eta={eta:g}', flush=True)
        ns_dsar_diffusion._last_params = params

    with torch.no_grad():
        skip = config.diffusion.num_diffusion_timesteps // config.time_travel.T_sampling
        n = x.size(0)
        x0_preds = []
        xs = [x]

        times = get_schedule_jump(config.time_travel.T_sampling,
                                  config.time_travel.travel_length,
                                  config.time_travel.travel_repeat)
        time_pairs = list(zip(times[:-1], times[1:]))
        # Keep torchvision transform: switching to torch.flip could change RNG use.
        Tg = transforms.RandomHorizontalFlip(p=1)

        for i, j in tqdm(time_pairs):
            i, j = i * skip, j * skip
            if j < 0:
                j = -1

            if j < i:
                t = (torch.ones(n) * i).to(x.device)
                next_t = (torch.ones(n) * j).to(x.device)
                at = compute_alpha(b, t.long())
                at_next = compute_alpha(b, next_t.long())
                xt = xs[-1].to(x.device)

                if ((i // skip) % 2) != 1:
                    xt = Tg(xt)

                if cls_fn is None:
                    et = model(xt, t)
                else:
                    # Original classifier guidance branch, unchanged.
                    classes = torch.ones(xt.size(0), dtype=torch.long,
                                         device=x.device) * class_num
                    et = model(xt, t, classes)
                    et = et[:, :3]
                    et = et - (1 - at).sqrt()[0, 0, 0, 0] * cls_fn(x, t, classes)

                if et.size(1) == 6:
                    et = et[:, :3]

                x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()

                if ((i // skip) % 2) != 1:
                    x0_t = Tg(x0_t)

                # Dual-statistics weights from the unclipped clean estimate.
                intensity = (x0_t.detach().mean(dim=1, keepdim=True) + 1.0) / 2.0
                mask_ship = torch.sigmoid(gamma * (intensity - tau))
                mask_bg = 1.0 - mask_ship

                # Keep the original cross-channel window statistics and normalization.
                def compute_sdgw(x, window_size=7, eps=1e-8):
                    B, C, H, W = x.shape
                    unfold = torch.nn.functional.unfold(
                        x, kernel_size=window_size, padding=window_size // 2)
                    mean = unfold.mean(dim=1, keepdim=True)
                    var = (unfold - mean).pow(2).mean(dim=1, keepdim=True)
                    std = var.sqrt() + eps
                    std_map = torch.nn.functional.fold(
                        std, output_size=(H, W), kernel_size=1)
                    if B > 1:
                        lo = std_map.amin(dim=(-2,-1), keepdim=True)
                        hi = std_map.amax(dim=(-2,-1), keepdim=True)
                        std_map = (std_map - lo) / (hi - lo + eps)
                    else:
                        std_map = (std_map - std_map.min()) / (std_map.max() - std_map.min() + eps)
                    return std_map

                sdgw_weight = compute_sdgw(x0_t.detach(), window_size=window_size)
                sdgw_weight = 1.0 - sdgw_weight
                W_NSDSAR = mask_bg * sdgw_weight


                # Amplitude clipping and measurement projection.
                x0_t = torch.clamp(x0_t, -1.0, 1.0)
                # Original pseudoinverse projection.

                x0_t_hat = x0_t - A_funcs.A_pinv(
                    A_funcs.A(x0_t.reshape(x0_t.size(0), -1)) - y.reshape(y.size(0), -1)
                ).reshape(*x0_t.size())

                # Evaluate the gradient at the projected point; fixed step.
                x0_t_hat, _ = _projected_step(
                    x0_t_hat, W_NSDSAR, A_funcs, lambda_tv)

                # Uniform scaling of newly drawn noise only.
                noise_weight = scalar
                c1 = (1 - at_next).sqrt() * eta
                c2 = (1 - at_next).sqrt() * ((1 - eta ** 2) ** 0.5)
                standard_noise = torch.randn_like(x0_t)
                modulated_noise = (noise_weight * standard_noise
                                   if noise_weight is not None else standard_noise)
                xt_next = at_next.sqrt() * x0_t_hat + c1 * modulated_noise + c2 * et

                x0_preds.append(x0_t.to('cpu'))
                xs.append(xt_next.to('cpu'))

            else:
                next_t = (torch.ones(n) * j).to(x.device)
                at_next = compute_alpha(b, next_t.long())
                x0_t = x0_preds[-1].to(x.device)
                standard_noise_travel = torch.randn_like(x0_t)
                # 回跳时复用最近一次反向步的调制权重，重新抽取独立噪声。
                modulated_noise_travel = (noise_weight * standard_noise_travel
                                          if noise_weight is not None else standard_noise_travel)
                xt_next = at_next.sqrt() * x0_t + modulated_noise_travel * (1 - at_next).sqrt()
                xs.append(xt_next.to('cpu'))

    return [xs[-1]], [x0_preds[-1]]

# Schedule from RePaint (retained unchanged).
def get_schedule_jump(T_sampling, travel_length, travel_repeat):

    jumps = {}
    for j in range(0, T_sampling - travel_length, travel_length):
        jumps[j] = travel_repeat - 1

    t = T_sampling
    ts = []

    while t >= 1:
        t = t-1
        ts.append(t)

        if jumps.get(t, 0) > 0:
            jumps[t] = jumps[t] - 1
            for _ in range(travel_length):
                t = t + 1
                ts.append(t)

    ts.append(-1)

    _check_times(ts, -1, T_sampling)

    return ts

def _check_times(times, t_0, T_sampling):
    # Check end
    assert times[0] > times[1], (times[0], times[1])

    # Check beginning
    assert times[-1] == -1, times[-1]

    # Steplength = 1
    for t_last, t_cur in zip(times[:-1], times[1:]):
        assert abs(t_last - t_cur) == 1, (t_last, t_cur)

    # Value range
    for t in times:
        assert t >= t_0, (t, t_0)
        assert t <= T_sampling, (t, T_sampling)
