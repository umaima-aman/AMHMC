import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import grad
import faiss.contrib.torch_utils
import math
import time
from torch.distributions import MultivariateNormal
from torch.utils.data import DataLoader
from scipy.special import ive, gammaln, logsumexp
from tqdm import tqdmF
from scipy.special import ive
import openood.utils.comm as comm
from openood.utils import Config
from .lr_scheduler import cosine_annealing

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def logp_and_grad(logp_fn, q, create_graph=False):

    q = q.detach().clone().requires_grad_(True)
    logp = logp_fn(q)

    g = torch.autograd.grad(
        logp.sum(),
        q,
        create_graph=create_graph,
        retain_graph=create_graph
    )[0]

    return logp, g


def metric_terms(q, logp_fn, ema_ref,
                 momentum=0.9,
                 scale=30.0,
                 ridge=5e-2):

    q_var = q.detach().clone().requires_grad_(True)

    logp = logp_fn(q_var)

    g = torch.autograd.grad(
        logp.sum(),
        q_var,
        create_graph=True,
        retain_graph=True
    )[0]

    diag = scale * g.square().mean(dim=1)

    if ema_ref is None:
        ema_ref = diag.detach().clone()

    lam = (
        momentum * ema_ref.detach()
        + (1.0 - momentum) * diag
        + ridge
    )

    grad_lam = torch.autograd.grad(
        lam.sum(),
        q_var,
        create_graph=False,
        retain_graph=False,
        allow_unused=True
    )[0]

    if grad_lam is None:
        grad_lam = torch.zeros_like(q_var)

    return (
        logp.detach(),
        g.detach(),
        lam.detach(),
        grad_lam.detach(),
        diag.detach(),
        ema_ref.detach()
    )


def rmhmc_leapfrog_curv(q0, logp_fn, eps_old, n_steps, fisher_ema):

    momentum = 0.9
    scale = 30.0
    ridge = 5e-2

    N, D = q0.shape
    manifold_dim = D - 1


    logp0, g0, lam0, grad_lam0, diag0, ema_ref = metric_terms(
        q0,
        logp_fn,
        fisher_ema,
        momentum=momentum,
        scale=scale,
        ridge=ridge
    )

    p0 = torch.randn_like(q0)

    p0 = p0 - (p0 * q0).sum(dim=1, keepdim=True) * q0

    p0 = p0 * torch.sqrt(lam0).unsqueeze(1)

    # Initial kinetic energy
    K0 = 0.5 * p0.square().sum(dim=1) / lam0

    logdetG0 = manifold_dim * torch.log(lam0)

    H0 = -logp0 + 0.5 * logdetG0 + K0

    # Leapfrog initialization

    eps_c = eps_old
    epsV = eps_c.view(N, 1)

    q = q0.clone()
    p = p0.clone()

    v = torch.zeros_like(q)

    for _ in range(n_steps):

        # Metric and score at current position
        logp, g, lam, grad_lam, _, _ = metric_terms(
            q,
            logp_fn,
            ema_ref,
            momentum=momentum,
            scale=scale,
            ridge=ridge
        )

        p_sq = p.square().sum(dim=1)

        metric_coeff = (
            manifold_dim / (2.0 * lam)
            - p_sq / (2.0 * lam.square())
        )

        force = g - metric_coeff.unsqueeze(1) * grad_lam

        force = force - (
            (force * q).sum(dim=1, keepdim=True) * q
        )

        # First half momentum update
        p = p + 0.5 * epsV * force

        p = p - (
            (p * q).sum(dim=1, keepdim=True) * q
        )

        # Position update

        v = p / lam.unsqueeze(1)

        v = v - (
            (v * q).sum(dim=1, keepdim=True) * q
        )

        q = q + epsV * v

        q = F.normalize(q, dim=1)

        p = p - (
            (p * q).sum(dim=1, keepdim=True) * q
        )

        # Second half momentum update

        logp2, g2, lam2, grad_lam2, _, _ = metric_terms(
            q,
            logp_fn,
            ema_ref,
            momentum=momentum,
            scale=scale,
            ridge=ridge
        )

        p_sq2 = p.square().sum(dim=1)

        metric_coeff2 = (
            manifold_dim / (2.0 * lam2)
            - p_sq2 / (2.0 * lam2.square())
        )

        force2 = g2 - metric_coeff2.unsqueeze(1) * grad_lam2

        force2 = force2 - (
            (force2 * q).sum(dim=1, keepdim=True) * q
        )

        p = p + 0.5 * epsV * force2

        p = p - (
            (p * q).sum(dim=1, keepdim=True) * q
        )


    logp1, g1, lamF, grad_lamF, diagF, _ = metric_terms(
        q,
        logp_fn,
        ema_ref,
        momentum=momentum,
        scale=scale,
        ridge=ridge
    )

    vF = p / lamF.unsqueeze(1)

    vF = vF - (
        (vF * q).sum(dim=1, keepdim=True) * q
    )

    K1 = 0.5 * (p * vF).sum(dim=1)

    logdetGf = manifold_dim * torch.log(lamF)

    H1 = -logp1 + 0.5 * logdetGf + K1


    dH = H1 - H0

    acc = torch.exp(-dH).clamp(max=1.0)

    accept = (
        torch.rand_like(acc) < acc
    ).float()

    q_final = (
        accept.view(N, 1) * q
        + (1.0 - accept).view(N, 1) * q0
    )

    q_final = F.normalize(q_final, dim=1)


    _, g_final = logp_and_grad(logp_fn, q_final)

    diag_final = scale * g_final.square().mean(dim=1)

    if ema_ref is None:
        fisher_ema = diag_final.detach().clone()
    else:
        fisher_ema = (
            momentum * ema_ref
            + (1.0 - momentum) * diag_final.detach()
        )


    diaginfo = {
        "accept_i": accept.cpu(),
        "dH_i": dH.cpu(),
        "lambda0_i": lam0.cpu(),
        "lambda_f_i": lamF.cpu(),
    }

    smooth = {
        "step_smoothness": (
            q_final - q0
        ).norm(dim=1).mean().item(),

        "velocity_smoothness": (
            vF.norm(dim=1).mean().item()
        ),

        "energy_smoothness": (
            dH.abs().mean().item()
        ),

        "curvature_smoothness": (
            (lamF - lam0).abs().mean().item()
        ),
    }

    eps_used = float(eps_c.mean().item())

    return q_final.detach(), diaginfo, smooth, fisher_ema, eps_used


def log_bessel_iv(nu, x):
    value = float(ive(nu, x))

    if np.isfinite(value) and value > 0:
        return math.log(value) + x

    log_x = math.log(x / 2.0)

    k_max = max(
        100,
        int(x + 10 * math.sqrt(x + 1) + 50)
    )

    k = np.arange(k_max + 1, dtype=np.float64)

    terms = (
        (2 * k + nu) * log_x
        - gammaln(k + 1)
        - gammaln(k + nu + 1)
    )

    return float(logsumexp(terms))

# Build FAISS index (GPU if available, fallback CPU)
def build_faiss_index(feat_dim, use_gpu=True):
    try:

        if use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            cfg = faiss.GpuIndexFlatConfig()
            cfg.device = 0
            return faiss.GpuIndexFlatL2(res, feat_dim, cfg)
    except Exception:
        pass

    return faiss.IndexFlatL2(feat_dim)


class FAISS_KDE:

    def __init__(self, feat_dim, bandwidth=3.0, K=200, use_gpu=True):
        self.feat_dim  = int(feat_dim)
        self.bandwidth = float(bandwidth)
        self.K = int(K)

        # Build FAISS index
        self.index = build_faiss_index(self.feat_dim, use_gpu)        

        kappa = torch.tensor(self.bandwidth, device=device, dtype=torch.float32)
        nu = self.feat_dim / 2 - 1
        log_i = log_bessel_iv(nu, self.bandwidth)

        self.log_C = ( nu * torch.log(kappa) - (self.feat_dim / 2) * math.log(2 * math.pi) - log_i).to(device)

        self.data = None

    def fit(self, features):
        if features.ndim != 2:
            raise ValueError(f"Expected 2D features, got {features.shape}")
        if features.size(1) != self.feat_dim:
            raise ValueError("Expected feature dimension {self.feat_dim}, "f"got {features.size(1)}")
        if features.size(0) < self.K:
            raise ValueError(f"K={self.K} exceeds available samples "f"({features.size(0)})")
        feats = features.float().to(device)
        feats = F.normalize(feats, dim=1)
        self.data = feats
        feats_np = feats.detach().cpu().numpy().astype("float32") 
        self.index.reset()
        self.index.add(feats_np)

    def vmf_kernel(self, dot_products):

        log_kernel = self.bandwidth * dot_products + self.log_C

        # stabilize
        maxv, _ = torch.max(log_kernel, dim=1, keepdim=True)
        weights = torch.exp((log_kernel - maxv))

        return weights, maxv

    def logpdf(self, x):
        if self.data is None:
            raise RuntimeError("FAISS KDE has not been fitted.")
        if x.size(-1) != self.feat_dim:
            raise ValueError(f"Expected dimension {self.feat_dim}, got {x.size(-1)}")

        x_flat = x.reshape(-1, self.feat_dim).contiguous()
        N = x_flat.size(0)

        x_np = x_flat.detach().cpu().numpy().astype("float32")
        _, idx = self.index.search(x_np, self.K)
        idx_t = torch.from_numpy(idx).to(device).long()

        neigh = self.data[idx_t].detach()

        dots = torch.sum(x_flat.unsqueeze(1) * neigh, dim=2)

        weights, maxv = self.vmf_kernel(dots)

        log_w = torch.log(weights)
        log_kde = torch.logsumexp(log_w, dim=1) + maxv.squeeze(1) - math.log(self.K)

        return log_kde

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, x):
        return self.net(x)

class GaussianPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.max_action = max_action
        self.action_dim = action_dim

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )

        self.mu = nn.Linear(128, action_dim)
        self.log_std = nn.Linear(128, action_dim)

    def forward(self, state):
        h = self.net(state)
        mu = self.mu(h)

        log_std = torch.clamp(self.log_std(h), -6, 2)

        return mu, log_std

    def sample(self, state):
        mu, log_std = self(state)
        std = torch.exp(log_std)

        eps = torch.randn_like(std)
        action_raw = mu + eps * std

        action = torch.tanh(action_raw) * self.max_action

        logp = (-0.5 * (eps**2 + 2 * log_std + np.log(2 * np.pi))).sum(1, keepdim=True)
        logp -= torch.log(1 - torch.tanh(action_raw)**2 + 1e-7).sum(1, keepdim=True)
        logp -= self.action_dim * np.log(self.max_action)

        return action, logp
    
#  Critic (2 Q-Networks)
class QNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=1))

#  SAC CONTROLLER 
class SACController:
    def __init__(
        self,
        state_dim=5,
        action_dim=1,
        max_action=0.05,
        gamma=0.99,
        tau=0.005,
        target_entropy=None,
    ):
        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau

        self.policy = GaussianPolicy(state_dim, action_dim, max_action).to(device)
        self.policy_target = GaussianPolicy(state_dim, action_dim, max_action).to(device)
        self.policy_target.load_state_dict(self.policy.state_dict())

        self.q1 = QNet(state_dim, action_dim).to(device)
        self.q2 = QNet(state_dim, action_dim).to(device)
        self.q1_target = QNet(state_dim, action_dim).to(device)
        self.q2_target = QNet(state_dim, action_dim).to(device)

        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=1e-4)
        self.q_opt = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=1e-4
        )

        if target_entropy is None:
            self.target_entropy = -action_dim
        else:
            self.target_entropy = target_entropy

        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=1e-4)

        self.buffer = []
        self.buffer_size = 200000

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, state):
        state = state.to(device).float()
        with torch.no_grad():
            action, _ = self.policy.sample(state)
        return action.cpu().numpy()

    def push_batch(self, s, a, r, s2, d):
        for i in range(s.size(0)):
            if len(self.buffer) >= self.buffer_size:
                self.buffer.pop(0)
            self.buffer.append((s[i], a[i], r[i], s2[i], d[i]))

    def update(self, iters=1, batch_size=256):
        if len(self.buffer) < batch_size:
            return None

        logs = {}

        for _ in range(iters):
            idx = np.random.choice(len(self.buffer), batch_size, replace=False)
            s, a, r, s2, d = zip(*[self.buffer[i] for i in idx])

            s = torch.stack(s).float().to(device)
            a = torch.stack(a).float().to(device)
            r = torch.stack(r).float().unsqueeze(1).to(device)
            s2 = torch.stack(s2).float().to(device)
            d = torch.stack(d).float().unsqueeze(1).to(device)
            r = r * self.reward_scale

            with torch.no_grad():
                a2, logp2 = self.policy_target.sample(s2)

                q1_t = self.q1_target(s2, a2)
                q2_t = self.q2_target(s2, a2)
                q_min = torch.min(q1_t, q2_t)

                target = r + self.gamma * (1 - d) * (q_min - self.alpha * logp2)

            # CRITIC UPDATE 
            q1_pred = self.q1(s, a)
            q2_pred = self.q2(s, a)
            q_loss = F.mse_loss(q1_pred, target) + F.mse_loss(q2_pred, target)

            self.q_opt.zero_grad()
            q_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q1.parameters(), 2.0)
            torch.nn.utils.clip_grad_norm_(self.q2.parameters(), 2.0)
            self.q_opt.step()

            #  ACTOR UPDATE 
            a_sample, logp = self.policy.sample(s)
            q1a = self.q1(s, a_sample)
            q2a = self.q2(s, a_sample)
            q_min = torch.min(q1a, q2a)

            #policy_loss = (self.alpha * logp - q_min).mean()
            policy_loss = (self.alpha.detach() * logp - q_min).mean()

            self.policy_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.policy_opt.step()

            # ALPHA UPDATE 
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()

            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

            # SOFT TARGET UPDATE 
            for p, tp in zip(self.policy.parameters(), self.policy_target.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

            for q, qt in zip(self.q1.parameters(), self.q1_target.parameters()):
                qt.data.copy_(self.tau * q.data + (1 - self.tau) * qt.data)

            for q, qt in zip(self.q2.parameters(), self.q2_target.parameters()):
                qt.data.copy_(self.tau * q.data + (1 - self.tau) * qt.data)

            logs = {
                "critic_loss": float(q_loss.item()),
                "actor_loss": float(policy_loss.item()),
                "alpha": float(self.alpha.item()),
            }

        return logs
    
# TRAINER WRAPPER FOR OUTLIERS
def generate_outliers(sampler, centroids, select):
    q_new, stats = sampler.sample(centroids)
    return q_new[:select], stats

#  RMHMC SAMPLER 
class FastRHMCSampler:

    def __init__(
        self,
        kde_list,
        controller,
        n_cls,
        feat_dim,
        n_samples=1000,
        num_neighbor=5,
        leapfrog_steps=3,
        eps_min=1e-4,
        eps_max=0.5
    ):
        self.kde_list = kde_list
        self.controller = controller
        self.n_cls = n_cls
        self.feat_dim = feat_dim
        self.n_samples = n_samples
        self.eps_min = eps_min
        self.eps_max = eps_max
        self.num_neighbor = num_neighbor

        self.leapfrog_steps = leapfrog_steps

        self.last_eps = None
        self.current_epoch = 0
        self.fisher_ema = None
        self.pending_transition = None
        self.sample_count = 0

    def set_epoch(self, e):
        self.current_epoch = int(e)
        self.sample_count = 0

    def init_q0(self, centroids):
        C = centroids.size(0)
        q0, mask = initialize_states(
            centroids, num_neighbor=self.num_neighbor, n_cls=C)
        if q0.size(0) >= self.n_samples:
            indices = torch.randperm(q0.size(0), device=device)[:self.n_samples]
        else:
            indices = torch.randint(
            0, q0.size(0),
            (self.n_samples,),
            device = q0.device
        )
        q0 = q0[indices]
        return q0
       
    def make_logp(self):
        kdes = self.kde_list
        C = self.n_cls

        def fn(x):
            vals = [kdes[c].logpdf(x) for c in range(C)]
            V = torch.stack(vals, dim=1)
            return torch.logsumexp(V, dim=1)

        return fn

    def sample(self, centroids):
        rhmc_start = time.time()

        N = self.n_samples
        q0 = self.init_q0(centroids)
        logp_fn = self.make_logp()

        if self.last_eps is None:
            eps_old = torch.full((N,), 0.03, device=device)
        else:
            eps_old = torch.as_tensor(self.last_eps, device=device).reshape(-1)
        if eps_old.numel() != N:
            raise ValueError(f"Expected {N} epsilon values, got {eps_old.numel()}")
            
        q_new, diag, smooth, self.fisher_ema, eps_used = rmhmc_leapfrog_curv(
            q0, logp_fn, eps_old, self.leapfrog_steps, self.fisher_ema
        )

        rhmc_time = time.time() - rhmc_start

        accept_i = diag["accept_i"].float().to(device)
        dH_i     = diag["dH_i"].float().to(device)

        lam0 = diag["lambda0_i"].float().to(device)
        lamF = diag["lambda_f_i"].float().to(device).view(-1, 1)

        epoch_frac = float(self.current_epoch) / 100.0
        ones_vec = torch.ones_like(accept_i)
        
        state = torch.stack([
            accept_i,
            #torch.abs(dH_i),
            torch.tanh(torch.abs(dH_i) / 10.0),
            eps_old / self.eps_max,
            torch.full_like(accept_i, epoch_frac),
            ones_vec
        ], dim=1).detach()

        actions_cpu = self.controller.act(state.cpu())
        actions = torch.from_numpy(actions_cpu).float().to(device).view(N,1)

        target_accept = 0.65
        base_eta = 0.5

        eta_eff = base_eta * (1.0 + actions)

        eps_raw = eps_old.view(N,1) * torch.exp(
            eta_eff * (accept_i.view(N,1) - target_accept)
        )
        eps_new = torch.clamp(eps_raw, self.eps_min, self.eps_max)
        self.last_eps = eps_new.detach().cpu().numpy()

        reward = (accept_i - torch.abs(dH_i))
        
        next_state = None
        if self.pending_transition is not None:
            prev_state, prev_action, prev_reward = self.pending_transition
            next_state = state.detach()
            self.controller.push_batch(
                     prev_state,
                     prev_action,
                     prev_reward,
                     next_state.cpu(),
                     torch.zeros(N)
    )
        self.pending_transition = (
                state.detach().cpu(),
                actions.detach().cpu(),
                reward.detach().cpu() 
        )

        updates = 20
        logs = self.controller.update(iters=updates, batch_size=256)

        dot  = (q_new * q0).sum(dim=1)
        geod = torch.acos(dot)

        # SUMMARY 
        summary = {
            "epoch_idx": self.current_epoch,
            "eps_old": float(eps_old.mean()),
            "eps_new": float(eps_new.mean()),
            "eps_used_curvature": eps_used,

            "accept_rate": float(accept_i.mean()),
            "accepted_outliers": int(accept_i.sum().item()),

            "dH_mean": float(dH_i.mean()),
            "dH_std": float(dH_i.std()),

            "energy_smoothness": smooth["energy_smoothness"],

            "lambda_min_0": float(lam0.min()),
            "lambda_max_0": float(lam0.max()),
            "lambda_min_f": float(lamF.min()),
            "lambda_max_f": float(lamF.max()),

            "eig_spread_0": float((lam0.max() - lam0.min())),
            "eig_spread_f": float((lamF.max() - lamF.min())),
            "cond_number": float((lamF.max() / lamF.min())) if lamF.min() > 0 else 1e9,

            "step_smoothness": smooth["step_smoothness"],
            "velocity_smoothness": smooth["velocity_smoothness"],
            "curvature_smoothness": smooth["curvature_smoothness"],

            "geodesic_error": float(geod.mean()),
            "isotropy_error": float((lam0 - lamF.view(-1)).abs().mean()),

            #"sac_actor_loss": logs["actor_loss"] if logs else None,
            #"sac_critic_loss": logs["critic_loss"] if logs else None,
            "sac_actor_loss": logs.get("actor_loss") if logs is not None else None,
            "sac_critic_loss": logs.get("critic_loss") if logs is not None else None,
            "sac_buffer_size": len(self.controller.buffer),

            "reward_mean": float(reward.mean()),
            "reward_min": float(reward.min()),
            "reward_max": float(reward.max()),

            "fisher_ema_mean": float(self.fisher_ema.mean()),
            "sample_count": self.sample_count + 1,
            "rhmc_time": rhmc_time,
        }

        self.sample_count += 1
        return q_new, summary


# FINAL AMHMCTrainer

class AMHMCTrainer:
    def __init__(self, net: nn.Module, train_loader, val_loader, config: Config) -> None:

        self.n_cls = config.dataset.num_classes
        self.sample_number = config.trainer.trainer_args.sample_number
        self.feat_dim = config.network.feat_dim

        try:
            self.penultimate_dim = net.backbone.feature_size
        except AttributeError:
            self.penultimate_dim = net.backbone.module.feature_size

        self.start_epoch = config.trainer.trainer_args.start_epoch
        self.K = config.trainer.trainer_args.K
        self.select = config.trainer.trainer_args.select
        self.w_disp = config.trainer.trainer_args.w_disp
        self.w_comp = config.trainer.trainer_args.w_comp
        self.loss_weight = config.trainer.trainer_args.loss_weight
        self.temp = config.trainer.trainer_args.temp

        self.bandwidth = config.trainer.trainer_args.bandwidth
        self.leapfrog = config.trainer.trainer_args.leapfrog
        self.num_neighbor = min(config.trainer.trainer_args.num_neighbor, self.n_cls - 1)
        self.synthesis_every = config.trainer.trainer_args.synthesis_every

        self.net = net
        self.train_loader = train_loader
        self.val_loader = val_loader               
        self.config = config

        self.kde = [
            FAISS_KDE(
                feat_dim=self.feat_dim,
                bandwidth=self.bandwidth,
                K=self.K,
                use_gpu=True
            )
            for _ in range(self.n_cls)
        ]

        self.controller = SACController(
            state_dim=5,
            action_dim=1,
            max_action=0.05
        )

        self.sampler = FastRHMCSampler(
            kde_list=self.kde,
            controller=self.controller,
            n_cls=self.n_cls,
            feat_dim=self.feat_dim,
            n_samples=self.sample_number,
            eps_min=1e-3,
            eps_max=0.2,
            leapfrog_steps=self.leapfrog,
            num_neighbor=self.num_neighbor
        )

        self.optimizer = torch.optim.SGD(
            net.parameters(),
            lr=config.optimizer.lr,
            momentum=config.optimizer.momentum,
            weight_decay=config.optimizer.weight_decay,
            nesterov=True,
        )

        self.criterion_comp = CompLoss(self.n_cls, temperature=self.temp).cuda()
        self.criterion_comp_ood = CompLoss_ood(self.n_cls, temperature=self.temp).cuda()
        self.criterion_disp = DispLoss(
            self.n_cls, self.feat_dim,
            config.trainer.trainer_args.proto_m,
            self.net, val_loader,
            temperature=self.temp
        ).cuda()

        self.data_dict = torch.zeros(self.n_cls, self.sample_number, self.feat_dim).cuda()
        self.number_dict = [0] * self.n_cls


    def train_epoch(self, epoch_idx):
        adjust_learning_rate(self.config, self.optimizer, epoch_idx - 1)
        self.net.train()

        self.sampler.set_epoch(epoch_idx)

        train_iter = iter(self.train_loader)
        loss_avg = 0.0
        ood_samples = None
        train_acc_avg = None        

        for train_step in tqdm(
            range(1, len(train_iter) + 1),
            desc=f"Epoch {epoch_idx:03d}",
            disable=not comm.is_main_process()
        ):

            if self.config.optimizer.warm:
                warmup_learning_rate(
                    self.config,
                    self.warmup_epochs,
                    self.warmup_from,
                    self.warmup_to,
                    epoch_idx - 1,
                    train_step,
                    len(train_iter),
                    self.optimizer
                )

            batch = next(train_iter)
            data = torch.cat([batch["data"][0], batch["data"][1]], dim=0).cuda()
            target = batch["label"].repeat(2).cuda()

            logits, feature = self.net.forward(data, return_feature=True)

            with torch.no_grad():
                pred = logits.argmax(dim=1)
                batch_acc = (pred == target).float().mean().item()

            if train_acc_avg is None:
                train_acc_avg = batch_acc
            else:
                train_acc_avg = 0.8 * train_acc_avg + 0.2 * batch_acc

            total = sum(self.number_dict)
            if total == self.n_cls * self.sample_number:
                # rolling update
                for i in range(feature.size(0)):
                    cls = target[i]
                    self.data_dict[cls] = torch.cat(
                        (self.data_dict[cls][1:], feature[i].detach().unsqueeze(0)), 0
                    )
            else:
                # fill bank
                for i in range(feature.size(0)):
                    cls = target[i]
                    if self.number_dict[cls] < self.sample_number:
                        self.data_dict[cls][self.number_dict[cls]] = feature[i].detach()
                        self.number_dict[cls] += 1

            if (
                sum(self.number_dict) == self.n_cls * self.sample_number
                and epoch_idx >= self.start_epoch
                and train_step % 20 == 0
                #and train_step % self.synthesis_every == 0
            ):
                for c in range(self.n_cls):
                    self.kde[c].fit(self.data_dict[c])

                means = torch.stack([
                    torch.mean(self.data_dict[i], dim=0) for i in range(self.n_cls)
                ])

                ood_samples, stats = generate_outliers(
                    sampler=self.sampler,
                    centroids=means,
                    select=self.select
                )

                if stats is not None and comm.is_main_process():
                    print(stats)

            ce_loss = nn.CrossEntropyLoss()(logits, target)
            disp_loss = self.criterion_disp(feature, target)
            comp_loss = self.criterion_comp(feature, self.criterion_disp.prototypes, target)
            loss = self.w_disp * disp_loss + self.w_comp * comp_loss + ce_loss

            lr_reg_loss = torch.zeros(1).cuda()[0]

            if ood_samples is not None and len(ood_samples) > 0:
                lr_reg_loss = self.criterion_comp_ood(ood_samples, self.criterion_disp.prototypes)

            loss = loss + self.loss_weight * lr_reg_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            loss_avg = 0.8 * loss_avg + 0.2 * float(loss)


        self.net.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        criterion_CE = nn.CrossEntropyLoss()

        with torch.no_grad():
            for batch in self.val_loader:
                data = batch["data"].cuda()
                target = batch["label"].cuda()

                logits, _ = self.net.forward(data, return_feature=True)
                loss = criterion_CE(logits, target)
                val_loss += loss.item() * target.size(0)

                pred = logits.argmax(dim=1)
                val_correct += (pred == target).sum().item()
                val_total += target.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        return self.net, {
            "epoch_idx": epoch_idx,
            "loss": self.save_metrics(loss_avg),
            "train_acc": float(train_acc_avg),    
            "val_loss": float(val_loss),          
            "val_acc": float(val_acc)             
        }


    def save_metrics(self, loss_avg):
        all_loss = comm.gather(loss_avg)
        return float(np.mean([x for x in all_loss]))

# LEARNING RATE UTILITIES 
def adjust_learning_rate(config, optimizer, epoch):
    lr = config.optimizer.lr
    if config.optimizer.cosine:
        eta_min = lr * (config.optimizer.lr_decay_rate ** 3)
        lr = eta_min + (lr - eta_min) * \
             (1 + math.cos(math.pi * epoch / config.optimizer.num_epochs)) / 2.0
    else:
        steps = np.sum(epoch > np.asarray(config.optimizer.lr_decay_epochs))
        if steps > 0:
            lr = lr * (config.optimizer.lr_decay_rate ** steps)

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


def warmup_learning_rate(config, warm_epochs, warmup_from, warmup_to,
                         epoch, batch_id, total_batches, optimizer):
    if config.optimizer.warm and epoch <= warm_epochs:
        p = (batch_id + (epoch - 1) * total_batches) / (warm_epochs * total_batches)
        lr = warmup_from + p * (warmup_to - warmup_from)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr


# LOSS FUNCTIONS 
class CompLoss(nn.Module):

    def __init__(self, n_cls, temperature=0.07, base_temperature=0.07):
        super().__init__()
        self.n_cls = n_cls
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, prototypes, labels):
        device = features.device

        proxy_labels = torch.arange(0, self.n_cls, device=device)
        batch_size = features.shape[0]

        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError("Labels mismatch in CompLoss")

        mask = torch.eq(labels, proxy_labels.T).float().to(device)

        contrast_feature = prototypes / (prototypes.norm(dim=-1, keepdim=True) )

        anchor_dot = torch.matmul(features, contrast_feature.T) / self.temperature

        logits = anchor_dot - anchor_dot.max(dim=1, keepdim=True)[0].detach()

        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        pos_log_prob = (mask * log_prob).sum(1)

        loss = -(self.temperature / self.base_temperature) * pos_log_prob.mean()
        return loss


class CompLoss_ood(nn.Module):

    def __init__(self, n_cls, temperature=0.07, base_temperature=0.07):
        super().__init__()
        self.n_cls = n_cls
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, prototypes):
        # prototypes: (C, D)
        contrast_feature = prototypes.clone()

        anchor_dot = torch.matmul(features, contrast_feature.T) / self.temperature

        logits = anchor_dot - anchor_dot.min(dim=1, keepdim=True)[0].detach()

        exp_logits = torch.exp(-logits)
        log_prob = logits + torch.log(exp_logits.sum(1, keepdim=True))

        loss = (self.temperature / self.base_temperature) * log_prob.mean()
        return loss


class DispLoss(nn.Module):

    def __init__(self, n_cls, feat_dim, proto_m, model, loader,
                 temperature=0.1, base_temperature=0.1):
        super().__init__()
        self.n_cls = n_cls
        self.feat_dim = feat_dim
        self.proto_m = proto_m
        self.temperature = temperature
        self.base_temperature = base_temperature

        self.model = model
        self.loader = loader

        self.register_buffer("prototypes", torch.zeros(self.n_cls, self.feat_dim))
        self.init_class_prototypes()

    def init_class_prototypes(self):

        self.model.eval()
        prototype_counts = [0] * self.n_cls

        with torch.no_grad():
            proto = torch.zeros(self.n_cls, self.feat_dim).cuda()
            start = time.time()

            for batch in self.loader:
                x = batch["data"].cuda()
                y = batch["label"].cuda()

                _, feats = self.model.forward(x, return_feature=True)

                for j, f in enumerate(feats):
                    c = y[j].item()
                    proto[c] += f
                    prototype_counts[c] += 1

            for c in range(self.n_cls):
                proto[c] /= max(1, prototype_counts[c])

            print(f"Time to initialize prototypes: {time.time()-start:.3f}s")

            self.prototypes = F.normalize(proto, dim=1).detach()

    def forward(self, features, labels):
        prototypes = self.prototypes.clone()

        # EMA update
        for j in range(features.size(0)):
            c = labels[j].item()
            old = prototypes[c]
            new = features[j]
            ema = old * self.proto_m + new * (1 - self.proto_m)
            prototypes[c] = F.normalize(ema, dim=0)

        # update buffer
        self.prototypes = prototypes.detach()

        # pair-wise negatives
        logits = torch.matmul(prototypes, prototypes.T) / self.temperature

        mask = torch.ones_like(logits) - torch.eye(self.n_cls, device=logits.device)
        logits = logits * mask

        exp_logits = torch.exp(logits)
        neg_prob = torch.log(exp_logits.sum(1) / (mask.sum(1) ))

        neg_prob = neg_prob[~torch.isnan(neg_prob)]
        loss = (self.temperature / self.base_temperature) * neg_prob.mean()
        return loss


def initialize_states(centroids, num_neighbor=5, n_cls=10):

    cos_sim = torch.mm(centroids, centroids.T)
    cos_sim.fill_diagonal_(-1)

    _, near_idx = torch.topk(cos_sim, num_neighbor, dim=1, largest=True)

    pairs = torch.zeros(n_cls * num_neighbor, 2, dtype=torch.long, device=centroids.device)
    for i in range(n_cls):
        pairs[i*num_neighbor:(i+1)*num_neighbor, 0] = i
        pairs[i*num_neighbor:(i+1)*num_neighbor, 1] = near_idx[i]

    midpoints = (centroids[pairs[:,0]] + centroids[pairs[:,1]]) * 0.5
    midpoints = F.normalize(midpoints, dim=1)

    # mask for OOD contrastive routing
    mask = torch.zeros(n_cls, n_cls*num_neighbor, dtype=torch.int, device=centroids.device)
    mask[pairs[:,0], torch.arange(n_cls*num_neighbor)] = 1
    mask[pairs[:,1], torch.arange(n_cls*num_neighbor)] = 1

    return midpoints, mask 
   
  
     
 