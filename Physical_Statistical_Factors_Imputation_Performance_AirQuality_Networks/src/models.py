"""The imputation methods.
Linear interpolation and Kalman smoothing work on the station's own series (original units); regression uses the same-hour
neighbours, weather and calendar. BRITS and SAITS use PyPOTS; TimeXer, Exformer and GRIN are PyTorch models trained with
the same settings as BRITS / SAITS. All deep models see standardised windows of T hours: channel 0 = target PM2.5,
channels 1-2 = neighbours' PM2.5, other channels = weather, calendar.
"""
import numpy as np
import pandas as pd

T_WIN = 336                                        # window length for the deep models (14 days, 14 patches of 24 h)
LAST_EPOCHS = [0]                                  # epochs run by the last train_torch call


# ============================================================================ classical
def fill_linear(y_masked, index):
    return pd.Series(y_masked, index=index).interpolate(method="time", limit_area="inside").to_numpy()


KALMAN_SPEC = dict(level="local level", freq_seasonal=[{"period": 24, "harmonics": 3}])


def fit_kalman(y, train_mask, maxiter=200):
    import statsmodels.api as sm
    yt = np.where(train_mask, y, np.nan)
    return sm.tsa.UnobservedComponents(yt, **KALMAN_SPEC).fit(disp=False, maxiter=maxiter).params


def fill_kalman(y_masked, params):
    import statsmodels.api as sm
    res = sm.tsa.UnobservedComponents(y_masked, **KALMAN_SPEC).smooth(params)
    signal = res.level.smoothed + res.freq_seasonal[0].smoothed
    return np.where(np.isnan(y_masked), signal, y_masked)


# ============================================================================ windows (shared by the deep models)
def window_start(s, l, n, T=T_WIN):
    return int(np.clip(s + l // 2 - T // 2, 0, n - T))


def run_windows(A, runs, T=T_WIN):
    """One window per run (gap), centred on it. A: (n, F) standardised array with NaN for missing/hidden hours."""
    starts = [window_start(s, l, len(A), T) for s, l in runs]
    return np.stack([A[w:w + T] for w in starts]).astype("float32"), starts


def train_window_starts(train_mask, T=T_WIN):
    full = np.convolve(train_mask.astype(int), np.ones(T, int), "valid") == T
    return np.where(full)[0]


def extract(pred_windows, starts, runs):
    """Read the run hours back out of predicted windows (target channel already selected)."""
    return [pred_windows[i, s - w:s - w + l] for i, ((s, l), w) in enumerate(zip(runs, starts))]


# ============================================================================ BRITS and SAITS (PyPOTS)
def build_pypots(name, n_features, quick, device, T=T_WIN):
    from pypots.imputation import BRITS, SAITS
    common = dict(n_steps=T, n_features=n_features, batch_size=32, epochs=2 if quick else 200,
                  patience=None if quick else 15, device=device)
    if name == "brits":
        return BRITS(rnn_hidden_size=64, **common)
    return SAITS(n_layers=2, d_model=64, n_heads=4, d_k=16, d_v=16, d_ffn=128, dropout=0.1, ORT_weight=1, MIT_weight=1, **common)


def pypots_impute(model, W):
    out = model.predict({"X": W})
    out = out["imputation"] if isinstance(out, dict) else out
    return np.asarray(out)[..., 0]


# ============================================================================ Regression (same-hour inputs)
def fit_regression(X, train_mask):
    """Least-squares fit of PM2.5 on the same-hour inputs (neighbours' PM2.5, weather, calendar), training split only.
    One sub-model per neighbour-availability pattern, so an hour with a missing neighbour still gets a fill."""
    y = X.iloc[:, 0].to_numpy()
    Z = X.iloc[:, 1:]
    nb = [c for c in Z if c.startswith("pm_")]
    other = [c for c in Z if not c.startswith("pm_")]
    models = {}
    for keep in [(True, True), (True, False), (False, True), (False, False)]:
        cols = other + [c for c, k in zip(nb, keep) if k]
        ok = train_mask & ~np.isnan(y) & Z[cols].notna().all(axis=1).to_numpy()
        D = np.c_[np.ones(ok.sum()), Z.loc[ok, cols].to_numpy()]
        models[keep] = (cols, np.linalg.lstsq(D, y[ok], rcond=None)[0])
    return models


def fill_regression(X, models):
    """Regression prediction for every hour (original units); the sub-model is picked by which neighbours are observed."""
    Z = X.iloc[:, 1:]
    nb = [c for c in Z if c.startswith("pm_")]
    avail = Z[nb].notna().to_numpy()
    out = np.full(len(X), np.nan)
    for keep, (cols, coef) in models.items():
        rows = (avail[:, 0] == keep[0]) & (avail[:, 1] == keep[1])
        if rows.any():
            out[rows] = coef[0] + Z.loc[rows, cols].to_numpy() @ coef[1:]
    return out


# ============================================================================ TimeXer, Exformer, GRIN (PyTorch)
# All three are trained with the same settings as BRITS / SAITS in PyPOTS: the same 336-h training windows (every 12 h),
# Adam (lr 0.001), batch 32, up to 200 epochs, early stopping (patience 15) on the validation-gap MSE, best weights kept.
# Training hides 20 % of the observed PM2.5 values at random (as SAITS's MIT); loss = MAE on the hidden values + MAE on
# the visible values (SAITS's MIT + ORT, weight 1 each).
# mask="block" (--mask block): in addition, each training window hides one block of the TARGET station's PM2.5 (neighbours
# stay visible, as in the real and test gaps), length drawn from the test gap lengths at a random position.
MIT_RATE = .2
BLOCK_LENGTHS = [1, 3, 6, 12, 24, 48, 72, 144]
N_PM = 3                                           # channels 0-2: target PM2.5 and the two neighbours' PM2.5


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def station_adjacency(coords):
    """Gaussian kernel on great-circle distances in miles (GRIN paper, eq. 12): w = exp(-(d / gamma)^2), no self-loops.
    The paper sets gamma to the SD of the distances of a 36+ station network; with 3 stations that SD (about 4.6 miles)
    would make every edge ~0, so gamma = the mean station distance. All pairs are within the paper's ~25-mile (40 km)
    threshold, so no edge is cut. coords: [(lat, lon)] in node order (target first)."""
    lat, lon = np.radians(np.array(coords)).T
    dlat, dlon = lat[:, None] - lat[None, :], lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    d = 2 * 3958.8 * np.arcsin(np.sqrt(a))                                    # miles
    off = ~np.eye(len(d), dtype=bool)
    W = np.where(off, np.exp(-(d / d[off].mean()) ** 2), 0.0)
    return W, d


def build_torch_model(name, n_features, adj=None):
    torch, nn = _torch()
    n_cov = n_features - N_PM                                              # weather + calendar channels

    class TXLayer(nn.Module):
        def __init__(self, d, h, dff, p):
            super().__init__()
            self.sa = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
            self.ca = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
            self.ff = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Dropout(p), nn.Linear(dff, d))
            self.n1, self.n2, self.n3, self.dp = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)

        def forward(self, h, e):
            h = self.n1(h + self.dp(self.sa(h, h, h, need_weights=False)[0]))      # patches + global token
            g = h[:, -1:]
            g = self.n2(g + self.dp(self.ca(g, e, e, need_weights=False)[0]))       # global token <- driver tokens
            h = torch.cat([h[:, :-1], g], 1)
            return self.n3(h + self.dp(self.ff(h)))

    class TimeXerImputer(nn.Module):
        """TimeXer with hour-level neighbour inputs. Endogenous tokens: 24-h patches of (value, mask) of the target AND the
        two neighbours, hour by hour, plus one global token. Exogenous tokens: one per weather / calendar variable (whole
        window), joined to the global token by cross-attention, as in TimeXer. Per-patch head reconstructs the target."""
        def __init__(self, T=T_WIN, pl=24, d=64, heads=4, layers=2, dff=128, p=.1):
            super().__init__()
            self.T, self.pl, self.P = T, pl, T // pl
            self.patch = nn.Linear(2 * N_PM * pl, d)
            self.pos = nn.Parameter(torch.randn(1, self.P, d) * .02)
            self.glb = nn.Parameter(torch.randn(1, 1, d) * .02)
            self.exo = nn.Linear(T, d)
            self.layers = nn.ModuleList([TXLayer(d, heads, dff, p) for _ in range(layers)])
            self.head = nn.Linear(d, pl)

        def forward(self, x, m, cov):                                 # x, m: (B, T, 3); cov: (B, T, C)
            B = x.shape[0]
            h = self.patch(torch.cat([x * m, m], -1).reshape(B, self.P, self.pl * 2 * N_PM)) + self.pos
            h = torch.cat([h, self.glb.expand(B, -1, -1)], 1)
            e = self.exo(cov.transpose(1, 2))
            for lay in self.layers:
                h = lay(h, e)
            return self.head(h[:, :self.P]).reshape(B, self.T)

    class ExLayer(nn.Module):
        def __init__(self, d, h, dff, p):
            super().__init__()
            self.h = h
            self.sa = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
            self.ff = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Dropout(p), nn.Linear(dff, d))
            self.n1, self.n2, self.dp = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p)

        def forward(self, h, blocked):                                 # blocked: (B, P, P) True = not allowed
            am = blocked.repeat_interleave(self.h, 0)
            h = self.n1(h + self.dp(self.sa(h, h, h, attn_mask=am, need_weights=False)[0]))
            return self.n2(h + self.dp(self.ff(h)))

    class ExformerImputer(nn.Module):
        """Trend/seasonal decomposition of the target, 24-h patches of all channels, and Exformer's sparse attention:
        normal patches attend to normal patches in a local window or at a fixed stride; extreme patches attend to extreme
        patches. Output = linear trend part + per-patch reconstruction of the seasonal part."""
        def __init__(self, T=T_WIN, n_exo=1, pl=24, d=64, heads=4, layers=2, dff=128, p=.1, local_window=3, stride=7, ma=25):
            super().__init__()
            self.T, self.pl, self.P, self.ma = T, pl, T // pl, ma
            self.trend = nn.Linear(T, T)
            self.embed = nn.Linear((2 + n_exo) * pl, d)
            self.pos = nn.Parameter(torch.randn(1, self.P, d) * .02)
            self.layers = nn.ModuleList([ExLayer(d, heads, dff, p) for _ in range(layers)])
            self.head = nn.Linear(d, pl)
            i = torch.arange(self.P)
            dist = (i[:, None] - i[None, :]).abs()
            self.register_buffer("base", (dist <= local_window // 2) | (dist % stride == 0))

        def sparse_mask(self, ext):                                    # ext: (B, P) bool
            normal = ~ext
            allowed = (self.base & normal[:, :, None] & normal[:, None, :]) | (ext[:, :, None] & ext[:, None, :])
            allowed = allowed | torch.eye(self.P, dtype=torch.bool, device=ext.device)
            return ~allowed

        def forward(self, x, m, exo, ext):
            B = x.shape[0]
            xf = (x * m).unsqueeze(1)
            pad = self.ma // 2
            tr = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(xf, (pad, pad), mode="replicate"), self.ma, 1).squeeze(1)
            seas = x * m - tr
            z = torch.cat([seas.unsqueeze(-1), m.unsqueeze(-1), exo], -1).reshape(B, self.P, -1)
            h = self.embed(z) + self.pos
            blocked = self.sparse_mask(ext)
            for lay in self.layers:
                h = lay(h, blocked)
            return self.trend(tr) + self.head(h).reshape(B, self.T)

    # ---------------------------------------------------------------- GRIN (Cini et al., ICLR 2022)
    class DiffConv(nn.Module):
        """Diffusion convolution: [x, P x, ..., P^K x] -> linear. The 3-station adjacency is symmetric, so the forward and
        backward transition matrices are equal and one support is used. include_self=False drops the x term."""
        def __init__(self, c_in, c_out, P, order, include_self=True):
            super().__init__()
            self.order, self.include_self = order, include_self
            self.register_buffer("P", P)
            self.lin = nn.Linear(c_in * (order + int(include_self)), c_out)

        def forward(self, x):                                          # x: (B, N, C)
            out, z = ([x] if self.include_self else []), x
            for _ in range(self.order):
                z = torch.einsum("nm,bmc->bnc", self.P, z)
                out.append(z)
            return self.lin(torch.cat(out, -1))

    class MPGRUCell(nn.Module):                                        # eqs. 3-6, gates by message passing
        def __init__(self, c_in, hid, P, order=2):
            super().__init__()
            self.ru = DiffConv(c_in + hid, 2 * hid, P, order)
            self.c = DiffConv(c_in + hid, hid, P, order)

        def forward(self, x, h):
            r, u = torch.sigmoid(self.ru(torch.cat([x, h], -1))).chunk(2, -1)
            c = torch.tanh(self.c(torch.cat([x, r * h], -1)))
            return u * h + (1 - u) * c

    class GRIL(nn.Module):
        """One direction: spatio-temporal encoder (MPGRU) + spatial decoder (eqs. 7-10)."""
        def __init__(self, n_cov, hid, P):
            super().__init__()
            c_in = 2 + n_cov                                           # value, mask, weather + calendar
            self.hid = hid
            self.cell = MPGRUCell(c_in, hid, P, order=2)
            self.first = nn.Linear(hid, 1)                             # eq. 7, first-stage imputation
            self.dec_in = nn.Linear(c_in, hid)
            self.dec_conv = DiffConv(2 * hid, hid, P, order=1, include_self=False)   # messages from the other stations only
            self.dec_out = nn.Sequential(nn.Linear(2 * hid, hid), nn.PReLU())
            self.second = nn.Linear(2 * hid, 1)                        # eq. 10, second-stage imputation

        def forward(self, x, m, u):                                    # x, m: (B, T, N, 1); u: (B, T, N, C)
            B, T, N, _ = x.shape
            h = x.new_zeros(B, N, self.hid)
            y1s, y2s, reps = [], [], []
            for t in range(T):
                xt, mt, ut = x[:, t], m[:, t], u[:, t]
                y1 = self.first(h)
                x1 = torch.where(mt > 0, xt, y1)                       # eq. 8, filler
                z = self.dec_in(torch.cat([x1, mt, ut], -1))
                s = self.dec_out(torch.cat([self.dec_conv(torch.cat([z, h], -1)), h], -1))
                y2 = self.second(torch.cat([s, h], -1))
                x2 = torch.where(mt > 0, xt, y2)
                reps.append(torch.cat([s, h], -1))                     # s_t || h_{t-1}, used by the final MLP (eq. 11)
                h = self.cell(torch.cat([x2, mt, ut], -1), h)
                y1s.append(y1); y2s.append(y2)
            st = lambda a: torch.stack(a, 1)
            return st(y1s), st(y2s), st(reps)

    class GRINImputer(nn.Module):
        """Bidirectional GRIN: forward and backward GRIL modules, final MLP on both representations (eq. 11).
        Nodes = the target station and its two neighbours; each node gets the weather + calendar inputs."""
        def __init__(self, n_cov, P, hid=64, ff=64):
            super().__init__()
            self.fwd, self.bwd = GRIL(n_cov, hid, P), GRIL(n_cov, hid, P)
            self.mlp = nn.Sequential(nn.Linear(4 * hid, ff), nn.ReLU(), nn.Linear(ff, 1))

        def forward(self, x, m, cov):                                  # x, m: (B, T, 3); cov: (B, T, C)
            x, m = x.unsqueeze(-1), m.unsqueeze(-1)
            u = cov.unsqueeze(2).expand(-1, -1, x.shape[2], -1)
            f1, f2, fr = self.fwd(x, m, u)
            fl = lambda a: a.flip(1)
            b1, b2, br = (fl(a) for a in self.bwd(fl(x), fl(m), fl(u)))
            y = self.mlp(torch.cat([fr, br], -1))
            return [a.squeeze(-1) for a in (y, f1, f2, b1, b2)]       # each (B, T, 3); y = final imputation

    if name == "timexer":
        return TimeXerImputer()
    if name == "exformer":
        return ExformerImputer(n_exo=(n_features - 1) + 2)
    P = adj / adj.sum(1, keepdims=True)                                # row-normalised transition matrix
    return GRINImputer(n_cov, torch.as_tensor(P, dtype=torch.float32))


def _forward(name, model, W, device, ext_thr, pl=24):
    """W: (B, T, F) standardised with NaN for missing / hidden values. Returns a list of outputs: TimeXer / Exformer
    [(B, T) target]; GRIN [(B, T, 3)] x 5 (final, forward 1st / 2nd stage, backward 1st / 2nd stage)."""
    torch, _ = _torch()
    f = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
    obs = ~np.isnan(W[..., :N_PM])
    x, m, cov = np.where(obs, W[..., :N_PM], 0.0), obs.astype("float32"), np.nan_to_num(W[..., N_PM:])
    if name == "timexer":
        return [model(f(x), f(m), f(cov))]
    if name == "grin":
        return model(f(x), f(m), f(cov))
    exo = np.concatenate([x[..., 1:], cov, m[..., 1:]], -1)            # neighbours, weather + calendar, neighbour masks
    B, T = x.shape[:2]
    ext = (np.where(obs[..., 0], x[..., 0], -np.inf).reshape(B, T // pl, pl) > ext_thr).any(-1)
    return [model(f(x[..., 0]), f(m[..., 0]), f(exo), torch.as_tensor(ext, device=device))]


def _target(name, out):
    return out[0][..., 0] if name == "grin" else out[0]


def train_torch(name, A, train_mask, val_W, val_true, val_hide, seed, quick, device, ext_thr=None, adj=None, log=print,
                mask="random"):
    """Same training settings as BRITS / SAITS (see the note above). val_hide: (B, T) validation-gap hours of the target.
    mask: "random" (default, 20 % random hours) or "block" (the same plus one target-station gap per window)."""
    torch, _ = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    starts = train_window_starts(train_mask)
    W_train = np.stack([A[s:s + T_WIN] for s in starts[::48 if quick else 12]]).astype("float32")
    if quick:
        W_train = W_train[:64]
    model = build_torch_model(name, A.shape[1], adj).to(device)
    log(f"training {name} on {len(W_train)} windows x {T_WIN} h x {A.shape[1]} features, "
        f"{sum(p.numel() for p in model.parameters()):,} parameters")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    epochs, patience, bs = (2, 2, 32) if quick else (200, 15, 32)
    best, best_state, wait = np.inf, None, 0
    LAST_EPOCHS[0] = 0
    for ep in range(epochs):
        LAST_EPOCHS[0] = ep + 1
        model.train()
        losses = []
        order = rng.permutation(len(W_train))
        for i in range(0, len(W_train), bs):
            W = W_train[order[i:i + bs]].copy()
            obs = ~np.isnan(W[..., :N_PM])
            hide = (rng.random(obs.shape) < MIT_RATE) & obs                    # MIT: hide 20 % of observed PM2.5
            if mask == "block":                                                # + one gap per window, target station only
                for j in range(len(W)):
                    L = int(rng.choice(BLOCK_LENGTHS))
                    s = int(rng.integers(0, T_WIN - L + 1))
                    hide[j, s:s + L, 0] = obs[j, s:s + L, 0]
            keep = obs & ~hide
            Win = W.copy()
            Win[..., :N_PM][hide] = np.nan
            outs = _forward(name, model, Win, device, ext_thr)
            y = torch.as_tensor(np.nan_to_num(W[..., :N_PM]), device=device)
            h = torch.as_tensor(hide, device=device).float()
            k = torch.as_tensor(keep, device=device).float()
            if name != "grin":                                                 # target-only output
                y, h, k = y[..., 0], h[..., 0], k[..., 0]
            mae = lambda o, w: ((o - y).abs() * w).sum() / w.sum().clamp(min=1)
            loss = sum(mae(o, h) + mae(o, k) for o in outs)                    # MIT + ORT
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([_target(name, _forward(name, model, val_W[j:j + 64], device, ext_thr)).cpu().numpy()
                                   for j in range(0, len(val_W), 64)])
        vm = float(np.mean((pred[val_hide] - val_true[..., 0][val_hide]) ** 2))
        log(f"  epoch {ep + 1:3d}  training loss {np.mean(losses):.4f}  validation MSE {vm:.4f}")
        if vm < best:
            best, wait = vm, 0
            best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                log(f"  early stop: no improvement for {patience} epochs, best validation MSE {best:.4f}")
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def torch_impute(name, model, W, device, ext_thr=None, batch=64):
    torch, _ = _torch()
    with torch.no_grad():
        return np.concatenate([_target(name, _forward(name, model, W[i:i + batch], device, ext_thr)).cpu().numpy()
                               for i in range(0, len(W), batch)])
