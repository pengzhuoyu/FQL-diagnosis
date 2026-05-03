from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np


def _call_critic(agent, observations, actions, *, training=False, rng=None):
    """Call an agent's critic while tolerating optional training/dropout args."""
    critic_fn = agent.network.select('critic')
    rng = jax.random.PRNGKey(0) if rng is None else rng

    call_attempts = (
        lambda: critic_fn(observations, actions, training=training, rngs={'dropout': rng}),
        lambda: critic_fn(observations, actions, training=training),
        lambda: critic_fn(observations, actions, rngs={'dropout': rng}),
        lambda: critic_fn(observations, actions),
    )
    last_error = None
    for attempt in call_attempts:
        try:
            return attempt()
        except TypeError as error:
            last_error = error
    raise last_error


def _standardize_qs(qs):
    """Ensure Q-values have shape [num_heads, batch_size]."""
    if qs.ndim == 0:
        return qs.reshape(1, 1)
    if qs.ndim == 1:
        return qs[None, :]
    return qs


def _get_qs(agent, observations, actions, *, training=False, rng=None):
    """Return critic outputs for all heads as a NumPy array."""
    qs = _call_critic(agent, observations, actions, training=training, rng=rng)
    qs = _standardize_qs(qs)
    return np.asarray(qs)


def _get_qs_jax(agent, observations, actions, *, training=False, rng=None):
    """Return critic outputs for all heads as a JAX array."""
    qs = _call_critic(agent, observations, actions, training=training, rng=rng)
    return _standardize_qs(qs)


def setup_diag_buffer(dataset, env, n=1000, seed=42):
    """Sample a fixed diagnostic set of (s, a) pairs from the offline dataset."""
    rng = np.random.RandomState(seed)
    dataset_size = getattr(dataset, 'size', len(dataset['actions']))
    idxs = rng.randint(0, dataset_size, size=n)

    original_p_aug = getattr(dataset, 'p_aug', None)
    if hasattr(dataset, 'p_aug'):
        dataset.p_aug = None
    batch = dataset.sample(len(idxs), idxs=idxs) if hasattr(dataset, 'sample') else {k: v[idxs] for k, v in dataset.items()}
    if hasattr(dataset, 'p_aug'):
        dataset.p_aug = original_p_aug

    actions = np.asarray(batch['actions'])
    random_actions = np.stack([env.action_space.sample() for _ in range(len(idxs))]).astype(actions.dtype, copy=False)
    return {
        'obs': jax.tree_util.tree_map(jnp.asarray, batch['observations']),
        'act_expert': jnp.asarray(actions),
        'act_random': jnp.asarray(random_actions),
    }


def _pairwise_stats(qs):
    """Compute mean pairwise disagreement and correlation across critic heads."""
    num_qs = qs.shape[0]
    if num_qs < 2:
        return 0.0, 1.0, 1.0, 1.0, 0.0

    diffs = []
    corrs = []
    for i, j in combinations(range(num_qs), 2):
        diffs.append(float(np.mean(np.abs(qs[i] - qs[j]))))
        corr = np.corrcoef(qs[i], qs[j])[0, 1]
        corrs.append(1.0 if np.isnan(corr) else float(corr))

    return (
        float(np.mean(diffs)),
        float(np.mean(corrs)),
        float(np.max(corrs)),
        float(np.min(corrs)),
        float(np.std(diffs)) if len(diffs) > 1 else 0.0,
    )


def _compute_head_var(qs):
    """Mean over samples of Var_i[Qi(s,a)]."""
    return float(np.mean(np.var(qs, axis=0)))


def _compute_head_grad_metrics(agent, observations, actions):
    """Compute gradient-variance metrics across critic heads."""

    def q_head_sums(action_batch, observation_batch):
        qs = _get_qs_jax(agent, observation_batch, action_batch)
        return qs.sum(axis=1)

    grads = jax.jacrev(q_head_sums, argnums=0)(actions, observations)
    grads = _standardize_qs(grads)

    grad_mean = grads.mean(axis=0, keepdims=True)
    grad_var = jnp.sum((grads - grad_mean) ** 2, axis=-1).mean()
    single_head_grad_sharpness = jnp.sum(grads**2, axis=-1).mean()
    ensemble_grad_sharpness = jnp.sum(jnp.squeeze(grad_mean, axis=0) ** 2, axis=-1).mean()

    return {
        'grad_var': float(grad_var),
        'single_head_grad_sharpness': float(single_head_grad_sharpness),
        'ensemble_grad_sharpness': float(ensemble_grad_sharpness),
        'grad_smooth_gain': float(single_head_grad_sharpness - ensemble_grad_sharpness),
        'grad_smooth_ratio': float(single_head_grad_sharpness / jnp.maximum(ensemble_grad_sharpness, 1e-12)),
    }


def _compute_rank(agent, observations, actions):
    """Compute effective rank and condition number of a critic Jacobian sketch."""
    if observations.ndim != 2 or actions.ndim != 2:
        return -1.0, -1.0

    input_dim = observations.shape[-1]

    def q_head0(sa):
        obs = sa[:input_dim][None]
        act = sa[input_dim:][None]
        qs = _get_qs_jax(agent, obs, act)
        return qs[0, 0]

    n_rank = min(200, observations.shape[0])
    sa = jnp.concatenate([observations[:n_rank], actions[:n_rank]], axis=-1)
    jacobians = np.asarray(jax.vmap(jax.grad(q_head0))(sa))
    singular_values = np.linalg.svd(jacobians, compute_uv=False)
    singular_values = np.maximum(singular_values, 1e-10)
    normalized = singular_values / singular_values.sum()
    eff_rank = float(np.exp(-np.sum(normalized * np.log(normalized))))
    cond_number = float(singular_values[0] / singular_values[min(len(singular_values) - 1, 49)])
    return eff_rank, cond_number


def _compute_smoothing_metrics(agent, observations, actions, *, n_perturb=100, sigma=0.05, seed=42):
    """Single-head versus ensemble action-space sharpness under shared perturbations."""
    key = jax.random.PRNGKey(seed)
    perturbations = jax.random.normal(key, (n_perturb,) + actions.shape) * sigma
    perturbed_actions = actions[None] + perturbations

    def one_batch(action_batch):
        return _get_qs_jax(agent, observations, action_batch)

    q_perturb = jax.vmap(one_batch)(perturbed_actions)
    per_head_var = jnp.var(q_perturb, axis=0)
    sharpness_single = float(per_head_var.mean())

    q_ensemble = q_perturb.mean(axis=1)
    sharpness_ensemble = float(jnp.var(q_ensemble, axis=0).mean())
    return (
        sharpness_single,
        sharpness_ensemble,
        sharpness_single - sharpness_ensemble,
        sharpness_single / max(sharpness_ensemble, 1e-12),
    )


def _compute_grad_metrics(agent, observations, actions, *, n_perturb=50, sigma=0.05, seed=42):
    """Compute ensemble-gradient norm and local variation in action space."""

    def q_mean_sum(action_batch, observation_batch):
        qs = _get_qs_jax(agent, observation_batch, action_batch)
        return qs.mean(axis=0).sum()

    grad_fn = jax.grad(q_mean_sum, argnums=0)
    grad_actions = grad_fn(actions, observations)
    grad_norm = float(jnp.linalg.norm(grad_actions, axis=-1).mean())

    key = jax.random.PRNGKey(seed)
    perturbations = jax.random.normal(key, (n_perturb,) + actions.shape) * sigma

    def one_perturb(eps):
        perturbed_grad = grad_fn(actions + eps, observations)
        return jnp.linalg.norm(perturbed_grad - grad_actions, axis=-1)

    grad_diffs = jax.vmap(one_perturb)(perturbations)
    grad_variation = float(np.asarray(grad_diffs).mean())
    return grad_norm, grad_variation


def _compute_mask_var(agent, observations, actions, *, n_samples=10, seed=123):
    """Variance of the ensemble-mean Q across dropout samples when supported."""
    keys = jax.random.split(jax.random.PRNGKey(seed), n_samples)

    def one_sample(key):
        qs = _get_qs_jax(agent, observations, actions, training=True, rng=key)
        return qs.mean(axis=0)

    q_samples = jax.vmap(one_sample)(keys)
    return float(np.asarray(q_samples).var(axis=0).mean())


def compute_diagnostic_metrics(
    agent,
    diag_buffer,
    *,
    step,
    n_perturb=100,
    sigma=0.05,
    rank_interval=50000,
    dropout_samples=10,
):
    """Compute a bundle of critic diagnostics on a fixed batch."""
    observations = diag_buffer['obs']
    expert_actions = diag_buffer['act_expert']
    random_actions = diag_buffer['act_random']

    qs_expert = _get_qs(agent, observations, expert_actions)
    num_qs = qs_expert.shape[0]
    mean_diff, mean_corr, max_corr, min_corr, std_diff = _pairwise_stats(qs_expert)
    head_means = [float(np.mean(qs_expert[k])) for k in range(num_qs)]
    q_mean_expert = float(np.mean(qs_expert))
    head_var = _compute_head_var(qs_expert)

    qs_random = _get_qs(agent, observations, random_actions)
    q_mean_random = float(np.mean(qs_random))
    overestimation = q_mean_random - q_mean_expert

    try:
        sharpness_single, roughness, smooth_gain, smooth_ratio = _compute_smoothing_metrics(
            agent,
            observations,
            expert_actions,
            n_perturb=n_perturb,
            sigma=sigma,
        )
    except Exception:
        sharpness_single, roughness, smooth_gain, smooth_ratio = (-1.0, -1.0, -1.0, -1.0)

    try:
        grad_norm, grad_variation = _compute_grad_metrics(
            agent,
            observations,
            expert_actions,
            n_perturb=max(1, n_perturb // 2),
            sigma=sigma,
        )
    except Exception:
        grad_norm, grad_variation = -1.0, -1.0

    try:
        head_grad_metrics = _compute_head_grad_metrics(agent, observations, expert_actions)
    except Exception:
        head_grad_metrics = {
            'grad_var': -1.0,
            'single_head_grad_sharpness': -1.0,
            'ensemble_grad_sharpness': -1.0,
            'grad_smooth_gain': -1.0,
            'grad_smooth_ratio': -1.0,
        }

    try:
        mask_var = _compute_mask_var(
            agent,
            observations,
            expert_actions,
            n_samples=dropout_samples,
        )
    except Exception:
        mask_var = -1.0

    eff_rank = -1.0
    cond_number = -1.0
    if rank_interval > 0 and step % rank_interval == 0:
        try:
            eff_rank, cond_number = _compute_rank(agent, observations, expert_actions)
        except Exception:
            pass

    diagnostics = {
        'num_qs': num_qs,
        'mean_pairwise_diff': mean_diff,
        'mean_pairwise_corr': mean_corr,
        'max_pairwise_corr': max_corr,
        'min_pairwise_corr': min_corr,
        'std_pairwise_diff': std_diff,
        'q_mean_expert': q_mean_expert,
        'q_mean_random': q_mean_random,
        'overestimation': overestimation,
        'head_var': head_var,
        'roughness': roughness,
        'sharpness_single': sharpness_single,
        'sharpness_ens': roughness,
        'smooth_gain': smooth_gain,
        'smooth_ratio': smooth_ratio,
        'grad_norm': grad_norm,
        'grad_variation': grad_variation,
        'mask_var': mask_var,
        'eff_rank': eff_rank,
        'cond_number': cond_number,
        'q_max': float(np.max(qs_expert)),
        'q_min': float(np.min(qs_expert)),
        'q_ensemble_std': float(np.mean(np.std(qs_expert, axis=0))),
    }
    diagnostics.update(head_grad_metrics)
    for idx, head_mean in enumerate(head_means[:10]):
        diagnostics[f'q_head_{idx}'] = head_mean
    return diagnostics


def format_diagnostic_summary(step, diagnostics):
    """Format a short human-readable diagnostic summary."""
    return (
        f'[DIAG {step:>7}] nq={diagnostics["num_qs"]} '
        f'pw_diff={diagnostics["mean_pairwise_diff"]:.3f} '
        f'pw_corr={diagnostics["mean_pairwise_corr"]:.4f} '
        f'Qexp={diagnostics["q_mean_expert"]:.2f} '
        f'Qrnd={diagnostics["q_mean_random"]:.2f} '
        f'overest={diagnostics["overestimation"]:.2f} '
        f'rough={diagnostics["roughness"]:.4f} '
        f'head_var={diagnostics["head_var"]:.4f} '
        f'grad_var={diagnostics["grad_var"]:.4f} '
        f'|gradQ|={diagnostics["grad_norm"]:.4f} '
        f'dgradQ={diagnostics["grad_variation"]:.4f} '
        f'mask_var={diagnostics["mask_var"]:.4f}'
    )
