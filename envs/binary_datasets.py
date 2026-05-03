import os

import numpy as np

from utils.datasets import Dataset

AWAC_DATA_DIR = '~/.datasets/awac-data'


def _process_expert_dataset(expert_dataset):
    observations = []
    next_observations = []
    actions = []
    rewards = []
    terminals = []

    for traj in expert_dataset:
        observations.append(np.vstack([step['state_observation'] for step in traj['observations']]))
        next_observations.append(np.vstack([step['state_observation'] for step in traj['next_observations']]))
        actions.append(np.vstack([step for step in traj['actions']]))
        rewards.append(traj['rewards'][:-1])
        terminals.append(traj['terminals'])

    return {
        'observations': np.concatenate(observations, dtype=np.float32),
        'next_observations': np.concatenate(next_observations, dtype=np.float32),
        'actions': np.concatenate(actions, dtype=np.float32),
        'rewards': np.concatenate(rewards, dtype=np.float32),
        'terminals': np.concatenate(terminals, dtype=np.float32),
    }


def _process_bc_dataset(bc_dataset):
    merged = {key: [] for key in bc_dataset[0] if 'info' not in key}
    for traj in bc_dataset:
        for key in merged:
            merged[key].append(traj[key])
    return {key: np.concatenate(values, dtype=np.float32).squeeze() for key, values in merged.items()}


def get_dataset(env_name, include_bc_data=True, clip_to_eps=True, eps=1e-5, data_dir=AWAC_DATA_DIR):
    """Load the binary Adroit dataset used by RLPD/AWAC-style runs."""
    env_prefix = env_name.split('-')[0]
    data_dir = os.path.expanduser(data_dir)

    expert_path = os.path.join(data_dir, f'{env_prefix}2_sparse.npy')
    if not os.path.exists(expert_path):
        raise FileNotFoundError(
            f'Binary Adroit dataset not found at {expert_path}. '
            'Download the AWAC datasets into ~/.datasets/awac-data or pass a custom data_dir.'
        )

    expert_dataset = np.load(expert_path, allow_pickle=True)
    dataset_split = int(0.9 * len(expert_dataset))
    dataset_dict = _process_expert_dataset(expert_dataset[:dataset_split])

    if include_bc_data:
        bc_path = os.path.join(data_dir, f'{env_prefix}_bc_sparse4.npy')
        if not os.path.exists(bc_path):
            raise FileNotFoundError(
                f'Binary BC dataset not found at {bc_path}. '
                'The binary setup expects both the expert and BC sparse datasets.'
            )
        bc_dataset = np.load(bc_path, allow_pickle=True)
        bc_dataset = bc_dataset[: int(0.9 * len(bc_dataset))]
        bc_dataset = _process_bc_dataset(bc_dataset)
        dataset_dict = {key: np.concatenate([dataset_dict[key], bc_dataset[key]]) for key in dataset_dict}

    if clip_to_eps:
        limit = 1 - eps
        dataset_dict['actions'] = np.clip(dataset_dict['actions'], -limit, limit)

    original_terminals = dataset_dict['terminals'].astype(np.float32)
    episode_terminals = np.zeros_like(original_terminals, dtype=bool)
    for idx in range(len(episode_terminals) - 1):
        transition_break = (
            np.linalg.norm(dataset_dict['observations'][idx + 1] - dataset_dict['next_observations'][idx]) > 1e-6
        )
        episode_terminals[idx] = transition_break or original_terminals[idx] == 1.0
    episode_terminals[-1] = True

    dataset_dict['masks'] = np.ones_like(original_terminals, dtype=np.float32)
    dataset_dict['terminals'] = episode_terminals.astype(np.float32)

    for key, value in dataset_dict.items():
        dataset_dict[key] = value.astype(np.float32)

    return Dataset.create(**dataset_dict)
