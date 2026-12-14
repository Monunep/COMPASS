import copy
import json
import logging
import math
import os
import random
import re
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class TransformerEncoder:
    def __init__(self,
                 model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 device: str = 'cpu'):
        self._available = False
        self._cache: Dict[str, np.ndarray] = {}

        try:
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.eval()
            self.model.to(device)
            self.dim = self.model.config.hidden_size
            self.device = device
            self._available = True
            logging.info(
                f"TransformerEncoder loaded: {model_name} (dim={self.dim})"
            )
        except Exception as e:
            logging.warning(
                f"Failed to load transformer '{model_name}': {e}. "
                f"Falling back to FeatureHashEncoder."
            )
            self._fallback = FeatureHashEncoder(dim=384)
            self.dim = 384

    def _mean_pool(self, model_output, attention_mask) -> torch.Tensor:
        token_embs = model_output.last_hidden_state
        mask_exp = attention_mask.unsqueeze(-1).expand(token_embs.size()).float()
        summed = torch.sum(token_embs * mask_exp, dim=1)
        counts = torch.clamp(mask_exp.sum(dim=1), min=1e-9)
        return summed / counts

    def encode(self, text: str) -> np.ndarray:

        if text in self._cache:
            return self._cache[text]

        if not self._available:
            vec = self._fallback.encode(text)
            if len(vec) < self.dim:
                vec = np.pad(vec, (0, self.dim - len(vec)))
            elif len(vec) > self.dim:
                vec = vec[:self.dim]
            self._cache[text] = vec
            return vec

        encoded = self.tokenizer(
            text, padding=True, truncation=True,
            max_length=512, return_tensors='pt'
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)

        embedding = self._mean_pool(outputs, encoded['attention_mask'])
        vec = embedding.squeeze(0).cpu().numpy().astype(np.float32)

        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec /= norm

        self._cache[text] = vec
        return vec

    def encode_batch(self, texts: List[str]) -> np.ndarray:

        uncached = [(i, t) for i, t in enumerate(texts) if t not in self._cache]

        if uncached and self._available:
            indices, batch_texts = zip(*uncached)
            encoded = self.tokenizer(
                list(batch_texts), padding=True, truncation=True,
                max_length=512, return_tensors='pt'
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                outputs = self.model(**encoded)

            embeddings = self._mean_pool(
                outputs, encoded['attention_mask']
            ).cpu().numpy().astype(np.float32)

            for idx, emb in zip(indices, embeddings):
                n = np.linalg.norm(emb)
                if n > 1e-8:
                    emb /= n
                self._cache[texts[idx]] = emb
        elif uncached:
            for _, t in uncached:
                self.encode(t)

        return np.stack([self._cache[t] for t in texts])

    def clear_cache(self):
        self._cache.clear()

class FeatureHashEncoder:
    def __init__(self, dim: int = 384):
        self.dim = dim

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r'\b[a-zA-Z][a-zA-Z0-9]*\b', text.lower())

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = self._tokenize(text)
        for tok in tokens:
            h1 = hash(tok) % self.dim
            h2 = hash(tok + "_sign")
            sign = 1.0 if h2 % 2 == 0 else -1.0
            vec[h1] += sign
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec /= norm
        return vec

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        return np.stack([self.encode(t) for t in texts])

class ReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.buffer: deque = deque(maxlen=capacity)
        self.prioritized = False

    def push(self,
             problem_features: np.ndarray,
             node_id: int,
             reward: float,
             children_ids: List[int],
             done: bool):
        self.buffer.append((
            problem_features.copy(),
            node_id,
            reward,
            list(children_ids),
            done
        ))

    def sample(self, batch_size: int):

        k = min(batch_size, len(self.buffer))
        batch = random.sample(list(self.buffer), k)
        weights = np.ones(k, dtype=np.float32)
        indices = np.array([], dtype=np.int64) 
        return batch, indices, weights

    def update_priorities(self, indices, td_errors):
        """No-op for uniform buffer."""
        pass

    def __len__(self) -> int:
        return len(self.buffer)


    def save(self, path: str):
        data = []
        for pf, nid, r, cids, done in self.buffer:
            data.append({
                "pf": pf.tolist(), "nid": nid, "r": r,
                "cids": cids, "done": done,
            })
        with open(path, 'w') as f:
            json.dump({"prioritized": False, "data": data}, f)

    def load(self, path: str, expected_dim: Optional[int] = None):
        if not os.path.exists(path):
            return
        with open(path, 'r') as f:
            raw = json.load(f)

        data = raw.get("data", raw) if isinstance(raw, dict) else raw
        if not data:
            return

        if expected_dim is not None and data[0].get("pf"):
            stored_dim = len(data[0]["pf"])
            if stored_dim != expected_dim:
                logging.warning(
                    f"Replay buffer dim mismatch: stored={stored_dim}, "
                    f"expected={expected_dim}. Starting with empty buffer."
                )
                return
        for entry in data:
            self.buffer.append((
                np.array(entry["pf"], dtype=np.float32),
                entry["nid"],
                entry["r"],
                entry["cids"],
                entry["done"],
            ))
        logging.info(
            f"Replay buffer loaded: {len(self.buffer)} transitions from {path}"
        )

class PrioritizedReplayBuffer:
    def __init__(self,
                 capacity: int = 50_000,
                 alpha: float = 0.6,
                 beta_start: float = 0.4,
                 beta_end: float = 1.0,
                 beta_steps: int = 13_600,
                 epsilon: float = 1e-6):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_steps = max(1, beta_steps)
        self.epsilon = epsilon
        self.prioritized = True

        # Circular buffer storage
        self.buffer: List[Optional[Tuple]] = [None] * capacity
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.position = 0
        self.size = 0

        self.sample_calls = 0
        self.max_priority = 1.0

    def push(self,
             problem_features: np.ndarray,
             node_id: int,
             reward: float,
             children_ids: List[int],
             done: bool):
        self.buffer[self.position] = (
            problem_features.copy(),
            node_id,
            reward,
            list(children_ids),
            done,
        )

        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _current_beta(self) -> float:
        frac = min(1.0, self.sample_calls / self.beta_steps)
        return self.beta_start + frac * (self.beta_end - self.beta_start)

    def sample(self, batch_size: int):
        if self.size == 0:
            return [], np.array([], dtype=np.int64), np.array([], dtype=np.float32)

        k = min(batch_size, self.size)

        prio_slice = self.priorities[:self.size]
        probs = prio_slice ** self.alpha
        total = probs.sum()
        if total <= 0:
            probs = np.ones_like(probs) / self.size
        else:
            probs = probs / total

        indices = np.random.choice(self.size, k, replace=False, p=probs)

        beta = self._current_beta()
        weights = (self.size * probs[indices]) ** (-beta)
        weights = weights / weights.max()
        weights = weights.astype(np.float32)

        batch = [self.buffer[i] for i in indices]

        self.sample_calls += 1
        return batch, indices, weights

    def update_priorities(self, indices, td_errors):
        if len(indices) == 0:
            return
        new_pri = np.abs(np.asarray(td_errors, dtype=np.float64)) + self.epsilon
        for idx, p in zip(indices, new_pri):
            self.priorities[idx] = p
        if new_pri.size > 0:
            self.max_priority = max(self.max_priority, float(new_pri.max()))

    def __len__(self) -> int:
        return self.size

    # Persistence

    def save(self, path: str):
        data = []
        for i in range(self.size):
            entry = self.buffer[i]
            if entry is None:
                continue
            pf, nid, r, cids, done = entry
            data.append({
                "pf": pf.tolist(), "nid": nid, "r": r,
                "cids": cids, "done": done,
                "priority": float(self.priorities[i]),
            })
        meta = {
            "prioritized": True,
            "alpha": self.alpha,
            "beta_start": self.beta_start,
            "beta_end": self.beta_end,
            "beta_steps": self.beta_steps,
            "sample_calls": self.sample_calls,
            "max_priority": self.max_priority,
            "data": data,
        }
        with open(path, 'w') as f:
            json.dump(meta, f)

    def load(self, path: str, expected_dim: Optional[int] = None):
        if not os.path.exists(path):
            return
        with open(path, 'r') as f:
            raw = json.load(f)
        if not isinstance(raw, dict) or "data" not in raw:
            logging.warning(
                f"PER buffer at {path} is in legacy format; "
                f"starting fresh (priorities will rebuild)."
            )
            return
        data = raw.get("data", [])
        if not data:
            return
        if expected_dim is not None and data[0].get("pf"):
            stored_dim = len(data[0]["pf"])
            if stored_dim != expected_dim:
                logging.warning(
                    f"Replay buffer dim mismatch: stored={stored_dim}, "
                    f"expected={expected_dim}. Starting with empty buffer."
                )
                return
        # Restore meta if present
        self.sample_calls = int(raw.get("sample_calls", 0))
        self.max_priority = float(raw.get("max_priority", 1.0))
        for entry in data:
            self.buffer[self.position] = (
                np.array(entry["pf"], dtype=np.float32),
                entry["nid"],
                entry["r"],
                entry["cids"],
                entry["done"],
            )
            self.priorities[self.position] = float(entry.get("priority", self.max_priority))
            self.position = (self.position + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
        logging.info(
            f"PER buffer loaded: {self.size} transitions, "
            f"sample_calls={self.sample_calls}, "
            f"max_priority={self.max_priority:.4f}"
        )

class DQNetwork(nn.Module):
    def __init__(self,
                 problem_dim: int = 384,
                 node_input_dim: int = 384,
                 node_embed_dim: int = 64,
                 hidden_dim: int = 256):
        super().__init__()
        self.problem_dim = problem_dim
        self.node_input_dim = node_input_dim

        self.node_projection = nn.Sequential(
            nn.Linear(node_input_dim, node_embed_dim),
            nn.ReLU(),
        )

        self.net = nn.Sequential(
            nn.Linear(problem_dim + node_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self,
                problem_features: torch.Tensor,
                node_features: torch.Tensor) -> torch.Tensor:
        node_emb = self.node_projection(node_features)
        x = torch.cat([problem_features, node_emb], dim=-1)
        return self.net(x)

# DQN Agent

class DQNAgent:
    def __init__(self,
                 problem_dim: int = 384,
                 node_embed_dim: int = 64,
                 max_nodes: int = 500,
                 hidden_dim: int = 256,
                 lr: float = 3e-4,
                 gamma: float = 0.95,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.9995,
                 target_update_freq: int = 20,
                 batch_size: int = 32,
                 buffer_capacity: int = 50_000,
                 checkpoint_dir: str = 'dqn_checkpoints',
                 transformer_model: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 llm_prior_lambda: float = 0.3,
                 use_prioritized_replay: bool = True,
                 per_alpha: float = 0.6,
                 per_beta_start: float = 0.4,
                 per_beta_end: float = 1.0,
                 per_beta_steps: int = 13_600,
                 per_epsilon: float = 1e-6):

        self.encoder = TransformerEncoder(model_name=transformer_model)
        actual_dim = self.encoder.dim   

        # Hyper-parameters
        self.problem_dim = actual_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.batch_size = batch_size
        self.checkpoint_dir = checkpoint_dir
        self.train_steps = 0
        self.llm_prior_lambda = llm_prior_lambda

        self._node_embeddings: Dict[int, np.ndarray] = {}
        self._default_node_emb = np.zeros(actual_dim, dtype=np.float32)

        self.q_net = DQNetwork(
            actual_dim, actual_dim, node_embed_dim, hidden_dim
        )
        self.target_net = DQNetwork(
            actual_dim, actual_dim, node_embed_dim, hidden_dim
        )
        self._sync_target()
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

        if use_prioritized_replay:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=buffer_capacity,
                alpha=per_alpha,
                beta_start=per_beta_start,
                beta_end=per_beta_end,
                beta_steps=per_beta_steps,
                epsilon=per_epsilon,
            )
            logging.info(
                f"Using PrioritizedReplayBuffer "
                f"(alpha={per_alpha}, beta {per_beta_start}->{per_beta_end} "
                f"over {per_beta_steps} samples)"
            )
        else:
            self.replay_buffer = ReplayBuffer(buffer_capacity)
            logging.info("Using uniform ReplayBuffer")

        os.makedirs(checkpoint_dir, exist_ok=True)


    def _sync_target(self):
        """Hard copy:  theta^- <- theta"""
        self.target_net.load_state_dict(self.q_net.state_dict())

    def register_templates(self, template_dict: Dict[int, dict]):
        for node_id, template in template_dict.items():
            self._register_single_node(node_id, template)
        logging.info(
            f"Registered {len(self._node_embeddings)} semantic node embeddings"
        )

    def register_node(self, node_id: int, template: dict):

        self._register_single_node(node_id, template)

    def _register_single_node(self, node_id: int, template: dict):
        p_type = template.get("problem_type", "unknown")
        desc = template.get("description", "")
        text = f"{p_type}: {desc}"
        self._node_embeddings[node_id] = self.encoder.encode(text)

    def get_node_embedding(self, node_id: int) -> np.ndarray:
        """Look up cached semantic embedding for a node."""
        return self._node_embeddings.get(node_id, self._default_node_emb)

    def get_node_embeddings_batch(self, node_ids: List[int]) -> np.ndarray:
        """Look up cached semantic embeddings for multiple nodes."""
        return np.stack([self.get_node_embedding(nid) for nid in node_ids])


    def encode_problem(self, problem_text: str) -> np.ndarray:
        """phi(p) in R^d — semantic encoding of the problem text."""
        return self.encoder.encode(problem_text)


    def get_q_values(self,
                     problem_features: np.ndarray,
                     node_ids: List[int]) -> np.ndarray:
        if not node_ids:
            return np.array([])

        self.q_net.eval()
        with torch.no_grad():
            n = len(node_ids)
            pf = torch.FloatTensor(problem_features).unsqueeze(0).expand(n, -1)
            nf = torch.FloatTensor(self.get_node_embeddings_batch(node_ids))
            q = self.q_net(pf, nf).squeeze(-1)
        return q.numpy()

    def select_nodes(self,
                     problem_features: np.ndarray,
                     candidate_ids: List[int],
                     beam_width: int = 2,
                     llm_scores: Optional[Dict[int, float]] = None
                     ) -> List[int]:
        if not candidate_ids:
            return []

        k = min(beam_width, len(candidate_ids))

        if random.random() < self.epsilon:
            return random.sample(candidate_ids, k)

        q_vals = self.get_q_values(problem_features, candidate_ids)

        if llm_scores is not None:
            combined = []
            for nid, q in zip(candidate_ids, q_vals):
                p_llm = llm_scores.get(nid, 0.0)
                score = float(q) + self.llm_prior_lambda * p_llm
                combined.append((nid, score))
        else:
            combined = list(zip(candidate_ids, q_vals.tolist()))

        combined.sort(key=lambda x: -x[1])
        selected = [nid for nid, _ in combined[:k]]

        logging.debug(
            f"DQN select_nodes: candidates={candidate_ids}, "
            f"Q={dict(zip(candidate_ids, q_vals.tolist()))}, "
            f"llm_scores={llm_scores}, selected={selected}"
        )
        return selected


    def store_transition(self,
                         problem_features: np.ndarray,
                         node_id: int,
                         reward: float,
                         children_ids: List[int],
                         done: bool):

        self.replay_buffer.push(
            problem_features, node_id, reward, children_ids, done
        )

    def train_step(self) -> Optional[float]:
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch, indices, is_weights = self.replay_buffer.sample(self.batch_size)

        states = torch.FloatTensor(np.array([b[0] for b in batch]))
        node_ids = [b[1] for b in batch]
        rewards = torch.FloatTensor([b[2] for b in batch])
        dones = torch.FloatTensor([float(b[4]) for b in batch])
        weights = torch.FloatTensor(is_weights)

        node_feats = torch.FloatTensor(
            self.get_node_embeddings_batch(node_ids)
        )

        self.q_net.train()
        current_q = self.q_net(states, node_feats).squeeze(-1)

        with torch.no_grad():
            max_next_q = torch.zeros(len(batch))
            for i, (pf, _, _, children, done) in enumerate(batch):
                if not done and children:
                    pf_t = torch.FloatTensor(pf).unsqueeze(0).expand(
                        len(children), -1
                    )
                    c_feats = torch.FloatTensor(
                        self.get_node_embeddings_batch(children)
                    )
                    q_next = self.target_net(pf_t, c_feats).squeeze(-1)
                    max_next_q[i] = q_next.max()

            target_q = rewards + self.gamma * max_next_q * (1.0 - dones)

        td_errors = current_q - target_q

        elem_loss = F.smooth_l1_loss(current_q, target_q, reduction='none')
        loss = (weights * elem_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.replay_buffer.update_priorities(
            indices, td_errors.detach().cpu().numpy()
        )

        self.train_steps += 1

        if self.train_steps % self.target_update_freq == 0:
            self._sync_target()
            logging.info(f"Target network synced at step {self.train_steps}")

        self.epsilon = max(
            self.epsilon_end, self.epsilon * self.epsilon_decay
        )

        return loss.item()


    def save(self, path: Optional[str] = None):
        if path is None:
            path = os.path.join(self.checkpoint_dir, 'dqn_agent.pt')
        torch.save({
            'q_net': self.q_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'train_steps': self.train_steps,
            'problem_dim': self.problem_dim,
        }, path)

        buf_path = path.replace('.pt', '_buffer.json')
        self.replay_buffer.save(buf_path)
        logging.info(
            f"DQN agent saved -> {path}  "
            f"(epsilon={self.epsilon:.4f}, steps={self.train_steps})"
        )

    def load(self, path: Optional[str] = None) -> bool:
        if path is None:
            path = os.path.join(self.checkpoint_dir, 'dqn_agent.pt')
        if not os.path.exists(path):
            logging.info(f"No DQN checkpoint at {path} -- starting fresh.")
            return False
        try:
            ckpt = torch.load(path, map_location='cpu', weights_only=False)

            stored_dim = ckpt.get('problem_dim')
            if stored_dim is not None and stored_dim != self.problem_dim:
                logging.warning(
                    f"Checkpoint dim={stored_dim} != current dim={self.problem_dim}. "
                    f"Starting fresh (architecture changed)."
                )
                return False
            self.q_net.load_state_dict(ckpt['q_net'])
            self.target_net.load_state_dict(ckpt['target_net'])
            self.optimizer.load_state_dict(ckpt['optimizer'])
            self.epsilon = ckpt['epsilon']
            self.train_steps = ckpt['train_steps']
        except Exception as e:
            logging.warning(
                f"Failed to load checkpoint {path}: {e}. Starting fresh."
            )
            return False

        buf_path = path.replace('.pt', '_buffer.json')
        self.replay_buffer.load(buf_path, expected_dim=self.problem_dim)
        logging.info(
            f"DQN agent loaded <- {path}  "
            f"(epsilon={self.epsilon:.4f}, steps={self.train_steps}, "
            f"buffer={len(self.replay_buffer)})"
        )
        return True

    def set_eval_mode(self):

        self.epsilon = 0.0
        self.q_net.eval()
        logging.info("DQN agent -> eval mode (epsilon=0)")
