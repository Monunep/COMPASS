import json
import os
import logging

import hydra
import json_repair
import numpy as np
from omegaconf import DictConfig

from template_opt import Reasoner
from utils import Agent, extract_objective, bool_accuracy

JUDGE_PROMPT = [
    """You are an expert evaluator of optimisation problem classification.""",
    """You are evaluating whether a selected problem template is appropriate
for solving a given optimisation problem.

**Problem:**
{problem}

**Selected template type:**
{template_type}

**Template description:**
{template_description}

Rate how well this template matches the problem on a scale from 0.0 to 1.0:
- 1.0 = Perfect match — the template captures ALL key aspects (objective type,
         constraint structure, decision variables) of the problem
- 0.7 = Good match — most structural aspects align, minor mismatches
- 0.4 = Partial match — some aspects align but important differences exist
- 0.1 = Weak match — only superficial similarity
- 0.0 = Complete mismatch — wrong problem category entirely

Focus on STRUCTURAL match (objective type, constraints, variables), NOT on
whether the code would execute correctly.

Return JSON only:
```json
{{
    "template_quality": <float between 0.0 and 1.0>,
    "reasoning": "<brief explanation>"
}}
```
"""
]

def evaluate_template_quality(client, llm: str,
                              problem: str,
                              template_type: str,
                              template_description: str) -> float:
    try:
        judge = Agent(JUDGE_PROMPT[0], client, llm)
        judge.clear()

        prompt = JUDGE_PROMPT[1].format(
            problem=problem[:2000],
            template_type=template_type,
            template_description=str(template_description)[:1000],
        )

        answer = judge.generate_reply(prompt)
        res = json_repair.loads(answer)
        score = float(res.get("template_quality", 0.0))
        score = max(0.0, min(1.0, score))

        reasoning = res.get("reasoning", "")
        logging.info(
            f"LLM Judge: template_quality={score:.2f} | {reasoning[:120]}"
        )
        return score

    except Exception as e:
        logging.warning(f"LLM judge failed: {e}. Falling back to binary.")
        return 0.5   


@hydra.main(version_base=None, config_path="conf", config_name="train")
def train(cfg: DictConfig) -> None:
    task         = cfg.task_name
    api_key      = cfg.api_key
    llm          = cfg.llm
    base_url     = cfg.url
    output_dir   = cfg.outpath
    path         = cfg.path

    os.makedirs(output_dir, exist_ok=True)

    # hyper-parameters

    gamma             = cfg.get("gamma", 0.95)
    n_train_steps     = cfg.get("n_train_steps", 4)
    checkpoint_every  = cfg.get("checkpoint_every", 10)
    dqn_checkpoint_dir = cfg.get("dqn_checkpoint_dir", "dqn_checkpoints")

    dqn_config = {
        "problem_dim":        cfg.get("problem_dim", 384),
        "node_embed_dim":     cfg.get("node_embed_dim", 64),
        "max_nodes":          cfg.get("max_nodes", 500),
        "hidden_dim":         cfg.get("hidden_dim", 256),
        "lr":                 cfg.get("lr", 3e-4),
        "gamma":              gamma,
        "epsilon_start":      cfg.get("epsilon_start", 1.0),
        "epsilon_end":        cfg.get("epsilon_end", 0.05),
        "epsilon_decay":      cfg.get("epsilon_decay", 0.995),
        "target_update_freq": cfg.get("target_update_freq", 20),
        "batch_size":         cfg.get("batch_size", 64),
        "buffer_capacity":    cfg.get("buffer_capacity", 50000),
        "checkpoint_dir":     dqn_checkpoint_dir,
        "transformer_model":  cfg.get("transformer_model",
                                       "sentence-transformers/all-MiniLM-L6-v2"),
        "llm_prior_lambda":   cfg.get("llm_prior_lambda", 1.0),

        "use_prioritized_replay": cfg.get("use_prioritized_replay", True),
        "per_alpha":              cfg.get("per_alpha", 0.6),
        "per_beta_start":         cfg.get("per_beta_start", 0.4),
        "per_beta_end":           cfg.get("per_beta_end", 1.0),
        "per_beta_steps":         cfg.get("per_beta_steps", 13600),
        "per_epsilon":            cfg.get("per_epsilon", 1e-6),
    }


    save_path = os.path.join(output_dir, f"train_{task}.json")
    processed_ids: set = set()
    if os.path.exists(save_path):
        with open(save_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    processed_ids.add(entry.get("id"))
                except json.JSONDecodeError:
                    pass
        logging.info(f"Resuming -- {len(processed_ids)} episodes already processed.")

    reasoner = Reasoner(
        user_input="__placeholder__",
        api_key=api_key,
        llm=llm,
        need_check=True,
        base_url=base_url,
        template_path=cfg.template_path,
        dag_path=cfg.dag_path,
        dqn_checkpoint_dir=dqn_checkpoint_dir,
        dqn_config=dqn_config,
        max_leaves=cfg.get("max_leaves", 2),
    )

    dqn_agent = reasoner.template_matcher.dqn_agent

    num_epochs   = cfg.get("num_epochs", 1)
    eval_every   = cfg.get("eval_every", 0)
    dag_update_min = cfg.get("dag_update_min_steps", 200)
    dag_update_eps = cfg.get("dag_update_eps_threshold", 0.5)
    reward_alpha    = cfg.get("reward_blend_alpha", 0.3)

    eval_path  = os.path.join(output_dir, f"eval_{task}.json")
    retry_path = os.path.join(output_dir, f"retry_{task}.json")

    episode_id        = 0
    total_reward      = 0.0
    total_exec_reward = 0.0
    total_loss        = 0.0
    loss_count        = 0

    dataset = []
    with open(path, 'r', encoding='utf-8', errors='replace') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                dataset.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    logging.info(
        f"Loaded {len(dataset)} problems. Will train for {num_epochs} epoch(s)."
    )

    def _run_one_episode(input_text, truth, solution_step, *,
                         train_dqn: bool, eval_mode: bool):
        reasoner.update_input(input_text)
        update, father_type, son_type = reasoner.dynamic_adjustment(
            solution_step, truth,
            dag_update_min_steps=dag_update_min,
            dag_update_eps_threshold=dag_update_eps,
            eval_mode=eval_mode,
        )

        solved_value = extract_objective(reasoner.final_result or "")
        is_accurate  = bool_accuracy(solved_value, truth)
        exec_reward  = 1.0 if is_accurate else 0.0

        template_type = reasoner.problem_type or "unknown"
        template_desc = ""
        if reasoner.thought_template:
            template_desc = reasoner.thought_template.get("description", "")
        judge_reward = evaluate_template_quality(
            client=reasoner.client,
            llm=llm,
            problem=input_text,
            template_type=template_type,
            template_description=template_desc,
        )
        dqn_reward = (reward_alpha * judge_reward
                      + (1.0 - reward_alpha) * exec_reward)

        if train_dqn:
            problem_features = dqn_agent.encode_problem(input_text)
            trajectory = reasoner.template_matcher.get_trajectory()
            for step_idx, (node_id, children_ids) in enumerate(trajectory):
                is_terminal = (step_idx == len(trajectory) - 1)
                step_reward = dqn_reward if is_terminal else 0.0
                dqn_agent.store_transition(
                    problem_features=problem_features,
                    node_id=node_id,
                    reward=step_reward,
                    children_ids=children_ids,
                    done=is_terminal,
                )
            logging.info(
                f"Stored {len(trajectory)} transitions "
                f"(buffer size: {len(dqn_agent.replay_buffer)})"
            )

        return {
            "update":        update,
            "father_type":   father_type,
            "son_type":      son_type,
            "solved":        solved_value,
            "is_accurate":   is_accurate,
            "exec_reward":   exec_reward,
            "judge_reward":  judge_reward,
            "dqn_reward":    dqn_reward,
            "template_type": template_type,
        }

    from collections import deque as _deque
    retry_queue = _deque(maxlen=50)
    max_retries_per_problem = cfg.get("max_retries_per_problem", 2)
    retry_delay = cfg.get("retry_delay", 3)

    episodes_since_last_retry = 0

    def _train_one(input_text, truth, solution_step, *,
                   ep_id, epoch, is_retry=False, retry_count=0):
        nonlocal total_reward, total_exec_reward, total_loss, loss_count

        tag = f"RETRY #{retry_count}" if is_retry else "Training"

        logging.info("=" * 60)
        logging.info(
            f"Epoch {epoch} | {tag} Episode {ep_id}  "
            f"(epsilon={dqn_agent.epsilon:.4f})"
        )
        logging.info("=" * 60)
        logging.info(f"Question: {str(input_text)[:120]}...")

        if (not is_retry and eval_every > 0
                and ep_id % eval_every == 0):
            saved_eps = dqn_agent.epsilon
            dqn_agent.epsilon = 0.0
            try:
                logging.info(
                    f"--- EVAL PROBE (epsilon=0, train_steps="
                    f"{dqn_agent.train_steps}) ---"
                )
                eval_stats = _run_one_episode(
                    input_text, truth, solution_step,
                    train_dqn=False, eval_mode=True,
                )
                eval_entry = {
                    "episode_id":       ep_id,
                    "epoch":            epoch,
                    "train_steps":      dqn_agent.train_steps,
                    "epsilon_resumed":  round(saved_eps, 4),
                    "eval_accurate":    eval_stats["is_accurate"],
                    "eval_solved":      eval_stats["solved"],
                    "truth":            truth,
                    "eval_judge":       round(eval_stats["judge_reward"], 4),
                    "eval_template":    eval_stats["template_type"],
                }
                with open(eval_path, 'a+', encoding='utf-8') as f:
                    f.write(json.dumps(eval_entry) + '\n')
                logging.info(
                    f"--- EVAL: accurate={eval_stats['is_accurate']}, "
                    f"template='{eval_stats['template_type']}' ---"
                )
            except Exception as ev:
                logging.warning(f"Eval probe failed: {ev}")
            finally:
                dqn_agent.epsilon = saved_eps

        if is_retry:
            saved_eps_retry = dqn_agent.epsilon
            dqn_agent.epsilon = 0.0

        stats = _run_one_episode(
            input_text, truth, solution_step,
            train_dqn=True,
            eval_mode=is_retry,
        )

        if is_retry:
            dqn_agent.epsilon = saved_eps_retry

        total_exec_reward += stats["exec_reward"]
        total_reward      += stats["dqn_reward"]

        logging.info(
            f"Solved: {stats['solved']} | Truth: {truth} | "
            f"Exec accurate: {stats['is_accurate']} "
            f"(r_exec={stats['exec_reward']}) | "
            f"Judge: {stats['judge_reward']:.2f} | "
            f"Blended r_dqn: {stats['dqn_reward']:.2f} "
            f"(alpha={reward_alpha})"
        )

        for _ in range(n_train_steps):
            loss = dqn_agent.train_step()
            if loss is not None:
                total_loss += loss
                loss_count += 1

        avg_loss = total_loss / loss_count if loss_count > 0 else 0.0
        logging.info(
            f"DQN train_steps={dqn_agent.train_steps} | "
            f"avg_loss={avg_loss:.6f} | epsilon={dqn_agent.epsilon:.4f}"
        )

        log_entry = {
            "id":              ep_id,
            "epoch":           epoch,
            "is_retry":        is_retry,
            "retry_count":     retry_count,
            "update":          stats["update"],
            "father_type":     stats["father_type"],
            "son_type":        stats["son_type"],
            "dqn_reward":      round(stats["dqn_reward"], 4),
            "exec_reward":     stats["exec_reward"],
            "accurate":        stats["is_accurate"],
            "solved":          stats["solved"],
            "truth":           truth,
            "epsilon":         round(dqn_agent.epsilon, 4),
            "dqn_loss":        round(avg_loss, 6),
            "buffer_size":     len(dqn_agent.replay_buffer),
        }

        target_log = retry_path if is_retry else save_path
        with open(target_log, 'a+', encoding='utf-8') as log_file:
            log_file.write(json.dumps(log_entry) + '\n')

        if ep_id % checkpoint_every == 0:
            dqn_agent.save()
            logging.info(f"Checkpoint saved at episode {ep_id}")

        if stats["update"] and retry_count < max_retries_per_problem:
            retry_queue.append({
                "input_text":    input_text,
                "truth":         truth,
                "solution_step": solution_step,
                "retry_count":   retry_count + 1,
                "orig_ep_id":    ep_id,
            })
            logging.info(
                f"Problem queued for retry (attempt {retry_count + 1}/"
                f"{max_retries_per_problem}, queue size={len(retry_queue)})"
            )

        return stats


    for epoch in range(1, num_epochs + 1):
        logging.info("#" * 70)
        logging.info(f"### EPOCH {epoch}/{num_epochs}  "
                     f"(epsilon={dqn_agent.epsilon:.4f}, "
                     f"train_steps={dqn_agent.train_steps})")
        logging.info("#" * 70)

        episodes_since_last_retry = 0

        for data in dataset:
            episode_id += 1

            try:
                input_text    = data.get('Question') or data.get('question')
                truth_raw     = data.get('Answer')   or data.get('answer')
                solution_step = (data.get('Response') or data.get('solution')
                                 or f"The target answer is {truth_raw}")

                if not input_text or truth_raw is None:
                    logging.warning(
                        f"Episode {episode_id}: Missing Question/Answer. Skipping."
                    )
                    continue

                if epoch == 1 and episode_id in processed_ids:
                    logging.info(
                        f"Episode {episode_id}: already processed, skipping."
                    )
                    continue

                try:
                    truth = float(truth_raw)
                except (ValueError, TypeError):
                    truth = truth_raw

                if (retry_queue
                        and episodes_since_last_retry >= retry_delay):
                    item = retry_queue.popleft()
                    episodes_since_last_retry = 0
                    try:
                        _train_one(
                            item["input_text"],
                            item["truth"],
                            item["solution_step"],
                            ep_id=item["orig_ep_id"],
                            epoch=epoch,
                            is_retry=True,
                            retry_count=item["retry_count"],
                        )
                    except Exception as re_err:
                        logging.warning(f"Retry failed: {re_err}")

                _train_one(
                    input_text, truth, solution_step,
                    ep_id=episode_id, epoch=epoch,
                )
                episodes_since_last_retry += 1

            except Exception as e:
                logging.error(
                    f"Error in episode {episode_id}: {e}", exc_info=True
                )
                continue

        while retry_queue:
            item = retry_queue.popleft()
            try:
                _train_one(
                    item["input_text"],
                    item["truth"],
                    item["solution_step"],
                    ep_id=item["orig_ep_id"],
                    epoch=epoch,
                    is_retry=True,
                    retry_count=item["retry_count"],
                )
            except Exception as re_err:
                logging.warning(f"Retry failed: {re_err}")

        dqn_agent.save()
        logging.info(
            f"=== Epoch {epoch}/{num_epochs} complete. "
            f"epsilon={dqn_agent.epsilon:.4f}, "
            f"train_steps={dqn_agent.train_steps} ==="
        )

 
 
    dqn_agent.save()
    cum_avg = total_reward / max(episode_id, 1)
    exec_avg = total_exec_reward / max(episode_id, 1)
    logging.info(
        f"Training complete. Episodes: {episode_id} | "
        f"Avg DQN reward: {cum_avg:.3f} | "
        f"Avg exec accuracy: {exec_avg:.3f}"
    )

if __name__ == "__main__":
    train()
