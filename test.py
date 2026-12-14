import json
import os
import datetime
import logging
import threading
import concurrent.futures
import signal
import hydra
from omegaconf import DictConfig, OmegaConf
from template_opt import Reasoner
from utils import extract_objective, bool_accuracy
import time


def get_time(format_str: str) -> str:
    return datetime.datetime.now().strftime(format_str)

try:
    OmegaConf.register_new_resolver("now", get_time)
except Exception as e:

    logging.warning(f"Resolver registration skipped: {e}")


_file_lock = threading.Lock()

def safe_append(filepath: str, data: dict):
    with _file_lock:
        with open(filepath, 'a', encoding='utf-8') as f:
            f.write(json.dumps(data) + '\n')


MAX_RETRIES = 3
RETRY_WAIT = 10 

def process_item(line: str, cfg) -> bool:

    for attempt in range(1, MAX_RETRIES + 1):
        success = _process_item_once(line, cfg, attempt)
        if success:
            return True
        if attempt < MAX_RETRIES:
            print(f"Retrying in {RETRY_WAIT}s (attempt {attempt}/{MAX_RETRIES})...")
            time.sleep(RETRY_WAIT)
    print(f"All {MAX_RETRIES} attempts failed for line: {line[:80]}...")
    return False

def _process_item_once(line: str, cfg, attempt: int = 1) -> bool:

    item_id = "unknown"

    try:
        data = json.loads(line)
        item_id = data.get("id") or data.get("ID") or "unknown"
        input_text = data.get("Question") or data.get("question") or ""

        truth_raw = data.get("Answer") or data.get("ground_truth") or data.get("answer")
        if truth_raw is None:
            logging.warning(f"ID {item_id}: no ground truth found, skipping accuracy check.")
            truth = None
        else:
            try:
                truth = float(truth_raw)
            except (ValueError, TypeError):
                truth = truth_raw

        # log file
        log_dir = os.path.join(cfg.outpath, "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_filename = os.path.join(log_dir, f"problem_{item_id}.log")

        logger = logging.getLogger(f"proc_{item_id}")
        logger.setLevel(logging.INFO)
        if logger.hasHandlers():
            logger.handlers.clear()

        handler = logging.FileHandler(log_filename, encoding='utf-8')
        handler.setFormatter(logging.Formatter('[%(asctime)s] %(message)s'))
        logger.addHandler(handler)
        logger.info(f"Processing ID: {item_id}")

        milp_prompt = "Let's solve a Mixed Integer Linear Programming (MILP) problem. You will be given a problem description that may include mathematical expressions or only natural language. Your goal is to formulate the problem as a MILP and provide a solution.\nInput:"
        user_input = milp_prompt + input_text

        dqn_checkpoint_dir = cfg.get("dqn_checkpoint_dir", "dqn_checkpoints")
        dqn_config = {
            "llm_prior_lambda": cfg.get("llm_prior_lambda", 0.3),
        }
        reasoner = Reasoner(
            user_input=user_input,
            api_key=cfg.api_key,
            llm=cfg.llm,
            need_check=True,
            base_url=cfg.url,
            template_path=cfg.template_path,
            dag_path=cfg.dag_path,
            dqn_checkpoint_dir=dqn_checkpoint_dir,
            dqn_config=dqn_config,
            max_leaves=cfg.get("max_leaves", 2),
        )

        reasoner.template_matcher.dqn_agent.set_eval_mode()

        problem_type, dag_end, solver_log = reasoner.reason_run()

        gurobi_code = getattr(reasoner, 'code_str', None) or "Code not captured"

        extracted_value = extract_objective(solver_log or "")
        is_accurate = bool_accuracy(extracted_value, truth) if truth is not None else None

        judge_summary = {
            'id': item_id,
            'type': problem_type,
            'accuracy': is_accurate,
            'dag_end': dag_end,
            'solve': extracted_value,
            'truth': truth
        }

        detailed_result = {
            'id': item_id,
            'input': input_text,
            'gurobi_code': gurobi_code,
            'result': solver_log,
            'accuracy': is_accurate
        }

        solve_file = os.path.join(cfg.outpath, f"solve_{cfg.task_name}.json")
        judge_file = os.path.join(cfg.outpath, f"judge_{cfg.task_name}.json")

        safe_append(solve_file, judge_summary)
        safe_append(judge_file, detailed_result)

        print(f"Finished ID: {item_id} | Accuracy: {is_accurate}")
        return True

    except Exception as e:
        print(f"Crash on ID {item_id} (attempt {attempt}): {str(e)}")
        logging.exception(f"Exception for ID {item_id} (attempt {attempt})")
        return False

    finally:

        logger_name = f"proc_{item_id}"
        proc_logger = logging.getLogger(logger_name)
        for h in list(proc_logger.handlers):
            h.close()
            proc_logger.removeHandler(h)


_executor_ref = None

def signal_handler(sig, frame):
    print("Interrupted — shutting down executor.")
    if _executor_ref is not None:
        _executor_ref.shutdown(wait=False, cancel_futures=True)
    exit(0)


@hydra.main(version_base=None, config_path="conf", config_name="test")
def run_test(cfg: DictConfig) -> None:
    global _executor_ref

    os.makedirs(cfg.outpath, exist_ok=True)
    os.makedirs(os.path.join(cfg.outpath, "logs"), exist_ok=True)

    print(f"Task: {cfg.task_name} | LLM: {cfg.llm}")

    if not os.path.exists(cfg.path):
        print(f"Error: Data path {cfg.path} not found!")
        return

    with open(cfg.path, 'r', encoding='utf-8') as file:
        lines = [line.strip() for line in file if line.strip()]

    max_workers = cfg.get("max_workers", 5)
    sleep_time = cfg.get("sleep_time", 0.1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        _executor_ref = executor

        futures = {}
        for line in lines:
            future = executor.submit(process_item, line, cfg)
            futures[future] = line
            time.sleep(sleep_time)

        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"Executor error: {e}")

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    run_test()
