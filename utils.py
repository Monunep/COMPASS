import re
import json
import io
import os
import sys
import time
import random
import threading
import builtins
import logging
import collections
import gurobipy as gp
from gurobipy import GRB
from contextlib import redirect_stdout, redirect_stderr

RPM_LIMIT = int(os.environ.get("OPTIDAG_RPM", "38"))
_RATE_LOCK = threading.Lock()
_CALL_TIMES = collections.deque()

def _rate_limit_wait():

    while True:
        with _RATE_LOCK:
            now = time.monotonic()

            while _CALL_TIMES and now - _CALL_TIMES[0] >= 60.0:
                _CALL_TIMES.popleft()
            if len(_CALL_TIMES) < RPM_LIMIT:
                _CALL_TIMES.append(now)
                return

            wait_for = 60.0 - (now - _CALL_TIMES[0]) + 0.05
        if wait_for > 0:
            logging.debug(f"[rate-limit] {len(_CALL_TIMES)} calls/60s, sleeping {wait_for:.2f}s")
            time.sleep(wait_for)

class Agent:
    def __init__(self, system_message, client, llm="gpt-3.5-turbo", dialog_round=20, **kwargs):
        self.system_message = [
            {"role": "system", "content": system_message}
        ]
        self.dialog_round = dialog_round
        self.messages = []
        self.client = client
        self.kwargs = kwargs
        self.llm = llm

    def generate_reply(self, prompt=None, tem=0.) -> str:
        self.messages.append({
            "role": "user",
            "content": prompt,
        })

        new_messages = []
        new_messages.extend(self.system_message)

        if len(self.messages) > self.dialog_round:
            self.messages = self.messages[-self.dialog_round:]

        new_messages.extend(self.messages)

        max_retries = 6
        backoff = 2.0
        last_exc = None
        for attempt in range(max_retries):
            _rate_limit_wait()
            try:
                completion = self.client.chat.completions.create(
                    model=self.llm,
                    messages=new_messages,
                    temperature=tem,
                )
                break
            except Exception as e:
                last_exc = e
                msg = str(e).lower()
                is_rate = ("429" in msg or "rate" in msg or "too many" in msg
                           or "quota" in msg)
                is_transient = ("timeout" in msg or "connection" in msg
                                or "temporarily" in msg or "service unavailable" in msg
                                or "internal server error" in msg
                                or "bad gateway" in msg or "gateway timeout" in msg
                                or "500" in msg or "502" in msg
                                or "503" in msg or "504" in msg)
                if not (is_rate or is_transient) or attempt == max_retries - 1:
                    raise
                sleep_s = backoff * (2 ** attempt) + random.uniform(0, 1)
                logging.warning(
                    f"[Agent] API error ({type(e).__name__}): {str(e)[:120]}. "
                    f"Retry {attempt + 1}/{max_retries} after {sleep_s:.1f}s"
                )
                time.sleep(sleep_s)
        else:
            raise last_exc

        assistant_message = completion.choices[0].message.content

        self.messages.append({"role": "assistant", "content": assistant_message})

        return assistant_message

    def clear(self):
        self.messages = []

    def system_update(self, system):
        self.system_message = system

def _code_split(code: str) -> list:
    code_lines = code.split('\n')
    code_list = []
    for line in code_lines:
        stripped = line.lstrip()
        is_continuation = (
            line.startswith(' ')
            or line.startswith('\t')
            or stripped.startswith(']')
            or stripped.startswith(')')
            or stripped.startswith('}')
            or stripped.startswith('elif')
            or stripped.startswith('else')
            or stripped.startswith('except')
            or stripped.startswith('finally')
        )
        if code_list and is_continuation:
            code_list[-1] += '\n' + line
        else:
            code_list.append(line)
    return code_list

def get_model_stats_from_code(code: str) -> dict:
    try:
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):

            exec_globals = {
                '__builtins__': builtins,
                'gp': gp,
                'GRB': GRB,
            }

            exec(code, exec_globals)

            model = exec_globals.get('model')
            if model is None:
                for key, value in exec_globals.items():
                    if isinstance(value, gp.Model):
                        model = value
                        break

            if model is None:
                raise ValueError("No Gurobi model found in executed code.")

            model.update()

            stats = {
                'variable_number': int(model.NumVars),
                'binary_variable_number': int(model.NumBinVars),
                'integer_variable_number': int(model.NumIntVars - model.NumBinVars),
                'constraint_number': int(model.NumConstrs),
                'nonzero_number': int(model.NumNZs),
                'runtime_seconds': float(model.Runtime)
            }

            model.dispose()
            return stats

    except Exception as e:
        return {
            'variable_number': 0,
            'binary_variable_number': 0,
            'integer_variable_number': 0,
            'constraint_number': 0,
            'nonzero_number': 0,
            'runtime_seconds': 0,
            'error': f"{type(e).__name__}: {str(e)}"
        }

def replace_fraction(match):
    x, y = map(float, match.groups())
    return str(x / y)

def extract_json(output: str) -> dict:
    if "```json" in output:
        output = output[output.find("```json") + 7:]
        output = output[:output.rfind("```")]

    while output and output[-1] != "}":
        output = output[:-1]
    while output and output[0] != "{":
        output = output[1:]

    if "$" in output:
        output = output.replace("$", "")

    if r"\text" in output:
        output = output.replace(r"\text", r"\\text")

    output = output.replace("\\", "\\\\")
    output = output.replace("\\\\quad", "\\\\")

    output = re.sub(r'(\d+)/(\d+)', replace_fraction, output)
    return json.loads(output)

def extract_and_execute_code(text: str):
    code_start_markers = ["```python", "```Python", "```"]
    code_end_marker = "```"

    code_start_index = -1
    code_start_marker_used = None
    for marker in code_start_markers:
        idx = text.lower().find(marker.lower())
        if idx != -1:
            code_start_index = idx
            code_start_marker_used = marker
            break

    if code_start_index == -1:
        return "No Python code found in the provided string.", None

    code_end_index = text.find(code_end_marker, code_start_index + len(code_start_marker_used))
    if code_end_index == -1:
        code_end_index = len(text)

    code_str = text[code_start_index + len(code_start_marker_used):code_end_index].strip()
    for marker in code_start_markers:
        code_str = code_str.replace(marker, "")
    code_str = code_str.replace(code_end_marker, "").strip()

    exec_globals = {'__builtins__': builtins}

    output_buffer = io.StringIO()
    try:
        with redirect_stdout(output_buffer):
            exec(code_str, exec_globals)
    except Exception as e:
        return f"An error occurred: {e}", code_str

    return output_buffer.getvalue(), code_str

def extract_single_objective(gurobi_output: str):
    match = re.search(r"Optimal objective\s+([\d\.e\+\-]+)", gurobi_output)
    if match:
        return match.group(1)

    match = re.search(r"Best objective ([\d\.e\+\-]+)", gurobi_output)
    if match:
        val = match.group(1)
        if val != "-":
            return val

    match = re.search(r"Objective Value:\s*([\d\.e\+\-]+)", gurobi_output)
    if match:
        return match.group(1)

    return None

def extract_objective(gurobi_output: str):
    match = extract_single_objective(gurobi_output)
    if match:
        try:
            return float(match)
        except ValueError:
            pass
    return 'infeasible'

def bool_accuracy(value, truth) -> bool:
    if value == truth:
        return True

    if value == 'infeasible' or truth == 'infeasible':

        logging.debug(f"Infeasible mismatch: value={value}, truth={truth}")
        return False

    try:
        truth = float(truth)
        value = float(value)
    except (ValueError, TypeError):
        return False

    if truth == 0:
        return abs(value - truth) <= 0.05
    return abs(value - truth) / abs(truth) <= 0.05

def write_template(template: dict, template_path: str, node_id: int):

    with open(template_path, "a", encoding='utf-8') as file:
        save_data = {"id": node_id, **template}
        file.write(json.dumps(save_data) + '\n')

def correct_template(node_id: int, updated_template: dict, template_path: str):

    with open(template_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()

    with open(template_path, 'w', encoding='utf-8') as file:
        for line in lines:
            try:
                data = json.loads(line)
                if data.get('id') == node_id:
                    data.update(updated_template)
                    file.write(json.dumps(data) + '\n')
                else:
                    file.write(line)
            except json.JSONDecodeError:
                file.write(line)
