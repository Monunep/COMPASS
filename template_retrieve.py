import copy
import json
import os
import logging
from typing import Dict, List, Optional, Tuple

import json_repair

from utils import Agent, extract_json, replace_fraction
from dqn import DQNAgent
import openai

prompt_template = [
    """
    You are a mathematical formulator working with a team of optimization experts. The objective is to tackle a complex optimization problem.
    """,
    """
    You are given a specific problem and its current basic problem type. You are also provided with a list of subtypes for this basic problem type.
    Input problem: {input_problem}.
    its current basic problem type:{basic_type}

    You are given a list of defined subtypes and the description of subtypes: {template_info}.

    Your task is to determine if the specific problem belongs to one of the given subtypes.
    If it does, return the subtype directly. Importantly, you must return the only subtype verbatim (don't return the description) which is provided in the list.
    If it does not, return "subtype not find".

    Also, return a boolean value indicating whether the input problem belongs to the defined subtypes.

    Return only the final answer in the following JSON format:
    ```json
    {{
        "matching_subtype": "<matching_subtype>",
        "reasoning": "<reasoning_process>",
        "belongs_to_subtypes": <boolean_value>
    }}
    ```
    - Note: use python-parseable JSON (no trailing commas).
    - Use '```json' and '```' to enclose the json block.
    """,
    """
    You are given a specific problem. You are also provided with a list of problem_types.

    - **Specific Problem**: {specific_problem}
    You are given a list of defined problem_type: {list_of_problem_types}.

    Your task is to determine if the specific problem belongs to one of the given problem_types.
    If it does, return the problem_type directly. Importantly, you must return the problem_type which is provided in the list.
    If it does not, return "problem_type not find".

    Also, return a boolean value indicating whether the input problem belongs to the defined problem_types.

    Return only the final answer in the following JSON format:
    ```json
    {{
        "matching_problem_type": "<matching_problem_type>",
        "reasoning": "<reasoning_process>",
        "belongs_to_problem_types": <boolean_value>
    }}
    ```
    - Note: use python-parseable JSON (no trailing commas).
    - Use '```json' and '```' to enclose the json block.
    """
]

soft_prior_prompt = [
    """
    You are a mathematical formulator working with a team of optimization experts. The objective is to tackle a complex optimization problem.
    """,
    """
    You are given a specific optimisation problem and a list of candidate template types. For EACH candidate, rate how compatible it is with the problem on a scale from 0.0 to 1.0.

    **Scoring guide:**
    - 1.0 = The problem is clearly an instance of this type
    - 0.7 = Strong match — most structural aspects align
    - 0.4 = Partial match — some aspects overlap
    - 0.1 = Weak match — only superficial similarity
    - 0.0 = No match at all

    **Input problem:**
    {input_problem}

    **Current parent type:**
    {basic_type}

    **Candidate subtypes with descriptions:**
    {template_info}

    Return the results in this exact JSON format (one entry per candidate):
    ```json
    {{
        "ratings": {{
            "<subtype_name_1>": <float_score>,
            "<subtype_name_2>": <float_score>
        }},
        "reasoning": "<brief explanation of each rating>"
    }}
    ```
    - Every candidate listed above MUST appear in "ratings".
    - Scores must be between 0.0 and 1.0.
    - Use '```json' and '```' to enclose the json block.
    """
]

formulate_problem_prompts = [
    """
    You are a mathematical formulator working with a team of optimization experts. The objective is to tackle a complex optimization problem.
    """,
    """
    You are given a specific problem, its current basic problem type, and the description of the basic problem type.

    Your task is to determine the more specific subtype of the given basic problem type that the specific problem belongs to, and provide a more detailed description of this subtype.

    - **Specific Problem**: {specific_problem}
    - **Current Basic Problem Type**: {current_basic_problem_type}
    - **Description of Basic Problem Type**: {description_of_basic_problem_type}

    Please provide the following information in JSON format:

    ```json
    {{
        "current_basic_problem_type": "{current_basic_problem_type}",
        "description_of_basic_problem_type": "{description_of_basic_problem_type}",
        "formulated_subtype": "<subtype>",
        "description_of_subtype": {{
            "description": "<the more precise description>",
            "constraints": {{
                "<Constraint 1>": "Detailed description of constraint 1",
                "<Constraint 2>": "Detailed description of constraint 2"
            }}
        }}
    }}
    ```
    """,
    """
    You are given a specific combinatorial optimization problem.

    Your task is to summarize the industrial scene type of this specific problem and provide a detailed description.

    Importantly, classify the problem into precise industrial scenarios (e.g. Traveling Salesman Problem, facility location problem, Parallel Machine Scheduling).
    Avoid broad categories such as linear programming, mixed-integer optimization, integer optimization, Integer Linear Programming.

    - **Specific Problem**: {specific_problem}

    Please provide the following information in JSON format:

    ```json
    {{
        "industrial_scene_type": "<industrial_scene_type>",
        "description_of_type": {{
            "description": "<the more precise description>",
            "constraints": {{
                "<Constraint 1>": "Detailed description of constraint 1",
                "<Constraint 2>": "Detailed description of constraint 2"
            }}
        }}
    }}
    ```
    """
]

GUROBI_CODE_TEMPLATE = (
    "### Gurobi Code:\n```python\n"
    "import json\n"
    "import numpy as np\n"
    "import math\n"
    "import gurobipy as gp\n"
    "from gurobipy import GRB\n\n"
    "# Create a new model\n"
    "model = gp.Model('model')\n\n"
    "# define parameters\n\n"
    "# define variables\n\n"
    "# define constraints\n\n"
    "# define objective\n\n"
    "# Optimize the model\n"
    "model.optimize()\n"
    "status = model.status\n\n"
    "obj_val = None\n"
    "if status == gp.GRB.INFEASIBLE:\n"
    "    obj_val = 'infeasible'\n"
    "elif status == gp.GRB.UNBOUNDED:\n"
    "    obj_val = 'unbounded'\n"
    "elif status == gp.GRB.OPTIMAL:\n"
    "    obj_val = model.objVal\n"
    "time_limit = model.TimeLimit\n"
    "print('Timecost:', time_limit)\n"
    "print('Objective Value:', obj_val)\n"
    "```"
)

collect_template = [
    """
    You are a mathematical formulator working with a team of optimization experts. The objective is to tackle a complex optimization problem.
    """,
    f"""
    Please list the steps to formulate a {{problem_type}} problem and use Gurobi to solve it.
    Record common errors that are easy to make during formulation. Output in JSON format.

    - **Problem Type**: {{problem_type}}
    - **Description of Problem Type**: {{description}}
    - **Specific Problem**: {{specific_problem}}
    - **Solution step of Specific Problem**: {{solution_step}}

    Your task is to return a template with five parts:
    1. **problem_type**: The provided problem type.
    2. **description**: The provided description.
    3. **reason_flow**: Step-by-step reasoning process.
    4. **example_application**: Detailed example matching the specific problem.
    5. **increment**: an empty list.

    In solution steps, you must use ONLY this fixed Gurobi code block:
    {GUROBI_CODE_TEMPLATE}

    Output JSON only. No markdown wrapping. All quotes must be properly escaped.
    Required keys: problem_type, description, reason_flow, example_application, increment.
    """
]

dag_construct = [
    """
    You are a mathematical formulator working with a team of optimization experts. The objective is to tackle a complex optimization problem.
    """,
    """
    You are given a primary problem type and its description, plus a list of other problem types with descriptions.

    Determine which problem types in the list are subtypes of the primary problem type.
    Return only subtypes that appear in the provided list. If none qualify, return an empty list.

    - **Primary Problem Type**: {primary_problem_type}
    - **Description of Primary Problem Type**: {description_type}
    - **List of Problem Types**: {list_of_problem_types}

    ```json
    {{
        "primary_problem_type": "{primary_problem_type}",
        "matching_subtypes": ["<problem_type>"]
    }}
    ```
    """
]

class TemplateMatcher:
    def __init__(self, client, llm,
                 template_path: str = 'dag_map/dag.jsonl',
                 dag_path: str = 'dag_map/dag_mapping.jsonl',
                 dqn_checkpoint_dir: str = 'dqn_checkpoints',
                 dqn_config: Optional[dict] = None):
        self.template_path = template_path
        self.dag_path = dag_path
        self.client = client
        self.model = llm

        self.template_dict = self.load_template()
        self.dag = self.load_dag()

        dqn_kwargs = dqn_config or {}
        dqn_kwargs.setdefault('checkpoint_dir', dqn_checkpoint_dir)
        self.dqn_agent = DQNAgent(**dqn_kwargs)
        self.dqn_agent.load()

        self.dqn_agent.register_templates(self.template_dict)

        self._trajectory: List[Tuple[int, List[int]]] = []


    def load_template(self) -> dict:
        data_dict = {}
        duplicates_found = 0
        if not os.path.exists(self.template_path):
            logging.warning(f"Template path {self.template_path} not found.")
            return {}
        with open(self.template_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    node_id = int(data.pop("id"))
                    if node_id in data_dict:
                        duplicates_found += 1
                    data_dict[node_id] = data  
                except Exception as e:
                    logging.error(f"Error loading template line: {e}")
        if duplicates_found > 0:
            logging.warning(
                f"Found {duplicates_found} duplicate IDs in {self.template_path}. "
                f"Keeping last entry for each. Run deduplicate_template_file() to clean."
            )
        return data_dict

    def deduplicate_template_file(self):

        if not os.path.exists(self.template_path):
            return

        clean_lines = []
        for node_id, template in sorted(self.template_dict.items()):
            entry = {"id": node_id, **template}
            clean_lines.append(json.dumps(entry))
        with open(self.template_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(clean_lines) + '\n')
        logging.info(
            f"Deduplicated template file: {len(clean_lines)} unique entries."
        )

    def load_dag(self) -> dict:
        if not os.path.exists(self.dag_path):
            logging.warning(f"DAG path {self.dag_path} not found. Initialising root.")
            return {0: []}
        with open(self.dag_path, 'r', encoding='utf-8') as f:
            content = f.read()
        if not content.strip():
            return {0: []}
        raw = json_repair.loads(content)
        dag = {int(k): [int(c) for c in v] for k, v in raw.items()}
        return dag

    def _prune_orphan_nodes(self):
        valid_ids = set(self.template_dict.keys())
        orphans = set()

        for node_id in list(self.dag.keys()):
            if node_id not in valid_ids:
                orphans.add(node_id)
                del self.dag[node_id]

        for parent in self.dag:
            before = self.dag[parent]
            after = [c for c in before if c in valid_ids]
            if len(after) < len(before):
                orphans.update(set(before) - set(after))
                self.dag[parent] = after

        if orphans:
            logging.warning(
                f"Pruned {len(orphans)} orphan node(s) from dag: {sorted(orphans)}"
            )

    def save_dag(self):
        self._prune_orphan_nodes()
        with open(self.dag_path, 'w', encoding='utf-8') as f:
            json.dump({str(k): v for k, v in self.dag.items()}, f)


    def get_template_id(self, problem_type: str) -> Optional[int]:
        for key, template in self.template_dict.items():
            if template.get("problem_type") == problem_type:
                return key
        return None


    def has_path(self, start_id: int, target_id: int, graph=None) -> bool:
        if graph is None:
            graph = self.dag
        visited = set()
        stack = [int(start_id)]
        while stack:
            current = stack.pop()
            if current == int(target_id):
                return True
            if current not in visited:
                visited.add(current)
                stack.extend(graph.get(current, []))
        return False

    def can_add_edge(self, father_id: int, sub_id: int) -> bool:
        return not self.has_path(start_id=sub_id, target_id=father_id)

    def _next_node_id(self) -> int:
        all_ids = set(self.dag.keys()) | set(self.template_dict.keys())
        if not all_ids:
            return 1
        return max(all_ids) + 1

    def transitive_reduction(self):
        new_dag = copy.deepcopy(self.dag)
        edges_removed = 0
        for u in list(self.dag.keys()):
            for v in list(self.dag[u]):
                new_dag[u].remove(v)
                if self.has_path(start_id=u, target_id=v, graph=new_dag):
                    logging.info(f"Pruned redundant DAG edge: {u} -> {v}")
                    edges_removed += 1
                else:
                    new_dag[u].append(v)
        if edges_removed > 0:
            self.dag = new_dag
            self.save_dag()

    def template_reduce_soft(self, problem: str, basic_type: str,
                             children_info: List[dict]
                             ) -> Dict[str, float]:
        if not children_info:
            return {}

        interpreter = Agent(soft_prior_prompt[0], self.client, self.model)
        interpreter.clear()

        input_prompt = soft_prior_prompt[1].format(
            input_problem=problem,
            basic_type=basic_type,
            template_info=children_info,
        )

        answer = interpreter.generate_reply(input_prompt)
        res = json_repair.loads(answer)

        ratings = res.get("ratings", {})

        cleaned: Dict[str, float] = {}
        for name, score in ratings.items():
            try:
                s = float(score)
                cleaned[name] = max(0.0, min(1.0, s))
            except (ValueError, TypeError):
                cleaned[name] = 0.0

        logging.info(
            f"Soft prior ratings for '{basic_type}': "
            f"{cleaned}"
        )
        return cleaned

    def template_reduce(self, problem: str, basic_type: str, sublist):
        """Original hard-gate method (kept for backward compatibility)."""
        interpreter = Agent(prompt_template[0], self.client, self.model)
        interpreter.clear()

        if basic_type == "Mixed Integer Programming":
            input_prompt = prompt_template[2].format(
                specific_problem=problem,
                list_of_problem_types=sublist
            )
            answer = interpreter.generate_reply(input_prompt)
            res = json_repair.loads(answer)
            belongs = res.get("belongs_to_problem_types", False)
            subtype = res.get("matching_problem_type", "")
            subtypes = [subtype] if subtype and "not find" not in subtype.lower() else []
        else:
            input_prompt = prompt_template[1].format(
                basic_type=basic_type,
                template_info=sublist,
                input_problem=problem
            )
            answer = interpreter.generate_reply(input_prompt)
            res = json_repair.loads(answer)
            belongs = res.get("belongs_to_subtypes", False)
            subtype = res.get("matching_subtype", "")
            subtypes = [subtype] if subtype and "not find" not in subtype.lower() else []

        return subtypes, "", belongs

    def final_template(self, problem: str, max_leaves: int = 2):
        logging.info("=" * 50)
        logging.info("Step 1: DQN + Soft Prior Beam Search in DAG")
        logging.info("=" * 50)

        problem_features = self.dqn_agent.encode_problem(problem)

        frontier = [0]
        visited = set()
        best_leaves = set()
        self._trajectory = []  

        while frontier:

            if len(best_leaves) >= max_leaves:
                logging.info(
                    f"  Reached max_leaves={max_leaves}, stopping expansion."
                )
                break

            current_id = frontier.pop(0)
            if current_id in visited:
                continue
            visited.add(current_id)

            if current_id not in self.template_dict:
                logging.warning(
                    f"Node {current_id} not found in template_dict, skipping."
                )
                continue

            current_type = self.template_dict[current_id]["problem_type"]
            children_ids = self.dag.get(current_id, [])

            self._trajectory.append((current_id, list(children_ids)))

            if not children_ids:
                best_leaves.add(current_id)
                continue

            valid_children = [
                c for c in children_ids if c in self.template_dict
            ]
            if not valid_children:
                best_leaves.add(current_id)
                continue

            children_info = [
                {
                    "problem_type": self.template_dict[c]["problem_type"],
                    "description": self.template_dict[c]["description"],
                }
                for c in valid_children
            ]

            llm_ratings = self.template_reduce_soft(
                problem, current_type, children_info
            )

            llm_scores: Dict[int, float] = {}
            for c_id in valid_children:
                c_type = self.template_dict[c_id]["problem_type"]
                llm_scores[c_id] = llm_ratings.get(c_type, 0.0)

            selected = self.dqn_agent.select_nodes(
                problem_features,
                valid_children,
                beam_width=2,
                llm_scores=llm_scores,
            )

            if selected:
                for st_id in selected:
                    frontier.append(st_id)
                    st_type = self.template_dict[st_id]["problem_type"]
                    q_val = self.dqn_agent.get_q_values(
                        problem_features, [st_id]
                    )[0]
                    p_llm = llm_scores.get(st_id, 0.0)
                    logging.info(
                        f"  Exploring: {st_type} "
                        f"(Q={q_val:.4f}, P_LLM={p_llm:.2f}, "
                        f"score={q_val + self.dqn_agent.llm_prior_lambda * p_llm:.4f})"
                    )
            else:
                best_leaves.add(current_id)

        logging.info(f"Leaf nodes selected: {best_leaves} (max_leaves={max_leaves})")

        templates = [
            self.template_dict[leaf]
            for leaf in best_leaves
            if leaf in self.template_dict
        ]
        if not templates:
            templates = [self.template_dict[0]]

        merged_template = {
            "problem_type": " + ".join(t["problem_type"] for t in templates),
            "description": "\n\n".join(
                f"[{t['problem_type']}]: {t['description']}" for t in templates
            ),
            "reason_flow": [],
            "example_application": templates[0].get("example_application", {}),
            "increment": [],
        }

        seen_steps = []
        for t in templates:
            for step in t.get("reason_flow", []):

                key = json.dumps(step, sort_keys=True) if isinstance(step, dict) else step
                if key not in seen_steps:
                    merged_template["reason_flow"].append(step)
                    seen_steps.append(key)

        return merged_template["problem_type"], True, merged_template

    def get_trajectory(self) -> List[Tuple[int, List[int]]]:
        return list(self._trajectory)

    def formulate_problem(self, problem: str, current_type: str):
        node_id = self.get_template_id(current_type)
        if node_id is None or node_id not in self.template_dict:
            logging.warning(
                f"formulate_problem: unknown type '{current_type}', "
                f"falling back to root."
            )
            node_id = 0

        description = self.template_dict[node_id]["description"]
        formulator = Agent(
            formulate_problem_prompts[0], self.client, self.model
        )
        formulator.clear()

        if node_id != 0:
            input_prompt = formulate_problem_prompts[1].format(
                current_basic_problem_type=current_type,
                description_of_basic_problem_type=description,
                specific_problem=problem
            )
        else:
            input_prompt = formulate_problem_prompts[2].format(
                specific_problem=problem
            )

        answer = formulator.generate_reply(input_prompt)
        res = json_repair.loads(answer)
        p_type = (res.get("formulated_subtype")
                  or res.get("industrial_scene_type"))
        p_desc = (res.get("description_of_subtype")
                  or res.get("description_of_type"))
        return p_type, p_desc

    def template_collect(self, problem: str, p_type: str,
                         p_desc, solution_step: str) -> dict:
        collector = Agent(collect_template[0], self.client, self.model)
        collector.clear()
        input_prompt = collect_template[1].format(
            specific_problem=problem,
            problem_type=p_type,
            description=p_desc,
            solution_step=solution_step
        )
        answer = collector.generate_reply(input_prompt)
        template = json_repair.loads(answer)

        new_id = self._next_node_id()

        self.template_dict[new_id] = template
        save_data = {"id": new_id, **template}

        with open(self.template_path, "a+", encoding='utf-8') as f:
            f.write(json.dumps(save_data) + '\n')

        self.dqn_agent.register_node(new_id, template)

        return new_id

    def dag_adjustment(self, father_type: str, sub_type: str,
                       sub_description, sub_id: int):
        father_id = self.get_template_id(father_type)

        if father_id is None and " + " in father_type:
            for part in father_type.split(" + "):
                father_id = self.get_template_id(part.strip())
                if father_id is not None:
                    logging.info(
                        f"dag_adjustment: resolved merged type "
                        f"'{father_type}' -> '{part.strip()}' (id={father_id})"
                    )
                    break

        if father_id is None:
            logging.warning(
                f"dag_adjustment: father type '{father_type}' not found. "
                f"Attaching to root (id=0) instead."
            )
            father_id = 0

        self.dag[sub_id] = []

        if (father_id in self.dag and self.dag[father_id]
                and father_id != 0):
            template_info = [
                {
                    "problem_type": self.template_dict[c]["problem_type"],
                    "description": self.template_dict[c]["description"],
                }
                for c in self.dag[father_id] if c in self.template_dict
            ]
            constructor = Agent(dag_construct[0], self.client, self.model)
            constructor.clear()
            input_prompt = dag_construct[1].format(
                primary_problem_type=sub_type,
                description_type=sub_description,
                list_of_problem_types=template_info
            )
            answer = constructor.generate_reply(input_prompt)
            res = json_repair.loads(answer)
            sonlist = res.get("matching_subtypes", [])

            if sonlist:
                son_id_list = [
                    self.get_template_id(pt)
                    for pt in sonlist
                    if self.get_template_id(pt) is not None
                ]

                self.dag[father_id] = list(
                    set(self.dag[father_id]) - set(son_id_list)
                )
                self.dag[sub_id] = son_id_list

        if self.can_add_edge(father_id, sub_id):
            if father_id not in self.dag:
                self.dag[father_id] = []
            if sub_id not in self.dag[father_id]:
                self.dag[father_id].append(sub_id)

        self.save_dag()

        self.transitive_reduction()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("TemplateMatcher with DQN + soft prior initialized.")
