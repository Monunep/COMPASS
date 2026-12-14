import openai
from template_retrieve import TemplateMatcher
from utils import Agent, extract_and_execute_code
import logging
import json
from utils import extract_objective, bool_accuracy, get_model_stats_from_code
import json_repair
import time

# Prompts

reason_prompt = [
    """
You are a mathematical formulator working with a team of optimization experts. The objective is to tackle a complex optimization problem.
""",
    """
You are an expert in problem analysis and can apply previous problem-solving approaches to new issues. The user will provide a specific task description and a thought template. Your goal is to analyze the user's task and generate a specific solution based on the thought template. If the instantiated solution involves Python code, only provide the code and let the compiler handle it. If the solution does not involve code, provide a final answer that is easy to extract from the text.
It should be noted that all the python code should be within one code block, the answer should not include more than one code block! And strictly follow the thought-template to instantiate the gurobi code but you should also adjust the input parameter according to the user input!

User Input:
{user_input}
Thought template:
{thought_template}

Please analyze the above user task description and thought template, and generate a specific, detailed solution. If the solution involves Python code, only provide the code. If not, provide a clear and extractable final answer.
"""
]

inspector_prompt = """
You are an excellent python programming master who are proficient in analyzing and editing python code, and you are also good at understanding the real-world problem. Your task is:
1. Analyze the given python code
2. Edit the input code to make sure the edited code is correct and could run and solve the problem correctly.
Your respond should follow the format below:
```python
## Edited code here
```
"""





other_llm_prompt = [
    """
You are a mathematical formulator working with a team of optimization experts.
""",
    """
You are an expert in problem analysis and can apply previous problem-solving approaches to new issues. The user will provide a specific task description and a thought template. Your goal is to analyze the user's task and generate a specific solution based on the thought template and initial solution.
It should be noted that all the python code should be within one code block, the answer should not include more than one code block! And strictly follow the thought-template to instantiate the gurobi code but you should also adjust the input parameter according to the user input!

User Input:
{user_input}
Thought template:
{thought_template}
Initial solution:
{initial_solution}
Please analyze the above user task description and thought template, and generate a specific, detailed solution. If the solution involves Python code, only provide the code. If not, provide a clear and extractable final answer.
"""
]


class Reasoner:

    def __init__(self, user_input, api_key=None, llm='deepseek-reasoner', need_check=True,
                 base_url='https://api.deepseek.com/v1/',
                 template_path='dag_map/dag.jsonl', dag_path='dag_map/dag_mapping.jsonl',
                 dqn_checkpoint_dir='dqn_checkpoints', dqn_config=None,
                 max_leaves: int = 2):
        self.api_key = api_key
        self.llm = llm
        self.base_url = base_url
        self.client = openai.Client(
            api_key=self.api_key,
            base_url=self.base_url,
        )
        self.template_path = template_path
        self.dag_path = dag_path
        self.max_leaves = max_leaves
        self.template_matcher = TemplateMatcher(
            llm=self.llm,
            client=self.client,
            template_path=self.template_path,
            dag_path=self.dag_path,
            dqn_checkpoint_dir=dqn_checkpoint_dir,
            dqn_config=dqn_config,
        )
        self.user_input = user_input
        self.need_check = need_check

        self.problem_type = None
        self.dag_end = None
        self.thought_template = None
        self.result = None
        self.final_result = None
        self.code_str = None
        self.stats = None

    def update_input(self, new_input: str):
        self.user_input = new_input

    def template_retrieve(self):
        self.problem_type, self.dag_end, self.thought_template = \
            self.template_matcher.final_template(
                self.user_input, max_leaves=self.max_leaves
            )

    def reason(self):
        reasoner = Agent(reason_prompt[0], self.client, self.llm)
        coder = Agent(inspector_prompt, self.client, self.llm)
        coder.clear()
        reasoner.clear()

        input_prompt = reason_prompt[1].format(
            user_input=self.user_input,
            thought_template=self.thought_template
        )

        logging.info("-" * 40)
        logging.info("step3: Get the answer! Call a Reasoner!")
        logging.info("-" * 40)

        self.result = reasoner.generate_reply(input_prompt)
        self.final_result, code_str = extract_and_execute_code(self.result)

        if self.need_check:
            self.count = 0
            inter_code_str = code_str
            self.inter_result = self.final_result

            logging.info("-" * 40)
            logging.info("step4: Debug the code!")
            logging.info("-" * 40)

            while (
                ('An error occurred' in str(self.inter_result))
                or (self.inter_result == '')
                or (self.inter_result is None)
                or (str(self.inter_result) == 'None')
            ):
                if self.count > 0:
                    logging.warning("Max debug retries reached. Proceeding with last result.")
                    break

                inter_input = (
                    f"User_input:{self.user_input}\n"
                    f"{inter_code_str}\n"
                    f"{self.inter_result}"
                )
                logging.info(f"Code error on attempt {self.count}. Calling coder.")
                corrected = coder.generate_reply(inter_input)
                self.inter_result, inter_code_str = extract_and_execute_code(corrected)
                self.count += 1

            self.final_result = self.inter_result

            self.code_str = inter_code_str
            if self.code_str:
                self.stats = get_model_stats_from_code(self.code_str)
            logging.info(self.code_str)

    def reason_run(self):
        start = time.perf_counter()
        self.template_retrieve()
        tem = time.perf_counter()
        self.reason()
        end = time.perf_counter()
        logging.info(f"Template retrieval: {tem - start:.2f}s | Reasoning: {end - tem:.2f}s")
        return self.problem_type, self.dag_end, self.final_result

    def dynamic_adjustment(self, solution_step: str, truth,
                           dag_update_min_steps: int = 200,
                           dag_update_eps_threshold: float = 0.5,
                           eval_mode: bool = False):
        self.template_retrieve()
        self.reason()

        logging.info("-" * 40)
        logging.info("step 5: template dynamic_adjustment!")
        logging.info("-" * 40)

        update_flag = False
        value = extract_objective(self.final_result)
        accuracy = bool_accuracy(value, truth)
        subtype = None

        if not accuracy:

            if eval_mode:
                logging.info(
                    "Accuracy check failed during eval probe — "
                    "dag update skipped (eval_mode=True)."
                )
                return update_flag, self.problem_type, subtype

            dqn_steps = self.template_matcher.dqn_agent.train_steps
            epsilon   = self.template_matcher.dqn_agent.epsilon
            steps_ok  = dqn_steps >= dag_update_min_steps
            eps_ok    = epsilon  <= dag_update_eps_threshold

            if not (steps_ok and eps_ok):
                reason_parts = []
                if not steps_ok:
                    reason_parts.append(
                        f"steps={dqn_steps}/{dag_update_min_steps}"
                    )
                if not eps_ok:
                    reason_parts.append(
                        f"epsilon={epsilon:.3f}>{dag_update_eps_threshold}"
                    )
                logging.info(
                    f"Accuracy check failed, but dag update DEFERRED "
                    f"({', '.join(reason_parts)})."
                )
                return update_flag, self.problem_type, subtype

            update_flag = True
            logging.info(
                f"Accuracy check failed (DQN steps={dqn_steps} >= "
                f"{dag_update_min_steps}, epsilon={epsilon:.3f} <= "
                f"{dag_update_eps_threshold}). Starting correction."
            )

            logging.info("-" * 40)
            logging.info("step 5.1: formulate problem type and description!")
            logging.info("-" * 40)
            subtype, sub_description = self.template_matcher.formulate_problem(
                self.user_input, self.problem_type
            )

            logging.info("-" * 40)
            logging.info("step 5.2: collect template from solution step!")
            logging.info("-" * 40)

            new_node_id = self.template_matcher.template_collect(
                self.user_input, subtype, sub_description, solution_step
            )

            logging.info("-" * 40)
            logging.info("step 5.3: adjust dag structure!")
            logging.info("-" * 40)

            self.template_matcher.dag_adjustment(
                self.problem_type,
                subtype,
                sub_description,
                new_node_id
            )
        else:
            logging.info("Accuracy check passed. No template update needed.")

        return update_flag, self.problem_type, subtype
