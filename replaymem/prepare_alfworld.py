"""Prepare a workspace-local AdaMEM ALFWorld checkout with explicit experiment knobs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

FAMILIES = (
    "pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place",
)


def manifest(data, split, per_family=None, seed=42):
    groups = {family: [] for family in FAMILIES}
    for game in (data / split).glob("*/*/game.tw-pddl"):
        if "movable" in str(game) or "Sliced" in str(game):
            continue
        raw = game.with_name("traj_data.json")
        if not raw.exists():
            continue
        family = json.loads(raw.read_text(encoding="utf8"))["task_type"]
        if family in groups and json.loads(game.read_text(encoding="utf8")).get("solvable"):
            groups[family].append(game.relative_to(data).as_posix())
    selected = []
    for family, items in groups.items():
        if per_family is not None and len(items) < per_family:
            raise ValueError(f"{split}: {family} has only {len(items)} eligible games")
        ordered = sorted(items, key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).digest())
        selected.extend(ordered[:per_family])
    return selected


def prepare(src, dst):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    def edit(name, replacements):
        path = dst / name
        contents = path.read_text(encoding="utf8")
        for old, new in replacements:
            if old not in contents:
                raise ValueError(f"{path}: patch anchor missing: {old!r}")
            contents = contents.replace(old, new)
        path.write_text(contents, encoding="utf8")

    edit("utils.py", [
        ("import ray\n", ""),
        ("@ray.remote\n", ""),
        ("            if not ray.is_initialized():\n                ray.init()\n", ""),
        ("RetrievalService.remote(selected_mem_type, split=split)", "RetrievalService(selected_mem_type, split=split)"),
        ("ray.get(service.query.remote(q, topk=topk))", "service.query(q, topk=topk)"),
        ('EMB_VLLM_SERVER = os.environ["EMB_VLLM_SERVER"]',
         'EMB_VLLM_SERVER = os.environ.get("EMB_VLLM_SERVER", "127.0.0.1")'),
        ('API_KEY  = "EMPTY"', 'API_KEY = os.environ.get("OPENAI_API_KEY", "EMPTY")'),
        ('all_embs = []', '''model = os.environ.get("EMBEDDING_MODEL", model)
    batch_size = min(batch_size, int(os.environ.get("EMBEDDING_BATCH_SIZE", batch_size)))
    max_chars = int(os.environ.get("EMBEDDING_MAX_CHARS", "0"))
    if max_chars > 0:
        half = max_chars // 2
        texts = [text if len(text) <= max_chars else text[:half] + "\\n...\\n" + text[-half:] for text in texts]
    all_embs = []'''),
    ])
    edit("agent_system/environments/prompts/alfworld.py", [
        ("<think>", "<rationale>"),
        ("</think>", "</rationale>"),
        ("You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <rationale> </rationale> tags. ",
         "Use a single short sentence in <rationale> </rationale> tags."),
    ])
    edit("examples/prompt_agent/gpt4o_alfworld.py", [
        ("r'<think>(.*?)</think>'", "r'<rationale>(.*?)</rationale>'"),
        ("    async def get_action_from_gpt(self, obs):",
         """    async def get_action_from_gpt(self, obs):
        obs += ("\\nOutput the required <action> and any requested memory or refresh decision tags first. "
                "Then give one short rationale sentence and stop.")"""),
        ("    async def get_strategy_from_gpt(self, obs):",
         """    async def get_strategy_from_gpt(self, obs):
        obs += ("\\nOutput the requested <strategy> block first. Keep it concise. "
                "Then give one short rationale sentence and stop.")"""),
        ('                raise RuntimeError(f"Empty response {resp} from {ip_addr} for prompt: {obs}")',
         '                logging.warning("Empty policy response; using look.")\n                return "<action>look</action>", time.time() - start_time'),
        ('                raise RuntimeError(f"Empty response {resp} from strategy server {ip_addr} for prompt: {obs}")',
         '                logging.warning("Empty strategy response; using direct observation.")\n                return "<strategy>Use the current observation to choose a valid action.</strategy>", time.time() - start_time'),
        ('seed=1, env_num=env_num, group_n=group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)',
         'seed=1, env_num=env_num, group_n=group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker, start_idx=start_idx)'),
        ('start_idx=(batch_start if split != "train" else 0),', 'start_idx=batch_start,'),
        ('test_times = 1000 if split == "train"', 'test_times = int(os.environ.get("TRAIN_ROLLOUTS", "1000")) if split == "train"'),
        ('steps = trajs[idx]["steps"]', 'steps = batch_trajs[idx]["steps"]'),
        ("step.get('observation', 'N/A')", "step.get('curr_prompt', 'N/A').split('Your admissible actions')[0].rsplit('your current observation is:', 1)[-1][-1200:]"),
        ("step.get('action', 'N/A')", "step.get('curr_action', 'N/A')"),
        ('                    extra_body={"min_tokens": 128}, ',
         '                    seed=int(os.environ.get("ALF_MODEL_SEED", "42")),'),
        ('        self.temperature = float(os.environ.get("TEMPERATURE", 0.7))',
         '''        self.temperature = float(os.environ.get("TEMPERATURE", 0.7))
        self.max_tokens = int(os.environ.get("ACTION_MAX_TOKENS", self.max_tokens))
        self.strategy_max_tokens = int(os.environ.get("STRATEGY_MAX_TOKENS", self.strategy_max_tokens))'''),
        ('            # Note: vLLM may not provide usage info, so we skip cost tracking for vLLM',
         '            if resp.usage is not None: self.track_api_cost(resp)'),
        ('    # Log API cost summary if using OpenAI backend\n    if agent.backend == "openai":',
         '    # Record usage from either OpenAI-compatible backend.\n    if agent.total_input_tokens:'),
        ('"round_idx": test_idx} for i in range(current_batch_size)]',
         '"round_idx": test_idx, "game_id": infos[i]["extra.gamefile"]} for i in range(current_batch_size)]'),
        ('            # Accumulate this batch', '''            for path in batch_trajs:
                path["won"] = bool(path["won"])
            # Accumulate this batch'''),
    ])
    edit("agent_system/environments/env_package/alfworld/envs.py", [
        ("import ray\n", ""),
        ("        if not ray.is_initialized():\n            ray.init()\n", ""),
        ("        env_worker = ray.remote(**resources_per_worker)(AlfworldWorker)", "        env_worker = AlfworldWorker"),
        ("worker = env_worker.remote(", "worker = env_worker("),
        ("worker.step.remote(", "worker.step("),
        ("worker.reset.remote()", "worker.reset()"),
        ("worker.getobs.remote()", "worker.getobs()"),
        ("ray.get(futures)", "futures"),
        ("ray.kill(worker)", "worker.env.close()"),
        ('import os', 'import os\nimport json\nfrom pathlib import Path'),
        ('        # Get available game files', '''        manifest = os.environ.get("ALF_GAME_MANIFEST")
        if manifest:
            with open(manifest, encoding="utf8") as source:
                ids = json.load(source)["train" if is_train else eval_dataset]
            by_id = {"/".join(Path(game).parts[-4:]): game for game in base_env.game_files}
            base_env.game_files = [by_id[game] for game in ids]
        # Get available game files'''),
        ('        if is_train:\n            # Training: multiple workers',
         '        if is_train and not manifest:\n            # Training: multiple workers'),
    ])
    edit("agent_system/environments/env_manager.py", [
        ('        self.extract_task(text_obs)\n', '''        self.extract_task(text_obs)
        if self.memory_type == "synapse":
            self.episode_examples = [
                get_top_k_memories(task, topk=self.top_k, memory_type="synapse")
                for task in self.tasks
            ]
'''),
        ('        env_history_length = 50', '        env_history_length = int(os.environ.get("ALF_HISTORY_STEPS", "50"))'),
        ('            if self.memory_type == "step_strategy":', '''            if self.memory_type == "synapse":
                examples = "\\n\\n".join(content for content, _ in self.episode_examples[i])
                examples = truncate_middle_text(examples, compute_dynamic_retrieval_max_chars(obs))
                obs += f"\\n\\nHere are some task solving trajectories on similar tasks:\\n{examples}"
            elif self.memory_type == "step_strategy":'''),
    ])
    for builder in ("build_index.py", "build_index_traj_level.py"):
        edit(builder, [
            ('traj_file = f"logs/{dataset_name}_old/{base_model_safe}/traj_train.json"',
             'traj_file = os.environ.get("ALF_TRAIN_TRAJECTORIES") or f"logs/{dataset_name}_old/{base_model_safe}/traj_train.json"'),
            *([("keys[10]", "keys[0]"), ("values[10]", "values[0]")] if "traj_level" in builder else []),
        ])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="command",required=True)
    patch=commands.add_parser("patch")
    patch.add_argument("source",type=Path)
    patch.add_argument("target",type=Path)
    pick=commands.add_parser("manifest")
    pick.add_argument("dataset",type=Path)
    pick.add_argument("output",type=Path)
    pick.add_argument("--train-per-family",type=int,default=3)
    pick.add_argument("--eval-per-family",type=int,default=2)
    pick.add_argument("--seed",type=int,default=42)
    args=cli.parse_args()
    if args.command=="patch":
        prepare(args.source,args.target)
    else:
        data={
            "train": manifest(args.dataset,"train",args.train_per_family,args.seed),
            "eval_out_of_distribution": manifest(args.dataset,"valid_unseen",args.eval_per_family,args.seed),
        }
        with args.output.open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2)
        print({key:len(value) for key,value in data.items()})


if __name__=="__main__":
    main()
