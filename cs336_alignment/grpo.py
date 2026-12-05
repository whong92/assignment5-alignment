from typing import Callable, Literal
from torch import Tensor
import pandas as pd
import numpy as np
import torch

from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
import wandb
from cs336_alignment.train import MODEL_NAME
from cs336_alignment.utils import (
    EvalInput
)
from functools import partial

def compute_group_normalized_rewards_from_raw_rewards(
    rewards_df: pd.DataFrame,
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """
    Expects a single-columned rewards_df with a float-valued rewards column
    """
    # assign groups
    num_groups = int(len(rewards_df) / group_size)
    rewards_df['group'] = np.concatenate([
        np.repeat(g, group_size) for g in range(num_groups)
    ])

    # compute mean and standard per group
    grouped_rewards = rewards_df.groupby('group', as_index=False)
    mean_rewards = grouped_rewards.mean().rename(columns={'reward': 'mean'})
    std_rewards = grouped_rewards.std().rename(columns={'reward': 'std'})

    # normalize
    rewards_df = rewards_df.merge(mean_rewards, on='group', how='left')
    rewards_df = rewards_df.merge(std_rewards, on='group', how='left')
    rewards_df['advantage'] = rewards_df['reward'] - rewards_df['mean']
    if normalize_by_std:
        rewards_df['advantage'] /= (rewards_df['std'] + advantage_eps)
    return Tensor(rewards_df['advantage']), Tensor(rewards_df['reward']), {}


def compute_group_normalized_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    # put into df
    rewards_df = pd.DataFrame.from_records([
        reward_fn(response, gt)
        for response, gt in
        zip(rollout_responses, repeated_ground_truths)
    ])[['reward']]

    return compute_group_normalized_rewards_from_raw_rewards(
        rewards_df,
        group_size,
        advantage_eps,
        normalize_by_std,
    )


def compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: Tensor,
    policy_log_probs: Tensor,
) -> Tensor:
    return - raw_rewards_or_advantages * policy_log_probs


def compute_grpo_clip_loss(
    advantages: Tensor,
    policy_log_probs: Tensor,
    old_log_probs: Tensor,
    cliprange: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    p = torch.exp(policy_log_probs) / torch.exp(old_log_probs)
    pA = advantages * p
    p_clip = torch.clip(
        p, 1 - cliprange, 1 + cliprange
    )
    p_clipA = advantages * p_clip
    return -torch.minimum(pA, p_clipA), {}



def compute_policy_gradient_loss(
    policy_log_probs: Tensor,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: Tensor | None = None,
    advantages: Tensor | None = None,
    old_log_probs: Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:

    if loss_type == "no_baseline":
        assert raw_rewards is not None
        return compute_naive_policy_gradient_loss(
            raw_rewards_or_advantages=raw_rewards,
            policy_log_probs=policy_log_probs,
        ), {}

    if loss_type == "reinforce_with_baseline":
        assert advantages is not None
        return compute_naive_policy_gradient_loss(
            raw_rewards_or_advantages=advantages,
            policy_log_probs=policy_log_probs
        ), {}

    if loss_type == "grpo_clip":
        assert old_log_probs is not None
        assert cliprange is not None
        return compute_grpo_clip_loss(
            advantages=advantages,
            policy_log_probs=policy_log_probs,
            old_log_probs=old_log_probs,
            cliprange=cliprange,
        )


def masked_mean(
    tensor: Tensor,
    mask: Tensor,
    dim: int | None= None,
) -> torch.Tensor:
    tensor_summed = torch.sum(tensor * mask, dim=dim)
    mask_summed = torch.sum(mask, dim=dim)
    return tensor_summed / mask_summed


def grpo_microbatch_train_step(
    policy_log_probs: Tensor,
    response_mask: Tensor,
    gradient_accumulation_steps: int,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: Tensor | None = None,
    advantages: Tensor | None = None,
    old_log_probs: Tensor | None = None,
    cliprange: float | None= None,
) -> tuple[Tensor, dict[str, Tensor]]:
    per_token_loss, metadata = compute_policy_gradient_loss(
        loss_type=loss_type,
        raw_rewards=raw_rewards,
        advantages=advantages,
        policy_log_probs=policy_log_probs,
        cliprange=cliprange,
        old_log_probs=old_log_probs,
    )
    loss = torch.mean(masked_mean(per_token_loss, response_mask, dim=1)) / gradient_accumulation_steps
    loss.backward()
    return loss, metadata


from typing import Self
from pydantic import BaseModel, model_validator, computed_field
from importlib.resources import read_text
from cs336_alignment import prompts
from cs336_alignment.utils import (
    EvalResult,
    get_math_benchmark_eval_inputs
)
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.eval_vllm import (
    evaluate_vllm,
    load_policy_into_vllm_instance,
    generate_eval_results,
    generate_outputs_for_eval
)
import json
import os
import yaml
from cs336_alignment.train import data_setup, AdamWClipped

from cs336_alignment.eval_vllm import (
    evaluate_vllm,
    policy_to_vllm_model,
    init_vllm,
    load_policy_into_vllm_instance
)
from torch.utils.data import Dataset, DataLoader
from cs336_alignment.utils import tokenize_prompt_and_output, sample_and_format_tokens
from transformers import PreTrainedTokenizerBase

prompt_template = read_text(prompts, "r1_zero.prompt")


class MathGRPODatasetFromFile(Dataset):
    def __init__(self, path: str):
        self.data: list[dict[str, str]] = []
        with open(path, "r") as fp:
            for line in fp.readlines():
                self.data.append(json.loads(line))
        self.data = self.data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]


def tokenize_prompt_and_output_grpo(
    prompt_strs: list[str],
    vllm_output_labels: list[list[int]],
    vllm_logprobs: list[float],
    tokenizer: PreTrainedTokenizerBase,
    max_seq_token_len: int | None = None,
):
    pad_token = tokenizer.pad_token_id
    prompt_tokens = tokenizer(prompt_strs, return_length=True)['input_ids']

    return sample_and_format_tokens(
        prompt_tokens=prompt_tokens,
        output_tokens=vllm_output_labels,
        pad_token=pad_token,
        max_seq_token_len=max_seq_token_len,
        log_probs=vllm_logprobs
    )


"""
{
    "input": "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: Emily has a bag which contains only blue and green marbles.  She knows that the ratio of green marbles to blue marbles in the bag is $3$ to $1$ and that the bag contains a total of $60$ marbles.  How many of the marbles in the bag are blue?\nAssistant: <think>", "text_output": "The ratio of green marbles to blue marbles is $3:1$</think> <answer> $15$ </answer>", "reward": 1.0, 
    "log_probs_output": [-3.42673659324646, -0.5691244602203369, -0.1784588247537613, -0.18887969851493835, -0.47787272930145264, -0.0005171154043637216, -0.02677338756620884, -0.020958853885531425, -0.059356439858675, -0.00011634149996098131, -0.2720237076282501, -0.4504334628582001, -0.003334559267386794, -1.5284628868103027, -0.0272010937333107, -1.3981349468231201, -1.131115198135376, -0.030416714027523994, -0.3030817210674286, -0.2022503763437271, -0.0021228890400379896, -0.3709796965122223, -1.415266513824463, -0.11193232983350754, -0.01549878716468811, -0.04938201606273651, -0.7966800332069397, -0.0002803409588523209, -1.2671520709991455], 
    "token_output": [785, 11341, 315, 6176, 3594, 38763, 311, 6303, 3594, 38763, 374, 400, 18, 25, 16, 3, 522, 26865, 29, 366, 9217, 29, 400, 16, 20, 3, 690, 9217, 397], 
    "advantages": 1.620181679725647
}

"""
def math_grpo_collate_fn(
    batch: list[dict[str, str]],
    tokenizer: PreTrainedTokenizerBase,
    max_seq_token_len: int | None = None
) -> dict[str, torch.Tensor]:
    tensorized_row = tokenize_prompt_and_output_grpo(
        prompt_strs = [b["input"] for b in batch],
        tokenizer=tokenizer,
        max_seq_token_len=max_seq_token_len,
        vllm_output_labels=[b["token_output"] for b in batch],
        vllm_logprobs=[b["log_probs_output"] for b in batch]
    )
    tensorized_row["advantages"] = torch.as_tensor(
        [b["advantages"] for b in batch],
        dtype=torch.float32
    )
    return tensorized_row


def make_math_grpo_collate_fn(
    tokenizer: PreTrainedTokenizerBase,
    max_seq_token_len: int | None = None
) -> Callable[[list[dict[str, str]]], dict[str, torch.Tensor]]:
    return partial(math_grpo_collate_fn, tokenizer=tokenizer, max_seq_token_len=max_seq_token_len)



def data_setup(dataset_path: str, batch_size: int, max_seq_token_len: int) -> DataLoader:
    dataset = MathGRPODatasetFromFile(path=dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_math_grpo_collate_fn(
            tokenizer=tokenizer, 
            max_seq_token_len=max_seq_token_len
        ),
    )
    return dataloader



class GRPOConfig(BaseModel):
    n_grpo_steps: int = 200
    learning_rate: float = 1e-5
    advantage_eps: float = 1e-6
    rollout_batch_size: int = 256
    group_size: int = 8
    sampling_temperature: float = 1.0
    sampling_min_tokens: int = 4 # As in Expiter, disallow empty string responses
    sampling_max_tokens: int = 1024
    epochs_per_rollout_batch: int = 1 # On-policy
    train_batch_size: int = 256 # On-policy
    gradient_accumulation_steps: int = 128 # microbatch size is 2, will fit on H100
    gpu_memory_utilization: float = 0.85
    loss_type: Literal[
        "no_baseline",
        "reinforce_with_baseline",
        "grpo_clip",
    ] = "reinforce_with_baseline"
    use_std_normalization: bool = True

    @computed_field
    @property
    def micro_train_batch_size(self) -> int:
        return self.train_batch_size // self.gradient_accumulation_steps

    @computed_field
    @property
    def n_prompts_per_rollout_batch(self) -> int:
        return self.rollout_batch_size // self.group_size

    @computed_field
    @property
    def n_microbatches_per_rollout_batch(self) -> int:
        return self.rollout_batch_size // self.micro_train_batch_size

    @model_validator(mode="after")
    def check_order(self) -> Self:
        assert self.train_batch_size % self.gradient_accumulation_steps == 0, (
            "train_batch_size must be divisible by gradient_accumulation_steps"
        )
        assert self.rollout_batch_size % self.group_size == 0, (
            "rollout_batch_size must be divisible by group_size"
        )
        assert self.train_batch_size >= self.group_size, (
            "train_batch_size must be greater than or equal to group_size"
        )
        return self


class ExperimentRunConfig(BaseModel):
    grpo_config: GRPOConfig = GRPOConfig()
    dataset_path_rel: str
    output_dir_rel: str
    device_model: str
    device_vllm: str
    base_path: str
    max_seq_tok_len: int
    model_ckpt_path: str | None = None

    @computed_field
    @property
    def dataset_path(self) -> str:
        return os.path.join(self.base_path, self.dataset_path_rel)

    @computed_field
    @property
    def output_dir(self) -> str:
        return os.path.join(self.base_path, self.output_dir_rel)


def eval_vllm_grpo(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    eval_inputs: list[EvalInput],
    eval_sampling_params: SamplingParams
) -> list[EvalResult]:
    generated_outputs = generate_outputs_for_eval(
        vllm_model, eval_inputs, eval_sampling_params
    )
    eval_results = generate_eval_results(
        eval_inputs, generated_outputs, reward_fn
    )
    return eval_results



def grpo_rollout(
    model: PreTrainedModel,
    vllm_instance: LLM,
    eval_sampling_params: SamplingParams,
    output_path: str,
    # wandb_run: wandb.Run,
    config: GRPOConfig,
) -> None:
    eval_inputs = get_math_benchmark_eval_inputs(
        prompt_template=prompt_template,
        split="train",
    )

    selected_indices = np.random.choice(
        len(eval_inputs), config.n_prompts_per_rollout_batch, replace=False
    )
    eval_inputs_selected = [
        eval_inputs[i]
        for i in selected_indices
        for _ in range(config.group_size)
    ]
    load_policy_into_vllm_instance(
        model,
        vllm_instance
    )
    eval_results = evaluate_vllm(
        vllm_model=vllm_instance,
        reward_fn=r1_zero_reward_fn,
        eval_inputs=eval_inputs_selected,
        eval_sampling_params=eval_sampling_params
    )

    eval_inputs_df = pd.DataFrame.from_records([e.model_dump() for e in eval_inputs_selected])
    rewards_df = pd.DataFrame.from_records([r.reward_fn_output for r in eval_results])
    generated_outputs_df = pd.DataFrame.from_records([r.generation_output.model_dump() for r in eval_results])
    combined_df = pd.concat([eval_inputs_df, rewards_df, generated_outputs_df], axis=1)
    combined_df = combined_df[
        ['prompt', 'text_output', 'reward', 'log_probs_output', 'token_output']
    ].rename(columns={'prompt': 'input', 'reward': 'reward'})
    advantages, _, _ = compute_group_normalized_rewards_from_raw_rewards(
        rewards_df=combined_df[['reward']],
        group_size=config.group_size,
        advantage_eps=config.advantage_eps,
        normalize_by_std=config.use_std_normalization
    )
    combined_df['advantages'] = advantages.numpy()

    combined_outputs_json = combined_df.to_dict(orient='records')

    with open(output_path, "w") as fp:
        for record in combined_outputs_json:
            fp.write(f"{json.dumps(record)}\n")


if __name__ == "__main__":
    with open("/workspace/assignment5-alignment/cs336_alignment/grpo_config.yaml", "r") as fp:
        config_dict = yaml.safe_load(fp)
    experiment_config = ExperimentRunConfig(**config_dict)

    GRPO_SAMPLING_PARAMS = SamplingParams(
        temperature=experiment_config.grpo_config.sampling_temperature,
        top_p=1.0,
        min_tokens=experiment_config.grpo_config.sampling_min_tokens,
        max_tokens=experiment_config.grpo_config.sampling_max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True,
        # since sampled tokens always returns, this should get us just the log prob of the sampled token
        # easy.
        logprobs=0,
    )

    model_path = experiment_config.model_ckpt_path if experiment_config.model_ckpt_path is not None else MODEL_NAME
    # model = AutoModelForCausalLM.from_pretrained(
    #     model_path,
    #     torch_dtype=torch.bfloat16,
    #     attn_implementation="flash_attention_2",
    #     force_download=False
    # ).to(experiment_config.device_model)

    # vllm_instance = init_vllm(
    #     model_path,
    #     device=experiment_config.device_vllm,
    #     seed=42,
    #     gpu_memory_utilization=0.5
    # )

    # rollout_output_path = os.path.join(experiment_config.output_dir, f"grpo_rollout_step_0.jsonl")

    # grpo_rollout(
    #     model=model,
    #     vllm_instance=vllm_instance,
    #     eval_sampling_params=GRPO_SAMPLING_PARAMS,
    #     config=experiment_config.grpo_config,
    #     output_path=rollout_output_path
    # )

    dataloader = data_setup(
        dataset_path="/workspace/output/grpo_rollout_step_0.jsonl",
        batch_size=2,
        max_seq_token_len=experiment_config.max_seq_tok_len,
    )

    for x in dataloader:
        response_masks = x['response_mask']
        labels = x['labels']
        logprobs = x['log_probs']
        input_toks = x['input_ids']
        for inp, r, lab, log in zip(input_toks, response_masks, labels, logprobs):
            print(lab[r][:10])
            print(log[r][:10])
            print(inp[r][:10])
        break



def grpo_train(experiment_config: ExperimentRunConfig):
    if not os.path.exists(experiment_config.output_dir):
        os.makedirs(experiment_config.output_dir, exist_ok=True)

    model_path = experiment_config.model_ckpt_path if experiment_config.model_ckpt_path is not None else MODEL_NAME
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(experiment_config.device_model)

    vllm_instance = init_vllm(
        model_path,
        device=experiment_config.device_vllm,
        seed=experiment_config.sft_config.seed,
    )

    sampling_params = SamplingParams(
        temperature=experiment_config.grpo_config.sampling_temperature,
        top_p=1.0,
        min_tokens=experiment_config.grpo_config.sampling_min_tokens,
        max_tokens=experiment_config.grpo_config.sampling_max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True,
        # since sampled tokens always returns, this should get us just the log prob of the sampled token
        # easy.
        logprobs=0,
        prompt_logprobs=0,
    )

    # re-initialize the optimizer and scheduler at each iteration since we are sft-ing from start each time
    optimizer = AdamWClipped(
        model.parameters(),
        lr=experiment_config.sft_config.lr,
        weight_decay=0.0,
        betas=(0.9, 0.95),
        max_grad_norm=1.0,
    )
    tot_num_steps = 0
    print("Start Training Loop.")
    for grpo_step in range(experiment_config.grpo_config.n_grpo_steps):
        print("Performing GRPO rollout.")
        rollout_output_path = os.path.join(experiment_config.output_dir, f"grpo_step_{grpo_step:03d}.jsonl")
        grpo_rollout(
            model=model,
            vllm_instance=vllm_instance,
            eval_sampling_params=sampling_params,
            config=experiment_config.grpo_config,
            output_path=rollout_output_path
        )
        # TODO: scrap this dataloader for one that will load rewards and ads as well
        # dataloader = data_setup(
        #     dataset_path=rollout_output_path,
        #     batch_size=experiment_config.sft_config.batch_size,
        #     max_seq_token_len=experiment_config.max_seq_tok_len,
        # )
        for inner_epoch in range(experiment_config.grpo_config.epochs_per_rollout_batch):
            # TODO: run evals
            pass