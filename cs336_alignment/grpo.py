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
    p = torch.exp(policy_log_probs - old_log_probs)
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


def masked_normalize(
    tensor: Tensor,
    mask: Tensor,
    dim: int | None= None,
    normalize_constant: float = 1.0,
) -> torch.Tensor:
    tensor_summed = torch.sum(tensor * mask, dim=dim)
    return tensor_summed / normalize_constant


def grpo_microbatch_train_step(
    policy_log_probs: Tensor,
    response_mask: Tensor,
    gradient_accumulation_steps: int,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: Tensor | None = None,
    advantages: Tensor | None = None,
    old_log_probs: Tensor | None = None,
    cliprange: float | None= None,
    normalization_type: Literal["masked_mean", "masked_normalize"] = "masked_mean",
) -> tuple[Tensor, dict[str, Tensor]]:
    per_token_loss, metadata = compute_policy_gradient_loss(
        loss_type=loss_type,
        raw_rewards=raw_rewards,
        advantages=advantages,
        policy_log_probs=policy_log_probs,
        cliprange=cliprange,
        old_log_probs=old_log_probs,
    )
    if normalization_type == "masked_mean":
        loss = torch.mean(masked_mean(per_token_loss, response_mask, dim=1)) / gradient_accumulation_steps
    elif normalization_type == "masked_normalize":
        seq_lens = torch.sum(response_mask, dim=1)
        normalization_constant = torch.max(seq_lens)
        loss = torch.mean(masked_normalize(per_token_loss, response_mask, dim=1, normalize_constant=normalization_constant)) / gradient_accumulation_steps
    else:
        raise ValueError(f"Invalid normalization type: {normalization_type}")

    loss.backward()
    return loss, metadata


from typing import Self
from pydantic import BaseModel, model_validator, computed_field
from importlib.resources import read_text
from cs336_alignment import prompts
from cs336_alignment.utils import (
    get_math_benchmark_eval_inputs,
    get_response_log_probs,
    sample_and_format_tokens,
)
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.eval_vllm import (
    evaluate_vllm,
    init_vllm,
    load_policy_into_vllm_instance,
)
from cs336_alignment.train import (
    AdamWClipped,
    WANDB_PROJECT,
    eval_model_and_save_results_to_dir,
)
import argparse
import json
import os
import yaml
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerBase
from pathlib import Path
from tqdm import tqdm

prompt_template = read_text(prompts, "r1_zero.prompt")


class MathGRPODatasetFromFile(Dataset):
    def __init__(self, path: str | Path):
        self.data: list[dict[str, str]] = []
        with open(path, "r") as fp:
            for line in fp.readlines():
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]


def tokenize_prompt_and_output_grpo(
    prompt_strs: list[str],
    vllm_output_labels: list[list[int]],
    vllm_logprobs: list[list[float]],
    tokenizer: PreTrainedTokenizerBase,
):
    pad_token = tokenizer.pad_token_id
    prompt_tokens = tokenizer(prompt_strs, return_length=True)['input_ids']

    return sample_and_format_tokens(
        prompt_tokens=prompt_tokens,
        output_tokens=vllm_output_labels,
        pad_token=pad_token,
        max_seq_token_len=None,
        log_probs=vllm_logprobs
    )


def math_grpo_collate_fn(
    batch: list[dict[str, str]],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    tensorized_row = tokenize_prompt_and_output_grpo(
        prompt_strs=[b["input"] for b in batch],
        tokenizer=tokenizer,
        vllm_output_labels=[b["token_output"] for b in batch],
        vllm_logprobs=[b["log_probs_output"] for b in batch],
    )
    tensorized_row["advantages"] = torch.as_tensor(
        [b["advantages"] for b in batch],
        dtype=torch.float32
    )
    tensorized_row["reward"] = torch.as_tensor(
        [b["reward"] for b in batch],
        dtype=torch.float32
    )
    return tensorized_row


def make_math_grpo_collate_fn(
    tokenizer: PreTrainedTokenizerBase,
) -> Callable[[list[dict[str, str]]], dict[str, torch.Tensor]]:
    return partial(math_grpo_collate_fn, tokenizer=tokenizer)


def data_setup(
    dataset_path: str | Path,
    batch_size: int,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> DataLoader:
    dataset = MathGRPODatasetFromFile(path=dataset_path)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_math_grpo_collate_fn(tokenizer=tokenizer),
    )
    return dataloader


class GRPOConfig(BaseModel):
    n_grpo_steps: int
    learning_rate: float
    advantage_eps: float
    rollout_batch_size: int
    group_size: int
    sampling_temperature: float
    sampling_min_tokens: int
    sampling_max_tokens: int
    epochs_per_rollout_batch: int
    train_batch_size: int
    gradient_accumulation_steps: int
    gpu_memory_utilization: float
    loss_type: Literal[
        "no_baseline",
        "reinforce_with_baseline",
        "grpo_clip",
    ]
    use_std_normalization: bool
    grpo_clip: float
    seed: int
    eval_every_n_steps: int
    normalization_type: Literal["masked_mean", "masked_normalize"]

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
        assert self.eval_every_n_steps >= 1, (
            "eval_every_n_steps must be at least 1"
        )
        return self


class ExperimentRunConfig(BaseModel):
    grpo_config: GRPOConfig
    output_dir_rel: str
    device_model: str
    device_vllm: str
    base_path: str
    model_path: str

    @computed_field
    @property
    def output_dir(self) -> str:
        return os.path.join(self.base_path, self.output_dir_rel)


def run_grpo_epoch_train(
    model: PreTrainedModel,
    dataloader: DataLoader,
    optimizer: AdamWClipped,
    run: wandb.Run,
    experiment_config: ExperimentRunConfig,
    num_train_steps_so_far: int,
) -> int:
    grpo_config = experiment_config.grpo_config
    total_num_samples = len(dataloader.dataset)
    num_samples_seen = 0
    tot_num_steps = num_train_steps_so_far
    for idx, data in tqdm(enumerate(dataloader), total=len(dataloader)):
        input_ids = data['input_ids'].to(experiment_config.device_model)
        labels = data['labels'].to(experiment_config.device_model)
        response_mask = data['response_mask'].to(experiment_config.device_model)
        raw_rewards = data['reward'].unsqueeze(dim=1).to(experiment_config.device_model)
        advantages = data['advantages'].unsqueeze(dim=1).to(experiment_config.device_model)
        old_log_probs = data['log_probs'].to(experiment_config.device_model)
        # Forward pass.
        ret = get_response_log_probs(
            model,
            input_ids=input_ids,
            labels=labels,
        )
        policy_log_probs = ret['log_probs']
        loss, _ = grpo_microbatch_train_step(
            policy_log_probs=policy_log_probs,
            response_mask=response_mask,
            gradient_accumulation_steps=grpo_config.gradient_accumulation_steps,
            loss_type=grpo_config.loss_type,
            raw_rewards=raw_rewards,
            advantages=advantages,
            old_log_probs=old_log_probs,
            cliprange=grpo_config.grpo_clip,
            normalization_type=grpo_config.normalization_type,
        )

        run.log({"loss": loss.cpu().item()}, step=tot_num_steps)
        tot_num_steps += 1

        num_samples_seen += len(input_ids)
        if ((idx + 1) % grpo_config.gradient_accumulation_steps == 0) or (num_samples_seen == total_num_samples):
            # Update weights every `gradient_accumulation_steps` batches.
            optimizer.step()
            # Zero gradients every `gradient_accumulation_steps` batches.
            optimizer.zero_grad()
    return tot_num_steps


def eval_model_and_save_results_grpo(
    model: PreTrainedModel,
    vllm_instance: LLM,
    run: wandb.Run,
    experiment_config: ExperimentRunConfig,
    grpo_step: int,
    step: int,
    eval_inputs: list[EvalInput] | None = None,
) -> None:
    eval_model_and_save_results_to_dir(
        model=model,
        vllm_instance=vllm_instance,
        run=run,
        output_dir=experiment_config.output_dir,
        artifact_file_name=f"{run.name}-grpo-step-{grpo_step:03d}",
        step=step,
        eval_inputs=eval_inputs,
    )


def grpo_rollout(
    model: PreTrainedModel,
    vllm_instance: LLM,
    eval_sampling_params: SamplingParams,
    output_path: str | Path,
    config: GRPOConfig,
    eval_inputs: list[EvalInput] | None = None,
) -> dict[str, float]:
    if eval_inputs is None:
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
        rewards_df=combined_df[['reward']].copy(),
        group_size=config.group_size,
        advantage_eps=config.advantage_eps,
        normalize_by_std=config.use_std_normalization
    )
    combined_df['advantages'] = advantages.numpy()

    combined_outputs_json = combined_df.to_dict(orient='records')

    with open(output_path, "w") as fp:
        for record in combined_outputs_json:
            fp.write(f"{json.dumps(record)}\n")

    rollout_metrics = {
        f"rollout/{col}": float(rewards_df[col].mean())
        for col in rewards_df.columns
    }
    rollout_metrics["rollout/mean_response_tokens"] = float(
        np.mean([len(r.generation_output.token_output) for r in eval_results])
    )
    return rollout_metrics


def grpo_train(experiment_config: ExperimentRunConfig) -> None:
    grpo_config = experiment_config.grpo_config
    os.makedirs(experiment_config.output_dir, exist_ok=True)

    np.random.seed(grpo_config.seed)
    torch.manual_seed(grpo_config.seed)

    run = wandb.init(
        entity="wai-ong11",
        project=WANDB_PROJECT,
        config=experiment_config.model_dump(mode="json"),
    )

    try:
        grpo_sampling_params = SamplingParams(
            temperature=grpo_config.sampling_temperature,
            top_p=1.0,
            min_tokens=grpo_config.sampling_min_tokens,
            max_tokens=grpo_config.sampling_max_tokens,
            stop=["</answer>"],
            include_stop_str_in_output=True,
            # since sampled tokens always returns, this should get us just the log prob of the sampled token
            logprobs=0,
        )

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            experiment_config.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).to(experiment_config.device_model)

        optimizer = AdamWClipped(
            model.parameters(),
            lr=grpo_config.learning_rate,
            weight_decay=0.0,
            betas=(0.9, 0.95),
            max_grad_norm=1.0,
        )

        vllm_instance = init_vllm(
            experiment_config.model_path,
            device=experiment_config.device_vllm,
            seed=grpo_config.seed,
            gpu_memory_utilization=grpo_config.gpu_memory_utilization,
        )

        train_eval_inputs = get_math_benchmark_eval_inputs(
            prompt_template=prompt_template,
            split="train",
        )
        test_eval_inputs = get_math_benchmark_eval_inputs(
            prompt_template=prompt_template,
            split="test",
        )

        tot_num_steps = 0
        print("Start Training Loop.")
        for grpo_step in range(grpo_config.n_grpo_steps):
            if grpo_step % grpo_config.eval_every_n_steps == 0:
                print(f"Evaluating at GRPO step {grpo_step}.")
                eval_model_and_save_results_grpo(
                    model=model,
                    vllm_instance=vllm_instance,
                    run=run,
                    experiment_config=experiment_config,
                    grpo_step=grpo_step,
                    step=tot_num_steps,
                    eval_inputs=test_eval_inputs,
                )

            print(f"Performing GRPO rollout at step {grpo_step}.")
            rollout_output_path = Path(experiment_config.output_dir, f"grpo_step_{grpo_step:03d}.jsonl")
            rollout_metrics = grpo_rollout(
                model=model,
                vllm_instance=vllm_instance,
                eval_sampling_params=grpo_sampling_params,
                config=grpo_config,
                output_path=rollout_output_path,
                eval_inputs=train_eval_inputs,
            )
            run.log(rollout_metrics, step=tot_num_steps)

            dataloader = data_setup(
                dataset_path=rollout_output_path,
                batch_size=grpo_config.micro_train_batch_size,
                tokenizer=tokenizer,
            )
            for _ in range(grpo_config.epochs_per_rollout_batch):
                model.train()
                tot_num_steps = run_grpo_epoch_train(
                    model=model,
                    dataloader=dataloader,
                    optimizer=optimizer,
                    run=run,
                    experiment_config=experiment_config,
                    num_train_steps_so_far=tot_num_steps,
                )

        print("Running final evaluation.")
        eval_model_and_save_results_grpo(
            model=model,
            vllm_instance=vllm_instance,
            run=run,
            experiment_config=experiment_config,
            grpo_step=grpo_config.n_grpo_steps,
            step=tot_num_steps,
            eval_inputs=test_eval_inputs,
        )

        model_output_dir = os.path.join(experiment_config.output_dir, "model")
        os.makedirs(model_output_dir, exist_ok=True)
        model.save_pretrained(model_output_dir)
    finally:
        run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "grpo_config.yaml",
    )
    args = parser.parse_args()
    with open(args.config, "r") as fp:
        config_dict = yaml.safe_load(fp)
    experiment_config = ExperimentRunConfig.model_validate(config_dict)
    grpo_train(experiment_config)