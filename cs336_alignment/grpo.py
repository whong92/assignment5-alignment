from typing import Callable, Literal
from torch import Tensor
import pandas as pd
import numpy as np
import torch

# from vllm import LLM, SamplingParams
# from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
# import wandb

# GRPO_SAMPLING_PARAMS = SamplingParams(
#     temperature=1.0,
#     top_p=1.0,
#     max_tokens=1024,
#     stop=["</answer>"],
#     include_stop_str_in_output=True,
#     # since sampled tokens always returns, this should get us just the log prob of the sampled token
#     # easy.
#     logprobs=0,
#     prompt_logprobs=0,
# )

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


# def grpo_rollout(
#     model: PreTrainedModel,
#     vllm_instance: LLM,
#     eval_sampling_params: SamplingParams,
#     output_path: str,
#     wandb_run: wandb.Run,
#     expert_iteration_config: ExpertIterationConfig,
#     expert_iteration: int,
# ) -> None:
#     eval_inputs = get_math_benchmark_eval_inputs(
#         prompt_template=prompt_template,
#         split="train",
#     )

#     num_data_to_sample = min(expert_iteration_config.data_batch_size, len(eval_inputs))
#     selected_indices = np.random.choice(len(eval_inputs), num_data_to_sample, replace=False)
#     eval_inputs_selected = [
#         eval_inputs[i]
#         for _ in range(expert_iteration_config.num_rollouts)
#         for i in selected_indices
#     ]

#     load_policy_into_vllm_instance(
#         model,
#         vllm_instance
#     )
#     eval_results = evaluate_vllm(
#         vllm_model=vllm_instance,
#         reward_fn=r1_zero_reward_fn,
#         eval_inputs=eval_inputs_selected,
#         eval_sampling_params=eval_sampling_params
#     )

#     eval_inputs_df = pd.DataFrame.from_records([e.model_dump() for e in eval_inputs_selected])
#     rewards_df = pd.DataFrame.from_records([r.reward_fn_output for r in eval_results])
#     generated_outputs_df = pd.DataFrame.from_records([r.generation_output.model_dump() for r in eval_results])
#     combined_df = pd.concat([eval_inputs_df, rewards_df, generated_outputs_df], axis=1)
#     good_outputs = combined_df.loc[
#         combined_df['reward'] > 0, ['prompt', 'text_output']
#     ].rename(columns={'prompt': 'input', 'text_output': 'output'})

#     good_outputs_json = good_outputs.to_dict(orient='records')

#     with open(output_path, "w") as fp:
#         for record in good_outputs_json:
#             fp.write(f"{json.dumps(record)}\n")