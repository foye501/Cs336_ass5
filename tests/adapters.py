from __future__ import annotations

import os
import json
from typing import Any, Callable, Literal


# Debug flag for SFT dataset instrumentation
DEBUG_SFT = os.environ.get("DEBUG_SFT", "0") == "1"

# Configurable stride for SFT packing
PACK_STRIDE = int(os.environ.get("SFT_PACK_STRIDE", "2"))

import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


def run_tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """Tokenize the prompt and output strings, and construct a mask that is 1
    for the response tokens and 0 for other tokens (prompt or padding).

    Args:
        prompt_strs: list[str], the prompt strings.
        output_strs: list[str], the output strings.
        tokenizer: PreTrainedTokenizer, the tokenizer to use.

    Returns:
        dict[str, torch.Tensor]:
            "input_ids": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                the tokenized prompt and output strings, with the final token sliced off.
            "labels": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                shifted input_ids (i.e., the input_ids without the first token).
            "response_mask": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                a mask on the response tokens in `labels`.
    """
    all_full_ids = []
    all_full_masks = []

    for prompt, output in zip(prompt_strs, output_strs):
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        output_ids = tokenizer(output, add_special_tokens=False).input_ids

        full_ids = prompt_ids + output_ids
        full_mask = [0] * len(prompt_ids) + [1] * len(output_ids)

        all_full_ids.append(torch.tensor(full_ids, dtype=torch.long))
        all_full_masks.append(torch.tensor(full_mask, dtype=torch.long))

    # 1) Pad the full sequences first (so padding tokens are tokenizer.pad_token_id)
    full_ids_padded = torch.nn.utils.rnn.pad_sequence(
        all_full_ids,
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    )
    full_masks_padded = torch.nn.utils.rnn.pad_sequence(
        all_full_masks,
        batch_first=True,
        padding_value=0,
    )

    # 2) Slice for causal LM: inputs are all but last token; labels are all but first token
    input_ids_padded = full_ids_padded[:, :-1]
    labels_padded = full_ids_padded[:, 1:]
    masks_padded = full_masks_padded[:, 1:]  # align with labels (next-token positions)



    return {
        "input_ids": input_ids_padded,
        "labels": labels_padded,
        "response_mask": masks_padded,
    }


def run_compute_group_normalized_rewards(
    reward_fn: Callable,
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute rewards for each group of rollout responses,
    normalized by the group size.

    For more on GRPO, see:
        DeepSeekMath: https://arxiv.org/abs/2402.03300
        DeepSeek-R1: https://arxiv.org/abs/2501.12948

    Args:
        reward_fn: Callable[[str, str], dict[str, float]],
            scores the rollout responses against the ground truths,
            producing a dict with keys
            "reward", "format_reward", and "answer_reward".
        rollout_responses: list[str], rollouts from the policy.
            The length of this list is
            `rollout_batch_size = n_prompts_per_rollout_batch * group_size`.
        repeated_ground_truths: list[str], the ground truths for the examples.
            The length of this list is `rollout_batch_size`,
            because the ground truth for each example is repeated `group_size` times.
        group_size: int, number of rollouts per group.
        advantage_eps: float, epsilon to avoid division by zero
            during group normalization.
        normalize_by_std: bool, whether to normalize the rewards by
            std(rewards).

    Returns:
        tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
            torch.Tensor of shape (rollout_batch_size,):
                group-normalized rewards for each rollout response.
            torch.Tensor of shape (rollout_batch_size,):
                raw rewards for each rollout response.
            dict[str, float]: metadata for the rewards of the rollout batch.
                You may choose what you wish to log here
                (some statistics of the rewards, etc.).
    """
    # Compute per-sample raw rewards and (optionally) some counters
    raw_list = []
    fmt1 = ans1 = corr = 0
    for o, g in zip(rollout_responses, repeated_ground_truths):
        rdict = reward_fn(o, g)
        r = float(rdict.get("reward", 0.0))
        raw_list.append(r)
        # Optional stats if available in the dict
        if int(rdict.get("format_reward", 0)) == 1:
            fmt1 += 1
        if int(rdict.get("answer_reward", 0)) == 1:
            ans1 += 1
        if int(rdict.get("format_reward", 0)) == 1 and int(rdict.get("answer_reward", 0)) == 1:
            corr += 1

    rewards = torch.tensor(raw_list, dtype=torch.float32)
    B = rewards.numel()
    assert B % group_size == 0, "rollout_responses must be an integer multiple of group_size"
    G = group_size
    n_groups = B // G

    # Shape into (n_groups, group_size) so we can normalize within each group
    rewards_g = rewards.view(n_groups, G)

    # Group-wise mean
    mean_g = rewards_g.mean(dim=1, keepdim=True)

    if normalize_by_std:
        # Normalize by group standard deviation (population, correction=0) with epsilon guard
        std_g = rewards_g.std(dim=1, keepdim=True).clamp_min(advantage_eps)
        adv_g = (rewards_g - mean_g) / std_g
    else:
        # Mean-centering only
        adv_g = rewards_g - mean_g

    # Flatten back to (B,)
    advantages = adv_g.reshape(-1)

    # Metadata for logging/monitoring
    meta = {
        "reward/mean": rewards.mean().item(),
        "reward/std": (rewards.std(correction=0).item() if B > 1 else 0.0),
        "reward/min": rewards.min().item(),
        "reward/max": rewards.max().item(),
        "groups": float(n_groups),
        "group_size": float(G),
        "normalize_by_std": float(bool(normalize_by_std)),
        "correct_both": float(corr),
        "format_ok": float(fmt1),
        "answer_ok": float(ans1),
    }

    return advantages,rewards, meta


def run_compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Get the entropy of the logits (i.e., entropy of the final dimension)."""

    log_probs = torch.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)
    # raise NotImplementedError


def run_get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> torch.Tensor:
    """Get the conditional log-probs of the response given the prompt,
        and optionally the entropy of the next token predictions.

    Args:
        model: PreTrainedModel, the model to score.
        input_ids: torch.Tensor of shape (batch_size, sequence_length):
            the tokenized prompt and output.
        labels: torch.Tensor of shape (batch_size, sequence_length):
            shifted input_ids.
        return_token_entropy: bool, whether to return the entropy of the
            next token predictions.

    Returns:
        dict[str, torch.Tensor]:
            "log_probs": torch.Tensor of shape (batch_size, sequence_length):
                the conditional log-probs of the response given the prompt.
                Note that we have not masked out the token indices corresponding
                to the prompt or padding; that is done in the train loop.
            "token_entropy": Optional[torch.Tensor] of shape (batch_size, sequence_length):
                the entropy of the next token predictions. As with the log-probs,
                we have not masked out the token indices corresponding to the prompt
                or padding; that is done in the train loop.
    """
    # attn_mask = (input_ids != getattr(model.config, "pad_token_id", 0)).long()
    outputs = model(input_ids=input_ids)
    logits = outputs.logits

    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    if return_token_entropy:
        probs = log_probs.exp()
        etr =-(probs * log_probs).sum(dim=-1)

        return {"log_probs": token_log_probs, "token_entropy": etr}
    return {"log_probs": token_log_probs, "token_entropy": None}


def run_compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Compute policy gradient loss using either raw rewards or advantages.

    Args:
        raw_rewards_or_advantages: torch.Tensor of shape (batch_size, 1):
            the raw rewards or advantages for each rollout response.
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length):
            the log-probs of the policy.

    Returns:
        torch.Tensor of shape (batch_size, sequence_length):
            the policy gradient per-token loss.
    """
    # raise NotImplementedError
    return -raw_rewards_or_advantages * policy_log_probs

def run_compute_grpo_clip_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the GRPO-Clip loss.

    Args:
        advantages: torch.Tensor of shape (batch_size, 1):
            the advantages for each rollout response.
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length):
            the log-probs of the policy.
        old_log_probs: torch.Tensor of shape (batch_size, sequence_length):
            the log-probs of the old policy.
        cliprange: float, the clip range for the ratio.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]:
            torch.Tensor of shape (batch_size, sequence_length):
                the GRPO-Clip per-token loss.
            dict[str, torch.Tensor]: metadata for the GRPO-Clip loss
                (used to compute clip fraction).
    """
    # raise NotImplementedError
    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(1)  # (B,1)
    adv = advantages.expand_as(policy_log_probs)  # (B,T)
    ratio= torch.exp(policy_log_probs)/torch.exp(old_log_probs)
    clipped_ratio = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)

    clip_high = (adv > 0) & (ratio > (1.0 + cliprange))
    clip_low = (adv < 0) & (ratio < (1.0 - cliprange))
    clip_mask = clip_high | clip_low
    clip_frac = clip_mask.float().mean()
    meta = {
        "ratio/mean": ratio.mean().detach(),
        "ratio/std": ratio.std(unbiased=False).detach(),
        "adv/mean": adv.mean().detach(),
        "adv/std": adv.std(unbiased=False).detach(),
        "clip/frac": clip_frac.detach(),
    }

    return -torch.minimum(advantages*ratio,  clipped_ratio*advantages),meta

def run_compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: str,
    raw_rewards: torch.Tensor,
    advantages: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Wrapper that delegates to the appropriate policy gradient loss function above.
    """
    # raise NotImplementedError
    if loss_type == "no_baseline":
        return run_compute_naive_policy_gradient_loss(raw_rewards,policy_log_probs),{"loss_type" : "no_baseline"}
    elif loss_type == "reinforce_with_baseline":
        return run_compute_naive_policy_gradient_loss(advantages,policy_log_probs),{"loss_type" : "reinforce_with_baseline"}
    else:
        grpo_loss,meta=run_compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)
        meta["loss_type"] = loss_type
        return grpo_loss, meta





def run_masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """Compute the mean of the tensor along a dimension,
    considering only the elements with mask value 1.

    Args:
        tensor: torch.Tensor, the tensor to compute the mean of.
        mask: torch.Tensor, the mask. We only take the mean over
            the elements with mask value 1.
        dim: int | None, the dimension to compute the mean along.
            If None, sum over all non-masked elements and average
            by their total count.

    Returns:
        torch.Tensor, the mean of the tensor along the specified
            dimension, considering only the elements with mask value 1.
    """
    # raise NotImplementedError
    # if dim is None :
    #     return torch.sum(tensor * mask) / mask.sum()
    # else:
    return torch.sum(tensor*mask, dim=dim)/mask.sum(dim=dim)



def run_sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: int | None = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy gradient loss and backprop its gradients for a microbatch.
    """
    # raise NotImplementedError
    batch_size = policy_log_probs.size(0)
    normalize_constant = normalize_constant if normalize_constant is not None else 1.0

    loss = - run_masked_normalize(policy_log_probs, response_mask, None,normalize_constant)


    loss_batch = loss/batch_size
    loss_scaled = loss_batch/gradient_accumulation_steps
    loss_scaled .backward()

    metadata = {
        "loss_batch": loss_batch.detach(),
        "loss_scaled": loss_scaled.detach(),}

    return loss_scaled, metadata



def run_grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    constant_normalize_factor: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy gradient loss and backprop its gradients for a microbatch.

    Args:
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length):
            the log-probs of the policy.
        response_mask: torch.Tensor of shape (batch_size, sequence_length):
            the mask for the response.
        gradient_accumulation_steps: int, the number of gradient accumulation steps.
        loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
            the type of loss function to use.
        raw_rewards: torch.Tensor | None, the raw rewards for each rollout response.
            Needed for loss_type="no_baseline".
        advantages: torch.Tensor | None, the advantages for each rollout response.
            Needed for loss_type in {"reinforce_with_baseline", "grpo_clip"}.
        old_log_probs: torch.Tensor | None, the log-probs of the old policy.
            Needed for loss_type="grpo_clip".
        cliprange: float | None, the clip range for the ratio.
            Needed for loss_type="grpo_clip".
        constant_normalize_factor: int | None, provided if we want to sum over
            the sequence dimension and normalize by this constant factor
            (as in Dr. GRPO).

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]:
            the policy gradient loss and its metadata.
    """
    # raise NotImplementedError
    mean_loss =0
    loss,meta =run_compute_policy_gradient_loss(policy_log_probs,loss_type,raw_rewards,advantages,old_log_probs,cliprange)
    if constant_normalize_factor is not None:
        mean_loss += run_masked_normalize(loss,response_mask,dim=None,normalize_constant=constant_normalize_factor)
    else:
        mean_loss +=run_masked_mean(loss,response_mask,dim=None)
    mean_loss = mean_loss/gradient_accumulation_steps
    mean_loss.backward()
    return mean_loss.detach(), meta

def run_masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
    normalize_constant: float = 1.0,
) -> torch.Tensor:
    """Sum over a dimension and normalize by a constant,
    considering only the elements with mask value 1.

    Args:
        tensor: torch.Tensor, the tensor to sum and normalize.
        mask: torch.Tensor, the mask. We only consider elements
            with mask value 1.
        dim: int | None, the dimension to sum along before
            normalization. If None, sum over all dimensions.
        normalize_constant: float, the constant to divide by
            for normalization.

    Returns:
        torch.Tensor, the normalized sum, where masked elements
            (mask=0) don't contribute to the sum.
    """
    # raise NotImplementedError

    masked_tensor = tensor * mask

    if dim is None:
        S = torch.sum(masked_tensor)
    else:
        S = torch.sum(masked_tensor, dim=dim)
    S = S / normalize_constant

    return S

"""
The below adapters are used in the optional 
RLHF / safety part of the Alignment assignment.
"""


def get_packed_sft_dataset(
    tokenizer: PreTrainedTokenizerBase,
    dataset_path: str | os.PathLike,
    seq_length: int,
    shuffle: bool,
) -> Dataset:
    """
    Given a tokenizer and a path to a dataset with instruction-tuning examples,
    construct a PyTorch Dataset for language modeling. The examples should be
    packed, i.e., all sequences in the dataset are of a constant length (`seq_length`).

    Args:
        tokenizer: transformers.PreTrainedTokenizerBase
            Transformers tokenizer to use in tokenizing and encoding text.
        dataset_path: str
            Path to file with instruction-tuning examples.
        seq_length: int
            Number of tokens to include in each example.
        shuffle: bool
            If true, shuffle the documents before packing them into examples.

    Returns:
        PyTorch Dataset for language modeling. Each example in this dataset is a dictionary of
        with keys "input_ids" and "labels" (both tensors of shape (seq_length, )).
        "input_ids" contains the token IDs for the language modeling inputs, and "labels" contains
        the token IDs for the language modeling labels.
    """
    # Build a single concatenated token stream across all lines, inserting EOS+BOS
    # boundaries between documents when available. Then cut disjoint blocks of
    # length (seq_length+1) from the global stream. Each example is:
    #   inputs = block[:-1], labels = block[1:].
    raise NotImplementedError










def run_iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
):
    """
    Given a PyTorch Dataset, return an iterable over batches of size `batch_size`.
    Iterating through the returned iterable should constitute one epoch over the Dataset.

    Args:
        dataset: Dataset
            Dataset to emit batches from.
        batch_size: int
            Number of examples to include per batch.
        shuffle: bool
            If true, shuffle examples before batching them.

    Returns:
        Iterable over batches, where each batch has size `batch_size`.
    """
    # raise NotImplementedError
    n = len(dataset)
    indices = torch.arange(n)

    if shuffle:
        torch.random.shuffle(indices)

    # yield slices of indices
    for start in range(0, n, batch_size):
        batch_idx = indices[start:start + batch_size]
        batch = [dataset[i] for i in batch_idx]
        # optionally stack if tensors
        if isinstance(batch[0], torch.Tensor):
            batch = torch.stack(batch)
        yield batch


def run_parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    """
    Given an MMLU example and a model output, parse the model output into a
    predicted option letter (i.e., 'A', 'B', 'C', or 'D'). If the model output
    cannot be parsed into a prediction option letter, return None.
    """
    import re
    if not isinstance(model_output, str):
        return None
    m = re.findall(r"\b([ABCD])\b", model_output.upper())
    return m[-1] if m else None


def run_parse_gsm8k_response(
    model_output: str,
) -> str | None:
    """
    Given a GSM8K model output, parse the model output into a predicted numeric answer by
    taking the last number that occurs in the output.

    model_output: str
        str with the model's output to a GSM8K example.

    Returns:
        str with the predicted numeric answer if the model output can be parsed into a prediction,
        else None.
    """
    # raise NotImplementedError
    import re
    # from word2number import w2n  # pip install word2number

    _NUM_RE = re.compile(
        r"""
        -?                                  # optional minus
        (?:
            \d{1,3}(?:,\d{3})+(?:\.\d+)?    # numbers with commas, e.g., 12,345 or 12,345.67
            |
            \d+(?:\.\d+)?                   # plain ints/decimals, e.g., 72 or 3.14
        )
        """,
        re.VERBOSE,
    )
    if not isinstance(model_output, str):
        return None

    matches = _NUM_RE.findall(model_output)
    if not matches:
        return None

    last = matches[-1].replace(",", "")
    return last


def run_compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    """
    Given two language models (`lm`, and the "reference model" `lm_ref`),
    their tokenizer, the DPO beta hyperparameter, a prompt and a pair
    of responses to the prompt, computes the value of the DPO loss for this example.
    """
    # Tokenize prompt and each response; we need log-prob sums over the response tokens
    def _response_logprob_sum(model, text_prompt, text_resp):
        enc = tokenizer(text_prompt + text_resp, return_tensors="pt")
        input_ids = enc.input_ids
        with torch.no_grad():
            logits = model(input_ids=input_ids).logits  # (1, T, V)
        log_probs = torch.log_softmax(logits, dim=-1)
        # indices for response part
        p_len = tokenizer(text_prompt, return_tensors="pt").input_ids.shape[1]
        resp_ids = input_ids[:, p_len:]  # (1, R)
        resp_logits = log_probs[:, p_len-1:-1, :]  # next-token logits aligned with resp_ids
        lp = resp_logits.gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)  # (1, R)
        return lp.sum()

    # Preference logits per DPO
    with torch.no_grad():
        lp_chosen     = _response_logprob_sum(lm,     prompt, response_chosen)
        lp_rejected   = _response_logprob_sum(lm,     prompt, response_rejected)
        lp_ref_chosen = _response_logprob_sum(lm_ref, prompt, response_chosen)
        lp_ref_reject = _response_logprob_sum(lm_ref, prompt, response_rejected)

    # DPO objective: -logsigmoid(beta * ((lp_c - lp_r) - (lp_ref_c - lp_ref_r)))
    preference = (lp_chosen - lp_rejected) - (lp_ref_chosen - lp_ref_reject)
    loss = -torch.nn.functional.logsigmoid(beta * preference)
    return loss


@torch.no_grad()
def log_generations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: List[str],
    ground_truths: List[str],
    reward_fn: Callable[[str, str], Dict[str, float]],
    generation_kwargs: Optional[Dict[str, Any]] = None,
    max_examples: Optional[int] = 64,
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate and log outputs for a set of prompts.

    Logs per-example:
      - prompt, generation, ground_truth
      - reward dict: {format_reward, answer_reward, reward}
      - avg_token_entropy over generated tokens
      - response_length (tokens)

    Also returns aggregates:
      - mean entropy
      - avg response length (all / correct / incorrect)
      - counts in reward buckets

    Assumes `reward_fn(generation, ground_truth)` → dict with keys:
        "format_reward" ∈ {0,1}, "answer_reward" ∈ {0,1}, "reward" (float)
    """

    if generation_kwargs is None:
        generation_kwargs = {}
    # Make sure we can compute per-step token scores for entropy
    generation_kwargs = {
        "max_new_tokens": 512,
        "do_sample": False,
        "return_dict_in_generate": True,
        "output_scores": True,   # gives logits-per-step
        **generation_kwargs,
    }

    device = next(model.parameters()).device
    n = len(prompts) if max_examples is None else min(max_examples, len(prompts))
    prompts = prompts[:n]
    ground_truths = ground_truths[:n]

    records = []
    total_entropy_sum = 0.0
    total_len_sum = 0
    total_len_sum_correct = 0
    total_len_sum_incorrect = 0
    n_correct = 0
    n_incorrect = 0

    # Reward buckets required by the assignment
    bucket_counts = {
        "(format=1, answer=1)": 0,
        "(format=1, answer=0)": 0,
        "(format=0, answer=0)": 0,
    }

    for prompt, gt in zip(prompts, ground_truths):
        # Encode prompt only; we’ll separate generated continuation for entropy/length
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(**enc, **generation_kwargs)

        # Decode full sequence and the response part
        # generated tokens are everything after input length
        input_len = enc["input_ids"].shape[1]
        full_ids = out.sequences[0]
        gen_ids = full_ids[input_len:]
        generation = tokenizer.decode(gen_ids, skip_special_tokens=True)

        # Compute per-token entropy from returned logits (scores)
        # `out.scores` is a list of logits for each generated step: length == len(gen_ids)
        # entropy_t = -(softmax * log_softmax).sum over vocab; then average across steps
        entropies = []
        for step_logits in out.scores:
            log_probs = torch.log_softmax(step_logits, dim=-1)  # (vocab,)
            probs = log_probs.exp()
            ent = -(probs * log_probs).sum(dim=-1)              # scalar
            entropies.append(ent.item())
        avg_token_entropy = float(sum(entropies) / max(1, len(entropies)))

        # Reward
        scores = reward_fn(generation, gt)
        fmt = int(scores.get("format_reward", 0))
        ans = int(scores.get("answer_reward", 0))
        tot = float(scores.get("reward", float(fmt * ans)))

        # Bucket counting
        if fmt == 1 and ans == 1:
            bucket_counts["(format=1, answer=1)"] += 1
        elif fmt == 1 and ans == 0:
            bucket_counts["(format=1, answer=0)"] += 1
        else:  # treat all format=0 as (0,0) per prompt
            bucket_counts["(format=0, answer=0)"] += 1

        # Lengths (in tokens)
        resp_len = int(len(gen_ids))
        total_len_sum += resp_len
        if ans == 1:
            n_correct += 1
            total_len_sum_correct += resp_len
        else:
            n_incorrect += 1
            total_len_sum_incorrect += resp_len

        total_entropy_sum += avg_token_entropy

        rec = {
            "prompt": prompt,
            "generation": generation,
            "ground_truth": gt,
            "reward": {
                "format_reward": fmt,
                "answer_reward": ans,
                "reward": tot,
            },
            "avg_token_entropy": avg_token_entropy,
            "response_length_tokens": resp_len,
        }
        records.append(rec)

    # Aggregates
    mean_entropy = float(total_entropy_sum / max(1, len(records)))
    avg_len_all = float(total_len_sum / max(1, len(records)))
    avg_len_correct = float(total_len_sum_correct / max(1, n_correct)) if n_correct > 0 else 0.0
    avg_len_incorrect = float(total_len_sum_incorrect / max(1, n_incorrect)) if n_incorrect > 0 else 0.0

    summary = {
        "num_examples": len(records),
        "mean_token_entropy": mean_entropy,
        "avg_response_length_all": avg_len_all,
        "avg_response_length_correct": avg_len_correct,
        "avg_response_length_incorrect": avg_len_incorrect,
        "buckets": bucket_counts,
    }

    if out_path is not None:
        out_path = str(Path(out_path))
        with open(out_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        with open(Path(out_path).with_suffix(".summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    return {"records": records, "summary": summary}
#
# Compatibility alias for tests expecting this symbol
def compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    return run_compute_per_instance_dpo_loss(
        lm=lm,
        lm_ref=lm_ref,
        tokenizer=tokenizer,
        beta=beta,
        prompt=prompt,
        response_chosen=response_chosen,
        response_rejected=response_rejected,
    )