from gsm_utils import PREFILL, extract_lenient, format_ok, reference_value


def _text(completion):
    # standard prompts -> str ; conversational prompts -> [{"role":..., "content":...}]
    return completion if isinstance(completion, str) else completion[-1]["content"]


def reward_correct(prompts, completions, reference, **kwargs):
    """1.0 if the (lenient) final answer equals the reference, else 0.0."""
    out = []
    for comp, ref in zip(completions, reference):
        got = extract_lenient(PREFILL + _text(comp))
        want = reference_value(ref)
        out.append(1.0 if (got is not None and want is not None and got == want) else 0.0)
    return out


def reward_format(prompts, completions, **kwargs):
    """1.0 if the response is exactly <think>reasoning</think><answer>number</answer>."""
    return [1.0 if format_ok(PREFILL + _text(c)) else 0.0 for c in completions]