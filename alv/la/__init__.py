"""Language stage (LA): language-conditioned flow matching of a DiT action head over codec latents.

``alv.la.models`` holds the policy (``policy``, on the action head in ``action_head`` and the frozen Qwen3-VL
``backbone``); the rest of the package holds the representation contract, the codec bridge, the data pipeline,
the training loop and the generation and streaming APIs.
"""
