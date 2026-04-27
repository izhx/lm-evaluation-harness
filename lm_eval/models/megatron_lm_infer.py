r"""
Megatron-LM backend for lm-evaluation-harness.

This module provides support for evaluating Megatron-LM models, including
both standard checkpoints and distributed checkpoints (.distcp format).

Parallelism Modes:
    1. Single GPU: devices=1, TP=1, PP=1
       - Standard single GPU evaluation

    2. Data Parallelism (DP): devices > 1, TP=1, PP=1
       - Each GPU has a full model replica
       - Data is distributed across GPUs
       - Results are gathered from all ranks

    3. Tensor Parallelism (TP): TP == devices, PP=1
       - Model layers are split across GPUs using Tensor Parallelism
       - No data parallelism

    4. Expert Parallelism (EP) for MoE models: EP > 1, TP=1, PP=1, devices=EP
       - Each GPU holds different experts
       - Tokens are routed via All-to-All communication
       - EP cannot be combined with TP or PP

Note: Pipeline Parallelism (PP > 1) is NOT currently supported.

Requirements:
    - Megatron-LM must be installed or accessible via MEGATRON_PATH environment variable
    - PyTorch with CUDA support

Usage Examples:
    # Set MEGATRON_PATH environment variable
    export MEGATRON_PATH=/path/to/Megatron-LM

    # Single GPU evaluation
    torchrun --nproc_per_node=1 -m lm_eval --model megatron_lm_inf \
        --model_args load=/path/to/ckpt,tokenizer_model=/path/to/tokenizer.model \
        --tasks arc_easy --batch_size 8

    # Data Parallelism (4 GPUs, each with full model replica)
    torchrun --nproc_per_node=4 -m lm_eval --model megatron_lm_inf \
        --model_args load=/path/to/ckpt,devices=4,tokenizer_model=/path/to/tokenizer.model \
        --tasks arc_easy --batch_size 8

    # Tensor Parallelism (2 GPUs for TP)
    torchrun --nproc_per_node=2 -m lm_eval --model megatron_lm_inf \
        --model_args load=/path/to/ckpt,devices=2,tensor_model_parallel_size=2,tokenizer_model=/path/to/tokenizer.model \
        --tasks arc_easy --batch_size 8

    # Expert Parallelism for MoE models (6 GPUs, EP=6)
    torchrun --nproc_per_node=6 -m lm_eval --model megatron_lm_inf \
        --model_args load=/path/to/moe_ckpt,devices=6,expert_model_parallel_size=6,tokenizer_model=/path/to/tokenizer.model \
        --tasks arc_easy --batch_size 8
"""

import logging
import os
import sys
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.models.utils import Collator
from lm_eval.utils import get_rolling_token_windows, make_disjoint_window


eval_logger = logging.getLogger(__name__)


def _add_megatron_to_path():
    """Add Megatron-LM to Python path.

    The MEGATRON_PATH environment variable must be set to the Megatron-LM installation directory.
    """
    megatron_path = os.environ.get("MEGATRON_PATH")
    if megatron_path is None:
        raise OSError(
            "MEGATRON_PATH environment variable is not set. "
            "Please set it to the path of your Megatron-LM installation: "
            "export MEGATRON_PATH=/path/to/Megatron-LM"
        )
    if not os.path.isdir(megatron_path):
        raise FileNotFoundError(f"Megatron-LM directory not found at: {megatron_path}")
    if megatron_path not in sys.path:
        sys.path.insert(0, megatron_path)
    return megatron_path


def _check_dist_ckpt(load_path: str) -> bool:
    """Check if the checkpoint is in distributed checkpoint format."""
    if not os.path.isdir(load_path):
        return False
    # Check for .distcp files
    for f in os.listdir(load_path):
        if f.endswith(".distcp"):
            return True
    # Check for metadata.json
    return os.path.exists(os.path.join(load_path, "metadata.json"))


def _parse_extra_args(extra_args: str | None) -> list[str]:
    """
    Parse extra_args string into a list of command line arguments.

    Uses space-separated arguments with shell-style quote handling.

    Examples:
        "--no-rope-fusion --trust-remote-code" -> ["--no-rope-fusion", "--trust-remote-code"]
        "--expert-tensor-parallel-size 1 --no-rope-fusion" -> ["--expert-tensor-parallel-size", "1", "--no-rope-fusion"]
    """
    import shlex

    if not extra_args:
        return []

    try:
        return shlex.split(extra_args)
    except ValueError as e:
        eval_logger.warning(
            f"Failed to parse extra_args with shlex: {e}, falling back to simple split"
        )
        return extra_args.split()


_INFER_MOD: Optional[SimpleNamespace] = None


def _get_infer_mod() -> SimpleNamespace:
    """Lazy-import Megatron inference stack; call only after ``MEGATRON_PATH`` is on ``sys.path``."""
    global _INFER_MOD
    if _INFER_MOD is not None:
        return _INFER_MOD
    from megatron.core.inference.engines import StaticInferenceEngine
    from megatron.core.inference.inference_request import InferenceRequest
    from megatron.core.inference.model_inference_wrappers.inference_wrapper_config import (
        InferenceWrapperConfig,
    )
    from megatron.core.inference.sampling_params import SamplingParams
    from megatron.core.inference.text_generation_controllers.text_generation_controller import (
        TextGenerationController,
    )
    from megatron.inference.endpoints.common import LOCK, send_do_generate
    from megatron.inference.text_generation.mcore_engine_server import (
        ModelInferenceWrapperServer,
        run_mcore_engine,
    )
    from megatron.training import get_tokenizer

    _INFER_MOD = SimpleNamespace(
        StaticInferenceEngine=StaticInferenceEngine,
        InferenceRequest=InferenceRequest,
        InferenceWrapperConfig=InferenceWrapperConfig,
        SamplingParams=SamplingParams,
        TextGenerationController=TextGenerationController,
        LOCK=LOCK,
        send_do_generate=send_do_generate,
        ModelInferenceWrapperServer=ModelInferenceWrapperServer,
        run_mcore_engine=run_mcore_engine,
        get_tokenizer=get_tokenizer,
    )
    return _INFER_MOD


def _get_inference_engine(args, model) -> Any:
    """Same construction as ``gpt_openai_eval_server.get_inference_engine``."""
    M = _get_infer_mod()
    tokenizer = M.get_tokenizer()
    inference_wrapper_config = M.InferenceWrapperConfig(
        hidden_size=args.hidden_size,
        inference_batch_times_seqlen_threshold=args.inference_batch_times_seqlen_threshold,
        fp32_residual_connection=args.fp32_residual_connection,
        params_dtype=args.params_dtype,
        padded_vocab_size=args.padded_vocab_size,
        inference_max_seq_length=args.inference_max_seq_length,
        inference_max_requests=args.inference_max_batch_size,
        nccl_all_reduce_for_prefill=args.nccl_all_reduce_for_prefill,
        fp8=args.fp8,
    )
    inference_wrapped_model = M.ModelInferenceWrapperServer(model, inference_wrapper_config)
    text_generation_controller = M.TextGenerationController(
        inference_wrapped_model=inference_wrapped_model,
        tokenizer=tokenizer,
    )
    return M.StaticInferenceEngine(
        text_generation_controller=text_generation_controller,
        max_batch_size=args.inference_max_batch_size,
    )


def _tokenizer_id(tokenizer, name: str) -> Optional[int]:
    fn = getattr(tokenizer, name, None)
    if fn is None:
        return None
    val = fn() if callable(fn) else fn
    return int(val) if val is not None else None


def _prefix_token_id(tokenizer) -> int:
    bid = _tokenizer_id(tokenizer, "bos")
    if bid is not None:
        return bid
    eid = _tokenizer_id(tokenizer, "eod")
    if eid is not None:
        return eid
    raise RuntimeError("Tokenizer has neither bos nor eod for empty-context scoring.")


def _empty_context_pair(controller, continuation: str) -> Tuple[List[int], List[int]]:
    continuation_enc = controller.tokenize_prompt(continuation, add_BOS=False)
    prefix = _prefix_token_id(controller.tokenizer)
    if not continuation_enc or continuation_enc[0] != prefix:
        return [prefix], continuation_enc
    return continuation_enc[:1], continuation_enc[1:]


def _encode_pair_causal(
    controller, context: str, continuation: str
) -> Tuple[List[int], List[int]]:
    if not context:
        return _empty_context_pair(controller, continuation)
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole_enc = controller.tokenize_prompt(context + continuation, add_BOS=False)
    context_enc = controller.tokenize_prompt(context, add_BOS=False)
    continuation_enc = whole_enc[len(context_enc) :]
    return context_enc, continuation_enc


def _trim_until(text: str, until: List[str]) -> str:
    if not until:
        return text
    best = len(text)
    for s in until:
        if not s:
            continue
        p = text.find(s)
        if p != -1:
            best = min(best, p)
    return text if best >= len(text) else text[:best]


@register_model("megatron_lm_inf")
class MegatronLMInferEval(LM):
    """
    Megatron-LM model adapter for lm-evaluation-harness.

    See module docstring for parallelism modes and usage examples.

    Args:
        load: Megatron checkpoint path (parent directory containing iter_xxx subdirectories)
        ckpt_step: Checkpoint step to load (e.g., 40000 loads iter_0040000), defaults to latest
        tokenizer_type: Tokenizer type (e.g., GPTSentencePieceTokenizer, Qwen2Tokenizer)
        tokenizer_model: Tokenizer model file path
        vocab_file: Vocabulary file path (optional)
        merge_file: BPE merge file path (optional)
        devices: Total number of GPUs to use (default: 1)
        tensor_model_parallel_size: Tensor parallelism degree (default: 1)
        pipeline_model_parallel_size: Pipeline parallelism degree (default: 1)
        expert_model_parallel_size: Expert parallelism degree for MoE models (default: 1)
        seq_length: Maximum sequence length
        micro_batch_size: Micro batch size (optional, uses checkpoint value if not specified)
        max_gen_toks: Maximum number of tokens to generate
        use_dist_ckpt: Whether to use distributed checkpoint format (auto-detected)
        extra_args: Extra MCore command line arguments, space-separated
        model_provider: ``gpt`` or ``mamba`` — same as ``--model-provider`` in ``gpt_openai_eval_server``
    """

    def __init__(
        self,
        load: str,
        ckpt_step: int | None = None,
        tokenizer_type: str = "HuggingFaceTokenizer",
        tokenizer_model: str | None = None,
        # vocab_file: str | None = None,
        # merge_file: str | None = None,
        devices: int = 1,
        tensor_model_parallel_size: int = 1,
        pipeline_model_parallel_size: int = 1,
        expert_model_parallel_size: int = 1,
        seq_length: int = 4096,
        micro_batch_size: int = 1,
        max_gen_toks: int = 256,
        use_dist_ckpt: bool | None = None,
        extra_args: str | None = None,
        model_provider: str = "gpt",
        # Model parameters (if not using --use-checkpoint-args)
        # num_layers: int | None = None,
        # hidden_size: int | None = None,
        # num_attention_heads: int | None = None,
        # ffn_hidden_size: int | None = None,
        # num_query_groups: int | None = None,
        **kwargs,
    ):
        super().__init__()

        self._max_length = seq_length
        self._batch_size = micro_batch_size if micro_batch_size is not None else 1
        self._max_gen_toks = max_gen_toks
        self._load_path = load
        self._ckpt_step = ckpt_step
        self._tp_size = tensor_model_parallel_size
        self._pp_size = pipeline_model_parallel_size
        self._ep_size = expert_model_parallel_size
        self._devices = devices

        # Validate parallelism configuration (NeMo-style)
        self._validate_parallelism_config(
            devices,
            tensor_model_parallel_size,
            pipeline_model_parallel_size,
            expert_model_parallel_size,
        )

        # Add Megatron to path
        _add_megatron_to_path()

        # Auto-detect distributed checkpoint
        if use_dist_ckpt is None:
            # Check iteration directories
            iter_dirs = [d for d in os.listdir(load) if d.startswith("iter_")]
            if iter_dirs:
                latest_iter = sorted(iter_dirs)[-1]
                iter_path = os.path.join(load, latest_iter)
                use_dist_ckpt = _check_dist_ckpt(iter_path)
            else:
                use_dist_ckpt = _check_dist_ckpt(load)

        self._use_dist_ckpt = use_dist_ckpt
        eval_logger.info(f"Using distributed checkpoint: {use_dist_ckpt}")
        eval_logger.info(f"Megatron pretrain model_provider: {model_provider}")

        # Initialize Megatron and load model
        self._initialize_megatron(
            load=load,
            ckpt_step=ckpt_step,
            tokenizer_type=tokenizer_type,
            tokenizer_model=tokenizer_model,
            # vocab_file=vocab_file,
            # merge_file=merge_file,
            devices=devices,
            tensor_model_parallel_size=tensor_model_parallel_size,
            pipeline_model_parallel_size=pipeline_model_parallel_size,
            expert_model_parallel_size=expert_model_parallel_size,
            seq_length=seq_length,
            micro_batch_size=micro_batch_size,
            use_dist_ckpt=use_dist_ckpt,
            extra_args=extra_args,
            # num_layers=num_layers,
            # hidden_size=hidden_size,
            # num_attention_heads=num_attention_heads,
            # ffn_hidden_size=ffn_hidden_size,
            # num_query_groups=num_query_groups,
            model_provider=model_provider,
            **kwargs,
        )

        eval_logger.info(f"Megatron-LM model loaded from {load}")
        eval_logger.info(f"Max sequence length: {self._max_length}")
        eval_logger.info(f"Batch size: {self._batch_size}")
        eval_logger.info(f"Parallelism mode: {self._parallelism_mode}")
        eval_logger.info(
            f"Devices: {self._devices}, TP: {self._tp_size}, PP: {self._pp_size}, EP: {self._ep_size}"
        )

    def _validate_parallelism_config(self, devices: int, tp: int, pp: int, ep: int):
        """
        Validate parallelism configuration (NeMo-style).

        Supported modes:
        1. Data Parallelism: tp=1, pp=1, devices>1 (with optional EP)
        2. Tensor Parallelism: tp == devices, pp=1
        3. Single GPU: devices=1

        For Expert Parallelism (EP > 1):
        - EP cannot be combined with TP or PP (must have TP=1, PP=1)
        - EP must equal devices (each expert parallel rank is also a data parallel rank)

        Note: Pipeline Parallelism (PP > 1) is NOT currently supported.
        """
        # Validate PP configuration - PP > 1 is not supported
        assert pp == 1, (
            f"Pipeline Parallelism (PP={pp}) is not currently supported. "
            f"Please use Tensor Parallelism (TP) or Data Parallelism instead."
        )

        # Validate EP configuration
        if ep > 1:
            # EP cannot be combined with TP or PP
            if tp > 1 or pp > 1:
                raise ValueError(
                    f"Expert Parallelism (EP={ep}) cannot be combined with "
                    f"Tensor Parallelism (TP={tp}) or Pipeline Parallelism (PP={pp}). "
                    f"Please use EP alone with TP=1, PP=1."
                )
            # EP must equal devices
            if devices != ep:
                raise ValueError(
                    f"Invalid Expert Parallelism configuration: devices={devices}, EP={ep}. "
                    f"When using Expert Parallelism (EP > 1), devices must equal expert-model-parallel-size."
                )

        # At this point, pp == 1 is guaranteed (pp > 1 was rejected above)
        if tp == 1:
            if devices == 1:
                self._parallelism_mode = "single"
                eval_logger.info("Parallelism mode: Single GPU")
            else:
                self._parallelism_mode = "data_parallel"
                if ep > 1:
                    eval_logger.info(
                        f"Parallelism mode: Data Parallel with EP={ep} (devices={devices})"
                    )
                else:
                    eval_logger.info(
                        f"Parallelism mode: Data Parallel with {devices} replicas"
                    )
        elif tp == devices:
            self._parallelism_mode = "tensor_parallel"
            eval_logger.info(f"Parallelism mode: Tensor Parallel (TP={tp})")
        else:
            raise ValueError(
                f"Invalid parallelism configuration: devices={devices}, TP={tp}. "
                f"For tensor parallelism, TP must equal devices. "
                f"For data parallelism, set TP=1."
            )

    def _initialize_megatron(self, model_provider='gpt', **kwargs):
        """Initialize Megatron, load checkpoint, and build the mcore static inference stack (``gpt_openai_eval_server``)."""
        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
        os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

        _get_infer_mod()

        from megatron.training import get_args, get_model, get_tokenizer
        from megatron.training.checkpointing import load_checkpoint
        from megatron.training.initialize import initialize_megatron

        devices = kwargs["devices"]
        tp_size = kwargs["tensor_model_parallel_size"]
        pp_size = kwargs["pipeline_model_parallel_size"]
        ep_size = kwargs["expert_model_parallel_size"]
        micro_batch = kwargs["micro_batch_size"]
        seq_len = kwargs["seq_length"]
        inf_max_requests = max(8, int(micro_batch))

        actual_tp = tp_size
        actual_pp = pp_size

        argv = [
            sys.argv[0],
            "--load",
            kwargs["load"],
            "--tensor-model-parallel-size",
            str(actual_tp),
            "--pipeline-model-parallel-size",
            str(actual_pp),
            "--expert-model-parallel-size",
            str(ep_size),
            "--seq-length",
            str(seq_len),
            "--tokenizer-type",
            kwargs["tokenizer_type"],
            "--no-load-optim",
            "--no-load-rng",
            "--bf16",
            "--use-checkpoint-args",
            "--use-mp-args-from-checkpoint-args",
            "--no-use-tokenizer-model-from-checkpoint-args",
            # "--no-masked-softmax-fusion",
            # "--no-bias-gelu-fusion",
            # "--no-bias-dropout-fusion",
            # "--attention-softmax-in-fp32",
            "--exit-on-missing-checkpoint",
            "--inference-max-seq-length",
            str(seq_len),
            "--inference-max-requests",
            str(inf_max_requests),
        ]

        argv.extend(["--micro-batch-size", str(micro_batch)])

        if kwargs.get("ckpt_step") is not None:
            argv.extend(["--ckpt-step", str(kwargs["ckpt_step"])])

        if kwargs.get("use_dist_ckpt"):
            argv.append("--use-dist-ckpt")
            argv.append("--auto-detect-ckpt-format")

        if kwargs.get("tokenizer_model"):
            argv.extend(["--tokenizer-model", kwargs["tokenizer_model"]])
        # if kwargs.get("vocab_file"):
        #     argv.extend(["--vocab-file", kwargs["vocab_file"]])
        # if kwargs.get("merge_file"):
        #     argv.extend(["--merge-file", kwargs["merge_file"]])

        # if kwargs.get("num_layers"):
        #     argv.extend(["--num-layers", str(kwargs["num_layers"])])
        # if kwargs.get("hidden_size"):
        #     argv.extend(["--hidden-size", str(kwargs["hidden_size"])])
        # if kwargs.get("num_attention_heads"):
        #     argv.extend(["--num-attention-heads", str(kwargs["num_attention_heads"])])
        # if kwargs.get("ffn_hidden_size"):
        #     argv.extend(["--ffn-hidden-size", str(kwargs["ffn_hidden_size"])])
        # if kwargs.get("num_query_groups"):
        #     argv.extend(["--num-query-groups", str(kwargs["num_query_groups"])])

        extra_args_list = _parse_extra_args(kwargs.get("extra_args"))
        if extra_args_list:
            argv.extend(extra_args_list)
            eval_logger.info(f"Extra MCore args: {extra_args_list}")

        original_argv = sys.argv
        sys.argv = argv

        eval_logger.info(f"Initializing Megatron with args: {' '.join(argv[1:])}")

        try:
            initialize_megatron(
                extra_args_provider=None,
                args_defaults={
                    "tokenizer_type": kwargs["tokenizer_type"],
                    "no_load_rng": True,
                    "no_load_optim": True,
                    "micro_batch_size": micro_batch,
                    "exit_on_missing_checkpoint": True,
                },
            )

            args = get_args()
            self._args = args

            from megatron.core import parallel_state

            self._parallel_state = parallel_state

            self._is_pipeline_last_stage = parallel_state.is_pipeline_last_stage()
            self._is_pipeline_first_stage = parallel_state.is_pipeline_first_stage()
            self._tp_rank = parallel_state.get_tensor_model_parallel_rank()
            self._pp_rank = parallel_state.get_pipeline_model_parallel_rank()
            self._dp_rank = parallel_state.get_data_parallel_rank()

            self._device = torch.device(f"cuda:{torch.cuda.current_device()}")
            self._global_rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_initialized()
                else 0
            )

            if self._parallelism_mode == "data_parallel":
                self._rank = self._global_rank
                self._world_size = devices
            else:
                self._rank = 0
                self._world_size = 1

            eval_logger.info(
                f"Parallel state - TP rank: {self._tp_rank}, PP rank: {self._pp_rank}, "
                f"DP rank: {self._dp_rank}, is_last_stage: {self._is_pipeline_last_stage}"
            )

            if model_provider == "gpt":
                from pretrain_gpt import model_provider as _model_provider
            elif model_provider == "mamba":
                from pretrain_mamba import model_provider as _model_provider
            else:
                raise ValueError(f"Invalid model provider {model_provider}")

            models = get_model(_model_provider, wrap_with_ddp=False)
            load_checkpoint(models, None, None, strict=False)
            assert len(models) == 1, f"Expected 1 model, got {len(models)}"
            model = models[0]
            model.eval()
            self.model = model

            self._engine = _get_inference_engine(args, model)
            self._controller = self._engine.text_generation_controller
            self.tokenizer = get_tokenizer()
            self._engine.disable_tqdm = True

            eval_logger.info("Megatron static inference engine ready (mcore server stack).")

        finally:
            sys.argv = original_argv

    @property
    def eot_token_id(self) -> int:
        """End of text token ID."""
        try:
            return self.tokenizer.eod
        except AttributeError:
            try:
                return self.tokenizer.eos_token_id
            except AttributeError:
                return self.tokenizer.eos_id

    @property
    def prefix_token_id(self) -> int:
        """Prefix token ID for loglikelihood (typically BOS or EOS)."""
        # Try to get BOS token first, fall back to EOT
        try:
            if (
                hasattr(self.tokenizer, "bos_token_id")
                and self.tokenizer.bos_token_id is not None
            ):
                return self.tokenizer.bos_token_id
        except AttributeError:
            pass
        return self.eot_token_id

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def accelerator(self):
        """Return accelerator interface for distributed operations (NeMo-style)."""
        return self._Accelerator(self._world_size, self._device)

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """All-gather a tensor across data-parallel ranks."""
        return self.accelerator.gather(tensor)

    def gather_object(self, obj, dst: int = 0):
        """Gather Python objects and return list on dst, None on others."""
        if not torch.distributed.is_initialized() or self.world_size == 1:
            return [obj]

        gathered_objects = [None] * self.world_size
        torch.distributed.all_gather_object(gathered_objects, obj)
        return gathered_objects if self.rank == dst else None

    def barrier(self) -> None:
        """Synchronize processes."""
        self.accelerator.wait_for_everyone()

    class _Accelerator:
        """
        Internal accelerator class for distributed operations.

        Provides NeMo-style interface for synchronization and result gathering.
        """

        def __init__(self, world_size, device):
            self.world_size = world_size
            self.device = device

        def wait_for_everyone(self):
            """Synchronize all processes."""
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

        def gather(self, local_tensor):
            """Gather tensors from all processes.

            Handles both 0-dimensional (scalar) and multi-dimensional tensors.
            """
            if not torch.distributed.is_initialized() or self.world_size == 1:
                return local_tensor

            # Handle 0-dimensional (scalar) tensors by reshaping to 1-d
            is_scalar = local_tensor.dim() == 0
            if is_scalar:
                local_tensor = local_tensor.unsqueeze(0)

            # Create list of tensors to gather into
            gathered_tensors = [
                torch.zeros_like(local_tensor) for _ in range(self.world_size)
            ]
            torch.distributed.all_gather(gathered_tensors, local_tensor)

            # Concatenate results
            result = torch.cat(gathered_tensors)

            return result

        def gather_object(self, local_obj):
            """Gather Python objects from all processes."""
            if not torch.distributed.is_initialized() or self.world_size == 1:
                return [local_obj]

            gathered_objects = [None] * self.world_size
            torch.distributed.all_gather_object(gathered_objects, local_obj)
            return gathered_objects

    def tok_encode(self, string: str, add_special_tokens: bool = False) -> list[int]:
        """Tokenize via ``TextGenerationController.tokenize_prompt`` (same as eval server)."""
        return self._controller.tokenize_prompt(string, add_BOS=add_special_tokens)

    def tok_decode(self, tokens: list[int]) -> str:
        """Detokenize via the controller (same as eval server)."""
        return self._controller._detokenize(tokens)

    def _model_forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Batched model forward (aligned with ``megatron_lm.MegatronLMEval``).

        Uses causal + padding attention masks. Loglikelihood batches use **right** padding
        (valid tokens on the left, padding on the right).
        """
        batch_size, seq_len = input_ids.shape

        causal_mask = torch.ones(
            (batch_size, 1, seq_len, seq_len), dtype=torch.bool, device=input_ids.device
        ).triu(diagonal=1)

        if attention_mask is not None and attention_mask.dim() == 2:
            if position_ids is None:
                position_ids = torch.arange(
                    seq_len, dtype=torch.long, device=input_ids.device
                )
                position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

            padding_mask = (1 - attention_mask).unsqueeze(1).unsqueeze(2).bool()
            attention_mask = causal_mask | padding_mask
        else:
            if position_ids is None:
                position_ids = torch.arange(
                    seq_len, dtype=torch.long, device=input_ids.device
                )
                position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
            attention_mask = causal_mask

        with torch.inference_mode():
            output = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
            )

        return output

    def _distribute_requests(self, requests: list) -> tuple[list, list[int]]:
        """
        Distribute requests across ranks for Data Parallelism.

        NOTE: When world_size > 1, lm_eval's evaluator already distributes
        requests to each rank based on lm.rank and lm.world_size.
        So we should NOT do additional distribution here - just return
        the requests as-is.

        Returns:
            local_requests: Requests for this rank (unchanged when world_size > 1)
            all_sizes: Number of requests per rank
        """
        # lm_eval already handles data distribution when world_size > 1
        # We just pass through the requests without additional splitting
        return requests, [len(requests)]

    def _gather_results(self, local_results: list, sizes: list[int]) -> list:
        """
        Gather results from all ranks for Data Parallelism.

        NOTE: When world_size > 1, lm_eval's evaluator already handles
        result gathering (via gather_object in evaluator.py line ~692).
        So we should NOT do additional gathering here - just return
        the results as-is.

        Args:
            local_results: Results from this rank
            sizes: Number of results per rank

        Returns:
            all_results: Results from this rank (unchanged when world_size > 1)
        """
        # lm_eval already handles result gathering when world_size > 1
        # We just return results without additional gathering
        return local_results

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        """Batched log-likelihood (same pattern as ``megatron_lm.MegatronLMEval``)."""
        new_reqs = []
        for context, continuation in [req.args for req in requests]:
            if context == "":
                continuation_enc = self.tok_encode(
                    continuation, add_special_tokens=False
                )
                if (
                    len(continuation_enc) > 0
                    and continuation_enc[0] == self.prefix_token_id
                ):
                    context_enc = continuation_enc[:1]
                    continuation_enc = continuation_enc[1:]
                else:
                    context_enc = [self.prefix_token_id]
            else:
                context_enc, continuation_enc = _encode_pair_causal(
                    self._controller, context, continuation
                )
            new_reqs.append(((context, continuation), context_enc, continuation_enc))

        return self._loglikelihood_tokens(new_reqs)

    def _loglikelihood_tokens(
        self,
        requests: list[tuple],
        disable_tqdm: bool = False,
    ) -> list[tuple[float, bool]]:
        """Batched token log-likelihood. Sequences are **right-padded** (real tokens left)."""
        local_requests, sizes = self._distribute_requests(requests)

        res = []

        def _collate(x):
            toks = x[1] + x[2]
            return -len(toks), tuple(toks)

        re_ord = Collator(local_requests, sort_fn=_collate)
        batch_n = self.batch_size if self.batch_size != "auto" else 1
        chunks = re_ord.get_batched(n=batch_n, batch_fn=None)

        pbar = tqdm(
            total=len(local_requests),
            disable=disable_tqdm or (self._global_rank != 0),
            desc="Running loglikelihood requests",
        )

        for chunk in chunks:
            inps = []
            ctxlens = []
            contlens = []

            for _, context_enc, continuation_enc in chunk:
                inp = (context_enc + continuation_enc)[-(self.max_length) :]
                ctxlen = len(context_enc) - max(
                    0,
                    len(context_enc) + len(continuation_enc) - self.max_length,
                )
                ctxlens.append(ctxlen)
                contlens.append(len(continuation_enc))
                inps.append(inp)

            max_len = max(len(inp) for inp in inps)
            padded_inps = []
            attention_mask_list = []
            for inp in inps:
                pad_len = max_len - len(inp)
                padded = inp + [self.eot_token_id] * pad_len
                padded_inps.append(padded)
                attention_mask_list.append([1] * len(inp) + [0] * pad_len)

            input_ids = torch.tensor(padded_inps, dtype=torch.long, device=self.device)
            attention_mask = torch.tensor(
                attention_mask_list, dtype=torch.long, device=self.device
            )

            logits = self._model_forward(input_ids, attention_mask=attention_mask)
            log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)

            for i, (ctxlen, contlen) in enumerate(zip(ctxlens, contlens, strict=True)):
                cont_log_probs = []
                greedy_tokens = []

                # Real tokens start at index 0 (right-padded batch).
                start_idx = ctxlen - 1
                end_idx = ctxlen + contlen - 1

                for j in range(start_idx, end_idx):
                    next_token = input_ids[i, j + 1].item()
                    cont_log_probs.append(log_probs[i, j, next_token].item())
                    greedy_tokens.append(torch.argmax(log_probs[i, j]).item())

                logprob = sum(cont_log_probs)

                actual_tokens = input_ids[i, start_idx + 1 : end_idx + 1].cpu().tolist()
                is_greedy = greedy_tokens == actual_tokens

                answer = (logprob, is_greedy)
                res.append(answer)

                cache_key = chunk[i][0]
                if cache_key is not None:
                    self.cache_hook.add_partial("loglikelihood", cache_key, answer)

                pbar.update(1)

        pbar.close()

        local_results = re_ord.get_original(res)
        return self._gather_results(local_results, sizes)

    def loglikelihood_rolling(
        self,
        requests: list[Instance],
        disable_tqdm: bool = False,
    ) -> list[float]:
        """Rolling log-likelihood (batched sub-windows via ``_loglikelihood_tokens``)."""
        local_requests, sizes = self._distribute_requests(
            [req.args for req in requests]
        )

        loglikelihoods = []

        for (string,) in tqdm(
            local_requests,
            disable=disable_tqdm or (self._global_rank != 0),
            desc="Running loglikelihood_rolling requests",
        ):
            rolling_token_windows = list(
                map(
                    make_disjoint_window,
                    get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.eot_token_id,
                        max_seq_len=self.max_length - 1,
                        context_len=1,
                    ),
                )
            )

            rolling_token_windows = [(None,) + x for x in rolling_token_windows]
            string_nll = self._loglikelihood_tokens(
                rolling_token_windows, disable_tqdm=True
            )
            string_nll = [x[0] for x in string_nll]
            string_nll = sum(string_nll)
            loglikelihoods.append(string_nll)

            self.cache_hook.add_partial("loglikelihood_rolling", (string,), string_nll)

        return self._gather_results(loglikelihoods, sizes)

    def generate_until(
        self,
        requests: list[Instance],
        disable_tqdm: bool = False,
    ) -> list[str]:
        """
        Generate text until stop condition with Data Parallelism support.

        Supports batched generation for improved throughput.
        With PP > 1, generation requires coordination between pipeline stages.

        Uses Collator to sort requests by length, minimizing padding within batches.
        This is critical for RoPE-based models where position offsets affect results.
        """
        # Distribute requests for Data Parallelism
        local_requests, sizes = self._distribute_requests(requests)

        if not local_requests:
            return self._gather_results([], sizes)

        results = []
        batch_size = self.batch_size if self.batch_size != "auto" else 1

        # Use Collator to sort by TOKEN length (negative for descending order)
        # This minimizes padding within each batch, which is critical for RoPE models
        # NOTE: We need to tokenize first to get the actual token count, not string length!
        def _collate_gen(req):
            # Sort by negative token length (longest first)
            ctx = req.args[0]
            # Tokenize to get actual token count for proper sorting
            tokens = self.tok_encode(ctx)
            return -len(tokens), ctx

        # group_by="gen_kwargs" ensures each batch has the same generation parameters
        # This is important when running multiple tasks with different gen_kwargs
        re_ord = Collator(
            local_requests,
            sort_fn=_collate_gen,
            group_by="gen_kwargs",
            group_fn=lambda x: x.args[1],
        )
        chunks = re_ord.get_batched(n=batch_size, batch_fn=None)

        pbar = tqdm(
            total=len(local_requests),
            disable=disable_tqdm or (self._global_rank != 0),
            desc="Running generate_until requests",
        )

        for chunk in chunks:
            batch_requests = chunk
            actual_batch_size = len(batch_requests)

            meta: List[Dict[str, Any]] = []
            for request in batch_requests:
                context, gen_kwargs = request.args
                gen_kwargs = deepcopy(gen_kwargs)
                until = gen_kwargs.pop("until", [])
                if isinstance(until, str):
                    until = [until]
                if "max_gen_toks" in gen_kwargs:
                    max_gen = int(gen_kwargs.pop("max_gen_toks"))
                else:
                    max_gen = int(gen_kwargs.pop("max_tokens", self.max_gen_toks))
                do_sample = bool(gen_kwargs.pop("do_sample", False))
                temperature = float(gen_kwargs.pop("temperature", 1.0))
                top_p = float(gen_kwargs.pop("top_p", 0.0))
                top_k = int(gen_kwargs.pop("top_k", 0))
                batch_key = (max_gen, temperature, do_sample, top_p, top_k)
                meta.append({"context": context, "until": until, "batch_key": batch_key})

            groups: Dict[Tuple[int, float, bool, float, int], List[int]] = {}
            for idx, m in enumerate(meta):
                groups.setdefault(m["batch_key"], []).append(idx)

            out_texts = [""] * len(batch_requests)
            M = _get_infer_mod()
            for batch_key, indices in groups.items():
                max_gen, temperature, do_sample, top_p, top_k = batch_key
                eff_top_k = 1 if not do_sample else top_k
                batch_prompts = [meta[i]["context"] for i in indices]
                with M.LOCK:
                    M.send_do_generate()
                    resp = M.run_mcore_engine(
                        self._engine,
                        batch_prompts,
                        temperature=float(temperature),
                        top_k=int(eff_top_k),
                        top_p=float(top_p),
                        logprobs=False,
                        tokens_to_generate=int(max_gen),
                        top_n_logprobs=0,
                    )
                if resp is None:
                    continue
                for local_idx, global_idx in enumerate(indices):
                    full = resp["text"][local_idx]
                    prompt = batch_prompts[local_idx]
                    raw = full[len(prompt) :] if full.startswith(prompt) else full
                    out_texts[global_idx] = _trim_until(raw, meta[global_idx]["until"])

            for i, request in enumerate(batch_requests):
                continuation = out_texts[i]
                results.append(continuation)
                self.cache_hook.add_partial(
                    "generate_until", request.args, continuation
                )

            pbar.update(actual_batch_size)

        pbar.close()

        # Reorder results to match original request order
        results = re_ord.get_original(results)

        # Gather results from all ranks
        all_results = self._gather_results(results, sizes)

        return all_results
