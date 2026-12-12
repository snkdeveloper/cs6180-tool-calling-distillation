"""Register the Qwen2.5-1.5B student (and its 3-shot baseline) with BFCL's official pipeline.

bfcl-eval 2026.3.23 ships configs for Qwen3 only. Qwen2.5 uses the same Hermes-style tool
prompt and <tool_call> output, so the student runs through BFCL's own QwenFCHandler unchanged.
Import this module, then call bfcl's CLI (`bfcl_eval.__main__.cli`) in the same process.
"""
import json
from pathlib import Path

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from overrides import override

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct-FC"
FEWSHOT = "Qwen/Qwen2.5-1.5B-Instruct-3shot-FC"
FEWSHOT_FILE = Path(__file__).with_name("fewshot_demos.json")


def tool_call_text(calls):
    """Assistant reply in Qwen's <tool_call> format (the format QwenFCHandler.decode_ast parses)."""
    return "\n".join('<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>'
                     % (c["name"], json.dumps(c["arguments"])) for c in calls)


class FewShotQwenFCHandler(QwenFCHandler):
    """Same as QwenFCHandler, plus 3 worked examples in the system message (in-context baseline)."""

    @override
    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        demos = json.loads(FEWSHOT_FILE.read_text())
        text = "Here are examples of how to answer.\n\n" + "\n\n".join(
            f"Example {i + 1}\nTools: {json.dumps(d['functions'])}\nUser: {d['query']}\nAssistant: {d['reply']}"
            for i, d in enumerate(demos))
        return {"message": [{"role": "system", "content": text}], "function": test_entry["function"]}


def _cfg(key, handler, display):
    return ModelConfig(model_name="Qwen/Qwen2.5-1.5B-Instruct", display_name=display,
                       url="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct", org="Qwen",
                       license="apache-2.0", model_handler=handler, input_price=None,
                       output_price=None, is_fc_model=True, underscore_to_dot=False)


MODEL_CONFIG_MAPPING[STUDENT] = _cfg(STUDENT, QwenFCHandler, "Qwen2.5-1.5B-Instruct (FC)")
MODEL_CONFIG_MAPPING[FEWSHOT] = _cfg(FEWSHOT, FewShotQwenFCHandler, "Qwen2.5-1.5B-Instruct 3-shot (FC)")
