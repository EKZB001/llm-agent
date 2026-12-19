"""Shared execution runtime for MacroTrack agents (single ReAct loop, LLM calls, tracing)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_project.config import MODEL_PROVIDER, utc_timestamp
from agent_project.model_router import call_chat_completion_with_fallback
from agent_project.tracing import calculate_cost, init_trace_file, record_step

ToolDispatcher = Callable[[str, str], Dict[str, Any]]
FinalizerFn = Callable[[Dict[str, Any]], Dict[str, Any]]


def encode_image_data_uri(image_path: Path) -> str:
    """Encode a local image file as a base64 data URI for multimodal prompts."""
    ext = image_path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if ext in {"jpg", "jpeg"} else f"image/{ext}"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def emit_trace_step(
    entry: Dict[str, Any],
    *,
    trace_output_path: Optional[Path] = None,
) -> None:
    """Persist a trace step to the global JSONL trace and optional per-run trace file."""
    record_step(entry)
    if trace_output_path is not None:
        trace_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(trace_output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def build_chat_messages(
    *,
    system_prompt: str,
    user_query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    image_path: Optional[Path] = None,
    max_history_messages: int = 10,
    max_history_chars: int = 1200,
) -> List[Dict[str, Any]]:
    """Build standard OpenAI chat messages with bounded history and optional image attachment."""
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if conversation_history:
        for msg in conversation_history[-max_history_messages:]:
            role = msg.get("role")
            content = str(msg.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content[:max_history_chars]})

    if image_path is not None:
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": user_query},
                {"type": "image_url", "image_url": {"url": encode_image_data_uri(image_path)}},
            ],
        })
    else:
        messages.append({"role": "user", "content": user_query})
    return messages


def invoke_llm_step(
    client: Any,
    *,
    messages: List[Dict[str, Any]],
    preferred_model: str,
    auto_fallback: bool = True,
    fallback_models: Optional[List[str]] = None,
    retries_per_model: Optional[int] = None,
    **create_kwargs: Any,
) -> Tuple[Any, str, int, int, float, float]:
    """Call chat completions with fallback routing and return response + usage/cost/latency."""
    t0 = time.time()
    response, used_model = call_chat_completion_with_fallback(
        client,
        preferred_model=preferred_model,
        fallback_models=fallback_models,
        auto_fallback=auto_fallback,
        retries_per_model=retries_per_model,
        messages=messages,
        **create_kwargs,
    )
    delay = round(time.time() - t0, 3)
    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    step_cost = calculate_cost(prompt_tokens, completion_tokens, model_name=used_model)
    return response, used_model, prompt_tokens, completion_tokens, step_cost, delay


def run_tool_calling_loop(
    *,
    user_query: str,
    system_prompt: str,
    tools: List[Dict[str, Any]],
    dispatch_tool: ToolDispatcher,
    client: Any,
    model_name: str,
    engine_name: str = "agent",
    conversation_history: Optional[List[Dict[str, str]]] = None,
    image_path: Optional[Path] = None,
    auto_fallback: bool = True,
    fallback_models: Optional[List[str]] = None,
    max_steps: int = 10,
    max_cost_usd: Optional[float] = 0.10,
    verbose: bool = False,
    extra_trace_fields: Optional[Dict[str, Any]] = None,
    on_final_answer: Optional[FinalizerFn] = None,
    record_observation_fn: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    trace_output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one bounded tool-calling ReAct loop shared across MacroTrack agents."""
    if image_path is not None and not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    init_trace_file()
    messages = build_chat_messages(
        system_prompt=system_prompt,
        user_query=user_query,
        conversation_history=conversation_history,
        image_path=image_path,
    )

    active_model = model_name.strip()
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost_usd = 0.0
    steps_completed = 0
    all_tool_executions: List[Dict[str, Any]] = []
    tool_observations: List[Dict[str, Any]] = []
    blocked_actions: List[Dict[str, Any]] = []
    static_trace = dict(extra_trace_fields or {})
    run_start = time.time()

    def _result(answer: str, status: str, **extra: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "answer": answer,
            "status": status,
            "model_used": active_model,
            "steps": steps_completed,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "cost_usd": round(total_cost_usd, 6),
            "latency_s": round(time.time() - run_start, 3),
            "tool_executions": all_tool_executions,
            "tool_observations": tool_observations,
            "blocked_actions": blocked_actions,
        }
        payload.update(extra)
        return payload

    for step in range(1, max_steps + 1):
        if max_cost_usd is not None and total_cost_usd >= max_cost_usd:
            limit_msg = f"Stopped: reached cost ceiling USD {total_cost_usd:.6f} >= {max_cost_usd:.2f}."
            emit_trace_step(
                {
                    "step": step,
                    "timestamp": utc_timestamp(),
                    "model_provider": MODEL_PROVIDER,
                    "model": active_model,
                    "engine": engine_name,
                    "status": "STOPPED_COST_LIMIT",
                    "message": limit_msg,
                },
                trace_output_path=trace_output_path,
            )
            return _result(limit_msg, "STOPPED_COST_LIMIT")

        if verbose:
            print(f"\n[Step {step}/{max_steps}] Model reasoning...")

        response, active_model, p_tok, c_tok, step_cost, delay = invoke_llm_step(
            client,
            messages=messages,
            preferred_model=active_model,
            auto_fallback=auto_fallback,
            fallback_models=fallback_models,
            tools=tools,
            tool_choice="auto",
        )
        steps_completed = step
        total_prompt_tokens += p_tok
        total_completion_tokens += c_tok
        total_cost_usd = round(total_cost_usd + step_cost, 6)
        message = response.choices[0].message

        trace_entry: Dict[str, Any] = {
            "step": step,
            "timestamp": utc_timestamp(),
            "model_provider": MODEL_PROVIDER,
            "model": active_model,
            "engine": engine_name,
            **static_trace,
            "response_time_seconds": delay,
            "delay_seconds": delay,
            "tokens": {"prompt": p_tok, "completion": c_tok, "total": p_tok + c_tok},
            "estimated_cost_usd": step_cost,
            "decision": {
                "has_tool_calls": bool(message.tool_calls),
                "content": message.content,
            },
        }

        if not message.tool_calls:
            draft_text = (message.content or "").strip() or "No summary provided."
            outcome_status = "COMPLETED"
            extra_out: Dict[str, Any] = {}

            if on_final_answer is not None:
                fin = on_final_answer({
                    "draft_text": draft_text,
                    "messages": messages,
                    "client": client,
                    "active_model": active_model,
                    "fallback_models": fallback_models,
                    "auto_fallback": auto_fallback,
                    "tool_observations": tool_observations,
                    "total_prompt_tokens": total_prompt_tokens,
                    "total_completion_tokens": total_completion_tokens,
                    "total_cost_usd": total_cost_usd,
                })
                if fin.get("continue_loop") and step < max_steps:
                    nudge_text = str(fin.get("nudge_message") or "").strip()
                    if nudge_text:
                        messages.append({"role": "assistant", "content": draft_text})
                        messages.append({"role": "user", "content": nudge_text})
                        trace_entry["status"] = "NUDGE_CONTINUE"
                        emit_trace_step(trace_entry, trace_output_path=trace_output_path)
                        continue
                draft_text = fin.get("answer", draft_text)
                outcome_status = fin.get("status", outcome_status)
                active_model = fin.get("model_used", active_model)
                total_prompt_tokens = fin.get("prompt_tokens", total_prompt_tokens)
                total_completion_tokens = fin.get("completion_tokens", total_completion_tokens)
                total_cost_usd = fin.get("cost_usd", total_cost_usd)
                steps_completed += int(fin.get("extra_steps", 0))
                if isinstance(fin.get("trace_update"), dict):
                    trace_entry.update(fin["trace_update"])
                if isinstance(fin.get("result_extra"), dict):
                    extra_out.update(fin["result_extra"])

            if verbose:
                print(f"[Step {step}] Goal reached — agent finished loop.")
            trace_entry["status"] = outcome_status
            emit_trace_step(trace_entry, trace_output_path=trace_output_path)
            return _result(draft_text, outcome_status, **extra_out)

        messages.append(message)
        trace_entry["tool_executions"] = []
        pending_user_injections: List[Dict[str, Any]] = []

        for call in message.tool_calls:
            fn_name = call.function.name
            fn_args = call.function.arguments
            if verbose:
                print(f"  -> Tool request: {fn_name}({fn_args})")

            tool_output = dispatch_tool(fn_name, fn_args)
            if isinstance(tool_output, dict) and "_inject_user_message" in tool_output:
                injected_msg = tool_output.pop("_inject_user_message")
                if isinstance(injected_msg, dict):
                    pending_user_injections.append(injected_msg)
            exec_rec = {"tool_name": fn_name, "arguments": fn_args, "output": tool_output}
            trace_entry["tool_executions"].append(exec_rec)
            all_tool_executions.append(exec_rec)

            if isinstance(tool_output, dict):
                status_val = tool_output.get("status")
                if status_val in {"blocked", "error"}:
                    blocked_actions.append({"tool_name": fn_name, "detail": tool_output})
                elif status_val == "success":
                    should_record = (
                        record_observation_fn(fn_name, tool_output)
                        if record_observation_fn is not None
                        else True
                    )
                    if should_record:
                        tool_observations.append({
                            "tool_name": fn_name,
                            "status": "success",
                            "result": tool_output.get("result"),
                        })

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(tool_output, ensure_ascii=False),
            })

        if pending_user_injections:
            messages.extend(pending_user_injections)

        trace_entry["status"] = "IN_PROGRESS"
        emit_trace_step(trace_entry, trace_output_path=trace_output_path)

    limit_msg = f"Stopped: reached maximum limit of {max_steps} steps without finalization."
    emit_trace_step(
        {
            "step": max_steps + 1,
            "timestamp": utc_timestamp(),
            "model_provider": MODEL_PROVIDER,
            "model": active_model,
            "engine": engine_name,
            "status": "STOPPED_MAX_STEPS",
            "message": limit_msg,
        },
        trace_output_path=trace_output_path,
    )
    return _result(limit_msg, "STOPPED_MAX_STEPS")
