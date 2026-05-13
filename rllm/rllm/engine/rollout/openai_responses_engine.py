import asyncio
import copy
import logging
import os
from typing import Any

import openai

from rllm.engine.rollout.rollout_engine import ModelOutput, RolloutEngine
from rllm.tools.tool_base import Tool

import base64
from io import BytesIO
from PIL import Image


def _image_to_openai_image_url(img):
    if isinstance(img, str):
        if img.startswith("data:image/"):
            return img
        if img.startswith(("http://", "https://")):
            return img
        return f"data:image/jpeg;base64,{img}"

    if isinstance(img, bytes):
        img_b64_str = base64.b64encode(img).decode("utf-8")
        return f"data:image/jpeg;base64,{img_b64_str}"

    if isinstance(img, dict):
        url = img.get("url")
        if isinstance(url, str) and url:
            if url.startswith("data:image/") or url.startswith(("http://", "https://")):
                return url
            return f"data:image/jpeg;base64,{url}"

        data = img.get("data")
        if isinstance(data, str) and data:
            if data.startswith("data:image/"):
                return data
            return f"data:image/jpeg;base64,{data}"

        raw_bytes = img.get("bytes")
        if isinstance(raw_bytes, bytes):
            img_b64_str = base64.b64encode(raw_bytes).decode("utf-8")
            return f"data:image/jpeg;base64,{img_b64_str}"

    if isinstance(img, Image.Image):
        buffered = BytesIO()
        img.save(buffered, format="JPEG")
        img_b64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{img_b64_str}"

    raise TypeError(f"Unsupported image payload type: {type(img).__name__}")


class OpenAIResponsesEngine(RolloutEngine):
    def __init__(
        self,
        model: str = "",
        max_prompt_length: int = 4096,
        max_response_length: int = 4096,
        max_model_length: int | None = None,
        api_retries: int = 3,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = os.getenv("OPENAI_API_KEY"),
        sampling_params: dict | None = None,
        reasoning: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        client_type: str = "openai",
        azure_endpoint: str | None = None,
        api_version: str | None = None,
        client_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ):
        self.model = model
        self.max_prompt_length = max_prompt_length
        self.max_response_length = max_response_length
        self.max_model_length = (
            max_model_length - 1
            if max_model_length is not None
            else max_prompt_length + max_response_length - 1
        )
        self.api_retries = api_retries
        self.sampling_params = sampling_params or {}
        self.reasoning = copy.deepcopy(reasoning)
        self.extra_body = copy.deepcopy(extra_body)
        self.client_type = client_type
        self.supports_native_tool_calling = True

        resolved_client_kwargs = dict(client_kwargs or {})
        if client_type == "azure":
            client_init_kwargs = {
                "azure_endpoint": azure_endpoint,
                "api_key": api_key,
                "api_version": api_version,
                **resolved_client_kwargs,
            }
            if base_url:
                client_init_kwargs["base_url"] = base_url
            self.client = openai.AsyncAzureOpenAI(**client_init_kwargs)
        else:
            self.client = openai.AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                **resolved_client_kwargs,
            )
        logging.getLogger("httpx").setLevel(logging.WARNING)

    @staticmethod
    def _convert_tools(tools: list[Tool | dict] | None) -> list[dict] | None:
        if not tools:
            return None

        converted: list[dict] = []
        for tool in tools:
            spec = tool.json if hasattr(tool, "json") else tool
            if not isinstance(spec, dict):
                continue
            fn = spec.get("function", {})
            converted.append(
                {
                    "type": "function",
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                }
            )

        return converted or None

    @staticmethod
    def _split_system_messages(messages: list[dict]) -> tuple[str | None, list[dict]]:
        instructions_parts: list[str] = []
        non_system: list[dict] = []
        for msg in messages:
            if msg.get("role") == "system":
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    instructions_parts.append(content)
            else:
                non_system.append(msg)
        instructions = "\n\n".join(instructions_parts).strip() or None
        return instructions, non_system

    @staticmethod
    def _convert_message_content(msg: dict) -> list[dict]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        images = msg.get("images") or []

        parts: list[dict] = []
        text_type = "output_text" if role == "assistant" else "input_text"

        if isinstance(content, str):
            if content:
                parts.append({"type": text_type, "text": content})
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type == "text":
                    parts.append({"type": text_type, "text": item.get("text", "")})
                elif item_type == "image_url" and role != "assistant":
                    image_url = item.get("image_url", {})
                    if isinstance(image_url, dict):
                        url = image_url.get("url", "")
                        detail = image_url.get("detail")
                    else:
                        url = str(image_url)
                        detail = None
                    converted = {"type": "input_image", "image_url": url}
                    if detail:
                        converted["detail"] = detail
                    parts.append(converted)

        if role != "assistant":
            for image in images:
                parts.append(
                    {
                        "type": "input_image",
                        "image_url": _image_to_openai_image_url(image),
                    }
                )

        if not parts:
            parts.append({"type": text_type, "text": ""})
        return parts

    def _convert_messages(self, messages: list[dict]) -> tuple[str | None, list[dict]]:
        instructions, non_system = self._split_system_messages(messages)
        converted_messages: list[dict] = []
        for msg in non_system:
            role = msg.get("role", "user")
            if role not in {"user", "assistant"}:
                role = "user"
            converted_messages.append(
                {
                    "role": role,
                    "content": self._convert_message_content(msg),
                }
            )
        return instructions, converted_messages

    async def get_model_response(self, messages: list[dict], **kwargs) -> ModelOutput:
        kwargs.pop("application_id", None)
        kwargs.pop("validate", None)
        kwargs.pop("enforce_max_prompt_length", None)
        kwargs.pop("stop_sequences", None)
        kwargs.pop("stop", None)

        sampling_params = self.sampling_params.copy()
        sampling_params.update(kwargs)

        tools = self._convert_tools(sampling_params.pop("tools", None))
        max_tokens = sampling_params.pop(
            "max_tokens",
            sampling_params.pop("max_new_tokens", self.max_response_length),
        )
        temperature = sampling_params.pop("temperature", None)
        top_p = sampling_params.pop("top_p", None)
        reasoning = sampling_params.pop("reasoning", None)
        if reasoning is None:
            reasoning = copy.deepcopy(self.reasoning)
        extra_body = sampling_params.pop("extra_body", None)
        if extra_body is None:
            extra_body = copy.deepcopy(self.extra_body)

        instructions, input_messages = self._convert_messages(messages)

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "input": input_messages,
            "max_output_tokens": max_tokens,
            "parallel_tool_calls": False,
        }
        if instructions:
            request_kwargs["instructions"] = instructions
        if tools:
            request_kwargs["tools"] = tools
        if reasoning is not None:
            request_kwargs["reasoning"] = reasoning
        if extra_body is not None:
            request_kwargs["extra_body"] = extra_body
        if temperature is not None:
            request_kwargs["temperature"] = temperature
        if top_p is not None:
            request_kwargs["top_p"] = top_p

        retries = self.api_retries
        while retries > 0:
            try:
                response = await self.client.responses.create(
                    timeout=3600, **request_kwargs
                )

                reasoning_parts: list[str] = []
                content_parts: list[str] = []
                tool_calls: list[dict] = []

                for item in getattr(response, "output", []):
                    item_type = getattr(item, "type", None)
                    if item_type == "reasoning":
                        for summary_item in getattr(item, "summary", []) or []:
                            text = getattr(summary_item, "text", "")
                            if text:
                                reasoning_parts.append(text)
                    elif item_type == "message":
                        for content_item in getattr(item, "content", []) or []:
                            text = getattr(content_item, "text", None)
                            if text:
                                content_parts.append(text)
                    elif item_type == "function_call":
                        tool_calls.append(
                            {
                                "id": getattr(item, "call_id", f"call_{len(tool_calls)}"),
                                "type": "function",
                                "function": {
                                    "name": getattr(item, "name", ""),
                                    "arguments": getattr(item, "arguments", "{}"),
                                },
                            }
                        )

                reasoning_text = "\n".join(reasoning_parts).strip()
                content_text = "\n".join(content_parts).strip()
                if reasoning_text:
                    text = f"<think>\n{reasoning_text}\n</think>\n\n{content_text}".strip()
                else:
                    text = content_text

                usage = getattr(response, "usage", None)
                prompt_length = int(getattr(usage, "input_tokens", 0) or 0)
                completion_length = int(getattr(usage, "output_tokens", 0) or 0)

                return ModelOutput(
                    text=text,
                    content=content_text,
                    reasoning=reasoning_text,
                    tool_calls=tool_calls or None,
                    prompt_ids=[],
                    completion_ids=[],
                    logprobs=[],
                    prompt_length=prompt_length,
                    completion_length=completion_length,
                    finish_reason=getattr(response, "status", None),
                )
            except openai.RateLimitError:
                retries -= 1
                if retries == 0:
                    raise Exception("Rate limit reached and retries exhausted.") from None
                print("Sleep for 5 seconds for API limit.")
                await asyncio.sleep(5)
            except Exception as exc:
                retries -= 1
                if retries == 0:
                    raise Exception(
                        f"Error processing content after retries: {exc}"
                    ) from exc
                print(f"Error: {exc}, retrying...")
                await asyncio.sleep(1)
