from __future__ import annotations

import asyncio
import base64
import re
import time
from io import BytesIO
from typing import Any, List, Optional

from PIL import Image

from rllm.agents.agent import Action, Episode, Step, Trajectory
from rllm.engine.rollout import RolloutEngine
from rllm.rewards.reward_fn import RewardFunction
from rllm.workflows.workflow import TerminationReason, Workflow


SYSTEM_PROMPT_DIRECT_ANSWER = """Answer the user's question using the provided text and images."""


def _to_pil_image(img: Any) -> Optional[Image.Image]:
    if isinstance(img, Image.Image):
        return img

    if isinstance(img, str) and img.startswith("data:image/"):
        try:
            _, encoded = img.split(",", 1)
            image_bytes = base64.b64decode(encoded)
            return Image.open(BytesIO(image_bytes)).convert("RGB")
        except Exception:  # noqa: BLE001
            return None

    if isinstance(img, dict):
        if "bytes" in img and img["bytes"] is not None:
            try:
                return Image.open(BytesIO(img["bytes"])).convert("RGB")
            except Exception:  # noqa: BLE001
                return None
        for key in ("data", "path", "url"):
            value = img.get(key)
            if not isinstance(value, str) or not value:
                continue
            if value.startswith("data:image/"):
                try:
                    _, encoded = value.split(",", 1)
                    image_bytes = base64.b64decode(encoded)
                    return Image.open(BytesIO(image_bytes)).convert("RGB")
                except Exception:  # noqa: BLE001
                    return None
            try:
                return Image.open(value).convert("RGB")
            except Exception:  # noqa: BLE001
                continue

    if isinstance(img, str):
        try:
            return Image.open(img).convert("RGB")
        except Exception:  # noqa: BLE001
            return None

    return None


def _extract_answer_text(content: str) -> str:
    if not isinstance(content, str):
        return ""
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", content, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    stripped = content.strip()
    if "<tool_call>" in stripped or "</tool_call>" in stripped:
        return ""
    return stripped


def _build_user_message(question: str, images: list[Image.Image]) -> tuple[dict, list[str]]:
    all_images: list[str] = []
    for img in images:
        buffer = BytesIO()
        img.save(buffer, format="JPEG")
        all_images.append(
            f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"
        )

    if all_images:
        image_labels = "\n".join(
            f"The following image is <image: {i}>: <image>"
            for i in range(len(all_images))
        )
        return (
            {
                "role": "user",
                "content": f"{image_labels}\n{question}",
                "images": all_images,
            },
            all_images,
        )

    return {"role": "user", "content": question}, all_images


class DirectAnswerWorkflow(Workflow):
    def __init__(
        self,
        rollout_engine: RolloutEngine,
        executor,
        reward_function: RewardFunction | None = None,
        system_prompt: str | None = None,
        max_turn_tokens: int | None = None,
        max_prompt_tokens: int | None = None,
        **kwargs,
    ):
        super().__init__(rollout_engine, executor, **kwargs)
        self.reward_function = reward_function
        self.system_prompt = system_prompt or SYSTEM_PROMPT_DIRECT_ANSWER
        self.max_turn_tokens = max_turn_tokens
        self.max_prompt_tokens = max_prompt_tokens

    def _get_default_stop_sequences(self) -> list[str]:
        chat_parser = getattr(self.rollout_engine, "chat_parser", None)
        eot_token = getattr(chat_parser, "eot_token", None)
        if isinstance(eot_token, str) and eot_token:
            stop_sequences = [eot_token]
            stripped_eot_token = eot_token.rstrip()
            if stripped_eot_token and stripped_eot_token not in stop_sequences:
                stop_sequences.append(stripped_eot_token)
            return stop_sequences
        return []

    async def run(self, task: dict, uid: str, **kwargs) -> Episode:
        self.reset(task=task, uid=uid)
        question = task.get("question", task.get("query", "No question provided"))
        answer = task.get("answer", "")
        raw_images = task.get("images") or []
        if not isinstance(raw_images, list):
            raw_images = [raw_images]
        pil_images: List[Image.Image] = []
        for img in raw_images:
            pil = _to_pil_image(img)
            if pil is not None:
                pil_images.append(pil)

        user_message, _ = _build_user_message(question, pil_images)
        messages = [
            {"role": "system", "content": self.system_prompt},
            user_message,
        ]

        request_kwargs = dict(kwargs)
        if self.max_turn_tokens is not None:
            request_kwargs.setdefault("max_tokens", self.max_turn_tokens)
        if not getattr(self.rollout_engine, "supports_native_tool_calling", False):
            stop_sequences = self._get_default_stop_sequences()
            if stop_sequences:
                request_kwargs.setdefault("stop", stop_sequences)

        start_time = time.time()
        response = await self.rollout_engine.get_model_response(messages=messages, **request_kwargs)

        content = response.text if hasattr(response, "text") and response.text else ""
        prediction = _extract_answer_text(content)
        unexpected_tool_calls = getattr(response, "tool_calls", None) or []
        if unexpected_tool_calls:
            prediction = ""

        assistant_message = {
            "role": "assistant",
            "content": content.strip(),
            "step_error": bool(unexpected_tool_calls),
        }
        messages.append(assistant_message)

        step = Step(
            chat_completions=messages.copy(),
            model_response=assistant_message["content"],
            action=Action(action={"type": "final_answer", "answer": prediction}),
            observation="",
            reward=0.0,
        )
        if unexpected_tool_calls:
            step.info["step_error"] = True
            step.info["unexpected_tool_calls"] = len(unexpected_tool_calls)
        step.done = True

        trajectory = Trajectory(
            name="direct_answer_agent",
            task=task,
            steps=[step],
            reward=0.0,
            info={},
        )

        episode = Episode()
        episode.id = uid
        episode.task = task
        episode.trajectories = [trajectory]
        episode.termination_reason = (
            TerminationReason.UNKNOWN
            if unexpected_tool_calls or not prediction
            else TerminationReason.ENV_DONE
        )
        episode.is_correct = False
        episode.metrics = {}
        episode.info = {
            "rounds": 1,
            "time_taken": time.time() - start_time,
            "prediction": prediction,
            "answer": answer,
            "token_usage": {
                "prompt": getattr(response, "prompt_length", 0),
                "completion": getattr(response, "completion_length", 0),
                "max_prompt": self.max_prompt_tokens,
            },
        }
        if unexpected_tool_calls:
            episode.info["unexpected_tool_calls"] = unexpected_tool_calls

        if self.reward_function is not None and prediction:
            try:
                if asyncio.iscoroutinefunction(self.reward_function):
                    reward_out = await self.reward_function(task, prediction)
                else:
                    loop = asyncio.get_running_loop()
                    reward_out = await loop.run_in_executor(
                        self.executor,
                        lambda: self.reward_function(task, prediction),
                    )
            except Exception as err:  # noqa: BLE001
                episode.info["reward_error"] = str(err)
            else:
                if reward_out.is_correct is not None:
                    episode.is_correct = bool(reward_out.is_correct)
                if isinstance(reward_out.metadata, dict):
                    episode.info["reward_metadata"] = reward_out.metadata
                if getattr(reward_out, "reward", None) is not None:
                    episode.info["reward_function_reward"] = float(reward_out.reward)

        if not episode.is_correct and prediction and answer:
            episode.is_correct = prediction.strip().lower() == answer.strip().lower()

        outcome_reward = 1.0 if episode.is_correct else 0.0
        trajectory.reward = outcome_reward
        step.reward = outcome_reward
        episode.metrics = {
            "reward/outcome": outcome_reward,
            "masked": 0.0 if prediction and not unexpected_tool_calls else 1.0,
        }
        if not prediction:
            episode.info["mask_reason"] = (
                "unexpected_tool_call" if unexpected_tool_calls else "no_final_answer"
            )

        return episode

    def reset(self, task: dict | None = None, uid: str | None = None):
        self.uid = uid
        self.task = task
        self._completed_trajectories = []

    def is_multithread_safe(self) -> bool:
        return True


__all__ = ["DirectAnswerWorkflow", "SYSTEM_PROMPT_DIRECT_ANSWER"]
