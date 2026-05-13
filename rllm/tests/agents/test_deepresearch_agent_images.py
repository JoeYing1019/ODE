import asyncio
import base64
from io import BytesIO
from types import SimpleNamespace

from PIL import Image

from vision_deepresearch_async_workflow.deepresearch_agent import MultiTurnReactAgent


def _make_data_uri(color: str) -> str:
    image = Image.new("RGB", (1, 1), color=color)
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    payload = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/jpeg;base64,{payload}"


class ScriptedAgent(MultiTurnReactAgent):
    def __init__(self, responses, tool_result):
        super().__init__(rollout_engine=SimpleNamespace(), tools={})
        self._responses = list(responses)
        self._tool_result = tool_result

    async def call_server(self, messages, max_tries=None, **kwargs):
        return SimpleNamespace(text=self._responses.pop(0))

    async def custom_call_tool(self, tool_name: str, tool_args: dict, **kwargs):
        return self._tool_result


class RecordingRolloutEngine:
    def __init__(self, eot_token: str = "<|im_end|>\n"):
        self.chat_parser = SimpleNamespace(eot_token=eot_token)
        self.calls = []

    async def get_model_response(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return SimpleNamespace(text="<answer>done</answer>", prompt_length=1, completion_length=1)


def test_message_images_flatten_to_all_images_for_initial_and_tool_results():
    tool_image = _make_data_uri("blue")
    agent = ScriptedAgent(
        responses=[
            '<tool_call>{"name": "image_search", "arguments": {"query": "cat"}}</tool_call>',
            "<answer>done</answer>",
        ],
        tool_result=[
            {"type": "image_url", "image_url": {"url": tool_image}, "title": "cat"},
            {"type": "text", "text": "extra context"},
        ],
    )

    result = asyncio.run(
        agent.run(question="question", images=[Image.new("RGB", (1, 1), "red")])
    )

    message_images = []
    for message in result["messages"]:
        message_images.extend(message.get("images", []))

    assert message_images == agent.all_images
    assert len(agent.all_images) == 2
    assert result["messages"][1]["images"] == [agent.all_images[0]]
    assert result["messages"][3]["images"] == [agent.all_images[1]]
    assert "<image: 0>" in result["messages"][1]["content"]
    assert "<image: 1>" in result["messages"][3]["content"]


def test_call_server_adds_default_stop_sequence_from_chat_parser():
    rollout_engine = RecordingRolloutEngine()
    agent = MultiTurnReactAgent(rollout_engine=rollout_engine, tools={})

    asyncio.run(agent.call_server(messages=[{"role": "user", "content": "hi"}]))

    assert rollout_engine.calls[0]["kwargs"]["stop"] == [
        "<|im_end|>\n",
        "<|im_end|>",
    ]


def test_call_server_preserves_explicit_stop_sequences():
    rollout_engine = RecordingRolloutEngine()
    agent = MultiTurnReactAgent(rollout_engine=rollout_engine, tools={})

    asyncio.run(
        agent.call_server(
            messages=[{"role": "user", "content": "hi"}],
            stop_sequences=["</answer>"],
        )
    )

    assert rollout_engine.calls[0]["kwargs"]["stop"] == ["</answer>"]
    assert "stop_sequences" not in rollout_engine.calls[0]["kwargs"]


def test_round_limit_requests_final_answer_instead_of_returning_unknown():
    agent = ScriptedAgent(
        responses=[
            "<think>still searching</think>",
            "<think>best effort</think><answer>final guess</answer>",
        ],
        tool_result=[],
    )
    agent.max_llm_calls = 1

    result = asyncio.run(agent.run(question="question"))

    assert result["termination"] == "answer"
    assert result["prediction"] == "final guess"
    assert any(
        "maximum number of reasoning rounds" in str(message.get("content", ""))
        for message in result["messages"]
        if isinstance(message, dict) and message.get("role") == "user"
    )
