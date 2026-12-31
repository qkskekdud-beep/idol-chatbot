from collections.abc import Iterator

from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.chat_models import generate_from_stream
from langchain_core.messages import AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from pydantic import Field


class RecordingModel(BaseChatModel):
    """실제 에이전트가 호출한 입력을 남기고 정해진 조각을 보낸다."""

    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-test-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return generate_from_stream(self._stream(messages))

    def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
        self.calls.append(list(messages))
        last = messages[-1]
        if isinstance(last, ToolMessage):
            parts = ["사진", " 왔어!"]
        elif "사진" in last.text:
            call = {"name": "send_photo", "args": {"scene": "무대 뒤"}, "id": "photo-1"}
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_calls=[call]))
            return
        elif last.text == "안녕!":
            parts = ["반가", "워!"]
        else:
            parts = [last.text, " 들었어!"]

        for part in parts:
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))
