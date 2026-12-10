from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from pydantic import BaseModel

from fllme.errors import SerializationError
from fllme.models.input import (
    BasicOutputType,
    GenerationInput,
    LLMConfig,
    ThinkingLevel,
    Tool,
    ToolsCallingMode,
    ToolsConfig,
    WebSearchTool,
)
from fllme.models.message import (
    Base64Source,
    MediaContent,
    Message,
    MessageSource,
    TextContent,
    ThinkingContent,
    ToolCallContent,
    ToolResponseContent,
    WebSearchQueryContent,
    UrlSource,
)
from fllme.models.output import (
    CitationType,
    FinishReason,
    GenerationOutput,
    StreamDelta,
    TextDelta,
    ThinkingDelta,
)
from fllme.models.model import LLMModel, ModelCapabilities, Provider, ThinkingStyle
from fllme.providers.base import closest_thinking_level
from fllme.providers.gemini.vertex_v1 import GeminiVertexV1


def _simple_input(text: str = "Hello") -> GenerationInput:
    return GenerationInput(
        model="gemini-2.5-flash",
        conversation=[
            Message(
                source=MessageSource.USER,
                contents=[TextContent(text=text)],
            ),
        ],
    )


async def _lines_from(chunks: list[dict[str, Any]]) -> AsyncIterator[str]:
    for chunk in chunks:
        yield f"data: {json.dumps(chunk)}"


class _Address(BaseModel):
    city: str
    zip_code: str


class _Contact(BaseModel):
    name: str
    address: _Address


class TestSerialize:
    def test_basic_text(self) -> None:
        adapter = GeminiVertexV1()
        payload = adapter.serialize(_simple_input("Hi"))
        assert payload["contents"] == [
            {"role": "user", "parts": [{"text": "Hi"}]},
        ]

    def test_system_prompt(self) -> None:
        adapter = GeminiVertexV1()
        inp = _simple_input()
        inp = inp.model_copy(update={"system_prompt": "Be helpful."})
        payload = adapter.serialize(inp)
        assert payload["systemInstruction"] == {
            "parts": [{"text": "Be helpful."}],
        }

    def test_no_system_prompt(self) -> None:
        adapter = GeminiVertexV1()
        payload = adapter.serialize(_simple_input())
        assert "systemInstruction" not in payload

    def test_generation_config(self) -> None:
        adapter = GeminiVertexV1()
        inp = _simple_input()
        inp = inp.model_copy(
            update={
                "llm_config": LLMConfig(
                    temperature=0.5,
                    top_p=0.9,
                    top_k=40,
                    max_tokens=512,
                    stop=["---"],
                ),
            }
        )
        payload = adapter.serialize(inp)
        gc = payload["generationConfig"]
        assert gc["temperature"] == 0.5
        assert gc["topP"] == 0.9
        assert gc["topK"] == 40
        assert gc["maxOutputTokens"] == 512
        assert gc["stopSequences"] == ["---"]

    def test_thinking_config(self) -> None:
        adapter = GeminiVertexV1()
        inp = _simple_input()
        inp = inp.model_copy(
            update={"llm_config": LLMConfig(thinking=ThinkingLevel.MEDIUM)},
        )
        payload = adapter.serialize(inp)
        assert payload["generationConfig"]["thinkingConfig"] == {
            "thinkingBudget": 8192,
        }

    def test_no_thinking_config(self) -> None:
        adapter = GeminiVertexV1()
        payload = adapter.serialize(_simple_input())
        assert "thinkingConfig" not in payload.get("generationConfig", {})

    def test_structured_output_uses_json_schema(self) -> None:
        adapter = GeminiVertexV1()
        inp = _simple_input()
        inp = inp.model_copy(update={"output_type": _Contact})
        payload = adapter.serialize(inp)
        gc = payload["generationConfig"]
        assert gc["responseMimeType"] == "application/json"
        assert gc["responseJsonSchema"] == _Contact.model_json_schema()
        assert "$defs" in gc["responseJsonSchema"]
        assert "responseSchema" not in gc

    def test_no_structured_output_by_default(self) -> None:
        adapter = GeminiVertexV1()
        payload = adapter.serialize(_simple_input())
        gc = payload.get("generationConfig", {})
        assert "responseJsonSchema" not in gc
        assert "responseMimeType" not in gc

    def test_multi_turn(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.USER,
                    contents=[TextContent(text="Hi")],
                ),
                Message(
                    source=MessageSource.MODEL,
                    contents=[TextContent(text="Hello!")],
                ),
                Message(
                    source=MessageSource.USER,
                    contents=[TextContent(text="How?")],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        assert len(payload["contents"]) == 3
        assert payload["contents"][0]["role"] == "user"
        assert payload["contents"][1]["role"] == "model"
        assert payload["contents"][2]["role"] == "user"

    def test_inline_image(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.USER,
                    contents=[
                        TextContent(text="Describe this."),
                        MediaContent(
                            media_type="image/jpeg",
                            source=Base64Source(data="abc123"),
                        ),
                    ],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        parts = payload["contents"][0]["parts"]
        assert len(parts) == 2
        assert parts[0] == {"text": "Describe this."}
        assert parts[1] == {
            "inlineData": {"mimeType": "image/jpeg", "data": "abc123"},
        }

    def test_gcs_file(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.USER,
                    contents=[
                        TextContent(text="Summarize."),
                        MediaContent(
                            media_type="application/pdf",
                            source=UrlSource(url="gs://bucket/doc.pdf"),
                        ),
                    ],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        parts = payload["contents"][0]["parts"]
        assert parts[1] == {
            "fileData": {
                "mimeType": "application/pdf",
                "fileUri": "gs://bucket/doc.pdf",
            },
        }

    def test_tool_definitions(self) -> None:
        adapter = GeminiVertexV1()
        inp = _simple_input()
        inp = inp.model_copy(
            update={
                "tool_config": ToolsConfig(
                    tools=[
                        Tool(
                            name="get_weather",
                            description="Get weather.",
                            parameters={
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                },
                                "required": ["city"],
                            },
                        ),
                    ],
                    parallel_calling=True,
                    mode=ToolsCallingMode.AUTO,
                ),
            }
        )
        payload = adapter.serialize(inp)
        assert len(payload["tools"]) == 1
        decls = payload["tools"][0]["functionDeclarations"]
        assert len(decls) == 1
        assert decls[0]["name"] == "get_weather"
        assert payload["toolConfig"] == {
            "functionCallingConfig": {"mode": "AUTO"},
        }

    def test_web_search_tool_serialization(self) -> None:
        adapter = GeminiVertexV1()
        inp = _simple_input()
        inp = inp.model_copy(
            update={
                "tool_config": ToolsConfig(
                    tools=[WebSearchTool()],
                    parallel_calling=False,
                    mode=ToolsCallingMode.AUTO,
                ),
            }
        )
        payload = adapter.serialize(inp)
        assert payload["tools"] == [{"enterpriseWebSearch": {}}]
        assert "toolConfig" not in payload

    def test_web_search_tool_with_excluded_domains(self) -> None:
        adapter = GeminiVertexV1()
        inp = _simple_input()
        inp = inp.model_copy(
            update={
                "tool_config": ToolsConfig(
                    tools=[WebSearchTool(exclude_domains=["example.com"])],
                    parallel_calling=False,
                    mode=ToolsCallingMode.AUTO,
                ),
            }
        )
        payload = adapter.serialize(inp)
        assert payload["tools"] == [
            {"enterpriseWebSearch": {"excludeDomains": ["example.com"]}},
        ]

    def test_web_search_and_function_tools_combined(self) -> None:
        adapter = GeminiVertexV1()
        inp = _simple_input()
        inp = inp.model_copy(
            update={
                "tool_config": ToolsConfig(
                    tools=[
                        Tool(
                            name="get_weather",
                            description="Get weather.",
                            parameters={
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        ),
                        WebSearchTool(),
                    ],
                    parallel_calling=True,
                    mode=ToolsCallingMode.AUTO,
                ),
            }
        )
        payload = adapter.serialize(inp)
        assert len(payload["tools"]) == 2
        assert payload["tools"][0]["functionDeclarations"][0]["name"] == "get_weather"
        assert payload["tools"][1] == {"enterpriseWebSearch": {}}
        assert payload["toolConfig"] == {
            "functionCallingConfig": {"mode": "AUTO"},
        }

    def test_tool_response_serialization(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.USER,
                    contents=[TextContent(text="Weather?")],
                ),
                Message(
                    source=MessageSource.MODEL,
                    contents=[
                        ToolCallContent(
                            id="call_1",
                            name="get_weather",
                            arguments={"city": "Paris"},
                        ),
                    ],
                ),
                Message(
                    source=MessageSource.TOOL,
                    contents=[
                        ToolResponseContent(
                            tool_call_id="call_1",
                            content='{"temp": 22}',
                        ),
                    ],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        assert payload["contents"][1]["role"] == "model"
        assert payload["contents"][1]["parts"][0] == {
            "functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
        }
        assert payload["contents"][2]["role"] == "user"
        assert payload["contents"][2]["parts"][0] == {
            "functionResponse": {
                "name": "get_weather",
                "response": {"temp": 22},
            },
        }

    def test_tool_response_plain_text(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.MODEL,
                    contents=[
                        ToolCallContent(
                            id="c1",
                            name="greet",
                            arguments={},
                        ),
                    ],
                ),
                Message(
                    source=MessageSource.TOOL,
                    contents=[
                        ToolResponseContent(
                            tool_call_id="c1",
                            content="hello world",
                        ),
                    ],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        resp_part = payload["contents"][1]["parts"][0]
        assert resp_part["functionResponse"]["response"] == {
            "result": "hello world",
        }

    def test_system_messages_excluded(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.SYSTEM,
                    contents=[TextContent(text="ignored")],
                ),
                Message(
                    source=MessageSource.USER,
                    contents=[TextContent(text="Hi")],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        assert len(payload["contents"]) == 1
        assert payload["contents"][0]["role"] == "user"


class TestParseStream:
    @pytest.mark.asyncio
    async def test_text_streaming(self) -> None:
        adapter = GeminiVertexV1()
        chunks: list[dict[str, Any]] = [
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Hello"}],
                            "role": "model",
                        },
                    }
                ],
                "modelVersion": "gemini-2.5-flash",
            },
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": " world"}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "safetyRatings": [],
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 3,
                    "totalTokenCount": 8,
                },
            },
        ]

        results: list[Any] = []
        async for item in adapter.parse_stream(
            BasicOutputType.TEXT, _lines_from(chunks)
        ):
            results.append(item)

        assert len(results) == 3
        assert isinstance(results[0], StreamDelta)
        assert isinstance(results[0].delta, TextDelta)
        assert results[0].delta.text == "Hello"
        assert isinstance(results[1], StreamDelta)
        assert isinstance(results[1].delta, TextDelta)
        assert results[1].delta.text == " world"
        assert isinstance(results[2], GenerationOutput)
        out: GenerationOutput = results[2]
        assert out.finish_reason == FinishReason.STOP
        assert out.usage.input_tokens == 5
        assert out.usage.output_tokens == 3

    @pytest.mark.asyncio
    async def test_thinking_stream(self) -> None:
        adapter = GeminiVertexV1()
        chunks: list[dict[str, Any]] = [
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "reasoning...", "thought": True}],
                            "role": "model",
                        },
                    }
                ],
            },
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Answer"}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "thoughtsTokenCount": 20,
                    "cachedContentTokenCount": 7,
                    "totalTokenCount": 35,
                },
            },
        ]

        results: list[Any] = []
        async for item in adapter.parse_stream(
            BasicOutputType.TEXT, _lines_from(chunks)
        ):
            results.append(item)

        assert isinstance(results[0], StreamDelta)
        assert isinstance(results[0].delta, ThinkingDelta)
        assert results[0].delta.thinking == "reasoning..."
        assert isinstance(results[1], StreamDelta)
        assert isinstance(results[1].delta, TextDelta)
        assert results[1].delta.text == "Answer"
        out: GenerationOutput = results[2]
        assert out.usage.thinking_tokens == 20
        assert out.usage.cache.read_tokens == 7

    @pytest.mark.asyncio
    async def test_function_call_stream(self) -> None:
        adapter = GeminiVertexV1()
        chunks: list[dict[str, Any]] = [
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "get_weather",
                                        "args": {"city": "Paris"},
                                    },
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 15,
                },
            },
        ]

        results: list[Any] = []
        async for item in adapter.parse_stream(
            BasicOutputType.TEXT, _lines_from(chunks)
        ):
            results.append(item)

        assert len(results) == 1
        assert isinstance(results[0], GenerationOutput)
        out: GenerationOutput = results[0]
        assert out.finish_reason == FinishReason.TOOL_USE
        assert len(out.message.contents) == 1
        tc = out.message.contents[0]
        assert isinstance(tc, ToolCallContent)
        assert tc.name == "get_weather"
        assert tc.arguments == {"city": "Paris"}

    @pytest.mark.asyncio
    async def test_safety_blocked(self) -> None:
        adapter = GeminiVertexV1()
        chunks: list[dict[str, Any]] = [
            {
                "candidates": [
                    {
                        "content": {"parts": [], "role": "model"},
                        "finishReason": "SAFETY",
                        "safetyRatings": [
                            {
                                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                                "probability": "HIGH",
                                "blocked": True,
                            }
                        ],
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 0,
                    "totalTokenCount": 5,
                },
            },
        ]

        results: list[Any] = []
        async for item in adapter.parse_stream(
            BasicOutputType.TEXT, _lines_from(chunks)
        ):
            results.append(item)

        out: GenerationOutput = results[0]
        assert out.finish_reason == FinishReason.CONTENT_FILTER
        assert out.safety is not None
        assert out.safety.blocked is True

    @pytest.mark.asyncio
    async def test_grounding_metadata_parsed_to_citations(self) -> None:
        adapter = GeminiVertexV1()
        chunks: list[dict[str, Any]] = [
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Paris is the capital of France."}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "groundingMetadata": {
                            "webSearchQueries": ["What is the capital of France ?"],
                            "groundingChunks": [
                                {
                                    "web": {
                                        "uri": "https://example.com/paris",
                                        "title": "Paris - Wikipedia",
                                    },
                                },
                            ],
                            "groundingSupports": [
                                {
                                    "segment": {
                                        "startIndex": 0,
                                        "endIndex": 32,
                                        "text": "Paris is the capital of France.",
                                    },
                                    "groundingChunkIndices": [0],
                                },
                            ],
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 13,
                },
            },
        ]

        results: list[Any] = []
        async for item in adapter.parse_stream(
            BasicOutputType.TEXT, _lines_from(chunks)
        ):
            results.append(item)

        out: GenerationOutput = results[-1]
        assert len(out.message.contents) > 0
        assert any(
            isinstance(content, WebSearchQueryContent)
            for content in out.message.contents
        )
        web_search_content = next(
            content
            for content in out.message.contents
            if isinstance(content, WebSearchQueryContent)
        )
        assert web_search_content.query == "What is the capital of France ?"
        assert len(out.citations) == 1
        citation = out.citations[0]
        assert citation.type == CitationType.SEARCH
        assert citation.url == "https://example.com/paris"
        assert citation.title == "Paris - Wikipedia"
        assert citation.span is not None
        assert citation.span.text == "Paris is the capital of France."

    @pytest.mark.asyncio
    async def test_skips_non_sse_lines(self) -> None:
        adapter = GeminiVertexV1()

        async def lines() -> AsyncIterator[str]:
            yield ""
            yield "event: message"
            yield f"data: {json.dumps({'candidates': [{'content': {'parts': [{'text': 'ok'}], 'role': 'model'}, 'finishReason': 'STOP'}], 'usageMetadata': {'promptTokenCount': 1, 'candidatesTokenCount': 1, 'totalTokenCount': 2}})}"
            yield "data: [DONE]"
            yield ""

        results: list[Any] = []
        async for item in adapter.parse_stream(BasicOutputType.TEXT, lines()):
            results.append(item)

        assert isinstance(results[0], StreamDelta)
        assert isinstance(results[1], GenerationOutput)

    @pytest.mark.asyncio
    async def test_function_call_with_thought_signature(self) -> None:
        adapter = GeminiVertexV1()
        chunks: list[dict[str, Any]] = [
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "search",
                                        "args": {"q": "test"},
                                    },
                                    "thoughtSignature": "abc123sig",
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 15,
                },
            },
        ]

        results: list[Any] = []
        async for item in adapter.parse_stream(
            BasicOutputType.TEXT, _lines_from(chunks)
        ):
            results.append(item)

        out: GenerationOutput = results[0]
        tc = out.message.contents[0]
        assert isinstance(tc, ToolCallContent)
        assert tc.thought_signature == "abc123sig"

    @pytest.mark.asyncio
    async def test_function_call_without_thought_signature(self) -> None:
        adapter = GeminiVertexV1()
        chunks: list[dict[str, Any]] = [
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "search",
                                        "args": {"q": "test"},
                                    },
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 15,
                },
            },
        ]

        results: list[Any] = []
        async for item in adapter.parse_stream(
            BasicOutputType.TEXT, _lines_from(chunks)
        ):
            results.append(item)

        out: GenerationOutput = results[0]
        tc = out.message.contents[0]
        assert isinstance(tc, ToolCallContent)
        assert tc.thought_signature is None


class TestSerializeThoughtSignature:
    def test_thought_signature_echoed_in_function_call(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.USER,
                    contents=[TextContent(text="Weather?")],
                ),
                Message(
                    source=MessageSource.MODEL,
                    contents=[
                        ToolCallContent(
                            id="call_1",
                            name="get_weather",
                            arguments={"city": "Paris"},
                            thought_signature="sig_xyz",
                        ),
                    ],
                ),
                Message(
                    source=MessageSource.TOOL,
                    contents=[
                        ToolResponseContent(
                            tool_call_id="call_1",
                            content='{"temp": 22}',
                        ),
                    ],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        fc_part = payload["contents"][1]["parts"][0]
        assert fc_part == {
            "functionCall": {
                "name": "get_weather",
                "args": {"city": "Paris"},
            },
            "thoughtSignature": "sig_xyz",
        }

    def test_no_thought_signature_when_none(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.MODEL,
                    contents=[
                        ToolCallContent(
                            id="call_1",
                            name="get_weather",
                            arguments={"city": "Paris"},
                        ),
                    ],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        fc_part = payload["contents"][0]["parts"][0]
        assert fc_part == {
            "functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
        }

    def test_thinking_content_serialized(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.MODEL,
                    contents=[
                        ThinkingContent(thinking="let me think..."),
                        TextContent(text="Answer"),
                    ],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        parts = payload["contents"][0]["parts"]
        assert parts[0] == {"text": "let me think...", "thought": True}
        assert parts[1] == {"text": "Answer"}

    def test_thinking_content_with_signature_serialized(self) -> None:
        adapter = GeminiVertexV1()
        inp = GenerationInput(
            model="gemini-2.5-flash",
            conversation=[
                Message(
                    source=MessageSource.MODEL,
                    contents=[
                        ThinkingContent(thinking="reasoning...", signature="think_sig"),
                        ToolCallContent(
                            id="c1",
                            name="search",
                            arguments={},
                            thought_signature="fc_sig",
                        ),
                    ],
                ),
            ],
        )
        payload = adapter.serialize(inp)
        parts = payload["contents"][0]["parts"]
        assert parts[0] == {
            "text": "reasoning...",
            "thought": True,
            "thoughtSignature": "think_sig",
        }
        assert parts[1] == {
            "functionCall": {
                "name": "search",
                "args": {},
            },
            "thoughtSignature": "fc_sig",
        }


def _thinking_input(level: ThinkingLevel) -> GenerationInput:
    return _simple_input().model_copy(update={"llm_config": LLMConfig(thinking=level)})


def _gemini_model(**caps: Any) -> LLMModel:
    return LLMModel(
        id="gemini",
        name="Gemini",
        provider=Provider.GEMINI,
        capabilities=ModelCapabilities(**caps),
    )


def _thinking_config(payload: dict[str, Any]) -> dict[str, Any]:
    cfg: dict[str, Any] = payload.get("generationConfig", {}).get("thinkingConfig", {})
    return cfg


class TestThinkingCapabilities:
    @pytest.mark.parametrize(
        ("level", "expected"),
        [(ThinkingLevel.LOW, "LOW"), (ThinkingLevel.HIGH, "HIGH")],
    )
    def test_level_style_sends_level_not_budget(
        self, level: ThinkingLevel, expected: str
    ) -> None:
        payload = GeminiVertexV1().serialize(
            _thinking_input(level), _gemini_model(thinking_style=ThinkingStyle.LEVEL)
        )
        assert _thinking_config(payload) == {"thinkingLevel": expected}

    def test_level_style_maps_to_closest_accepted(self) -> None:
        model = _gemini_model(
            thinking_style=ThinkingStyle.LEVEL,
            thinking_efforts=[ThinkingLevel.LOW, ThinkingLevel.HIGH],
        )
        payload = GeminiVertexV1().serialize(
            _thinking_input(ThinkingLevel.MEDIUM), model
        )
        assert _thinking_config(payload) == {"thinkingLevel": "HIGH"}

    def test_budget_style_is_capped_to_model_maximum(self) -> None:
        model = _gemini_model(
            thinking_style=ThinkingStyle.BUDGET, thinking_budget_max=24576
        )
        payload = GeminiVertexV1().serialize(_thinking_input(ThinkingLevel.HIGH), model)
        assert _thinking_config(payload) == {"thinkingBudget": 24576}

    def test_budget_style_is_raised_to_model_minimum(self) -> None:
        model = _gemini_model(
            thinking_style=ThinkingStyle.BUDGET, thinking_budget_min=2048
        )
        payload = GeminiVertexV1().serialize(_thinking_input(ThinkingLevel.LOW), model)
        assert _thinking_config(payload) == {"thinkingBudget": 2048}

    def test_budget_within_range_unchanged(self) -> None:
        model = _gemini_model(thinking_budget_min=128, thinking_budget_max=24576)
        payload = GeminiVertexV1().serialize(
            _thinking_input(ThinkingLevel.MEDIUM), model
        )
        assert _thinking_config(payload) == {"thinkingBudget": 8192}

    def test_none_style_omits_thinking_config(self) -> None:
        payload = GeminiVertexV1().serialize(
            _thinking_input(ThinkingLevel.HIGH),
            _gemini_model(thinking_style=ThinkingStyle.NONE),
        )
        assert _thinking_config(payload) == {}

    def test_without_capabilities_unchanged(self) -> None:
        payload = GeminiVertexV1().serialize(_thinking_input(ThinkingLevel.HIGH))
        assert _thinking_config(payload) == {"thinkingBudget": 32768}


class TestClosestThinkingLevel:
    def test_unrestricted_returns_level(self) -> None:
        assert (
            closest_thinking_level(ThinkingLevel.MEDIUM, None) == ThinkingLevel.MEDIUM
        )

    def test_accepted_level_kept(self) -> None:
        accepted = [ThinkingLevel.LOW, ThinkingLevel.HIGH]
        assert closest_thinking_level(ThinkingLevel.LOW, accepted) == ThinkingLevel.LOW

    def test_tie_goes_higher(self) -> None:
        accepted = [ThinkingLevel.LOW, ThinkingLevel.HIGH]
        assert (
            closest_thinking_level(ThinkingLevel.MEDIUM, accepted) == ThinkingLevel.HIGH
        )

    def test_picks_nearest(self) -> None:
        accepted = [ThinkingLevel.LOW, ThinkingLevel.MEDIUM]
        assert (
            closest_thinking_level(ThinkingLevel.HIGH, accepted) == ThinkingLevel.MEDIUM
        )


def _tools_input(*tools: Tool | WebSearchTool) -> GenerationInput:
    return _simple_input().model_copy(
        update={
            "tool_config": ToolsConfig(
                tools=list(tools),
                parallel_calling=False,
                mode=ToolsCallingMode.AUTO,
            ),
        }
    )


_FUNC = Tool(name="f", description="d", parameters={"type": "object"})


class TestSearchWithFunctionTools:
    def test_unsupported_model_mixing_raises(self) -> None:
        model = _gemini_model(search_with_function_tools=False)
        with pytest.raises(SerializationError, match="search"):
            GeminiVertexV1().serialize(_tools_input(_FUNC, WebSearchTool()), model)

    def test_unsupported_model_search_only_unchanged(self) -> None:
        model = _gemini_model(search_with_function_tools=False)
        payload = GeminiVertexV1().serialize(_tools_input(WebSearchTool()), model)
        assert payload["tools"] == [{"enterpriseWebSearch": {}}]

    def test_unsupported_model_function_only_unchanged(self) -> None:
        model = _gemini_model(search_with_function_tools=False)
        payload = GeminiVertexV1().serialize(_tools_input(_FUNC), model)
        assert len(payload["tools"]) == 1
        assert "functionDeclarations" in payload["tools"][0]

    def test_default_model_mixing_unchanged(self) -> None:
        for model in (None, _gemini_model()):
            payload = GeminiVertexV1().serialize(
                _tools_input(_FUNC, WebSearchTool()), model
            )
            assert len(payload["tools"]) == 2
