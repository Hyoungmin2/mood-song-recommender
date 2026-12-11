"""
llm_agent.py의 "라우팅이 실패해도 앱은 멈추지 않는다"는 핵심 설계 보장을
검증하는 테스트. test_llm_error_handling.py(llm_normalizer.py용)와 똑같은
구조/철학을 route_with_llm()에 대해 그대로 적용한 것.

llm_normalizer.py가 실패할 수 있는 경우(레이트리밋/연결 끊김/서버 에러/
타임아웃/빈 응답 등)에 더해서, tool calling 특유의 실패 모드도 검증함:
모델이 도구를 하나도 안 고르는 경우, 모르는 도구 이름을 반환하는 경우,
인자(arguments) JSON이 깨진 경우, 필수 필드(title/mood_text)가 빠진 경우.

네트워크 호출 자체를 가짜 클라이언트(FakeGroqClient)로 대체하기 때문에
실제 GROQ_API_KEY나 네트워크 연결이 전혀 필요 없음 - CI나 오프라인
환경에서도 그대로 실행 가능함. (test_llm_agent_routing_eval.py는 반대로
실제 API 키/네트워크가 꼭 있어야 의미가 있는 테스트라서 역할이 다름.)

실행 방법:
    pip3 install pytest  (처음 한 번만)
    pytest -v test_llm_agent_error_handling.py
"""
import json

import httpx
import pytest

import llm_agent


FAKE_REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


class _FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, name, arguments):
        self.id = "call_fake_1"
        self.type = "function"
        self.function = _FakeFunction(name, arguments)


def _make_tool_call_response(tool_calls):
    class _Message:
        pass

    class _Choice:
        pass

    class _Response:
        pass

    message = _Message()
    message.tool_calls = tool_calls
    message.content = None
    choice = _Choice()
    choice.message = message
    response = _Response()
    response.choices = [choice]
    return response


class _FakeCompletions:
    def __init__(self, behavior):
        self.behavior = behavior

    def create(self, **kwargs):
        b = self.behavior
        if b == "rate_limit":
            response = httpx.Response(429, request=FAKE_REQUEST)
            raise __import__("groq").RateLimitError("rate limit exceeded", response=response, body=None)
        if b == "connection_error":
            raise __import__("groq").APIConnectionError(request=FAKE_REQUEST)
        if b == "internal_server_error":
            response = httpx.Response(500, request=FAKE_REQUEST)
            raise __import__("groq").InternalServerError("internal error", response=response, body=None)
        if b == "generic_exception":
            # 라이브러리가 공식 문서화하지 않은 완전히 예상 밖의 예외까지도
            # 전부 잡아내는지 확인 (groq 전용 예외 타입이 아닌 경우).
            raise RuntimeError("completely unexpected failure")
        if b == "timeout":
            raise __import__("groq").APITimeoutError(request=FAKE_REQUEST)
        if b == "no_tool_calls":
            # 모델이 도구를 하나도 안 고르고 그냥 텍스트로 답하려 한 경우
            return _make_tool_call_response([])
        if b == "unknown_tool":
            # 모델이 존재하지 않는 도구 이름을 반환한 경우(모델이 지어냄)
            return _make_tool_call_response(
                [_FakeToolCall("delete_all_songs", json.dumps({}))]
            )
        if b == "bad_json_arguments":
            # function.arguments가 유효한 JSON이 아닌 경우
            return _make_tool_call_response(
                [_FakeToolCall("find_similar_song", "{이건 json이 아님")]
            )
        if b == "non_dict_arguments":
            # JSON으로는 파싱되지만 object(dict)가 아닌 경우 (예: 리스트)
            return _make_tool_call_response(
                [_FakeToolCall("find_similar_song", json.dumps(["bad guy"]))]
            )
        if b == "missing_required_title":
            # find_similar_song인데 필수 필드 title이 없음
            return _make_tool_call_response(
                [_FakeToolCall("find_similar_song", json.dumps({"artist": "Billie Eilish"}))]
            )
        if b == "missing_required_mood_text":
            # search_by_mood인데 필수 필드 mood_text가 없음
            return _make_tool_call_response(
                [_FakeToolCall("search_by_mood", json.dumps({"artist": "아이유"}))]
            )
        if b == "empty_string_title":
            # title이 있긴 한데 빈 문자열/공백만 있음
            return _make_tool_call_response(
                [_FakeToolCall("find_similar_song", json.dumps({"title": "   "}))]
            )
        raise AssertionError(f"unknown behavior: {b}")


class _FakeChat:
    def __init__(self, behavior):
        self.completions = _FakeCompletions(behavior)


class _FakeGroqClient:
    """groq.Groq(...)를 대체하는 가짜 클라이언트. 생성자 시그니처만 흉내낸다."""
    def __init__(self, behavior):
        self.chat = _FakeChat(behavior)


BEHAVIORS = [
    "rate_limit",
    "connection_error",
    "internal_server_error",
    "generic_exception",
    "timeout",
    "no_tool_calls",
    "unknown_tool",
    "bad_json_arguments",
    "non_dict_arguments",
    "missing_required_title",
    "missing_required_mood_text",
    "empty_string_title",
]


@pytest.fixture
def fake_groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_key_for_agent_error_handling_test")


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_route_with_llm_fails_silently(monkeypatch, fake_groq_key, behavior):
    """
    client.chat.completions.create()가 어떤 방식으로 실패하든(레이트리밋,
    연결 끊김, 서버 에러, 완전히 예상 못한 예외, 타임아웃), 또는 모델이
    도구를 안 고르거나/모르는 도구를 고르거나/인자가 깨져있거나/필수
    필드가 빠져있거나 비어있든, route_with_llm()은 예외를 던지지 않고
    None을 반환해야 한다.
    """
    import groq as groq_module

    monkeypatch.setattr(
        groq_module, "Groq", lambda api_key: _FakeGroqClient(behavior)
    )

    result = llm_agent.route_with_llm("bad guy 같은 분위기의 다른 곡 추천해줘")
    assert result is None, f"behavior={behavior!r}인데 예외 없이 None을 반환하지 못함: {result!r}"


def test_route_with_llm_missing_package(monkeypatch):
    """groq 패키지 자체가 설치 안 돼있는 경우 (ImportError)도 조용히 None."""
    import builtins

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "groq":
            raise ImportError("simulated: groq not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert llm_agent.route_with_llm("bad guy 같은 분위기의 다른 곡 추천해줘") is None


def test_route_with_llm_missing_key(monkeypatch):
    """GROQ_API_KEY가 아예 설정 안 돼있는 경우도 조용히 None."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm_agent.route_with_llm("bad guy 같은 분위기의 다른 곡 추천해줘") is None


def test_route_with_llm_empty_text(fake_groq_key):
    """빈 문자열/공백만 있는 입력은 API를 아예 호출하지 않고 None."""
    assert llm_agent.route_with_llm("") is None
    assert llm_agent.route_with_llm("    ") is None


def test_is_agent_available_false_without_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm_agent.is_agent_available() is False


def test_is_agent_available_true_with_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_key")
    assert llm_agent.is_agent_available() is True


@pytest.mark.parametrize("behavior,expected_tool", [
    ("song_ok", "find_similar_song"),
    ("mood_ok", "search_by_mood"),
])
def test_route_with_llm_succeeds_on_well_formed_tool_call(monkeypatch, fake_groq_key, behavior, expected_tool):
    """
    실패 경로만 확인하면 '항상 None을 반환하는 버그'도 테스트를 통과해버릴
    수 있으므로, 정상적으로 모양이 갖춰진 tool call에 대해서는 실제로 올바른
    tool/arguments를 반환하는지도 함께 확인한다 (양성 대조군).
    """
    import groq as groq_module

    class _OkCompletions:
        def create(self, **kwargs):
            if behavior == "song_ok":
                return _make_tool_call_response(
                    [_FakeToolCall("find_similar_song", json.dumps({"title": "bad guy", "artist": "Billie Eilish"}))]
                )
            return _make_tool_call_response(
                [_FakeToolCall("search_by_mood", json.dumps({"mood_text": "비오고 기분 칙칙해", "artist": "아이유"}))]
            )

    class _OkChat:
        def __init__(self):
            self.completions = _OkCompletions()

    class _OkClient:
        def __init__(self, api_key=None):
            self.chat = _OkChat()

    monkeypatch.setattr(groq_module, "Groq", _OkClient)

    result = llm_agent.route_with_llm("아무 입력")
    assert result is not None
    assert result["tool"] == expected_tool
    if expected_tool == "find_similar_song":
        assert result["arguments"]["title"] == "bad guy"
    else:
        assert result["arguments"]["mood_text"] == "비오고 기분 칙칙해"
