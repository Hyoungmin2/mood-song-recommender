"""
llm_normalizer.py / context_parser.py의 "LLM이 실패해도 앱은 멈추지 않는다"는
핵심 설계 보장을 실제로 검증하는 테스트.

test_llm_normalizer.py는 정상적으로 응답이 오는 경우(실제 Groq API 호출)를
검증하는 테스트였고, 이 파일은 반대로 "Groq API가 실패하는 경우"를 전부
인위적으로 재현해서 normalize_with_llm()과 parse_context(use_llm=True)가
예외를 밖으로 내보내지 않고 조용히 None/기존 동작으로 폴백하는지 확인한다.

네트워크 호출 자체를 가짜 클라이언트(FakeGroqClient)로 대체하기 때문에
실제 GROQ_API_KEY나 네트워크 연결이 전혀 필요 없음 - CI나 오프라인
환경에서도 그대로 실행 가능함. (test_llm_normalizer.py는 반대로 실제 API
키/네트워크가 꼭 있어야 의미가 있는 테스트라서 역할이 다름.)

실행 방법:
    pip3 install pytest  (처음 한 번만)
    pytest -v test_llm_error_handling.py
"""
import httpx
import pandas as pd
import pytest

import context_parser
import llm_normalizer


FAKE_REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _make_ok_response(content):
    """정상 응답과 같은 모양이지만 content만 바꿔치기한 가짜 응답 객체."""
    class _Message:
        pass

    class _Choice:
        pass

    class _Response:
        pass

    message = _Message()
    message.content = content
    choice = _Choice()
    choice.message = message
    response = _Response()
    response.choices = [choice]
    return response


class _FakeCompletions:
    def __init__(self, behavior):
        self.behavior = behavior

    def create(self, **kwargs):
        if self.behavior == "rate_limit":
            response = httpx.Response(429, request=FAKE_REQUEST)
            raise __import__("groq").RateLimitError("rate limit exceeded", response=response, body=None)
        if self.behavior == "connection_error":
            raise __import__("groq").APIConnectionError(request=FAKE_REQUEST)
        if self.behavior == "internal_server_error":
            response = httpx.Response(500, request=FAKE_REQUEST)
            raise __import__("groq").InternalServerError("internal error", response=response, body=None)
        if self.behavior == "generic_exception":
            # 라이브러리가 공식 문서화하지 않은, 완전히 예상 밖의 예외까지도
            # 전부 잡아내는지 확인 (groq 전용 예외 타입이 아닌 경우).
            raise RuntimeError("completely unexpected failure")
        if self.behavior == "empty_content":
            return _make_ok_response("")
        if self.behavior == "none_content":
            return _make_ok_response(None)
        if self.behavior == "no_choices":
            class _Response:
                choices = []
            return _Response()
        if self.behavior == "timeout":
            raise __import__("groq").APITimeoutError(request=FAKE_REQUEST)
        raise AssertionError(f"unknown behavior: {self.behavior}")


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
    "empty_content",
    "none_content",
    "no_choices",
    "timeout",
]


@pytest.fixture
def fake_groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_key_for_error_handling_test")


@pytest.fixture(scope="module")
def dataset_df():
    return pd.read_csv("data/stage2_dataset.csv")


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_normalize_with_llm_fails_silently(monkeypatch, fake_groq_key, behavior):
    """
    client.chat.completions.create()가 어떤 방식으로 실패하든(레이트리밋,
    연결 끊김, 서버 에러, 완전히 예상 못한 예외, 빈/None 응답, choices가
    비어있는 응답, 타임아웃) normalize_with_llm()은 예외를 던지지 않고
    None을 반환해야 한다.
    """
    import groq as groq_module

    monkeypatch.setattr(
        groq_module, "Groq", lambda api_key: _FakeGroqClient(behavior)
    )

    result = llm_normalizer.normalize_with_llm("오늘 비오고 기분 칙칙해")
    assert result is None, f"behavior={behavior!r}인데 예외 없이 None을 반환하지 못함: {result!r}"


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_parse_context_degrades_to_rule_based_only(monkeypatch, fake_groq_key, dataset_df, behavior):
    """
    핵심 보장: use_llm=True로 호출했는데 LLM 호출이 (어떤 이유로든) 실패하면,
    parse_context()의 결과가 use_llm=False로 호출했을 때와 "완전히 동일"해야
    한다. 즉 LLM 실패가 조금이라도 결과에 영향을 주면 안 됨 - 이게 이
    프로젝트의 "LLM은 실패해도 앱은 그대로 동작한다"는 핵심 설계 주장의
    실제 증거.
    """
    import groq as groq_module

    monkeypatch.setattr(
        groq_module, "Groq", lambda api_key: _FakeGroqClient(behavior)
    )

    text = "오늘 비오고 기분 칙칙해"

    target_without_llm, matched_without_llm = context_parser.parse_context(
        text, dataset_df, use_llm=False
    )
    target_with_failing_llm, matched_with_failing_llm = context_parser.parse_context(
        text, dataset_df, use_llm=True
    )

    assert matched_with_failing_llm == matched_without_llm, (
        f"behavior={behavior!r}: LLM이 실패했는데도 matched 결과가 달라짐 - "
        f"{matched_with_failing_llm!r} != {matched_without_llm!r}"
    )
    assert target_with_failing_llm == target_without_llm, (
        f"behavior={behavior!r}: LLM이 실패했는데도 target 특징값이 달라짐"
    )


def test_normalize_with_llm_missing_package(monkeypatch):
    """groq 패키지 자체가 설치 안 돼있는 경우 (ImportError)도 조용히 None."""
    import builtins

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "groq":
            raise ImportError("simulated: groq not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert llm_normalizer.normalize_with_llm("오늘 비오고 기분 칙칙해") is None


def test_normalize_with_llm_missing_key(monkeypatch):
    """GROQ_API_KEY가 아예 설정 안 돼있는 경우도 조용히 None."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm_normalizer.normalize_with_llm("오늘 비오고 기분 칙칙해") is None


def test_is_llm_available_false_without_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm_normalizer.is_llm_available() is False


def test_is_llm_available_true_with_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_key")
    assert llm_normalizer.is_llm_available() is True
