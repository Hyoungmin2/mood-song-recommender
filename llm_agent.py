"""
Agentic tool-calling 라우터: 사용자가 탭을 직접 고르지 않고 자유 문장 하나만
넣으면, LLM(Groq, 네이티브 tool calling/function calling)이 "곡 기반 추천"과
"무드 기반 추천" 중 어느 쪽을 쓸지 스스로 고르고, 그 함수에 넘길 인자(곡
제목/아티스트, 또는 무드 설명/아티스트)까지 함께 추출해준다.

--- 기존 LLM 정규화(llm_normalizer.py)와의 차이 (2026-12-11) ---
llm_normalizer.normalize_with_llm()은 "번역기" 역할만 한다: 입력 문장을
표준 표현으로 바꿔 쓸 뿐, 그 뒤에 어느 추천 함수를 호출할지는 여전히 사람이
(앱의 탭 선택으로) 정한다.

이 모듈은 "어떤 함수를 호출할지" 자체를 LLM이 정하게 한다 - 이게 agentic
tool calling/function calling이다. 다만 기존 설계의 hallucination 방지
원칙은 그대로 유지한다:
  - LLM이 고를 수 있는 도구는 미리 정의한 JSON Schema 2개(find_similar_song,
    search_by_mood)뿐이고, 둘 다 기존에 이미 검증된 결정론적 함수
    (recommend.py의 SongRecommender.recommend / recommend_by_target, 그리고
    context_parser.parse_context)로만 연결된다. LLM이 오디오 특징값을 직접
    만들어내는 경로는 여전히 없다.
  - LLM은 "어떤 도구"와 "그 도구에 넘길 구조화된 인자"(제목/아티스트, 또는
    무드 설명 문자열 + 아티스트)만 고른다 - 추천 로직 자체는 한 글자도
    LLM을 거치지 않는다.
  - 호출이 실패하는 모든 경우(groq 패키지 없음/키 없음/네트워크·타임아웃·
    레이트리밋/모델이 도구를 하나도 안 고름/모르는 도구 이름/인자 JSON
    파싱 실패/필수 인자 누락)에 전부 조용히 None을 반환한다. 상위(app.py)는
    None이면 "자동 판단 실패" 안내를 보여주고 사용자가 기존 수동 탭
    (곡으로 찾기/기분으로 찾기)을 쓰도록 유도한다 - llm_normalizer.py와
    동일한 "실패하면 조용히 폴백" 철학.

--- 모델/파라미터 ---
llm_normalizer.py와 같은 모델(openai/gpt-oss-20b)을 그대로 재사용함 - Groq
문서 확인 결과 tool use를 지원하는 모델임(parallel tool use는 미지원이지만,
이 라우터는 애초에 도구를 1개만 고르면 되므로 상관없음).

--- 2026-12-11 수정: 라우팅 실수 1건 발견 후 프롬프트 보강 ---
실제 Groq API로 12개 케이스(곡 기반 6 + 무드 기반 6)를 돌려본 1차 결과
11/12 (ISSUES.md 참고) - "장맛비라 꿀꿀하다, 방탄소년단 노래 중에 찾아줘"
(무드 패러프레이즈 + "~노래 중에 찾아줘" 표현)를 find_similar_song으로
잘못 라우팅하고 "장맛비라 꿀꿀하다" 자체를 title로 넣어버림. 실제 곡
제목이 전혀 없는데 "OO 노래 중에 찾아줘"라는 표현이 "비슷한 곡 찾기"
패턴과 표면적으로 비슷해서 헷갈린 것으로 판단함. 두 가지로 보강함:
  1) find_similar_song 설명에 "title은 반드시 실제 존재하는 곡의 고유한
     이름이어야 하고, 무드/날씨/감정 문구를 title로 착각해서는 안 된다"는
     제약을 명시적으로 추가.
  2) SYSTEM_PROMPT에 "문장에 실제 곡 제목(고유명사)이 없으면, 아티스트가
     언급돼도 반드시 search_by_mood를 쓰라"는 명시적 판단 규칙을 추가.
  3) reasoning_effort를 "low"에서 "medium"으로 올림 - llm_normalizer.py도
     "low"에서는 더 깊은 유추가 필요한 패러프레이즈를 놓치는 경우가 있어서
     "medium"으로 올렸던 것과 같은 이유(ISSUES.md "LLM(Anthropic/Groq API,
     ...)" 관련 과거 항목 참고).
수정 후 재검증 결과는 ISSUES.md에 추가로 기록함.
"""
import json
import os

from dotenv import load_dotenv

load_dotenv()

LLM_MODEL_NAME = "openai/gpt-oss-20b"
MAX_INPUT_CHARS = 300

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "find_similar_song",
            "description": (
                "Use this ONLY when the user names a specific, real, existing song title (and "
                "optionally its artist) that they already like, and wants OTHER similar songs "
                "recommended. The 'title' argument must be an actual song name (a proper noun) "
                "- never a mood, feeling, weather, or activity phrase. Do NOT use this if the "
                "user only describes a mood/feeling/weather/activity without naming an actual "
                "song, even if they also name an artist and ask to search 'within that artist's "
                "songs' - that pattern belongs to search_by_mood instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "The real, existing song title the user mentioned, as close to verbatim as possible. Must never be a mood/weather/feeling phrase.",
                    },
                    "artist": {
                        "type": "string",
                        "description": "The artist of that song, if mentioned. Empty string if not mentioned.",
                    },
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_by_mood",
            "description": (
                "Use this when the user describes a mood, feeling, weather, walking pace, or "
                "activity (not a specific existing song) and wants song recommendations that "
                "fit that vibe. This also covers phrasing like '<mood description>, find it "
                "among <artist>'s songs' or '<mood description>, <artist> style' - as long as "
                "no actual song title is named, it's a mood search even if an artist is named."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mood_text": {
                        "type": "string",
                        "description": "The user's mood/situation description, in the original Korean, verbatim.",
                    },
                    "artist": {
                        "type": "string",
                        "description": "A preferred artist to anchor the recommendation's genre, if mentioned. Empty string if not mentioned.",
                    },
                },
                "required": ["mood_text"],
            },
        },
    },
]

KNOWN_TOOLS = {"find_similar_song", "search_by_mood"}

SYSTEM_PROMPT = (
    "너는 한국어 노래 추천 앱의 라우터다. 사용자의 한 문장을 보고, 아래 두 도구 중 "
    "정확히 하나를 호출해서 그 문장을 처리해야 한다. 절대 직접 텍스트로 답변하지 "
    "말고, 반드시 도구 호출(tool call)로만 응답해라.\n\n"
    "핵심 판단 기준: 문장 안에 실제 노래 제목(구체적인 곡 이름 고유명사)이 "
    "등장하면 find_similar_song을 써라. 아티스트 이름이 함께 언급돼도, 문장에 "
    "실제 곡 제목이 없다면(기분/날씨/활동 묘사만 있다면) 반드시 search_by_mood를 "
    "써라 - '그 아티스트 노래 중에서 찾아줘/추천해줘'처럼 아티스트의 카탈로그 "
    "안에서 찾아달라는 표현도, 실제 곡 제목이 없으면 search_by_mood다. 기분/"
    "날씨/감정을 나타내는 문구를 title 인자로 넣지 마라."
)


def is_agent_available():
    """
    app.py 사이드바의 "🤖 Agentic 모드" 토글을 활성화/비활성화할지 판단하는
    용도 - llm_normalizer.is_llm_available()과 동일한 기준(groq 패키지 설치 +
    GROQ_API_KEY 설정)을 그대로 재사용한다. 실제 API 호출 성공은 보장하지
    않음 - 그건 route_with_llm()의 실패 시 None 폴백으로 처리됨.
    """
    try:
        import groq  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("GROQ_API_KEY"))


def route_with_llm(text, api_key=None, timeout=10.0):
    """
    text를 보고 두 도구(find_similar_song/search_by_mood) 중 하나를 고르고
    그 인자를 추출해서 {"tool": str, "arguments": dict} 형태로 반환한다.

    실패하면(라이브러리 없음/키 없음/API 에러/도구 미선택/모르는 도구/인자
    파싱 실패/필수 필드 누락 전부 포함) None을 반환한다 - 호출부는 None이면
    자동 판단에 실패했다고 안내하고 기존 수동 탭을 쓰게 하면 됨.
    """
    if not text or not text.strip():
        return None

    try:
        from groq import Groq
    except ImportError:
        return None

    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        return None

    truncated = text.strip()[:MAX_INPUT_CHARS]

    try:
        client = Groq(api_key=key)
        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            max_tokens=600,
            temperature=0,
            reasoning_effort="medium",
            tools=TOOLS,
            tool_choice="required",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": truncated},
            ],
            timeout=timeout,
        )
        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None)
        if not tool_calls:
            return None

        call = tool_calls[0]
        tool_name = call.function.name
        if tool_name not in KNOWN_TOOLS:
            return None

        try:
            arguments = json.loads(call.function.arguments)
        except (ValueError, TypeError):
            return None

        if not isinstance(arguments, dict):
            return None

        if tool_name == "find_similar_song":
            if not str(arguments.get("title") or "").strip():
                return None
        elif tool_name == "search_by_mood":
            if not str(arguments.get("mood_text") or "").strip():
                return None

        return {"tool": tool_name, "arguments": arguments}
    except Exception:
        # 네트워크 에러, 레이트리밋, 타임아웃, 응답 형식 이상 등 - 전부
        # 조용히 폴백. 여기서 예외를 올리면 app.py 전체가 죽어버림.
        return None


if __name__ == "__main__":
    # 수동 점검용: GROQ_API_KEY가 .env에 설정돼 있어야 실제로 호출됨.
    samples = [
        "bad guy 같은 분위기의 다른 곡 추천해줘",
        "오늘 비오고 기분 칙칙해, 아이유 노래로",
        "뛰면서 듣기 좋은 빠른 노래 추천해줘, 방탄소년단 느낌으로",
        "Billie Eilish의 bury a friend 랑 비슷한 곡 있어?",
    ]
    for s in samples:
        print(f"입력: {s!r}")
        print(f"라우팅: {route_with_llm(s)!r}")
        print()
