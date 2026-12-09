"""
자유 텍스트를 LLM(Groq API)으로 "정규화"해서, 기존 규칙 기반 키워드
매칭(KEYWORD_RULES)이 더 잘 잡을 수 있는 표현으로 바꿔주는 선택적 전처리 단계.

--- 설계 의도 ---
오디오 특징 목표값을 실제로 계산하는 로직(KEYWORD_RULES, CONCEPT_EXAMPLE_SENTENCES,
그리고 그 위의 1단계 substring / 2단계 임베딩 매칭)은 전부 그대로 둔다.
LLM은 그 로직에 끼어들어 특징값을 직접 정하지 않고, 오직 "사용자가 사전에
없는 표현으로 말했을 때, 사전에 있는 표준 표현으로 바꿔 말해주는 번역기"
역할만 한다.

이렇게 분리하는 이유:
  - 특징 매핑(어떤 표현이 danceability/energy/valence를 얼마나 바꾸는지)은
    여전히 사람이 정하고 검증한 결정론적 규칙이라, LLM이 엉뚱한 소리를
    해도(환각) 최악의 경우 "매칭 안 됨"으로 끝나지 절대 터무니없는 특징값이
    나오지 않는다.
  - 기존 1단계/2단계와 동일한 "실패하면 조용히 원문 그대로 폴백" 패턴을
    그대로 따른다: groq 패키지 미설치, API 키 미설정, 네트워크 실패,
    타임아웃, 레이트리밋 등 어떤 이유로든 실패하면 None을 반환하고, 상위
    (context_parser.parse_context)는 LLM 없이 기존 로직만으로 계속 동작한다.
    즉 이 파일이 아예 없어도, 혹은 API 키를 설정하지 않아도 기존 동작은
    100% 그대로 보존된다.

--- 왜 Anthropic이 아니라 Groq인가 (2026-12-09) ---
처음엔 Anthropic API(claude-haiku-4-5)로 설계했는데, 실제로 쓰려면 최소
$5 선불 크레딧 결제가 필요했음. 이 작업은 "짧은 문장 하나를 표준 표현으로
바꿔 말해주는" 가벼운 작업이라 굳이 유료로 할 필요가 없다고 판단해서,
카드 등록 없이 무료로 쓸 수 있는 Groq API(OpenAI 호환, 오픈소스 가중치
모델을 호스팅)로 바꿈. 무료 한도를 넘겨도 과금되는 게 아니라 429 에러만 돌아옴
(Groq 공식 문서 확인함 - ISSUES.md 참고). 로직/인터페이스(normalize_with_llm
함수 시그니처, 반환값, 실패 시 폴백 방식)는 전혀 바뀌지 않았고 내부 구현만
교체됨.

--- 사용법 ---
.env 파일에 GROQ_API_KEY를 설정하면 활성화된다 (.env.example 참고,
console.groq.com에서 무료로 발급 가능).
키가 없으면 normalize_with_llm()은 그냥 None을 반환한다.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# 작고 빠른 모델 사용 - 이 단계는 "표현 바꿔 말하기" 정도의 단순 작업이라
# 크고 비싼 모델이 필요 없음. Groq가 모델을 교체/폐기하면 여기만 바꾸면 됨.
# 2026-12-09: 처음 고른 "llama-3.1-8b-instant"가 실제 계정에서 404(model_not_found)
# 나는 걸 발견함 - Groq 쪽 모델 라인업이 문서보다 더 자주 바뀌는 것으로 보여서,
# 실제 계정에서 client.models.list()로 지금 쓸 수 있는 모델을 직접 조회해서
# 그중 채팅용 소형 모델인 "openai/gpt-oss-20b"로 교체함(ISSUES.md 참고).
LLM_MODEL_NAME = "openai/gpt-oss-20b"

# 사용자 입력이 비정상적으로 길 경우를 대비한 안전장치 (오남용 방지).
MAX_INPUT_CHARS = 300

SYSTEM_PROMPT = """너는 한국어 문장을 다른 말로 설명하지 않고, 아래 "표준 표현 목록"에 있는 단어를 써서 다시 표현해주는 번역기 역할만 한다.

표준 표현 목록: {concepts}

규칙:
1. 입력 문장의 의미가 표준 표현 목록 중 하나(또는 여러 개)와 비슷하면, 그 표준 단어를 그대로 포함한 10단어 이내의 짧은 한국어 문장으로 바꿔 써라.
2. 입력 문장이 표준 표현 목록과 전혀 관련 없으면, 입력 문장을 그대로 돌려줘라.
3. 절대 설명하지 말고, 다시 쓴 문장 하나만 출력해라. 따옴표나 다른 텍스트를 붙이지 마라."""


def _canonical_concepts():
    # 순환 import 방지: 모듈 로드 시점이 아니라 호출 시점에 가져온다.
    # (context_parser가 이 파일을 import하므로, 반대 방향으로 모듈 최상단에서
    # import하면 순환 import가 됨)
    from context_parser import KEYWORD_RULES

    # 중복 제거하되 원래 순서는 유지
    seen = set()
    ordered = []
    for keyword in KEYWORD_RULES:
        if keyword not in seen:
            seen.add(keyword)
            ordered.append(keyword)
    return ordered


def is_llm_available():
    """
    현재 환경에서 LLM 정규화를 실제로 켤 수 있는 "최소 조건"만 빠르게
    확인한다 (app.py 사이드바 토글을 활성화/비활성화할지 판단하는 용도).
    groq 패키지가 설치돼 있고 GROQ_API_KEY가 설정돼 있어야 True.

    실제 API 호출이 성공한다는 보장은 아니다 - 네트워크 문제, 레이트리밋,
    타임아웃 등은 이 함수가 아니라 normalize_with_llm()의 "실패하면 조용히
    None 반환" 폴백으로 처리된다. 재랭킹 토글의
    reranker.enough_data_for_rerank()와 같은 역할이지만, 데이터 양이 아니라
    패키지/키 유무로 판단한다는 점이 다르다 - 이 기능은 콜드스타트 문제가
    없어서 임계값(threshold) 개념 자체가 없음.
    """
    try:
        import groq  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("GROQ_API_KEY"))


def normalize_with_llm(text, api_key=None, timeout=10.0):
    """
    text를 LLM으로 정규화해서 돌려준다. 실패하면 (라이브러리 없음/키 없음/
    API 에러 전부 포함) None을 반환한다 - 호출부는 None이면 그냥 원문만
    쓰면 됨.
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
        concepts = _canonical_concepts()
        client = Groq(api_key=key)
        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            max_tokens=600,
            temperature=0,
            # gpt-oss 계열은 "추론(reasoning)" 모델이라, reasoning_effort를
            # 낮추지 않으면 내부적으로 생각하는 토큰이 max_tokens를 다
            # 써버려서 정작 최종 답변(content)이 빈 문자열로 나오는 문제가
            # 있었음(ISSUES.md 참고). "none"은 이 모델에서 400 에러가 나서
            # (low/medium/high만 허용) 처음엔 "low"로 설정했는데, "low"에선
            # 좀 더 깊은 유추가 필요한 파라프레이즈(예: "쾌적하네" -> "시원")를
            # 못 잡는 경우가 있어서 "medium"으로 올림 - 응답 속도가 중요한
            # 기능이 아니라 토큰을 좀 더 쓰더라도 정확도를 택함.
            reasoning_effort="medium",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT.format(concepts=", ".join(concepts))},
                {"role": "user", "content": truncated},
            ],
            timeout=timeout,
        )
        normalized = response.choices[0].message.content.strip()
        return normalized or None
    except Exception:
        # 네트워크 에러, 레이트리밋, 타임아웃, 응답 형식 이상 등 - 전부
        # 조용히 폴백. 여기서 예외를 올리면 parse_context 전체가 죽어버림.
        return None


if __name__ == "__main__":
    # 수동 점검용: GROQ_API_KEY가 .env에 설정돼 있어야 실제로 호출됨.
    samples = [
        "장맛비라 꿀꿀하다",
        "오늘 저녁 뭐 먹을지 고민중이야",
        "밖에 나가서 천천히 걸으면서 듣고싶어",
    ]
    for s in samples:
        print(f"입력: {s!r}")
        print(f"정규화: {normalize_with_llm(s)!r}")
        print()
