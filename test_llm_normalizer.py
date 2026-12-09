"""
LLM 정규화 단계(llm_normalizer.py)가 실제로 1단계(substring) 매칭이 놓치는
표현을 얼마나 잘 "표준 표현"으로 바꿔주는지 확인하는 테스트 스크립트.

- 테스트 문장은 전부 KEYWORD_RULES에 있는 키워드를 "글자 그대로" 포함하지
  않도록 일부러 골랐다 (바꿔 말하기 전엔 1단계가 절대 못 잡는 표현들).
  use_embedding=False로 돌려서 2단계(임베딩)의 기여를 배제하고, 순수하게
  LLM 정규화 단계만의 효과를 측정한다.
- 마지막 2개는 "아무 개념과도 관련 없는 문장" 네거티브 컨트롤 - LLM이
  억지로 아무 키워드나 끼워맞추지 않는지 확인한다.

실행 전: .env에 GROQ_API_KEY를 설정해야 함 (.env.example 참고,
console.groq.com에서 무료로 발급 가능).
키가 없으면 전부 "스킵됨"으로 표시하고 정직하게 알려준다(거짓 실패 방지).
"""
import os

import pandas as pd
from dotenv import load_dotenv

import context_parser
import llm_normalizer
from llm_normalizer import normalize_with_llm

load_dotenv()

# (입력 문장, 이 중 하나라도 매칭되면 성공인 허용 키워드 목록)
# 빈 리스트면 "아무 것도 매칭되면 안 되는" 네거티브 컨트롤.
TEST_CASES = [
    ("오늘따라 기분이 붕 뜨는 것 같아", ["신남", "신나", "행복", "happy"]),
    ("마음이 너무 무겁고 가라앉아", ["우울", "슬픔", "슬퍼", "다운"]),
    ("번아웃 와서 손가락 하나 까딱하기 싫어", ["다운", "우울"]),
    ("오늘 왠지 다 좋고 만족스러워", ["행복", "신남", "신나"]),
    ("요즘 사는 게 참 즐겁다", ["행복", "신남", "신나"]),
    ("마음이 가라앉고 눈물이 날 것 같아", ["우울", "슬픔", "슬퍼"]),
    ("거북이처럼 느긋하게 걷고싶어", ["느리게", "느림", "산책", "여유"]),
    ("집 앞을 어슬렁어슬렁 돌아다니는 중", ["산책", "느리게", "여유"]),
    ("총알처럼 질주하고 싶은 기분이야", ["빠르게", "빠름"]),
    ("지금 숨차게 달리고 있어", ["뛰면서", "조깅", "런닝", "빠르게"]),
    ("땀 뻘뻘 흘리면서 운동장 돌고 있어", ["뛰면서", "조깅", "런닝"]),
    ("하늘이 티 없이 쨍쨍해", ["맑음", "화창"]),
    ("하루종일 추적추적 내려서 눅눅해", ["비", "장마"]),
    ("며칠째 계속 질척하게 내리네", ["비", "장마"]),
    ("하늘이 뿌옇고 우중충해", ["흐림", "구름"]),
    ("하늘에 뭉게뭉게 뜬 게 가득해", ["구름", "흐림"]),
    ("선선하니 살랑살랑 불어와 좋다", ["바람", "시원"]),
    ("에어컨 튼 것처럼 쾌적하네", ["시원", "바람"]),
    ("오싹할 정도로 묘한 기운이 감도는 노래가 좋아", ["신비"]),
    ("뭔가 홀린 듯한 몽환적인 느낌을 원해", ["신비"]),
    # 네거티브 컨트롤 - 아무 개념과도 안 맞아야 정상
    ("오늘 저녁 뭐 먹을지 고민중이야", []),
    ("이 코드 왜 안 돌아가지", []),
]


def already_api_available():
    try:
        import groq  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("GROQ_API_KEY"))


def main():
    if not already_api_available():
        print(
            "GROQ_API_KEY가 설정되지 않았거나 groq 패키지가 "
            "설치되지 않음 - 테스트를 건너뜀 (.env.example 참고해서 .env에 "
            "키를 설정하고 `pip install groq`를 먼저 할 것)."
        )
        return

    df = pd.read_csv("data/stage2_dataset.csv")

    passed, failed = 0, []
    for text, acceptable in TEST_CASES:
        # API는 케이스당 딱 한 번만 호출한다. parse_context(use_llm=True)가
        # 내부에서 normalize_with_llm을 다시 호출하면 (요청이 완전히
        # 결정론적이지 않을 수 있어서) 화면에 보여준 결과랑 실제 매칭에 쓰인
        # 결과가 서로 달라질 수 있어서, 호출 결과를 캐싱해서 재사용하도록
        # 일시적으로 몽키패치함.
        llm_text = normalize_with_llm(text)
        original_normalize = llm_normalizer.normalize_with_llm
        llm_normalizer.normalize_with_llm = lambda *args, **kwargs: llm_text
        try:
            _, matched = context_parser.parse_context(text, df, use_embedding=False, use_llm=True)
        finally:
            llm_normalizer.normalize_with_llm = original_normalize

        matched_keywords = set()
        for label in matched:
            # "우울(LLM정규화:'...')" 형태에서 순수 키워드만 추출
            matched_keywords.add(label.split("(")[0])

        if acceptable:
            ok = any(k in matched_keywords for k in acceptable)
        else:
            ok = len(matched_keywords) == 0

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed.append((text, acceptable, matched, llm_text))

        print(f"[{status}] {text!r}")
        print(f"       LLM 정규화 결과: {llm_text!r}")
        print(f"       매칭됨: {matched}")
        print()

    total = len(TEST_CASES)
    print(f"--- 결과: {passed}/{total} 통과 ---")
    if failed:
        print("\n실패한 케이스:")
        for text, acceptable, matched, llm_text in failed:
            print(f"  입력: {text!r}")
            print(f"  기대(허용 키워드): {acceptable}")
            print(f"  LLM 정규화: {llm_text!r}")
            print(f"  실제 매칭: {matched}")
            print()


if __name__ == "__main__":
    main()
