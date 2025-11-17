import os
import re
import json
import traceback
from dotenv import load_dotenv

# LangChain 관련 라이브러리
from langchain_chroma import Chroma 
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from typing import List, Dict, Any

# --- [API 키 설정] ---
load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

if not OPENAI_API_KEY:
    print("치명적 오류: OPENAI_API_KEY가 .env 파일에 설정되지 않았습니다.")
    exit()

# OpenAI 클라이언트 초기화 (OpenAI 라이브러리 직접 사용)
try:
    from openai import OpenAI
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
except Exception as e:
    print(f"OpenAI 클라이언트 초기화 오류: {e}")
    exit()

# --- [DB 설정] ---
CHROMA_DB_PATH_LAW = "./chroma_db" # 법령 DB 경로
CHROMA_DB_PATH_PRECEDENTS = "./chroma_db_precedents" # 판례 DB 경로
COLLECTION_NAME_LAW = "law_collection"
COLLECTION_NAME_PRECEDENTS = "precedent_collection"

# --- [0단계] 질문 의도 분류 (신규 추가) ---
def classify_query_intent(user_query) -> str:
    """
    LLM을 사용하여 질문 의도를 'LAW_EXPLANATION' 또는 'JUDGMENT_REQUIRED'로 분류합니다.
    """
    system_prompt = (
        "사용자의 질문을 분석하여 그 의도를 다음 둘 중 하나로 분류하십시오.\n"
        "1. LAW_EXPLANATION: 법령의 정의, 처벌 수위, 목록(예: 12대 중과실), 단순 규정 등 '법의 원칙'에 대한 설명을 요구하는 경우.\n"
        "2. JUDGMENT_REQUIRED: '과실 비율', '책임 소재', '예측되는 처벌', '법률 적용 사례' 등 구체적인 사실 관계를 바탕으로 '법률적 판단'이나 '적용 사례'를 요구하는 경우.\n"
        "반드시 'LAW_EXPLANATION' 또는 'JUDGMENT_REQUIRED' 둘 중 하나만 출력하고, 다른 설명은 포함하지 마십시오."
    )
    
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query}
            ],
            temperature=0.0
        )
        intent = response.choices[0].message.content.strip()
        return intent if intent in ["LAW_EXPLANATION", "JUDGMENT_REQUIRED"] else "LAW_EXPLANATION"
    except Exception as e:
        print(f"의도 분류 중 오류: {e}")
        return "LAW_EXPLANATION" # 안전하게 기본값 설정

# --- [1단계] LLM이 법령/조항 추론 ---
def predict_relevant_laws(user_query, previous_attempts=None) -> List[str]:
    """
    LLM이 사용자 질문을 분석하여 관련 법령/조항 문자열 리스트를 추론합니다.
    """
    system_prompt = (
        "당신은 대한민국 법률 전문가입니다.\n"
        "사용자의 [질문]에 답변하기 위해 대한민국 법률에서 근거가 되는 '법령명'과 '조항'을 모두 찾아내십시오.\n"
        "질문의 '핵심 용어'를 '직접 정의'하거나 '주요 목록'을 규정하는 '가장 기본이 되는(primary)' 조항을 우선적으로 찾아야 합니다.\n"
        "출력 형식은 '법령명 제N조' 또는 '법령명 제N조의N' 형태여야 합니다.\n"
        "반드시 쉼표(,)로만 구분하여 한 줄로 출력하고, 다른 설명이나 따옴표를 붙이지 마십시오.\n"
        "출력하는 법령 조항의 총 개수는 10개를 초과해서는 안 됩니다. 가장 핵심적인 조항 10개만 선택하십시오.\n"
    )
    if previous_attempts:
        system_prompt += (
            f"\n[중요] 이전 시도에서 {previous_attempts}를 추론했으나, "
            "관련 조항을 DB에서 찾지 못했습니다. 이는 잘못된 추론일 수 있습니다.\n"
            "질문을 다시 분석하여 '다른' 법령이나 '더 정확한' 조항을 추론하십시오."
        )
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query}
            ],
            temperature=0.0 
        )
        
        predicted_laws_str = response.choices[0].message.content.strip().replace('"', '')
        predicted_laws_list = [law.strip() for law in predicted_laws_str.split(',') if law.strip()]
        
        if len(predicted_laws_list) > 15:
            predicted_laws_list = predicted_laws_list[:15]

        return predicted_laws_list

    except Exception as e:
        print(f"LLM 호출 중 오류: {e}")
        return []

# --- [1.5단계] 조항 파서 (LLM 출력 -> DB 필터) ---
def parse_law_filters(law_strings) -> List[Dict[str, Any]]:
    """
    LLM이 추론한 ['법령 제N조'] 문자열 리스트를 
    DB 메타데이터('N' 또는 'N의N') 형식으로 정확히 파싱합니다.
    """
    filters = []
    
    # 조항 추출 정규식 (사용자 제공 코드와 동일)
    pattern_full = re.compile(r'(.+?)\s*(제\d+(?:의\d+)?조?)') 

    for s in law_strings:
        match_full = pattern_full.search(s)
        
        if match_full:
            source = match_full.group(1).strip()
            article_raw = match_full.group(2).strip()
            
            # 여기서 article_number 파싱 로직을 유지합니다. (사용자 제공 코드와 동일)
            article_number = article_raw.replace('제', '').replace('조', '')
            
            if article_number:
                filters.append({
                    "$and": [
                        {"source": source},
                        {"article_number": article_number}
                    ]
                })
            else: 
                filters.append({"source": source})
        else:
            filters.append({"source": s})
            
    return filters

# --- [2.0단계] 법령 DB 검색 (Statute Retrieval) ---
def query_law_db(filters):
    """
    법령 DB에서 필터와 일치하는 '모든' 문서를 가져옵니다. (db.get 사용)
    """
    
    if not filters:
        print("-> 법령 필터가 없어 검색을 중단합니다.")
        return []

    try:
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        db_laws = Chroma(
            persist_directory=CHROMA_DB_PATH_LAW, 
            embedding_function=embedding_model, 
            collection_name=COLLECTION_NAME_LAW
        )
        
        if len(filters) > 1:
            db_filter = {"$or": filters}
        elif len(filters) == 1:
            db_filter = filters[0]
        else:
            return []

        results = db_laws.get(
            where=db_filter,
            include=["documents", "metadatas"] 
        )
        
        retrieved_docs = []
        doc_texts = results.get('documents', [])
        doc_metas = results.get('metadatas', [{} for _ in doc_texts])
        
        for text, meta in zip(doc_texts, doc_metas):
            retrieved_docs.append(Document(page_content=text, metadata=meta))

        return retrieved_docs

    except Exception as e:
        print(f"법령 DB 검색 중 오류: {e}")
        return []

# --- [2.5단계] 판례 DB 검색 (Precedent Retrieval) ---
def query_precedent_db(user_query):
    """
    판례 DB에서 사용자 질문과 가장 유사한 판례 문서를 검색합니다. (유사도 검색)
    """
    PRECEDENT_DB_PATH = CHROMA_DB_PATH_PRECEDENTS
    PREC_COLLECTION_NAME = COLLECTION_NAME_PRECEDENTS
    
    try:
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        db_prec = Chroma(
            persist_directory=PRECEDENT_DB_PATH,
            embedding_function=embedding_model,
            collection_name=PREC_COLLECTION_NAME
        )
        
        # ⭐️ 판례는 내용 기반 판단이 중요하므로 벡터 유사도 검색을 사용합니다.
        retriever = db_prec.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5} # 가장 유사한 판례 5개만 검색
        )
        
        retrieved_cases = retriever.invoke(user_query)
        return retrieved_cases

    except Exception as e:
        print(f"판례 DB 검색 중 오류: {e}")
        return []


# --- [3단계] 최종 답변 생성 ---
def generate_final_answer(user_query, retrieved_laws, retrieved_cases, intent): # ⭐️ intent 인자 추가
    """
    검색된 법령과 판례를 통합하여 최종 답변을 생성합니다.
    """
    if not retrieved_laws and not retrieved_cases:
        return "관련 법령 및 판례 근거를 DB에서 찾지 못했습니다. DB 구축이 필요하거나 질문을 구체화해주세요."

    # 1. 법령 컨텍스트 생성 (항상 포함)
    law_context = ""
    for i, doc in enumerate(retrieved_laws):
        meta = doc.metadata
        law_context += f"[근거 L{i+1} - {meta.get('source')} 제{meta.get('article_number')}조 {meta.get('clause_number')}항]\n"
        law_context += f"내용: {doc.page_content}\n\n"
        
    # 2. 판례 컨텍스트 생성 (JUDGMENT_REQUIRED이고 실제로 검색된 경우에만 생성)
    case_context = ""
    if intent == "JUDGMENT_REQUIRED" and retrieved_cases:
        for i, doc in enumerate(retrieved_cases):
            meta = doc.metadata
            case_context += f"[사례 C{i+1} - {meta.get('case_name')} / 사건번호: {meta.get('case_number')}]\n"
            case_context += f"참조 조문: {meta.get('ref_articles', '정보 없음')}\n"
            case_context += f"판결 요지: {doc.page_content}\n\n"
        
    # 3. ⭐️ 시스템 프롬프트 수정: 의도에 따라 지침 변경
    if intent == "JUDGMENT_REQUIRED" and case_context:
        # 판단이 필요하고, 판례를 찾은 경우
        system_prompt = (
            "당신은 대한민국 교통사고 전문 변호사입니다.\n"
            "제공된 [법령 규칙]과 [판례 사례]를 통합적으로 분석하여, 사용자 질문에 대해 '법률적 판단'을 내리십시오.\n"
            "**과실 비율, 처벌 예측 등 판단이 필요한 부분은 반드시 가장 유사한 판례를 비교하여 논리적인 근거를 제시해야 합니다.**\n"
            "법령 조항과 판례 사건번호를 명확히 인용하며 전문적으로 답변하십시오.\n"
            "최종적으로 결론을 가장 유사한 판례를 근거로 유죄 또는 배상 책임 성립의 확률을 100% 기준으로 예측하여 답변에 작성해라.\n"
        )
    else:
        # 단순 설명만 필요한 경우 또는 판례를 찾지 못했으나 법령은 있는 경우
        system_prompt = (
            "당신은 대한민국 교통사고 전문 변호사입니다.\n"
            "오직 [제공된 법령 규칙]만을 근거로 하여 [사용자 질문]에 대해 명확하고 전문적으로 답변하십시오.\n"
            "법령 정의 및 목록에 대해 설명할 때는 내용을 절대 요약하거나 단순화하지 말고, 근거 자료에 있는 법률 원문 텍스트 그대로 모두 인용하여 출력하십시오.\n"
            "**판례 사례가 제공되지 않았거나, 단순 설명만 필요하므로, 판례 내용을 절대 언급하지 마십시오.**\n"
            "법령 조항을 명확히 인용하며 전문적으로 답변하십시오.\n"
        )
    
    user_content = (
        f"[사용자 질문]:\n{user_query}\n\n"
        f"---[제공된 법령 규칙]---\n{law_context}\n"
    )
    # 판단이 필요한 경우에만 판례 컨텍스트를 추가
    if case_context:
         user_content += f"---[제공된 판례 사례]---\n{case_context}\n"

    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.1 
        )
        
        return response.choices[0].message.content

    except Exception as e:
        print(f"LLM 답변 생성 중 오류: {e}")
        return "답변 생성 중 오류가 발생했습니다."

# --- 메인 로직 통합 함수 ---
def answer_traffic_query(user_input):
    """
    사용자 질문을 받아 RAG 파이프라인을 실행하고 최종 답변을 반환합니다.
    (법령 + 조건부 판례 이중 검색 및 자가 수정 로직 포함)
    """
    
    # 0. ⭐️ 질문 의도 분류 (신규)
    intent = classify_query_intent(user_input)
    
    # 1. 1차 시도 (추론 및 법령 검색)
    predicted_laws = predict_relevant_laws(user_input)
    filters = parse_law_filters(predicted_laws)
    laws_docs = query_law_db(filters) # ⭐️ 법령 DB 검색
    
    # 2. 2단계 검색 실패 시 (0건), 1단계를 '재시도' (Self-Correction Loop)
    if not laws_docs and predicted_laws: 
        predicted_laws_retry = predict_relevant_laws(user_input, previous_attempts=predicted_laws)
        
        if predicted_laws_retry != predicted_laws: 
            filters = parse_law_filters(predicted_laws_retry)
            laws_docs = query_law_db(filters) # 2단계 재검색

    # 3. ⭐️ 판례 검색 (조건부 실행)
    cases_docs = []
    if intent == "JUDGMENT_REQUIRED":
        cases_docs = query_precedent_db(user_input)
            
    # 4. 최종 답변 생성
    final_answer = generate_final_answer(user_input, laws_docs, cases_docs, intent)
    return final_answer

# --- [메인 실행 로직] ---
if __name__ == "__main__":
    
    print("교통사고 법률 QA (종료: quit / 종료)")
    print("--------------------------------------------------")
    
    while True:
        # 사용자 입력 받기
        user_input = input("질문: ").strip()
        
        if user_input.lower() == 'quit' or user_input.lower() == '종료':
            print("\n시스템을 종료합니다.")
            break
        if not user_input:
            continue

        # 시스템 로직 호출
        response = answer_traffic_query(user_input)
        
        # 결과 출력
        print("\n" + "="*50)
        print("최종 답변:")
        print(response)
        print("="*50 + "\n")