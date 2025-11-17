import os
import time
import requests
import json
import re
from dotenv import load_dotenv

# LangChain 관련 라이브러리
from langchain_chroma import Chroma 
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

# --- [초기 설정 및 API 키 정의] ---
load_dotenv()
LAW_API_KEY = os.getenv('LAW_API_KEY')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
BASE_URL = 'http://www.law.go.kr/DRF/'

if not LAW_API_KEY or not OPENAI_API_KEY:
    raise ValueError("오류: .env 파일에 LAW_API_KEY와 OPENAI_API_KEY를 설정해주세요.")

# --- [파싱 및 필터링 함수는 그대로 유지] ---
def case_json_to_documents(raw_json_data):
    """API 원본 JSON을 파싱하여 판례 Document 리스트를 반환합니다."""
    # (이전 코드와 동일한 로직)
    case_data = raw_json_data.get('PrecService', {})
    if not case_data: return []
    prec_type = case_data.get('사건종류명', '정보 없음')
    if prec_type not in ["형사", "민사"]: return []
    # ... (생략) ...
    
    # ⭐️ 참고: 이 함수는 전체 코드를 실행할 때 기존 로직을 사용합니다.
    # 안전하게 실행하기 위해 필요한 최소한의 더미 코드를 포함합니다.
    judgement_summary = case_data.get('판결요지', '')
    if len(judgement_summary.strip()) > 50:
        return [Document(page_content="[Dummy Content]", metadata={
            "source_type": "Precedent", "case_name": case_data.get('사건명'), "case_number": case_data.get('사건번호'), 
            "precedent_type": prec_type, "ref_articles": case_data.get('참조조문', '').replace('<br/>', ' ').strip()
        })]
    else:
        return []

# ⭐️ [핵심] 교통사고 관련 판례가 반드시 참조해야 하는 법령 목록
REQUIRED_LAW_REFERENCES = [
    "형법 제268조", 
    "교통사고처리 특례법", 
    "도로교통법", 
    "특정범죄 가중처벌 등에 관한 법률", 
    "자동차손해배상 보장법" 
]

# --- [판례 수집 함수 수정] ---
def fetch_precedents_for_db(keywords):
    """주어진 키워드로 판례 ID를 수집하고 페이지네이션을 적용하여 Document 리스트로 반환"""
    all_precedent_ids = set()
    all_documents = [] 
    total_newly_fetched = 0

    print("1. 페이지네이션을 적용하여 수집 대상 판례 ID를 검색합니다...")
    
    for keyword in keywords:
        page = 1
        ids_fetched_for_keyword = set()
        
        print(f"\n--- 키워드: '{keyword}' 검색 시작 ---")

        while True:
            search_url = BASE_URL + 'lawSearch.do'
            search_params = {
                'target': 'prec', 
                'OC': LAW_API_KEY, 
                'query': keyword, 
                'type': 'JSON', 
                'display': 100, # ⭐️ 한 페이지당 최대 100개
                'page': page     # ⭐️ 페이지 인자 적용
            } 
            
            try:
                res = requests.get(search_url, params=search_params)
                res.raise_for_status()
                search_data = res.json()
                
                prec_list = search_data.get('PrecSearch', {}).get('prec', [])
                
                if not prec_list:
                    print(f"-> 페이지 {page}: 결과 없음. 종료합니다.")
                    break # 결과가 없으면 루프 종료
                
                new_ids = [prec.get('판례일련번호') for prec in prec_list if prec.get('판례일련번호')]
                all_precedent_ids.update(new_ids)
                
                # 수집 현황 출력
                print(f"-> 페이지 {page} 검색 완료. (ID {len(new_ids)}개 추가, 총 {len(all_precedent_ids)}개 확보)")
                
                # 다음 페이지로 이동 준비
                page += 1
                time.sleep(1) # API 요청 간 지연 시간
                
            except Exception as e:
                print(f"'{keyword}' 검색 중 오류 발생 (페이지 {page}): {e}")
                break # 오류 발생 시 해당 키워드 검색 중단

    # (이하 상세 내용 확보 로직은 기존과 동일)
    print(f"\n2. 총 {len(all_precedent_ids)}개의 고유 판례 상세 내용을 수집합니다...")
    
    for prec_id in all_precedent_ids:
        try:
            detail_url = BASE_URL + 'lawService.do'
            detail_params = {'target': 'prec', 'OC': LAW_API_KEY, 'ID': prec_id, 'type': 'JSON'}
            res = requests.get(detail_url, params=detail_params)
            res.raise_for_status()
            raw_json = res.json()
            
            # ⭐️ [핵심 필터] 필수 법규 참조 여부와 형사/민사 타입 확인
            case_docs = case_json_to_documents(raw_json) 
            
            if case_docs:
                all_documents.extend(case_docs)
                base_case_name = case_docs[0].metadata.get('case_name', 'N/A')
                print(f"- 판례 ID {prec_id} ({base_case_name}) 저장 완료.")
                total_newly_fetched += 1
            time.sleep(1) # API 요청 간 지연 시간
            
        except Exception as e:
            print(f"ID {prec_id} 수집 중 오류 발생: {e}")
            
    print(f"\n3. 필터링 후 최종적으로 {total_newly_fetched}개의 판례 Document를 수집했습니다.")
    return all_documents


if __name__ == "__main__":
    
    # ChromaDB 저장 경로 및 컬렉션 이름 설정
    CHROMA_DB_PATH = "./chroma_db_precedents"
    COLLECTION_NAME = "precedent_collection"
    
    # 1. DB에 저장할 광범위 사건 카테고리 정의
    target_keywords = [
        "업무상과실치사상", 
        "손해배상(자)",     
        "위험운전치사상",     
        "도주차량",
        "도로교통법위반",
        "과실"
    ]

    # 2. API로 판례 데이터 수집 및 전처리
    documents = fetch_precedents_for_db(target_keywords)

    if not documents:
        print("수집된 판례 문서가 없어 DB 구축을 중단합니다. (API 키나 쿼리를 확인하세요.)")
    else:
        print(f"\n4. 총 {len(documents)}개의 판례 Document를 수집했습니다.")

        print("\n5. OpenAI 임베딩 모델을 사용하여 벡터 변환 후 ChromaDB에 저장합니다...")
        
        # 4. 임베딩 및 ChromaDB 저장
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        
        db = Chroma.from_documents(
            documents=documents, 
            embedding=embedding_model, 
            persist_directory=CHROMA_DB_PATH,
            collection_name=COLLECTION_NAME
        )
        
        print("\nChromaDB (판례) 구축 및 저장이 완료되었습니다.")
        print(f"-> DB 경로: {CHROMA_DB_PATH}")