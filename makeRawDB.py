import os
import time
import requests
import json
from dotenv import load_dotenv

# LangChain 관련 라이브러리
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

# .env 파일에서 환경 변수를 불러옴
load_dotenv()

# API 키 설정
LAW_API_KEY = os.getenv('LAW_API_KEY')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

# API 기본 주소
BASE_URL = 'http://www.law.go.kr/DRF/'

# ChromaDB 저장 경로 및 컬렉션 이름 설정
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "law_collection"

# ⭐️ [수정됨] '조문가지번호'를 포함하여 '항' 단위 Document를 생성하는 함수
def law_json(raw_json_data):
    """API 원본 JSON을 파싱하여 '항(Clause)' 단위의 Document 리스트를 반환합니다."""
    try:
        law_data = raw_json_data['법령']
    except KeyError:
        return [] # 빈 리스트 반환

    basic_info = law_data.get('기본정보', {})
    law_name = basic_info.get('법령명_한글', '정보 없음')
    ministry_info = basic_info.get('소관부처', {})
    ministry = ministry_info.get('content', '정보 없음') 
    enforce_date = basic_info.get('시행일자', '정보 없음')
    
    # 이 법령의 모든 조항이 공유할 기본 메타데이터
    base_metadata = {
        "source": law_name,
        "ministry": ministry,
        "enforce_date": enforce_date
    }

    article_documents = [] # 최종 Document 객체를 담을 리스트
    
    articles_data = law_data.get('조문', {}).get('조문단위', [])
    
    # '조문(Article)' 단위로 루프
    for article in articles_data:
        article_title = article.get('조문제목', '')
        
        # --- ⭐️ [핵심 수정] 조문번호 및 가지번호 처리 ---
        base_article_number = article.get('조문번호', '')
        branch_number = article.get('조문가지번호', '') # 예: "2" or ""
        
        # DB에 저장될 최종 조문 번호 (메타데이터용)
        # 예: "148" 또는 "148의2"
        final_article_number = base_article_number
        
        # page_content에 표시될 조문 번호 (텍스트용)
        # 예: "제148조" 또는 "제148조의2"
        article_display_number = f"제{base_article_number}조"
        
        if branch_number:
            final_article_number = f"{base_article_number}의{branch_number}"
            article_display_number = f"제{base_article_number}조의{branch_number}"
        # --- [수정 완료] ---
            
        article_full_title = f"\n{article_display_number}({article_title})" if article_title else f"\n{article_display_number}"
        article_content_raw = article.get('조문내용', '') # '항'이 없는 조문의 본문

        clauses = article.get('항', [])
        if isinstance(clauses, dict): clauses = [clauses] 

        # --- '항' 단위 청킹 로직 ---
        if not clauses:
            # '항'이 없고 '조' 본문만 있는 경우
            page_content = f"{article_full_title}\n{article_content_raw}"
            article_metadata = base_metadata.copy()
            
            # ⭐️ [수정됨] 올바른 조문번호(final_article_number) 사용
            article_metadata['article_number'] = final_article_number
            article_metadata['article_title'] = article_title
            article_metadata['clause_number'] = "N/A" # 항 없음
            article_documents.append(
                Document(page_content=page_content.strip(), metadata=article_metadata)
            )
        else:
            # '항'이 하나 이상 있는 경우
            
            # '항'이 시작되기 전의 '조' 본문 처리
            if article_content_raw:
                page_content = f"{article_full_title}\n{article_content_raw}"
                article_metadata = base_metadata.copy()
                # ⭐️ [수정됨] 올바른 조문번호(final_article_number) 사용
                article_metadata['article_number'] = final_article_number
                article_metadata['article_title'] = article_title
                article_metadata['clause_number'] = "조 본문" # 항 아님
                article_documents.append(
                    Document(page_content=page_content.strip(), metadata=article_metadata)
                )

            # '항' 단위로 루프
            for clause in clauses:
                clause_number = clause.get('항번호', 'N/A')
                clause_content = clause.get('항내용', '')
                
                # '호(Items)'가 있는 경우
                items = clause.get('호', [])
                if isinstance(items, dict): items = [items]
                
                item_texts = []
                for item in items:
                    item_content = item.get('호내용', '')
                    item_texts.append(f"  {item_content}")
                
                joined_item_texts = "\n".join(item_texts)
                full_clause_text = f"{clause_content}\n{joined_item_texts}".strip()
                
                page_content = f"{article_full_title} (항: {clause_number})\n{full_clause_text}"
                
                article_metadata = base_metadata.copy()
                # ⭐️ [수정됨] 올바른 조문번호(final_article_number) 사용
                article_metadata['article_number'] = final_article_number
                article_metadata['article_title'] = article_title
                article_metadata['clause_number'] = clause_number
                
                article_documents.append(
                    Document(page_content=page_content.strip(), metadata=article_metadata)
                )
                
    return article_documents # '항' 단위 Document 리스트 반환

def fetch_laws_for_db(keywords):
    """주어진 키워드들로 법령 데이터를 가져와 '항(Clause)' 단위 Document 리스트로 반환"""
    all_law_ids = set()
    all_documents_by_clause = [] 

    print("1. 수집 대상 법령 ID 검색을 시작합니다...")
    for keyword in keywords:
        try:
            search_url = BASE_URL + 'lawSearch.do'
            search_params = {'target': 'law', 'OC': LAW_API_KEY, 'query': keyword, 'type': 'JSON'}
            res = requests.get(search_url, params=search_params)
            res.raise_for_status()
            search_data = res.json()
            ids = [law['법령ID'] for law in search_data['LawSearch']['law']]
            all_law_ids.update(ids)
            print(f"- '{keyword}' 검색 완료. ID {len(ids)}개 추가.")
            time.sleep(1)
        except Exception as e:
            print(f"'{keyword}' 검색 중 오류 발생: {e}")
    
    print(f"\n2. 총 {len(all_law_ids)}개의 고유 법령 상세 내용을 수집합니다...")
    for law_id in all_law_ids:
        try:
            detail_url = BASE_URL + 'lawService.do'
            detail_params = {'target': 'law', 'OC': LAW_API_KEY, 'ID': law_id, 'type': 'JSON'}
            res = requests.get(detail_url, params=detail_params)
            res.raise_for_status()
            raw_json = res.json()
            
            # ⭐️ 수정된 law_json 함수 호출
            clause_docs = law_json(raw_json) 
            
            if clause_docs:
                all_documents_by_clause.extend(clause_docs)
                base_law_name = clause_docs[0].metadata.get('source', 'N/A')
                print(f"- 법령 ID {law_id} ({base_law_name}) 완료. (항 {len(clause_docs)}개 수집)")
            time.sleep(1)
        except Exception as e:
            print(f"ID {law_id} 수집 중 오류 발생: {e}")
            
    return all_documents_by_clause # 모든 '항(Clause)' Document 리스트 반환


if __name__ == "__main__":
    
    if not LAW_API_KEY or not OPENAI_API_KEY:
        raise ValueError("오류: .env 파일에 LAW_API_KEY와 OPENAI_API_KEY를 설정해주세요.")

    # 1. DB에 저장할 법령 키워드 정의
    target_keywords = [
        "도로교통법",
        "교통사고처리 특례법",
        "형법",
        "민법",
        "특정범죄 가중처벌 등에 관한 법률",
        "자동차손해배상 보장법"
    ]

    # 2. API로 법령 데이터 수집 및 '항(Clause)' 단위로 전처리
    documents = fetch_laws_for_db(target_keywords)

    if not documents:
        print("수집된 문서가 없어 DB 구축을 중단합니다.")
    else:
        print(f"\n3. 총 {len(documents)}개의 '항(Clause)' 단위 청크를 수집했습니다.")

        print("\n4. OpenAI 임베딩 모델을 사용하여 벡터 변환 후 ChromaDB에 저장합니다...")
        # 4. 임베딩 및 ChromaDB 저장
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        
        db = Chroma.from_documents(
            documents=documents, 
            embedding=embedding_model, 
            persist_directory=CHROMA_DB_PATH,
            collection_name=COLLECTION_NAME
        )
        
        print("\nChromaDB 구축 및 저장이 완료되었습니다.")
        print(f"-> DB 경로: {CHROMA_DB_PATH}")