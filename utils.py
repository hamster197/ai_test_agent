import os
from operator import itemgetter
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.globals import set_llm_cache
from langchain_community.cache import InMemoryCache

INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "faiss_index")

set_llm_cache(InMemoryCache())

def new_vectorstore(embeddings):
    urls = [
        "https://bg.irenicus.ru/",
        "https://bg.irenicus.ru/index.php", 
        "https://bg.irenicus.ru/centr.php",
        "https://bg.irenicus.ru/vracham.php", 
        "https://bg.irenicus.ru/pacientam.php", 
        "https://bg.irenicus.ru/nauka.php", 
        "https://bg.irenicus.ru/meropriyatiya.php", 
        "https://bg.irenicus.ru/obrazovanie.php", 
        "https://bg.irenicus.ru/kontakty.php", 
        "https://bg.irenicus.ru/napravleniya.php"
    ]
    
    # continue_on_failure=True гарантирует, что ошибка на одном URL не сломает загрузку остальных
    loader = WebBaseLoader(
        web_paths=urls,
        continue_on_failure=True, 
        header_template={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
    )
    
    print(f"Начало загрузки {len(urls)} URL...")
    data = loader.load()
    print(f"✅ Успешно загружено документов: {len(data)} из {len(urls)}")
    
    # Проверяем, какие именно URL сохранились
    loaded_sources = set(doc.metadata.get("source") for doc in data)
    missing_urls = set(urls) - loaded_sources
    if missing_urls:
        print(f"⚠️ ВНИМАНИЕ: Не удалось загрузить следующие URL: {missing_urls}")
    
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','], 
        chunk_size=1500,
        chunk_overlap=200 
    )
    
    docs = text_splitter.split_documents(data)
    print(f"✅ Разбито на {len(docs)} фрагментов (chunks).")
    
    print("Создание FAISS индекса...")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(INDEX_PATH)
    print("Индекс успешно сохранен.")
    
    return vectorstore

def get_vectorstore(embeddings):
    try:
        fais = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)

        return fais
    
    except Exception as e:
        return new_vectorstore(embeddings)

def format_docs(docs):
    """Форматирует список документов в единый текст. for get_answer()"""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

store = {}

def get_session_history(session_id: str):
    """for get_answer()"""
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

def get_answer(model, vectorstore, question, session_id: str = "session-1"):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    docs = retriever.invoke(question)
    sources = list(set(doc.metadata.get("source", "Неизвестный источник") for doc in docs))
    context_text = format_docs(docs)

    prompt = ChatPromptTemplate.from_messages([
    ("system", """Ты ассистент, отвечающий на вопросы на основе предоставленного контекста.

        Правила:
            - Отвечай только на русском языке
            - Отвечай только на основе контекста ниже
            - Если ответа нет в контексте — скажи нет ответа на сайте
            - Не придумывай информацию

    Контекст:
        {context}"""),
        MessagesPlaceholder(variable_name="history"), 
        ("human", "{question}"),
                                            ])
    rag_chain = (
        {
             "context": itemgetter("question") | retriever | format_docs,
             "question": itemgetter("question"),
             "history": itemgetter("history"),
        }
        | prompt
        | model
        | StrOutputParser()
        )

    rag_chain_with_retry = rag_chain.with_retry(
        stop_after_attempt=3,
        wait_exponential_jitter=True
                                                )
    chain_with_memory = RunnableWithMessageHistory(
                        rag_chain_with_retry,
                        get_session_history,
                        input_messages_key="question",   
                        history_messages_key="history",  
                                                    )
    config = {"configurable": {"session_id": session_id}}

    try:
        response = chain_with_memory.invoke({"question": question}, config=config)
        return {
            "answer": response,
            "sources": sources
        }
    
    except Exception as e:
        print(f"❌ КРИТИЧЕСКАЯ ОШИБКА при генерации ответа: {e}")
        return {
            "answer": "Произошла внутренняя ошибка при обработке запроса.",
            "sources": []
        }

    return response

# add caching ad new fias #gigachat==0.1.43