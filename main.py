from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain.schema import Document
from sqlalchemy import select
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import os
import time

from db import SessionLocal, init_db
from chunk_model import Chunk

from dotenv import load_dotenv
from metricas import em, f1_token, retrieval_metrics
from preprocess_judicial import preprocess

load_dotenv()


def save_chunks(chunks):
    init_db()

    with SessionLocal() as session:
        
        objs = [
            Chunk(
                content = d.page_content
            )
            for d in chunks
        ]
        session.bulk_save_objects(objs)
        session.commit()

def load_gold_jsonl(path: str):
    import json
    gold = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            gold.append({
                "qid": str(item.get("qid")),
                "question": item["question"],
                "answer": item["answer"],
                "support_snippet": item.get("support_snippet", "")
            })
    return gold

def buscar_chunks(palavra: str, case_sensitive: bool = False):
    """Busca todos os chunks que contenham `palavra`."""
    comodin = f"%{palavra}%"

    with SessionLocal() as session:
        stmt = (
            select(Chunk)
            .where(
                Chunk.content.like(comodin)
                if case_sensitive
                else Chunk.content.ilike(comodin)
            )
        )
        return session.scalars(stmt).all()


def melhora_query(user_query: str):
    prompt_template = ChatPromptTemplate.from_template("""
            Voce é um especialista em criar formatar pergunta de usuário que otimiza o retorno do retrieve de solucões RAG.
            Para a query abaixo, quero que voce a transforme, editando-a, com o intuito de que os documentos retornados na busca sejam os melhores possiveis
            para responder a query.
            O RAG é de integrações de aplicações de sistemas, em que o RAG serve como auxilio em um chat de perguntas sobre entradas, saídas, payloads endpoints
            e regras de negocios das aplicações que compoem uma arquitetura de software.
            Responda apenas a query otimizada como output.
            query: {query}
            query otimizada:
            """)

    chain = prompt_template | model | StrOutputParser()
    
    query_otimizada = chain.invoke({"query": user_query})
    return query_otimizada

def interact(retriever):
    while True:
        q = input("pergunta algo sobre o processo: ")
        
        # melhorar a query enviando-a para uma LLM
        q_otimizada = melhora_query(q)
        
        
        resultados = retriever.get_relevant_documents(q)
        prompt_template = ChatPromptTemplate.from_template("""
            Você é um assistente que responde SOMENTE com base no contexto abaixo.
            - Se a resposta não estiver no contexto, diga exatamente: "Não tem informação suficiente no documento."
            - Ao responder, inclua um pequeno trecho literal do contexto que comprove a resposta.

            Contexto:
            {contexto}

            Pergunta: {questao}
            Resposta:
            """)

        chain = prompt_template | model | StrOutputParser()
            
        context = " ".join(chunk.page_content for chunk in resultados)
            
        pred = chain.invoke({"questao": q_otimizada, 
                                    "contexto": context})
        
        print(pred)

def evaluate(gold, retriever, k=5):
    rows = []
    for item in gold:
        q, a, sup = item["question"], item["answer"], item["support_snippet"]

        # 1) Retrieval
        t0 = time.perf_counter()
        resultados = retriever.get_relevant_documents(q)
        t1 = time.perf_counter()

        rmet = retrieval_metrics(resultados[:k], sup)

        # melhorando a query
        q_melhorada = melhora_query(q)
        
        prompt_template = ChatPromptTemplate.from_template("""
            Você é um assistente que responde SOMENTE com base no contexto abaixo.
            - Se a resposta não estiver no contexto, diga exatamente: "Não tem informação suficiente no documento."
            - Ao responder, inclua um pequeno trecho literal do contexto que comprove a resposta.

            Contexto:
            {contexto}

            Pergunta: {questao}
            Resposta:
            """)
        chain = prompt_template | model | StrOutputParser()
        
        context = " ".join(chunk.page_content for chunk in resultados)
        
        pred = chain.invoke({"questao": q_melhorada, 
                                "contexto": context})

        rows.append({
            "qid": item["qid"],
            "EM": em(pred, a),
            "F1": f1_token(pred, a),
            "Recall@{}".format(k): rmet["recall_at_k"],
            "ContextPrecision@{}".format(k): rmet["context_precision"],
            "RetrieveTime_ms": (t1 - t0) * 1000,
            "pred": pred,
        })
        #print("##################################")
        #print("pergunta: ", q)
        #print("pred: ", pred)
        #print("gold: ", a)
        #print("##################################")

    # Agregados
    n = len(rows)
    agg = {
        "EM_mean": sum(r["EM"] for r in rows) / n,
        "F1_mean": sum(r["F1"] for r in rows) / n,
        "Recall@k_mean": sum(r[f"Recall@{k}"] for r in rows) / n,
        "ContextPrecision@k_mean": sum(r[f"ContextPrecision@{k}"] for r in rows) / n,
        "RetrieveTime_ms_mean": sum(r["RetrieveTime_ms"] for r in rows) / n,
        "N": n,
    }
    return rows, agg


loader = PyPDFDirectoryLoader("arquivos")
docs = loader.load()
print(len(docs), "páginas carregadas")

# criar chunks
fixed_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    separators=[
        "\n\n",              # parágrafos
        "\n",                # linhas
        ". ",                # frases
        "; ", 
        " "            # fallback
    ]
)

fixed_chunks = fixed_splitter.split_documents(docs)

# criando embeddings
embedding = OpenAIEmbeddings(model="text-embedding-3-large")

# Caminho onde o índice será salvo
INDEX_PATH = "faiss_index"

# Se já existir, apenas carregar
if os.path.exists(INDEX_PATH):
    print("FAISS index já existe. Carregando...")
    vectorstore = FAISS.load_local(INDEX_PATH, embedding, allow_dangerous_deserialization=True)
else:
    print("FAISS index não encontrado. Criando...")
    # chunks -> sua lista de Document
    vectorstore = FAISS.from_documents(fixed_chunks, embedding, normalize_L2=True)
    vectorstore.save_local(INDEX_PATH)


# configurando conexão com vectordb faiss para consultar buscas e criando retriever
faiss_loaded = FAISS.load_local("faiss_index", embeddings=embedding, allow_dangerous_deserialization=True)
retriever = faiss_loaded.as_retriever(search_kwargs={"k": 5})

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

gold = load_gold_jsonl("gold_rag_arc.jsonl")

rows, agg = evaluate(gold, retriever)
print(agg)

#interact(retriever)
    