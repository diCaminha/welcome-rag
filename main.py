from langchain.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document
from sqlalchemy import select
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import os

from db import SessionLocal, init_db
from chunk_model import Chunk

from dotenv import load_dotenv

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


loader = PyPDFLoader("doc_julgado.pdf")

docs = loader.load()

print(f"{len(docs)} páginas carregadas.")
print(docs[2].page_content[:300]) 

for i, d in enumerate(docs):
    print(f"Página {i}: {len(d.page_content)} caracteres")

# criar chunks
fixed_splitter = CharacterTextSplitter(
    chunk_size=180,
    chunk_overlap=50,
    separator="\n"
)
fixed_chunks = fixed_splitter.split_documents(docs)

chunk_example = fixed_chunks[10]

print(f"Docs in           : {len(docs)}")
print(f"Fixed chunks      : {len(fixed_chunks)}")
print(f"Example of chunk: {chunk_example.page_content}")

# criando embeddings
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Caminho onde o índice será salvo
INDEX_PATH = "faiss_index"

# Se já existir, apenas carregar
if os.path.exists(INDEX_PATH):
    print("FAISS index já existe. Carregando...")
    vectorstore = FAISS.load_local(INDEX_PATH, embedding, allow_dangerous_deserialization=True)
else:
    print("FAISS index não encontrado. Criando...")
    # chunks -> sua lista de Document
    vectorstore = FAISS.from_documents(fixed_chunks, embedding)
    vectorstore.save_local(INDEX_PATH)

# configurando conexão com vectordb faiss para consultar buscas e criando retriever
faiss_loaded = FAISS.load_local("faiss_index", embeddings=embedding, allow_dangerous_deserialization=True)
retriever = faiss_loaded.as_retriever(search_kwargs={"k": 5})

while True:
    #consultando no db
    pergunta = input("faça uma pergunta: ")

    resultados = retriever.get_relevant_documents(pergunta)

    context = " ".join(chunk.page_content for chunk in resultados)

    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt_template = ChatPromptTemplate.from_template(
        """
        Você é um assistente de IA que pode responder perguntas com base em um contexto.
        Somente responda se a pergunta for relacionada ao contexto.
        Caso nao encontre a resposta no contexto dado, responda que não tem informação suficiente.
        Contexto: {contexto}
        Pergunta: {questao}
        
        """
    )

    chain = prompt_template | model | StrOutputParser()

    response = chain.invoke({"questao": pergunta, 
                            "contexto": context})

    print(response)