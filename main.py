from langchain.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document

from dotenv import load_dotenv

load_dotenv()


loader = PyPDFLoader("doc_julgado.pdf")

docs = loader.load()

print(f"{len(docs)} páginas carregadas.")
print(docs[2].page_content[:300]) 
# criação do loader do langchain de dados do pdf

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



model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt_template = ChatPromptTemplate.from_template(
    """
    Você é um assistente de IA que pode responder perguntas sobre um processo judicial.
    Somente responda se a pergunta for relacionada ao processo judicial.
    Somente responsa se de fato voce souber a resposta.
    Caso nao saiba a resposta, responda que nao sabe.
    Responda a pergunta: {question}
    """
)

chain = prompt_template | model | StrOutputParser()

response = chain.invoke({"question": "Quais substancias entorpecentes foram encontradas no deposito?"})

print(response)