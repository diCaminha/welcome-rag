from langchain.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser


from dotenv import load_dotenv

load_dotenv()


loader = PyPDFLoader("doc_julgado.pdf")

docs = loader.load()

print(f"{len(docs)} páginas carregadas.")
print(docs[2].page_content[:300]) 
# criação do loader do langchain de dados do pdf



model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

questao = "SUS tem duas portas de acesso para a saúde"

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

response = chain.invoke({"questao": questao, "contexto": ""})

print(response)


