# chatbot.py - Otimizado para Docker/AMD ROCm

import os
import chromadb
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.embeddings import resolve_embed_model
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.query_engine import RetrieverQueryEngine

# --- Configurações de Paths e Modelos (Deve ser consistente com index_project.py) ---
VECTOR_DB_PATH = "./storage/chroma_db" # Path de persistência do ChromaDB no container
COLLECTION_NAME = "code_knowledge"     # Nome da coleção no ChromaDB
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2" 

# Configurações do LLM (Ollama)
OLLAMA_URL = "http://ollama:11434" # Acessa o outro container Docker pelo nome do serviço
LLM_MODEL = "mistral"
LLM_TIMEOUT = 180.0 # Aumentado para 3 minutos para a primeira consulta lenta

# --- Configuração de Aceleração da GPU (ROCm) ---
# Usado para garantir que o retriever use o modelo de embedding acelerado
GPU_DEVICE = "cuda"

def run_chatbot():
    """
    Carrega o índice ChromaDB persistido e inicia o loop de chat.
    """
    
    # 1. Validação de Path
    if not os.path.exists(VECTOR_DB_PATH):
        print(f"ERRO: Diretório de armazenamento '{VECTOR_DB_PATH}' não encontrado.")
        print("Execute 'python index_project.py' dentro do container 'rag_app_service' primeiro.")
        return
    
    # 2. Configurar LLM (Ollama) e Embeddings (Acelerado)
    print("Configurando LLM e Embeddings (usando GPU AMD)...")
    
    # LLM (Mistral) - A URL aponta para o container Ollama
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_URL,           
        request_timeout=LLM_TIMEOUT    
    )

    # Embeddings - Força o uso da GPU (ROCm/PyTorch via 'cuda')
    Settings.embed_model = resolve_embed_model(
        EMBED_MODEL,
        device=GPU_DEVICE              
    )
    
    # 3. Carregar o Índice a partir do ChromaDB
    print("Carregando o índice do projeto a partir do ChromaDB...")
    try:
        chroma_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
        chroma_collection = chroma_client.get_collection(COLLECTION_NAME)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # O VectorStoreIndex é carregado a partir do Vector Store
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=Settings.embed_model
        )
        
    except Exception as e:
        print(f"Erro ao carregar o ChromaDB. Verifique se o index_project.py rodou corretamente. Erro: {e}")
        return

    # 4. Criar o Motor de Consulta (Query Engine)
    # query_engine = index.as_query_engine(...)

    query_engine = index.as_query_engine(
        similarity_top_k=5, 
        system_prompt=(
            "Você é um assistente de código útil e detalhista que **responde exclusivamente em Português do Brasil**. "
            "Use APENAS o contexto fornecido sobre o projeto de software para responder às perguntas. Não adivinhe, "
            "se a informação não estiver no contexto, diga que não sabe. Garanta que toda a sua saída seja em Português."
        )
    )

    print("\n" + "="*40)
    print("--- Documentação Viva Pronta! ---")
    print("Faça sua pergunta sobre o código (ou digite 'bye' para sair):")
    print("="*40)

    # 5. Loop de Chat Interativo
    while True:
        prompt = input("Você: ")
        if prompt.lower() in ["exit", "sair", "bye", "quit", "/bye"]:
            print("Encerrando a sessão.")
            break
        
        try:
            # Envia a pergunta para o motor RAG (Acelerado pela GPU)
            response = query_engine.query(prompt)
            print(f"\nIA: {response}\n")

        except Exception as e:
            # Mensagem de erro mais clara, focando na comunicação inter-container
            print(f"\nOcorreu um erro de comunicação com o Ollama. Verifique se o container 'ollama_service' está ativo. Erro: {e}\n")

if __name__ == "__main__":
    run_chatbot()