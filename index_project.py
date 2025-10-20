# index_project.py - Otimizado para Docker/AMD ROCm

import os
import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.embeddings import resolve_embed_model
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext

# --- Configurações de Paths e Modelos ---
# O diretório de dados mapeado do seu host via Docker
DATA_DIR = "./WMS" 
# O diretório de persistência do ChromaDB mapeado do seu host via Docker
VECTOR_DB_PATH = "./storage/chroma_db" 
COLLECTION_NAME = "code_knowledge"
# Modelo de Embedding (Ollama usa este nome para baixar o modelo de embedding, se necessário)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2" 

# --- Configuração de Aceleração da GPU (ROCm) ---
# No ambiente Docker ROCm/PyTorch, 'cuda' é o dispositivo que mapeia para a GPU AMD.
GPU_DEVICE = "cuda"

def setup_index():
    """
    Carrega documentos, configura o modelo de embedding na GPU e cria/atualiza o índice ChromaDB.
    """
    print(f"Iniciando a indexação do diretório: {DATA_DIR}")

    # 1. Validação do Diretório de Dados
    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        print(f"ERRO: O diretório de dados '{DATA_DIR}' não existe ou está vazio.")
        print("Certifique-se de que a pasta WMS foi mapeada corretamente no Docker.")
        return

    # 2. Carregar Documentos
    # Adicionando exclusão para arquivos binários e de mídia comuns
    reader = SimpleDirectoryReader(
        input_dir=DATA_DIR,
        exclude=[
            "*.png", "*.jpg", "*.jpeg", "*.bin", "*.lock", "*.zip", 
            "*.mp4", "*.mov", "*.avi", "*.mp3", "*.wav", "*.ogg",
            # Excluindo arquivos de configuração comuns de ambientes virtuais/git
            "*.gitignore", "*.venv", "venv", "__pycache__"
        ],
        recursive=True
    )
    documents = reader.load_data()
    print(f"Documentos carregados: {len(documents)}")

    # 3. Configurar Embeddings (Acelerado pela GPU)
    # Garante que o LlamaIndex use a GPU AMD via PyTorch/ROCm
    Settings.embed_model = resolve_embed_model(
        EMBED_MODEL,
        device=GPU_DEVICE  # <-- FORÇA O USO DA GPU
    )
    print(f"Modelo de Embedding ({EMBED_MODEL}) configurado para usar o dispositivo: {GPU_DEVICE}")
    
    # 4. Configurar e Conectar ao ChromaDB
    # Cria a estrutura de diretórios, se necessário
    os.makedirs(VECTOR_DB_PATH, exist_ok=True) 

    # Conecta ao cliente persistente no diretório mapeado
    chroma_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
    # Usa get_or_create_collection para garantir que não haja erro
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # 5. Criar o Index
    print("Criando o índice vetorial (Esta etapa usa a GPU e será acelerada)...")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # O LlamaIndex fará automaticamente a ingestão (criação de embeddings e salvamento)
    # usando o pipeline configurado.
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=Settings.embed_model, # Usa o modelo de embedding configurado no Settings
        show_progress=True
    )

    print("\n--- Indexação Completa! ---")
    # Não precisa mais de index.storage_context.persist(), pois o ChromaDB é persistente por natureza.
    print(f"Banco de dados vetorial salvo e persistente em: {VECTOR_DB_PATH}")

if __name__ == "__main__":
    setup_index()