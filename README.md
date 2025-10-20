Aqui está o arquivo `README.md` completo no formato Markdown, pronto para ser copiado e colado na raiz do seu projeto.

-----

# 🚀 Projeto RAG Acelerado com LlamaIndex, Ollama e GPU AMD (ROCm)

Este projeto implementa um sistema de Geração Aumentada por Recuperação (RAG) usando **LlamaIndex** para indexar documentos de código (em `./WMS`) e o **Ollama** para executar um Modelo de Linguagem de Grande Escala (LLM) localmente.

O projeto é configurado para a **aceleração via GPU AMD** utilizando a plataforma **ROCm** e gerenciamento via **Docker Compose**, garantindo portabilidade e alta performance na indexação e na inferência.

## 📝 Visão Geral do Sistema

| Componente | Função | Aceleração | Observação |
| :--- | :--- | :--- | :--- |
| **`rag_app`** (Container PyTorch/ROCm) | Scripts Python (`index_project.py`, `chatbot.py`) | GPU AMD (ROCm) | Usado para criar **Embeddings** e rodar o **Chatbot**. |
| **`ollama`** (Container Ollama) | Servidor LLM (`mistral`) | GPU AMD (ROCm) | Fornece as **respostas finais** usando o contexto RAG. |
| **`./WMS`** | Diretório de Documentos/Código Fonte | N/A | Pasta mapeada para ser lida pelo `index_project.py`. |
| **`./storage`** | Persistência do Banco de Dados Vetorial (ChromaDB) | N/A | Diretório onde o índice RAG é salvo. |

## ⚙️ Pré-requisitos

Para rodar este projeto com aceleração de hardware, você precisa ter:

1.  **Git** (Para clonar o repositório).
2.  **Docker e Docker Compose** (Essenciais para gerenciar os serviços e o ROCm).
3.  **Drivers Base ROCm da AMD no Host:** Seu sistema operacional (Linux ou WSL2) deve ter o *driver* de baixo nível do ROCm instalado para que o Docker possa detectar e mapear o dispositivo GPU.

## 🛠️ Configuração e Instalação

Siga estas etapas na ordem para colocar o sistema em funcionamento.

### 1\. Clonar o Repositório

```bash
git clone <URL_DO_SEU_REPOSITORIO>
cd <nome_do_seu_projeto>
```

### 2\. Adicionar os Documentos do Projeto

Coloque todos os arquivos de código-fonte, documentação ou texto que você deseja que o RAG use como base de conhecimento no diretório:

```bash
mkdir WMS
# Copie seus arquivos .py, .md, .txt, etc. para ./WMS/
```

### 3\. Iniciar os Containers (Docker Compose)

O arquivo `docker-compose.yml` inicia o Ollama e a aplicação RAG, configurados para usar a GPU AMD.

```bash
docker compose up -d
```

*Isto pode levar alguns minutos, pois o Docker fará o download das imagens `ollama/ollama` e `rocm/pytorch:latest`.*

### 4\. Baixar o Modelo LLM (Mistral)

O servidor Ollama precisa baixar o modelo Mistral que será usado para as respostas.

```bash
docker exec ollama_service ollama pull mistral
```

## ⚡ Etapas de Execução

### 1\. Indexação dos Documentos (Criação do RAG)

Este passo é crucial e usa a aceleração da GPU AMD para gerar os Embeddings rapidamente. A pasta `./storage/chroma_db` será criada.

```bash
docker exec rag_app_service python index_project.py
```

### 2\. Iniciar o Chatbot Interativo

Após a indexação, inicie a aplicação RAG interativa. O script fará a comunicação com o Ollama, que usará a GPU para gerar as respostas.

```bash
docker exec -it rag_app_service python chatbot.py
```

Você verá a mensagem de boas-vindas e poderá começar a fazer perguntas em **Português** sobre o código no diretório `./WMS`.

> **Dica:** A primeira pergunta pode demorar um pouco (até 3 minutos, devido ao timeout configurado) enquanto o Ollama carrega o modelo Mistral na memória da GPU. As consultas subsequentes serão muito mais rápidas.

## 🤝 Contribuição e Desenvolvimento

Para desenvolver ou depurar seus scripts Python dentro do ambiente acelerado:

1.  Inicie os serviços: `docker compose up -d`
2.  Acesse o shell interativo do container **`rag_app_service`**:
    ```bash
    docker exec -it rag_app_service bash
    ```
3.  Você estará no diretório `/app`. Você pode executar scripts, instalar pacotes Python (se necessário) ou depurar a partir daqui.

## 🗑️ Limpeza (Removendo o Ambiente)

Para parar e remover os containers:

```bash
docker compose down
```

Para remover os containers **e todos os dados persistidos** (`./storage` e `./ollama_data`):

```bash
docker compose down -v
# CUIDADO: Isso deleta seu índice RAG e o modelo Mistral baixado.
```