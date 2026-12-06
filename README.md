# Assistente de suporte com RAG

Assistente de perguntas e respostas para suporte de TI que consulta uma base de conhecimento, mostra as fontes utilizadas e encaminha o usuário para a abertura de chamado quando não encontra uma orientação confiável.

**Demo ao vivo:** https://math4ez.github.io/Portfolio-PRINCIPAL/assistente-suporte/

![Demo do assistente de suporte](docs/screenshots/demo-vpn.png)

## O problema

Bases de conhecimento de suporte costumam ter procedimentos úteis, mas difíceis de encontrar. Um chatbot genérico pode responder rápido, porém também pode inventar passos. Este projeto aplica RAG (*Retrieval-Augmented Generation*) com três proteções:

1. a resposta é fundamentada em trechos recuperados da base;
2. as fontes são exibidas para conferência;
3. perguntas fora da base recebem fallback explícito, sem procedimento inventado.

## Funcionalidades

- 12 guias fictícios de suporte em português, divididos em 48 trechos;
- busca híbrida: embeddings multíngues MiniLM + TF-IDF para termos exatos, siglas e nomes de sistemas;
- upload e indexação de documentos TXT, Markdown, PDF e DOCX de até 5 MB;
- documentos enviados e embeddings persistidos em SQLite;
- resposta extrativa com citações quando nenhum provedor de LLM está configurado;
- geração opcional com modelo compatível com a API da OpenAI, usando somente as fontes recuperadas;
- API REST com FastAPI;
- registro de interações e feedback em SQLite;
- remoção de documentos enviados e detecção de arquivo duplicado por hash;
- métricas de respostas, fallback e utilidade;
- interface Streamlit;
- integração em tempo real com a documentação oficial pelo Microsoft Learn MCP, sem chave de API;
- demo estática com upload local, busca semântica opcional e fontes oficiais do Microsoft Learn;
- encaminhamento para a [Triagem inteligente de chamados](https://github.com/math4ez/triagem-ia-chamados-suporte), que classifica o chamado e pode enviá-lo ao relatório de SLA.

## Arquitetura

```text
Documentos ──► extração ──► chunking ──► embeddings MiniLM ──► SQLite
                                                              │
Pergunta ──► busca semântica + TF-IDF ──► trechos + fontes ───┤
   │                                                          ▼
   │                                           resposta extrativa ou LLM opcional
   └─ sem relevância suficiente ─► fallback + texto de chamado

API FastAPI ──► SQLite (documentos, vetores, interações e feedback)
Demo estática ──► upload local + busca lexical/semântica + Microsoft Learn MCP
```

Os embeddings são gerados localmente com FastEmbed/ONNX usando `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensões), sem chave de API. O modelo é baixado na primeira execução e fica em `data/model-cache/`. Se ele estiver indisponível, a API continua em modo lexical. Para forçar esse modo, defina `ASSISTANT_RETRIEVAL=lexical`.

A busca combina 45% de similaridade semântica e 55% de TF-IDF. Essa proporção manteve siglas e nomes de sistemas fortes sem perder paráfrases. Os vetores dos documentos enviados ficam em SQLite como BLOB `float32`; para uma base grande, a camada de persistência pode ser trocada por PostgreSQL com `pgvector`, Qdrant ou outro banco vetorial.

## Avaliação

O arquivo `data/evaluation.json` contém 22 perguntas: 18 dentro da base e 4 fora do escopo. A avaliação verifica se o documento principal recuperado é o esperado ou se o sistema faz fallback corretamente.

Resultado atual:

```text
Acurácia de recuperação/fallback: 22/22 = 100,0%
```

É uma base pequena e criada para demonstração; o número não deve ser interpretado como desempenho em produção. Ele serve como teste de regressão para mudanças na base e no recuperador.

Execute:

```bash
python scripts/evaluate.py
```

## Como rodar a API

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Endpoints principais:

| Método | Rota | Uso |
|---|---|---|
| `GET` | `/health` | Estado da API e quantidade de documentos |
| `GET` | `/documents` | Lista documentos da base e enviados |
| `POST` | `/documents/upload` | Envia e indexa TXT, Markdown, PDF ou DOCX |
| `DELETE` | `/documents/{id}` | Remove um documento enviado |
| `POST` | `/external/microsoft-learn/search` | Busca documentação oficial em tempo real |
| `POST` | `/external/microsoft-learn/import` | Importa e indexa uma página do Microsoft Learn |
| `POST` | `/ask` | Faz uma pergunta |
| `POST` | `/feedback` | Registra se a resposta ajudou |
| `GET` | `/metrics` | Interações, fallback e utilidade |

Exemplo de pergunta:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Minha VPN não conecta quando trabalho de casa"}'
```

Exemplo de upload:

```bash
curl -X POST http://127.0.0.1:8000/documents/upload \
  -F 'file=@procedimento.pdf' \
  -F 'title=Procedimento interno' \
  -F 'category=Suporte'
```

O arquivo é extraído, dividido em trechos de até cerca de 900 caracteres com sobreposição, vetorizado e salvo no SQLite. Enviar o mesmo conteúdo novamente retorna `409 Conflict`.

Busca na fonte real:

```bash
curl -X POST http://127.0.0.1:8000/external/microsoft-learn/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Outlook não sincroniza e-mails Microsoft 365","limit":3}'
```

A integração usa o endpoint público `https://learn.microsoft.com/api/mcp`, inicializa uma sessão MCP, confirma a ferramenta `microsoft_docs_search` em `tools/list` e chama a busca oficial. Também é possível enviar `include_external: true` em `/ask`: as fontes oficiais voltam em `external_sources` e, se a base local não responder, a primeira fonte fundamenta a resposta. Páginas encontradas podem ser importadas com `/external/microsoft-learn/import`, que usa `microsoft_docs_fetch`, divide o Markdown em trechos e indexa o conteúdo no SQLite.
## Geração opcional com LLM

Sem chave configurada, o projeto usa a resposta extrativa. Para habilitar um provedor compatível com a API da OpenAI:

```bash
export OPENAI_API_KEY='sua-chave'
export OPENAI_MODEL='gpt-4.1-mini'
# Opcional, para outro provedor compatível:
# export OPENAI_BASE_URL='https://api.openai.com/v1'
uvicorn app.main:app --reload
```

A chave fica somente no ambiente do servidor. Se o provedor falhar ou demorar, o sistema volta automaticamente para a resposta extrativa.

## Interface Streamlit

```bash
streamlit run streamlit_app.py
```

## Testes

```bash
python -m unittest discover -s tests -v
```

Os testes cobrem resposta com fontes, fallback, conjunto de avaliação, busca híbrida com embedder controlado, parsing de DOCX, upload/indexação/pergunta/remoção pela API, fonte externa Microsoft Learn com cliente controlado, feedback e métricas.

## Docker

```bash
docker build -t assistente-suporte-rag .
docker run --rm -p 8000:8000 assistente-suporte-rag
```

## Estrutura

```text
app/
  assistant.py    orquestração, fallback e geração opcional
  database.py     documentos, vetores, interações e feedback em SQLite
  embeddings.py   provedor local de embeddings FastEmbed/ONNX
  knowledge.py    leitura, seções e chunking
  main.py         API FastAPI
  microsoft_learn.py cliente MCP da documentação oficial
  retrieval.py    busca lexical TF-IDF e híbrida semântica
  uploads.py      extração de TXT, Markdown, PDF e DOCX
data/
  evaluation.json perguntas de avaliação
  knowledge/      12 guias fictícios em Markdown
docs/
  index.html      demo estática
  screenshots/    prints reais da demo
scripts/
  evaluate.py     avaliação de recuperação/fallback
tests/
streamlit_app.py
```

## Limitações e próximos passos

- A base é fictícia e não contém procedimentos internos de nenhuma organização.
- A busca semântica melhora paráfrases, mas perguntas muito distantes do vocabulário e do contexto dos documentos ainda podem cair no fallback.
- O modelo de embeddings tem cerca de 220 MB no cache local da versão Python; na demo, a versão quantizada do navegador tem cerca de 118 MB e só é baixada se o usuário ativar a busca semântica.
- PDFs escaneados sem camada de texto precisam de OCR antes da indexação.
- A demo pública não chama um LLM, para não expor chave nem gerar custo.
- Em produção, seriam necessários autenticação, controle de acesso por documento, revisão editorial da base, observabilidade e avaliação com perguntas reais anonimizadas.
- A fonte externa depende da disponibilidade e do formato das ferramentas do Microsoft Learn MCP; se ela falhar, a base local continua respondendo.
- Próximos passos naturais: autenticação para upload/importação, sincronização com SharePoint/Confluence/Notion, painel de perguntas sem resposta e avaliação maior de qualidade.

## Tecnologias

Python, FastAPI, FastEmbed, ONNX, MiniLM, Microsoft Learn MCP, scikit-learn, SQLite, pypdf, python-docx, Streamlit, HTML, CSS e JavaScript.
