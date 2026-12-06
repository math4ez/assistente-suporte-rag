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
- recuperação local com TF-IDF, sinônimos de domínio e limite mínimo de relevância;
- resposta extrativa com citações quando nenhum provedor de LLM está configurado;
- geração opcional com modelo compatível com a API da OpenAI, usando somente as fontes recuperadas;
- API REST com FastAPI;
- registro de interações e feedback em SQLite;
- métricas de respostas, fallback e utilidade;
- interface Streamlit;
- demo estática no navegador, sem enviar a pergunta para servidor;
- encaminhamento para a [Triagem inteligente de chamados](https://github.com/math4ez/triagem-ia-chamados-suporte), que classifica o chamado e pode enviá-lo ao relatório de SLA.

## Arquitetura

```text
Pergunta
   │
   ▼
Recuperador TF-IDF ──► trechos relevantes + fontes
   │                              │
   │                              ▼
   │                    resposta extrativa ou LLM opcional
   │
   └─ sem relevância suficiente ─► fallback + texto de chamado

API FastAPI ──► SQLite (interações e feedback)
Demo estática ──► recuperação local no navegador
```

A recuperação local foi escolhida para a demo ser reproduzível, gratuita e sem chave de API. A camada de geração é opcional e separada: trocar o recuperador por embeddings e banco vetorial não exige mudar os endpoints.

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
| `GET` | `/documents` | Lista os guias da base |
| `POST` | `/ask` | Faz uma pergunta |
| `POST` | `/feedback` | Registra se a resposta ajudou |
| `GET` | `/metrics` | Interações, fallback e utilidade |

Exemplo:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Minha VPN não conecta quando trabalho de casa"}'
```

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

Os testes cobrem resposta com fontes, fallback, conjunto de avaliação, endpoints, feedback e métricas.

## Docker

```bash
docker build -t assistente-suporte-rag .
docker run --rm -p 8000:8000 assistente-suporte-rag
```

## Estrutura

```text
app/
  assistant.py    orquestração, fallback e geração opcional
  database.py     interações e feedback em SQLite
  knowledge.py    leitura e divisão dos guias
  main.py         API FastAPI
  retrieval.py    recuperador TF-IDF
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
- TF-IDF depende de vocabulário semelhante; embeddings melhorariam perguntas formuladas de formas muito diferentes.
- A demo pública não chama um LLM, para não expor chave nem gerar custo.
- Em produção, seriam necessários autenticação, controle de acesso por documento, revisão editorial da base, observabilidade e avaliação com perguntas reais anonimizadas.
- O próximo passo natural é comparar TF-IDF com embeddings e medir qualidade das respostas, não apenas recuperação.

## Tecnologias

Python, FastAPI, scikit-learn, SQLite, Streamlit, HTML, CSS e JavaScript.
