# FinBase Customer Support — Frontend

A React + Vite customer support interface for the FinBase knowledge-base chat API.

Customers can ask questions, read grounded answers, expand the sources behind each
answer to inspect policy metadata, and continue with follow-up questions in the
same conversation. Topic cards add an optional category filter and a starter
question.

## Run locally

Start the FinBase backend on `http://localhost:8000`, then:

```bash
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite (by default `http://localhost:5173`).

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Base URL of the FinBase FastAPI backend |

To point the UI at another API host, copy `.env.example` to `.env.local` and
update `VITE_API_BASE_URL`.

## Scripts

```bash
npm run dev      # start the Vite dev server
npm run build    # create a production build in dist/
npm run preview  # preview the production build
npm run lint     # run Oxlint
```

## How it talks to the backend

- `POST {VITE_API_BASE_URL}/api/chat` with `{ question, conversation_id?, category? }`.
  The same handler is also available at `POST /chat`.
- The first question omits `conversation_id`; the returned ID is reused on every
  follow-up so the backend can resolve references such as "What about senior
  citizens?".
- Topic cards map to the backend's category values: `fixed_deposits_wealth`,
  `credit_cards`, `personal_loans`, and `kyc_security`.
- Source cards render the verified references returned by the API (`source`,
  `page`, `category`, `section_heading`, `policy_reference`, `clause_reference`).
- `New conversation` aborts any in-flight request and clears local chat state.
