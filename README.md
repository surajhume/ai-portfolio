# Suraj Hume Portfolio — Vercel deployment

## Project files
- `index.html` — portfolio frontend. Chat requests send only the visitor's question.
- `api/chat.py` — Vercel Python serverless endpoint. It retrieves resume passages from FAISS and sends them to Gemini.
- `resume/` — source PDF resume files used to build the vector index.
- `scripts/build_index.py` — extracts PDF text, creates Gemini embeddings, and writes the FAISS index.
- `.python-version` — pins the Vercel function runtime to Python 3.12.
- `vercel.json` — includes the generated index files in the serverless function bundle and allows 60 seconds for retrieval and generation.

## Build the resume index

Put one or more PDF resumes in `resume/`, then install the Python dependencies and build the index:

```powershell
python -m pip install -r requirements.txt
$env:GEMINI_API_KEY = "your-gemini-api-key"
python scripts/build_index.py
```

The script writes `data/resume.faiss` and `data/chunks.json`. Include both generated files in the deployment so the serverless function can load them. `chunks.json` contains extracted resume text; treat it as personal data and avoid publishing it in a public repository unless that is intentional. Re-run the script whenever the resume changes.

## Required Vercel environment variables

In Vercel, open **Project → Settings → Environment Variables** and add:

1. `GEMINI_API_KEY` — used for resume and question embeddings and answer generation.
2. `UPSTASH_REDIS_REST_URL` — the REST URL from an Upstash Redis database.
3. `UPSTASH_REDIS_REST_TOKEN` — the REST token from the same Upstash database.

Add these to Production and Preview as needed. Keep all values secret. The endpoint allows **10 requests per IP per 60-second window** and fails closed on Vercel if Upstash is not configured.

## Deploy and local development

After generating the index files, deploy the repository to Vercel and configure the environment variables above. For local development, set the variables in your shell or an untracked `.env` file, then run `vercel dev`. Local development allows an in-memory rate-limit fallback if Upstash is not configured.

## Security notes
- API keys and Upstash credentials are read only by the server from environment variables.
- The server ignores system instructions sent by the browser and treats retrieved resume text as untrusted data.
- Prompt instructions reduce prompt-injection risk but cannot guarantee that a model will never be tricked. Keep secrets out of model context and responses.
- Rate limiting is not a substitute for monitoring usage, configuring provider quotas, or bot protection.
