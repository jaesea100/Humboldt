# Deploying the backend (Railway)

This is the runbook for hosting the Puzzle backend (`server.py`, FastAPI) on
**Railway** so it runs 24/7 with a public URL — no laptop required. The frontend
(`web/`) then just points at that URL.

> **What this costs.** Railway Hobby is **$5/mo + usage**, and memory is billed
> at ~$10/GB-month. This backend keeps the ~1.3 GB embedding model + PyTorch
> resident (~2 GB), so always-on lands around **~$20/mo**. Enable *app sleeping*
> (step 6) to pay only while it's actually being used.

---

## Prerequisites

- A Railway account (you already have a project from earlier deploys).
- The backend code on GitHub (it is — `main`).
- The `Dockerfile` and `.dockerignore` at the repo root (already added). Railway
  auto-detects the Dockerfile and builds from it.
- Your secret values from the local `.env` (Supabase + DeepSeek keys).

---

## 1. Upgrade to the Hobby plan

Railway dashboard → workspace/account **Settings → Plans** → upgrade to **Hobby**
and add a payment method. (The "30-day" limit you hit was the free trial credit
expiring; Hobby removes it.)

## 2. Point the service at the repo

Either use your existing Puzzle service, or **New → Deploy from GitHub repo** →
pick `jaesea100/Puzzle`. Railway detects the root `Dockerfile` and uses it.

> The Dockerfile only copies `requirements.txt` + `server.py` and pre-downloads
> the embedding model, so the build is self-contained. The build is heavy
> (installs PyTorch + bakes in ~1.3 GB of model) and may take several minutes.
> If a build ever times out, delete the model-predownload `RUN` line in the
> Dockerfile — the model will then download on the first request instead.

## 3. Set the environment variables

Service → **Variables** → add (values from your local `.env`):

| Variable | Value |
|---|---|
| `SUPABASE_URL` | your Supabase project URL |
| `SUPABASE_SERVICE_KEY` | your Supabase service key (admin — keep secret) |
| `DEEPSEEK_API_KEY` | your DeepSeek key |

Optional: set `PUZZLE_QNORM=off` to skip the DeepSeek call on the default query
path (then the DeepSeek key isn't needed). Don't set `PORT` — Railway injects it,
and the app already binds to it.

## 4. Generate a public URL

Service → **Settings → Networking → Generate Domain**. You'll get something like:
```
https://puzzle-production-xxxx.up.railway.app
```

## 5. Test it

Open `https://<your-domain>/health` in a browser — you should get an OK response.
First request may be slow if the service just started.

## 6. Enable app sleeping (optional, saves money)

Service → **Settings** → enable **Serverless / App Sleeping**. The service sleeps
when there's no traffic and wakes on the next request (first hit is slow while the
model reloads). Best if traffic is sparse; skip it if you want instant responses.

## 7. Point the frontend at the backend

Set `NEXT_PUBLIC_API_URL` to the Railway domain in two places:

- **Local dev:** `web/.env.local` → `NEXT_PUBLIC_API_URL=https://<your-domain>`
- **Frontend host** (Vercel/Netlify — the `humboldt-search` deploy): add the same
  variable in its environment settings, then redeploy.

After this, your cofounder only needs `cd web && npm run dev` — no Python, no
secrets.

---

## Notes & follow-ups

- **Secrets live only in Railway**, server-side. Never commit `.env`; share secret
  values via a password manager, not chat/email.
- **The `/query` endpoint is public** once the domain is live (CORS is `*`, no
  auth). Fine for a private demo; add an API key or rate limit before a real
  launch.
- **Updating the backend:** push changes to GitHub and Railway redeploys
  automatically (if the service is linked to the repo).
