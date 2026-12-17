# REACH Cloudflare Hugging Face Zero-Leak Proxy

Allows an external AI agent (or cloud GPU runner) to download gated Hugging Face
weights (`facebook/sam-3d-body-dinov3`) using **only one capability URL link** —
zero `HF_TOKEN` or API key env var needed on the client:

- Your `HF_TOKEN` stays encrypted inside Cloudflare Worker Secrets (`wrangler secret put HF_TOKEN`).
- Large weights (`model.ckpt` 2.11 GB, `assets/mhr_model.pt` 696 MB) return Hugging Face's
  `302` presigned CDN link (`us.aws.cdn.hf.co`), so bytes transfer directly from AWS/HF CDN to
  the requester without crossing your PC or hitting Cloudflare Worker bandwidth.
- Strictly fail-closed: requires the secret `/p/<WORKER_LINK_SLUG>` prefix and rejects
  everything except `GET`/`HEAD` requests matching `ALLOWED_REPOS`.

## Owner Setup (One Time)

```bash
cd cloud/cf_hf_proxy

# 1. Authenticate Wrangler with your Cloudflare account if needed
wrangler login

# 2. Deploy and store your HF token + secret link slug encrypted in Cloudflare
wrangler deploy
wrangler secret put HF_TOKEN
wrangler secret put WORKER_LINK_SLUG
```

Give the remote agent ONLY the link `https://reach-hf-proxy.<your-subdomain>.workers.dev/p/<WORKER_LINK_SLUG>`.

Rotate or revoke anytime without changing your Hugging Face account:

```bash
wrangler secret put WORKER_LINK_SLUG
# or delete the worker completely:
wrangler delete
```

## Agent / Runner Usage (Zero Token Env Vars Needed)

```bash
export HF_SAM_ENDPOINT="https://reach-hf-proxy.<your-subdomain>.workers.dev/p/<WORKER_LINK_SLUG>"
bash cloud/bootstrap_flowhmr.sh
```
