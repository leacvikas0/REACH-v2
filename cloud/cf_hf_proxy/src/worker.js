/**
 * REACH Hugging Face Zero-Leak Gated Model Proxy (Cloudflare Worker)
 *
 * Lets a remote agent download allowlisted gated Hugging Face weights
 * (`facebook/sam-3d-body-dinov3`) using ONLY ONE capability URL link:
 *   https://<worker>.workers.dev/p/<WORKER_LINK_SLUG>
 *
 * - Zero HF_TOKEN or API key env var needed on the client (`token=False` works).
 * - Owner's HF_TOKEN stays encrypted inside Cloudflare Worker Secrets.
 * - Multi-GB LFS weights return HF's `302` presigned AWS CDN link so bytes
 *   stream AWS CDN -> client directly without passing through owner's PC.
 *
 * Secrets (set via `wrangler secret put`, never stored in code):
 *   HF_TOKEN          Owner's Hugging Face token with gated model access
 *   WORKER_LINK_SLUG  Random revocable path slug embedded in the link handed to agents
 */

const HF_ORIGIN = "https://huggingface.co";
const DEFAULT_ALLOWED = "facebook/sam-3d-body-dinov3";
const MAX_INTERNAL_HOPS = 2;

const FORWARDED_RESPONSE_HEADERS = [
  "content-type",
  "content-length",
  "content-range",
  "accept-ranges",
  "etag",
  "location",
  "x-repo-commit",
  "x-linked-size",
  "x-linked-etag",
];

function constantTimeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  if (ab.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i += 1) {
    diff |= ab[i] ^ bb[i];
  }
  return diff === 0;
}

function parseAllowedRepoSet(env) {
  const raw = env.ALLOWED_REPOS || DEFAULT_ALLOWED;
  const out = new Set();
  for (const part of raw.split(",")) {
    const trimmed = part.trim();
    if (/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(trimmed)) {
      out.add(trimmed);
    }
  }
  return out;
}

export function stripCapabilityPrefix(pathname, expectedSlug) {
  if (!expectedSlug || !pathname) return null;
  const parts = pathname.split("/");
  // Expect /p/<slug>/<rest...> -> ["", "p", slug, ...]
  if (parts.length < 4 || parts[1] !== "p") return null;
  if (!constantTimeEqual(parts[2], expectedSlug)) return null;
  return "/" + parts.slice(3).join("/");
}

export function isAllowedHfPath(pathname, allowedSet) {
  if (!pathname || pathname.includes("..") || pathname.includes("\\") || pathname.includes("%2e%2e") || pathname.includes("%2E%2E")) {
    return false;
  }
  const segs = pathname.split("/").filter(Boolean);

  // /api/models/<owner>/<repo>(/revision/<rev>|/tree/<rev>...)?
  if (segs.length >= 4 && segs[0] === "api" && segs[1] === "models") {
    const repo = `${segs[2]}/${segs[3]}`;
    if (!allowedSet.has(repo)) return false;
    if (segs.length === 4) return true;
    return segs[4] === "revision" || segs[4] === "tree";
  }

  // /<owner>/<repo>/resolve/<rev>/... or /<owner>/<repo>/raw/<rev>/...
  if (segs.length >= 5 && (segs[2] === "resolve" || segs[2] === "raw")) {
    const repo = `${segs[0]}/${segs[1]}`;
    return allowedSet.has(repo);
  }

  return false;
}

function buildSafeHeaders(upstreamHeaders, hfToken) {
  const out = new Headers();
  for (const key of FORWARDED_RESPONSE_HEADERS) {
    const val = upstreamHeaders.get(key);
    if (val !== null) {
      if (key === "location" && hfToken && val.includes(hfToken)) {
        throw new Error("Upstream redirect unexpectedly contained secret token.");
      }
      out.set(key, val);
    }
  }
  out.set("cache-control", "no-store");
  out.set("x-reach-proxy", "cf-hf-zero-leak");
  return out;
}

function jsonError(status, message) {
  return new Response(JSON.stringify({ error: message }), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
    },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const allowedSet = parseAllowedRepoSet(env);

    if (request.method === "GET" && url.pathname === "/health") {
      return new Response(
        JSON.stringify({
          ok: true,
          service: "reach-hf-proxy",
          configured: Boolean(env.HF_TOKEN && env.WORKER_LINK_SLUG),
          allowed_repos: Array.from(allowedSet),
        }),
        {
          status: 200,
          headers: {
            "content-type": "application/json; charset=utf-8",
            "cache-control": "no-store",
          },
        }
      );
    }

    if (!env.HF_TOKEN || !env.WORKER_LINK_SLUG) {
      return jsonError(503, "Worker secrets HF_TOKEN / WORKER_LINK_SLUG are not configured.");
    }

    const innerPath = stripCapabilityPrefix(url.pathname, env.WORKER_LINK_SLUG);
    if (!innerPath) {
      return jsonError(401, "Invalid or missing capability link.");
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonError(405, "Read-only proxy allows GET and HEAD only.");
    }

    if (!isAllowedHfPath(innerPath, allowedSet)) {
      return jsonError(403, "Path is outside the allowed read-only model list.");
    }

    let target = `${HF_ORIGIN}${innerPath}${url.search}`;
    for (let hop = 0; hop <= MAX_INTERNAL_HOPS; hop += 1) {
      const upstreamReqHeaders = new Headers();
      upstreamReqHeaders.set("authorization", `Bearer ${env.HF_TOKEN}`);
      upstreamReqHeaders.set("user-agent", request.headers.get("user-agent") || "reach-hf-proxy/1.0");
      const rangeHdr = request.headers.get("range");
      if (rangeHdr) upstreamReqHeaders.set("range", rangeHdr);
      const acceptHdr = request.headers.get("accept");
      if (acceptHdr) upstreamReqHeaders.set("accept", acceptHdr);

      const upstreamResp = await fetch(target, {
        method: request.method,
        headers: upstreamReqHeaders,
        redirect: "manual",
      });

      const isRedirect = upstreamResp.status >= 300 && upstreamResp.status < 400;
      const loc = upstreamResp.headers.get("location");
      if (isRedirect && loc) {
        const resolved = new URL(loc, target);
        if (resolved.origin === HF_ORIGIN && hop < MAX_INTERNAL_HOPS) {
          target = resolved.toString();
          continue;
        }
        const headers = buildSafeHeaders(upstreamResp.headers, env.HF_TOKEN);
        headers.set("location", resolved.toString());
        return new Response(null, { status: upstreamResp.status, headers });
      }

      const headers = buildSafeHeaders(upstreamResp.headers, env.HF_TOKEN);
      return new Response(request.method === "HEAD" ? null : upstreamResp.body, {
        status: upstreamResp.status,
        headers,
      });
    }

    return jsonError(502, "Exceeded maximum internal Hugging Face redirect hops.");
  },
};
