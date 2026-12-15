/**
 * ControlLab Studio — Unified Smart Failover Gateway (Cloudflare Worker — 100% Free)
 *
 * Routes visitors to Streamlit Cloud when healthy and fast (< 3s).
 * Automatically falls back to Hugging Face Static Space (stlite, zero server load)
 * whenever Streamlit Cloud is overloaded, slow, sleeping, or returning 5xx.
 *
 * Optional manual override query parameters for testing:
 *   ?server=streamlit  -> forces Streamlit Cloud
 *   ?server=hf         -> forces Hugging Face Static Space
 */

const PRIMARY_URL = "https://controllab-studio.streamlit.app";
const BACKUP_URL = "https://aaayuob-controllab.static.hf.space";
const HEALTH_ENDPOINT = `${PRIMARY_URL}/~/+/_stcore/health`;
const TIMEOUT_MS = 3000;

export default {
  async fetch(request) {
    const reqUrl = new URL(request.url);
    const forced = reqUrl.searchParams.get("server");

    if (forced === "hf") {
      return Response.redirect(BACKUP_URL + "/", 302);
    }
    if (forced === "streamlit") {
      return Response.redirect(PRIMARY_URL + "/", 302);
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);

    try {
      const resp = await fetch(HEALTH_ENDPOINT, {
        method: "GET",
        signal: controller.signal,
        headers: { "Cache-Control": "no-cache" },
      });
      clearTimeout(timer);

      if (resp.ok) {
        const text = (await resp.text()).trim().toLowerCase();
        if (text === "ok") {
          return Response.redirect(PRIMARY_URL + "/", 302);
        }
      }
    } catch (_) {
      clearTimeout(timer);
    }

    // Primary is slow (>3s), sleeping, overloaded, or down -> seamless redirect to HF Static (stlite)
    return Response.redirect(BACKUP_URL + "/", 302);
  },
};
