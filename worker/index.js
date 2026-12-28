/**
 * BAMBOO · Cloudflare Worker
 *
 * - Phục vụ giao diện web BAMBOO (`web/index.html`) qua Static Assets.
 * - Chuyển tiếp toàn bộ `/api/*` tới máy chủ BAMBOO (`bamboo.exe --web`) qua biến `BACKEND_URL`.
 *
 * `BACKEND_URL` là URL công khai của máy chủ BAMBOO, ví dụ:
 *   - Cloudflare Tunnel:  https://bamboo-api.example.com  (hoặc https://xxx.trycloudflare.com)
 *   - VPS / máy chủ khác: https://bamboo.example.com
 *
 * Đặt biến:  npx wrangler secret put BACKEND_URL
 * (chạy thử local: tạo tệp `.dev.vars` với dòng `BACKEND_URL=http://127.0.0.1:8787`)
 */

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname.startsWith('/api/')) return proxyApi(request, url, env);
    return env.ASSETS.fetch(request);
  },
};

async function proxyApi(request, url, env) {
  const backend = String(env.BACKEND_URL || '').trim().replace(/\/+$/, '');
  if (!backend) {
    return Response.json(
      { ok: false, error: 'Worker chưa cấu hình BACKEND_URL. Chạy: npx wrangler secret put BACKEND_URL' },
      { status: 502 }
    );
  }

  const target = new URL(url.pathname + url.search, backend + '/');
  const headers = new Headers(request.headers);
  headers.delete('host');
  headers.set('x-forwarded-host', url.host);
  headers.set('x-forwarded-proto', url.protocol.replace(':', ''));

  const init = { method: request.method, headers, redirect: 'manual' };
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    // Đọc trọn body thành ArrayBuffer để gửi kèm Content-Length: máy chủ BAMBOO chỉ đọc body
    // theo Content-Length (không hỗ trợ Transfer-Encoding: chunked).
    init.body = await request.arrayBuffer();
  }

  let res;
  try {
    res = await fetch(target.toString(), init);
  } catch (e) {
    return Response.json(
      { ok: false, error: 'Không kết nối được máy chủ BAMBOO (' + target.origin + '): ' + (e && e.message ? e.message : e) },
      { status: 502 }
    );
  }

  const out = new Headers(res.headers);
  out.delete('content-encoding');
  out.delete('content-length');
  out.delete('transfer-encoding');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: out });
}
