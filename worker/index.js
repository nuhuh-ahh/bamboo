/**
 * BAMBOO · Cloudflare Worker
 *
 * Hai chế độ:
 *  1. Có `BACKEND_URL` → proxy toàn bộ `/api/*` tới máy chủ BAMBOO (`bamboo.exe --web`).
 *  2. Không có `BACKEND_URL` → chạy API ngay trong Worker (chế độ cloud, 24/7, không cần máy chủ):
 *     - Model duy nhất: BAMBOO-2, gọi trực tiếp gateway Kilo bằng `fetch` (không cần khoá API).
 *     - Tài khoản, phiên đăng nhập, lịch sử chat, kiến thức đã dạy lưu trong KV (`BAMBOO_KV`).
 *     - Giao diện web (`web/index.html`) phục vụ qua Static Assets.
 *
 * Biến tuỳ chọn (chế độ cloud):
 *   KILO_API_KEY   nếu có → dùng model `kilo-auto/balanced` + Authorization Bearer
 *   BAMBOO2_MODEL  đổi tên model gửi lên gateway (mặc định `kilo-auto/small`)
 *   KILO_GATEWAY   đổi URL gateway (mặc định https://api.kilo.ai/api/gateway)
 *   BAMBOO_ADMIN_PASSWORD  đổi mật khẩu quản trị /admin (mặc định giống bản Rust: fireflystillbest)
 */

const DAILY_CREDITS = 10000;
const MAX_TOKENS = 900;
const DEFAULT_GATEWAY = 'https://api.kilo.ai/api/gateway';
const MODEL_KEYLESS = 'kilo-auto/small';
const MODEL_KEYED = 'kilo-auto/balanced';
const SESSION_TTL = 30 * 24 * 3600; // 30 ngày
const COOKIE_NAME = 'bamboo_sid';
const ADMIN_COOKIE = 'bamboo_admin';
const ADMIN_SESSION_TTL = 12 * 3600; // 12 giờ
const DEFAULT_ADMIN_PASSWORD = 'fireflystillbest'; // giống mật khẩu mặc định bản Rust; đổi bằng biến BAMBOO_ADMIN_PASSWORD
const MAX_HISTORY_TURNS = 6; // số tin nhắn cũ đưa vào ngữ cảnh

const SYSTEM_VI = 'Bạn là BAMBOO-2, phiên bản test thông minh hơn của BAMBOO-1: BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn và trả lời tự nhiên hơn; cả BAMBOO-1 và BAMBOO-2 đều được huấn luyện từ AI. Hãy trả lời tự nhiên, ngắn gọn (khoảng 150 từ), trung thực, đúng ngôn ngữ người dùng. Nếu không chắc chắn, hãy nói không biết thay vì bịa. Không nhắc tới mô hình nền, nhà cung cấp hay việc được chuyển tiếp.';
const SYSTEM_EN = 'You are BAMBOO-2, the smarter test version of BAMBOO-1: BAMBOO-2 is a fork of BAMBOO-1 but smarter and more natural; both BAMBOO-1 and BAMBOO-2 are trained from AI. Answer naturally and briefly (about 150 words), honestly, in the user\'s language. If unsure, say you don\'t know instead of making things up. Do not mention any underlying model, provider, or forwarding.';

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname.startsWith('/api/')) {
      const backend = String(env.BACKEND_URL || '').trim();
      if (backend) return proxyApi(request, url, env, backend);
      return localApi(request, url, env);
    }
    return env.ASSETS.fetch(request);
  },
};

/* ───────────────────────────── chế độ proxy (BACKEND_URL) ───────────────────────────── */

async function proxyApi(request, url, env, backend) {
  const base = backend.replace(/\/+$/, '');
  const target = new URL(url.pathname + url.search, base + '/');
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
    return json({ ok: false, error: 'Không kết nối được máy chủ BAMBOO (' + target.origin + '): ' + (e && e.message ? e.message : e) }, 502);
  }
  const out = new Headers(res.headers);
  out.delete('content-encoding');
  out.delete('content-length');
  out.delete('transfer-encoding');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: out });
}

/* ───────────────────────────── chế độ cloud (không cần máy chủ) ───────────────────────────── */

async function localApi(request, url, env) {
  const kv = env.BAMBOO_KV;
  if (!kv) return json({ ok: false, error: 'Worker thiếu KV binding BAMBOO_KV (tạo bằng: npx wrangler kv namespace create BAMBOO_KV rồi thêm id vào wrangler.jsonc).' }, 500);

  const p = url.pathname;
  const m = request.method;
  try {
    if (p === '/api/models' && m === 'GET') return handleModels();
    if (p === '/api/stats' && m === 'GET') return await handleStats(kv);
    if (p === '/api/auth/register' && m === 'POST') return await handleRegister(request, kv);
    if (p === '/api/auth/login' && m === 'POST') return await handleLogin(request, kv);
    if (p === '/api/auth/logout' && m === 'POST') return await handleLogout(request, kv);
    if (p === '/api/auth/me' && m === 'GET') return await handleMe(request, kv);
    if (p === '/api/chats' && m === 'GET') return await handleChats(request, kv);
    if (p.startsWith('/api/chats/')) {
      const id = decodeURIComponent(p.slice('/api/chats/'.length));
      if (m === 'GET') return await handleChatGet(request, kv, id);
      if (m === 'DELETE') return await handleChatDelete(request, kv, id);
    }
    if (p === '/api/ask' && m === 'POST') return await handleAsk(request, env, kv);
    if (p === '/api/feedback' && m === 'POST') {
      const body = await readJson(request);
      return json({ ok: true, id: String((body && body.id) || ''), hidden: false });
    }
    if (p === '/api/teach' && m === 'POST') return await handleTeach(request, kv);
    if (p === '/api/viet' && m === 'POST') return await handleViet(request, env, kv);
    if (p === '/api/learn' && m === 'POST') {
      return json({ ok: false, error: 'Chế độ Cloudflare (không cần máy chủ) chưa hỗ trợ tự học từ web — hãy dùng BAMBOO-Local trên máy.' }, 400);
    }
    if (p === '/api/admin/me' && m === 'GET') return await handleAdminMe(request, kv);
    if (p === '/api/admin/login' && m === 'POST') return await handleAdminLogin(request, env, kv);
    if (p === '/api/admin/logout' && m === 'POST') return await handleAdminLogout(request, kv);
    if (p === '/api/admin/accounts' && m === 'GET') return await handleAdminAccounts(request, kv);
    if (p === '/api/admin/grant' && m === 'POST') return await handleAdminGrant(request, kv);
    if (p === '/api/admin/impersonate' && m === 'POST') return await handleAdminImpersonate(request, kv);
    if (p === '/api/admin/chats' && m === 'GET') return await handleAdminChats(request, url, kv);
    if (p === '/api/admin/chat' && m === 'GET') return await handleAdminChat(request, url, kv);
    if (p.startsWith('/api/admin/')) {
      return json({ ok: false, error: 'Không tìm thấy API quản trị: ' + p }, 404);
    }
    return json({ ok: false, error: 'Không tìm thấy API: ' + p }, 404);
  } catch (e) {
    return json({ ok: false, error: 'Lỗi máy chủ: ' + (e && e.message ? e.message : e) }, 500);
  }
}

function handleModels() {
  return json({
    ok: true,
    default: 'bamboo-2',
    active: 'bamboo-2',
    kb_first: false,
    daily_credits: DAILY_CREDITS,
    models: [
      {
        id: 'bamboo-2',
        name: 'BAMBOO-2',
        tag: 'Test · Khuyến nghị',
        desc: 'Model test thông minh hơn và trả lời tự nhiên hơn. BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn; cả hai model đều được huấn luyện từ AI. Chúng tôi khuyên dùng model này.',
        recommended: true,
        reasoning_supported: true,
      },
    ],
  });
}

async function handleStats(kv) {
  let taught = 0;
  try {
    const raw = await kv.get('taught');
    if (raw) taught = (JSON.parse(raw) || []).length;
  } catch (e) { /* bỏ qua */ }
  return json({
    ok: true,
    version: '0.6.0-cloud',
    entries: 0,
    curated: 0,
    world: 0,
    questions: 0,
    vocab: 0,
    lexicon: 0,
    lexicon_vi: 0,
    lexicon_en: 0,
    lexicon_zh: 0,
    learned: taught,
    context_capacity: 1000000,
    context_used: 0,
    context_turns: 0,
    load_ms: 0,
    model: 'bamboo-2',
  });
}

/* ─────────────── tài khoản / phiên ─────────────── */

async function handleRegister(request, kv) {
  const body = await readJson(request);
  const username = String((body && body.username) || '').trim();
  const password = String((body && body.password) || '');
  if (!/^[A-Za-z0-9_.-]{3,32}$/.test(username)) {
    return json({ ok: false, error: 'Tên đăng nhập phải 3–32 ký tự, chỉ gồm chữ cái, số, _, - hoặc .' }, 400);
  }
  if (password.length < 6 || password.length > 128) {
    return json({ ok: false, error: 'Mật khẩu phải từ 6 đến 128 ký tự.' }, 400);
  }
  const key = userKey(username);
  if (await kv.get(key)) {
    return json({ ok: false, error: 'Tên đăng nhập này đã được dùng. Hãy chọn tên khác hoặc đăng nhập.' }, 409);
  }
  const salt = randomHex(16);
  const hash = await pbkdf2Hex(password, salt, 100000);
  const user = {
    username: username,
    salt: salt,
    hash: hash,
    iter: 100000,
    device_id: randomHex(16),
    created_at: Date.now(),
  };
  await kv.put(key, JSON.stringify(user));
  const token = await createSession(kv, username);
  return json({ ok: true, user: userPublic(user) }, 200, { 'Set-Cookie': sessionCookie(token) });
}

async function handleLogin(request, kv) {
  const body = await readJson(request);
  const username = String((body && body.username) || '').trim();
  const password = String((body && body.password) || '');
  const user = await getUser(kv, username);
  if (!user) return json({ ok: false, error: 'Sai tên đăng nhập hoặc mật khẩu.' }, 401);
  const hash = await pbkdf2Hex(password, user.salt, user.iter || 100000);
  if (!timingSafeEqualHex(hash, user.hash)) return json({ ok: false, error: 'Sai tên đăng nhập hoặc mật khẩu.' }, 401);
  const token = await createSession(kv, user.username);
  return json({ ok: true, user: userPublic(user) }, 200, { 'Set-Cookie': sessionCookie(token) });
}

async function handleLogout(request, kv) {
  const token = readCookie(request, COOKIE_NAME);
  if (token) {
    try { await kv.delete('sess:' + token); } catch (e) { /* bỏ qua */ }
  }
  return json({ ok: true }, 200, { 'Set-Cookie': COOKIE_NAME + '=; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=0' });
}

async function handleMe(request, kv) {
  const user = await sessionUser(request, kv);
  if (!user) return json({ ok: false, error: 'Chưa đăng nhập.', auth_required: true }, 401);
  const chats = await getChatList(kv, user.username);
  return json({ ok: true, user: userPublic(user, chats.length) });
}

async function handleChats(request, kv) {
  const user = await sessionUser(request, kv);
  if (!user) return json({ ok: false, error: 'Chưa đăng nhập.', auth_required: true }, 401);
  return json({ ok: true, chats: await getChatList(kv, user.username) });
}

async function handleChatGet(request, kv, id) {
  const user = await sessionUser(request, kv);
  if (!user) return json({ ok: false, error: 'Chưa đăng nhập.', auth_required: true }, 401);
  const chat = await getChat(kv, user.username, id);
  if (!chat) return json({ ok: false, error: 'Không tìm thấy cuộc trò chuyện.' }, 404);
  return json({
    ok: true,
    chat: { id: chat.id, title: chat.title || '', created_at: chat.created_at, updated_at: chat.updated_at },
    messages: chat.messages || [],
  });
}

async function handleChatDelete(request, kv, id) {
  const user = await sessionUser(request, kv);
  if (!user) return json({ ok: false, error: 'Chưa đăng nhập.', auth_required: true }, 401);
  const list = await getChatList(kv, user.username);
  const kept = list.filter(function (c) { return c.id !== id; });
  if (kept.length !== list.length) {
    await kv.put(chatsKey(user.username), JSON.stringify(kept));
    await kv.delete(chatKey(user.username, id));
  }
  return json({ ok: true });
}

/* ─────────────── hỏi đáp: BAMBOO-2 → gateway Kilo ─────────────── */

async function handleAsk(request, env, kv) {
  const user = await sessionUser(request, kv);
  if (!user) return json({ ok: false, error: 'Bạn cần đăng nhập để hỏi.', auth_required: true }, 401);

  const body = await readJson(request);
  if (!body) return json({ ok: false, error: 'JSON không hợp lệ.' }, 400);
  const text = String(body.text || '').trim();
  const images = Array.isArray(body.images) ? body.images.filter(function (im) { return im && im.data; }) : [];
  if (!text && !images.length) return json({ ok: false, error: 'Câu hỏi trống.' }, 400);
  if (text.length > 8000) return json({ ok: false, error: 'Câu hỏi quá dài (tối đa 8000 ký tự).' }, 400);

  const started = Date.now();
  const lang = detectLang(text);
  const system = lang === 'en' ? SYSTEM_EN : SYSTEM_VI;

  // Ngữ cảnh hội thoại gần đây + kiến thức đã dạy.
  let chatId = String(body.chat_id || '').trim();
  let chat = chatId ? await getChat(kv, user.username, chatId) : null;
  const now = Date.now();
  if (!chat) {
    chatId = newChatId();
    chat = { id: chatId, title: '', created_at: now, updated_at: now, messages: [] };
  }
  const history = (chat.messages || []).slice(-MAX_HISTORY_TURNS);
  const messages = [{ role: 'system', content: await buildSystem(kv, system) }];
  for (const h of history) {
    if (!h || !h.text) continue;
    messages.push({ role: h.role === 'user' ? 'user' : 'assistant', content: String(h.text) });
  }
  if (images.length) {
    const parts = [];
    if (text) parts.push({ type: 'text', text: text });
    for (const im of images.slice(0, 4)) {
      const mime = /^image\/[a-z0-9.+-]+$/i.test(String(im.mime || '')) ? String(im.mime).toLowerCase() : 'image/png';
      parts.push({ type: 'image_url', image_url: { url: 'data:' + mime + ';base64,' + String(im.data) } });
    }
    messages.push({ role: 'user', content: parts });
  } else {
    messages.push({ role: 'user', content: text });
  }

  const result = await callGateway(env, user, messages, MAX_TOKENS);
  if (!result.ok) return json({ ok: false, error: result.error }, result.status || 502);

  const reply = result.text;
  chat.messages = chat.messages || [];
  chat.messages.push({ role: 'user', text: text || '[ảnh]', kind: '', model: '', reasoning: '', images: images.length, credits: 0, ts: now });
  chat.messages.push({ role: 'bot', text: reply, kind: 'gen', model: 'bamboo-2', reasoning: String(body.reasoning || ''), images: 0, credits: 0, ts: Date.now() });
  chat.updated_at = now;
  if (!chat.title) chat.title = (text || 'Cuộc trò chuyện').replace(/\s+/g, ' ').slice(0, 60);
  await kv.put(chatKey(user.username, chatId), JSON.stringify(chat));
  const list = await getChatList(kv, user.username);
  const others = list.filter(function (c) { return c.id !== chatId; });
  others.unshift({ id: chat.id, title: chat.title, created_at: chat.created_at, updated_at: chat.updated_at });
  await kv.put(chatsKey(user.username), JSON.stringify(others.slice(0, 200)));

  const pub = userPublic(user, others.length);
  return json({
    ok: true,
    text: reply,
    kind: 'gen',
    label: 'trả lời',
    doc_id: '',
    source: null,
    score: 0,
    detail: '',
    ms: Date.now() - started,
    chat_id: chatId,
    credits_total: DAILY_CREDITS,
    credits_used: pub.credits_used,
    credits_remaining: pub.credits_remaining,
    turbo_credits: 0,
    image_credits: 0,
    context_turns: history.length,
    context_tokens: estimateTokens(messages),
    lang: lang,
  });
}

async function handleTeach(request, kv) {
  const body = await readJson(request);
  const q = String((body && body.question) || '').trim();
  const a = String((body && body.answer) || '').trim();
  if (!q || !a) return json({ ok: false, error: 'Cần nhập cả câu hỏi và câu trả lời.' }, 400);
  if (q.length > 500 || a.length > 4000) return json({ ok: false, error: 'Câu hỏi tối đa 500 ký tự, câu trả lời tối đa 4000 ký tự.' }, 400);
  let list = [];
  try {
    const raw = await kv.get('taught');
    if (raw) list = JSON.parse(raw) || [];
  } catch (e) { list = []; }
  const id = list.length ? Math.max.apply(null, list.map(function (it) { return Number(it.id) || 0; })) + 1 : 1;
  list.push({ id: id, q: q, a: a, at: Date.now() });
  if (list.length > 200) list = list.slice(-200);
  await kv.put('taught', JSON.stringify(list));
  return json({ ok: true, id: id, saved: true });
}

async function handleViet(request, env, kv) {
  const user = await sessionUser(request, kv);
  const body = await readJson(request);
  const seed = String((body && body.seed) || '').trim();
  if (!seed) return json({ ok: false, error: 'Cần nhập đoạn mở đầu.' }, 400);
  if (seed.length > 4000) return json({ ok: false, error: 'Đoạn mở đầu quá dài.' }, 400);
  const messages = [
    { role: 'system', content: 'Bạn là BAMBOO-2. Hãy viết tiếp đoạn văn người dùng đưa ra một cách tự nhiên, cùng ngôn ngữ, khoảng 1–2 câu, chỉ trả về phần viết tiếp.' },
    { role: 'user', content: seed },
  ];
  const result = await callGateway(env, user || { device_id: 'bamboo-viet' }, messages, 300);
  if (!result.ok) return json({ ok: false, error: result.error }, result.status || 502);
  return json({ ok: true, text: result.text });
}

async function buildSystem(kv, base) {
  let extra = '';
  try {
    const raw = await kv.get('taught');
    const list = raw ? JSON.parse(raw) || [] : [];
    if (list.length) {
      extra = '\n\nKiến thức người dùng đã dạy (chỉ dùng khi liên quan):';
      list.slice(-20).forEach(function (it) {
        extra += '\n- ' + String(it.q).slice(0, 120) + ' → ' + String(it.a).slice(0, 400);
      });
    }
  } catch (e) { /* bỏ qua */ }
  return base + extra;
}

async function callGateway(env, user, messages, maxTokens) {
  const base = String(env.KILO_GATEWAY || DEFAULT_GATEWAY).replace(/\/+$/, '');
  const endpoint = base.endsWith('/chat/completions') ? base : base + '/chat/completions';
  const key = String(env.KILO_API_KEY || '').trim();
  const model = String(env.BAMBOO2_MODEL || '').trim() || (key ? MODEL_KEYED : MODEL_KEYLESS);
  const device = String((user && user.device_id) || '').trim() || 'bamboo-cloud';

  const headers = {
    'Content-Type': 'application/json',
    'Accept': 'application/json',
    'X-Device-Id': device,
  };
  if (key) headers['Authorization'] = 'Bearer ' + key;
  const payload = {
    model: model,
    messages: messages,
    temperature: 0.3,
    max_tokens: maxTokens,
    stream: false,
    user: device,
  };

  let res;
  try {
    res = await fetch(endpoint, { method: 'POST', headers: headers, body: JSON.stringify(payload) });
  } catch (e) {
    return { ok: false, status: 502, error: 'Không gọi được gateway (' + (e && e.message ? e.message : e) + ').' };
  }
  const raw = await res.text();
  if (!res.ok) {
    if (res.status === 429) return { ok: false, status: 429, error: 'Gateway đang giới hạn tần suất (429) — thử lại sau ít phút.' };
    let detail = raw.slice(0, 200);
    try {
      const j = JSON.parse(raw);
      detail = (j && j.error && (j.error.message || j.error)) || detail;
    } catch (e) { /* giữ detail thô */ }
    return { ok: false, status: 502, error: 'Gateway trả lỗi HTTP ' + res.status + ': ' + String(detail).slice(0, 200) };
  }
  let data;
  try {
    data = JSON.parse(raw);
  } catch (e) {
    return { ok: false, status: 502, error: 'Gateway trả về dữ liệu không phải JSON.' };
  }
  const choice = data && data.choices && data.choices[0];
  const content = choice && choice.message && choice.message.content;
  const textOut = typeof content === 'string' ? content.trim() : '';
  if (!textOut) return { ok: false, status: 502, error: 'Model không trả lời được (phản hồi rỗng).' };
  return { ok: true, text: textOut };
}

/* ─────────────── bảng quản trị (/api/admin/*) ─────────────── */

async function adminSession(request, kv) {
  const token = readCookie(request, ADMIN_COOKIE);
  if (!token) return false;
  try {
    return (await kv.get('admin_sess:' + token)) === '1';
  } catch (e) {
    return false;
  }
}

function adminRequired() {
  return json({ ok: false, error: 'Chưa đăng nhập quản trị.', admin_required: true }, 401);
}

function adminCookie(token) {
  return ADMIN_COOKIE + '=' + token + '; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=' + ADMIN_SESSION_TTL;
}

async function handleAdminMe(request, kv) {
  if (!(await adminSession(request, kv))) return adminRequired();
  return json({ ok: true, admin: true });
}

async function handleAdminLogin(request, env, kv) {
  const body = await readJson(request);
  const password = String((body && body.password) || '');
  const expected = String(env.BAMBOO_ADMIN_PASSWORD || env.ADMIN_PASSWORD || '').trim() || DEFAULT_ADMIN_PASSWORD;
  if (!password || !timingSafeEqualHex(password, expected)) {
    return json({ ok: false, error: 'Mật khẩu quản trị không đúng.' }, 401);
  }
  const token = randomHex(32);
  await kv.put('admin_sess:' + token, '1', { expirationTtl: ADMIN_SESSION_TTL });
  return json({ ok: true }, 200, { 'Set-Cookie': adminCookie(token) });
}

async function handleAdminLogout(request, kv) {
  const token = readCookie(request, ADMIN_COOKIE);
  if (token) {
    try { await kv.delete('admin_sess:' + token); } catch (e) { /* bỏ qua */ }
  }
  return json({ ok: true }, 200, { 'Set-Cookie': ADMIN_COOKIE + '=; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=0' });
}

async function handleAdminAccounts(request, kv) {
  if (!(await adminSession(request, kv))) return adminRequired();
  const users = await listAllUsers(kv);
  const accounts = [];
  for (const u of users) {
    const chats = await getChatList(kv, u.username);
    accounts.push(adminUserJson(u, chats.length));
  }
  return json({ ok: true, accounts: accounts });
}

async function handleAdminGrant(request, kv) {
  if (!(await adminSession(request, kv))) return adminRequired();
  const body = await readJson(request);
  if (!body) return json({ ok: false, error: 'JSON không hợp lệ.' }, 400);
  const username = String(body.username || '').trim().toLowerCase();
  const user = await getUser(kv, username);
  if (!user) return json({ ok: false, error: 'Không tìm thấy tài khoản.' }, 400);
  const action = String(body.action || 'grant');
  if (action === 'reset') {
    user.used = 0;
  } else if (action === 'grant' || action === '') {
    const credits = Number(body.credits);
    if (!Number.isInteger(credits) || credits < 1 || credits > 1000000) {
      return json({ ok: false, error: 'Số credit tặng phải từ 1 đến 1.000.000.' }, 400);
    }
    user.bonus = Number(user.bonus || 0) + credits;
  } else {
    return json({ ok: false, error: 'Hành động không hợp lệ.' }, 400);
  }
  await kv.put(userKey(user.username), JSON.stringify(user));
  const chats = await getChatList(kv, user.username);
  return json({ ok: true, user: adminUserJson(user, chats.length) });
}

async function handleAdminImpersonate(request, kv) {
  if (!(await adminSession(request, kv))) return adminRequired();
  const body = await readJson(request);
  const username = String((body && body.username) || '').trim().toLowerCase();
  const user = await getUser(kv, username);
  if (!user) return json({ ok: false, error: 'Không tìm thấy tài khoản.' }, 404);
  const token = await createSession(kv, user.username);
  return json({ ok: true, user: userPublic(user) }, 200, { 'Set-Cookie': sessionCookie(token) });
}

async function handleAdminChats(request, url, kv) {
  if (!(await adminSession(request, kv))) return adminRequired();
  const username = String(url.searchParams.get('username') || '').trim().toLowerCase();
  if (!username) return json({ ok: false, error: 'Thiếu tham số username.' }, 400);
  const user = await getUser(kv, username);
  if (!user) return json({ ok: false, error: 'Không tìm thấy tài khoản.' }, 404);
  const list = await getChatList(kv, user.username);
  const chats = list.map(function (c) {
    return {
      id: c.id,
      title: c.title || '',
      created: Math.floor((c.created_at || 0) / 1000),
      updated: Math.floor((c.updated_at || c.created_at || 0) / 1000),
    };
  });
  return json({ ok: true, chats: chats });
}

async function handleAdminChat(request, url, kv) {
  if (!(await adminSession(request, kv))) return adminRequired();
  const username = String(url.searchParams.get('username') || '').trim().toLowerCase();
  const id = String(url.searchParams.get('id') || '').trim();
  if (!username) return json({ ok: false, error: 'Thiếu tham số username.' }, 400);
  const user = await getUser(kv, username);
  if (!user) return json({ ok: false, error: 'Không tìm thấy tài khoản.' }, 404);
  const chat = await getChat(kv, user.username, id);
  if (!chat) return json({ ok: false, error: 'Không tìm thấy cuộc trò chuyện' }, 404);
  const fallbackTs = Math.floor((chat.updated_at || chat.created_at || Date.now()) / 1000);
  const messages = (chat.messages || []).map(function (m) {
    return {
      role: m.role === 'user' ? 'user' : 'bot',
      text: String(m.text || ''),
      kind: String(m.kind || ''),
      model: String(m.model || (m.role === 'user' ? '' : 'bamboo-2')),
      reasoning: String(m.reasoning || ''),
      images: Number(m.images || 0),
      credits: Number(m.credits || 0),
      ts: m.ts ? Math.floor(m.ts / 1000) : fallbackTs,
    };
  });
  return json({
    ok: true,
    chat: {
      id: chat.id,
      title: chat.title || '',
      created: Math.floor((chat.created_at || 0) / 1000),
      updated: fallbackTs,
    },
    messages: messages,
  });
}

async function listAllUsers(kv) {
  const out = [];
  let cursor = '';
  for (let page = 0; page < 20; page++) {
    const opts = { prefix: 'user:' };
    if (cursor) opts.cursor = cursor;
    const res = await kv.list(opts);
    for (const k of res.keys) {
      const raw = await kv.get(k.name);
      if (!raw) continue;
      try { out.push(JSON.parse(raw)); } catch (e) { /* bỏ qua */ }
    }
    if (res.list_complete || !res.cursor) break;
    cursor = res.cursor;
  }
  out.sort(function (a, b) { return (a.created_at || 0) - (b.created_at || 0); });
  return out;
}

function adminUserJson(user, chatCount) {
  const bonus = Number(user.bonus || 0);
  const used = Number(user.used || 0);
  return {
    username: user.username,
    day: vnDay(),
    credits_total: DAILY_CREDITS,
    credits_used: used,
    credits_bonus: bonus,
    credits_allowance: DAILY_CREDITS + bonus,
    credits_remaining: Math.max(0, DAILY_CREDITS + bonus - used),
    created: user.created_at ? Math.floor(user.created_at / 1000) : 0,
    chats: chatCount || 0,
  };
}

/* ─────────────── tiện ích ─────────────── */

function json(data, status, extraHeaders) {
  const headers = new Headers({ 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  if (extraHeaders) {
    for (const k of Object.keys(extraHeaders)) headers.set(k, extraHeaders[k]);
  }
  return new Response(JSON.stringify(data), { status: status || 200, headers: headers });
}

async function readJson(request) {
  try {
    const text = await request.text();
    if (!text) return {};
    return JSON.parse(text);
  } catch (e) {
    return null;
  }
}

function userKey(username) {
  return 'user:' + String(username || '').trim().toLowerCase();
}
function chatsKey(username) {
  return 'chats:' + String(username || '').trim().toLowerCase();
}
function chatKey(username, id) {
  return 'chat:' + String(username || '').trim().toLowerCase() + ':' + id;
}

async function getUser(kv, username) {
  const name = String(username || '').trim();
  if (!name) return null;
  try {
    const raw = await kv.get(userKey(name));
    return raw ? JSON.parse(raw) : null;
  } catch (e) {
    return null;
  }
}

async function createSession(kv, username) {
  const token = randomHex(32);
  await kv.put('sess:' + token, String(username), { expirationTtl: SESSION_TTL });
  return token;
}

async function sessionUser(request, kv) {
  const token = readCookie(request, COOKIE_NAME);
  if (!token) return null;
  let username = null;
  try {
    username = await kv.get('sess:' + token);
  } catch (e) {
    return null;
  }
  if (!username) return null;
  return await getUser(kv, username);
}

function sessionCookie(token) {
  return COOKIE_NAME + '=' + token + '; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=' + SESSION_TTL;
}

function readCookie(request, name) {
  const header = request.headers.get('Cookie') || '';
  const parts = header.split(';');
  for (const part of parts) {
    const idx = part.indexOf('=');
    if (idx < 0) continue;
    if (part.slice(0, idx).trim() === name) return part.slice(idx + 1).trim();
  }
  return '';
}

function vnDay() {
  const d = new Date(Date.now() + 7 * 3600 * 1000); // ngày theo giờ Việt Nam
  return d.toISOString().slice(0, 10);
}

function userPublic(user, chatCount) {
  const bonus = Number((user && user.bonus) || 0);
  const used = Number((user && user.used) || 0);
  return {
    username: user.username,
    day: vnDay(),
    credits_total: DAILY_CREDITS,
    credits_used: used,
    credits_bonus: bonus,
    credits_remaining: Math.max(0, DAILY_CREDITS + bonus - used),
    credits_allowance: DAILY_CREDITS + bonus,
    chats: chatCount || 0,
  };
}

async function getChatList(kv, username) {
  try {
    const raw = await kv.get(chatsKey(username));
    const list = raw ? JSON.parse(raw) : [];
    return Array.isArray(list) ? list : [];
  } catch (e) {
    return [];
  }
}

async function getChat(kv, username, id) {
  if (!id) return null;
  try {
    const raw = await kv.get(chatKey(username, id));
    return raw ? JSON.parse(raw) : null;
  } catch (e) {
    return null;
  }
}

function newChatId() {
  return 'c' + Date.now().toString(36) + randomHex(3);
}

function randomHex(bytes) {
  const buf = new Uint8Array(bytes);
  crypto.getRandomValues(buf);
  let out = '';
  for (let i = 0; i < buf.length; i++) out += buf[i].toString(16).padStart(2, '0');
  return out;
}

function hexToBytes(hex) {
  const clean = String(hex || '').replace(/[^0-9a-fA-F]/g, '');
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  return out;
}

function bytesToHex(buf) {
  const bytes = new Uint8Array(buf);
  let out = '';
  for (let i = 0; i < bytes.length; i++) out += bytes[i].toString(16).padStart(2, '0');
  return out;
}

async function pbkdf2Hex(password, saltHex, iterations) {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey('raw', enc.encode(password), 'PBKDF2', false, ['deriveBits']);
  const bits = await crypto.subtle.deriveBits(
    { name: 'PBKDF2', salt: hexToBytes(saltHex), iterations: iterations || 100000, hash: 'SHA-256' },
    key,
    256
  );
  return bytesToHex(bits);
}

function timingSafeEqualHex(a, b) {
  const x = String(a || '');
  const y = String(b || '');
  if (x.length !== y.length) return false;
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x.charCodeAt(i) ^ y.charCodeAt(i);
  return diff === 0;
}

function detectLang(text) {
  const s = String(text || '');
  if (/[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]/i.test(s)) return 'vi';
  if (/\b(là|gì|không|thế nào|tôi|bạn|hãy|vì sao|tại sao)\b/i.test(s)) return 'vi';
  if (/[a-zA-Z]/.test(s)) return 'en';
  return 'vi';
}

function estimateTokens(messages) {
  let chars = 0;
  for (const m of messages) {
    if (typeof m.content === 'string') chars += m.content.length;
    else if (Array.isArray(m.content)) {
      for (const part of m.content) if (part && part.text) chars += String(part.text).length;
    }
  }
  return Math.round(chars / 3);
}
