// Sinh `worker/kb-data.js` từ bản xuất kho tri thức của bản Rust (BAMBOO-1 dùng dữ liệu sẵn).
//
// Cách dùng:
//   ./target/release/bamboo.exe --dump-kb kb.json
//   node scripts/build-worker-kb.js kb.json
//
// Đầu ra: mảng KB_DOCS = [id, lang, world, câu hỏi đầu, câu trả lời, " tok1 tok2 ", " tok3 "] và
// bảng KB_IDF (idf theo token đã bỏ dấu). Token của câu hỏi có trọng số 1.0, token chỉ có trong
// câu trả lời có trọng số 0.35 (giống Q_WEIGHT / A_WEIGHT của bản Rust).
'use strict';
const fs = require('fs');
const path = require('path');

const STOPWORDS = new Set([
  'la', 'cua', 'va', 'co', 'khong', 'duoc', 'nhung', 'cac', 'mot', 'o', 'tai', 'trong', 'voi',
  'de', 'ma', 'thi', 'nay', 'kia', 'ay', 'gi', 'nao', 'the', 'a', 'nhe', 'nha', 'vay',
  'bao', 'nhieu', 'lam', 'ra', 'vao', 'len', 'xuong', 'cung', 'da', 'dang', 'se', 'bi',
  'boi', 'vi', 'nen', 'neu', 'khi', 'luc', 'tu', 'den', 'toi', 'ban', 'minh', 'chung', 'ta',
  'no', 'cai', 'chiec', 'hay', 'hoac', 'nhu', 'deu', 'rat', 'hon', 'nhat', 'moi', 'tung',
  'chinh', 'bang', 'theo', 've', 'roi', 'nua', 'di', 'day', 'hoi', 'biet', 'muon', 'can',
  'phai', 'giup', 'gium', 'xin', 'ai', 'dau', 'u', 'oi', 'nhi', 'ha', 'nhung', 'ok', 'oke', 'uk', 'uh', 'vang',
  'is', 'are', 'was', 'were', 'what', 'which', 'who', 'whom', 'how', 'when', 'where', 'why',
  'of', 'and', 'or', 'does', 'did', 'could', 'would', 'should', 'will', 'you', 'your', 'i',
  'we', 'our', 'its', 'this', 'that', 'these', 'those', 'been', 'with', 'by', 'from', 'as',
  'please', 'tell', 'about', 'have', 'has', 'had', 'there', 'they', 'their', 'she', 'his', 'her',
  'not', 'no', 'yes', 'at', 'for', 'on', 'if',
  '的', '是', '吗', '呢', '了', '什么', '哪', '哪里', '哪个', '多少', '几', '怎么', '怎样', '请',
  '问', '我', '你', '您', '他', '她', '它', '在', '有', '和', '用', '说', '叫做', '等于',
]);

const FOLD = {
  'à': 'a', 'á': 'a', 'ạ': 'a', 'ả': 'a', 'ã': 'a', 'â': 'a', 'ầ': 'a', 'ấ': 'a', 'ậ': 'a', 'ẩ': 'a', 'ẫ': 'a', 'ă': 'a', 'ằ': 'a', 'ắ': 'a', 'ặ': 'a', 'ẳ': 'a', 'ẵ': 'a',
  'è': 'e', 'é': 'e', 'ẹ': 'e', 'ẻ': 'e', 'ẽ': 'e', 'ê': 'e', 'ề': 'e', 'ế': 'e', 'ệ': 'e', 'ể': 'e', 'ễ': 'e',
  'ì': 'i', 'í': 'i', 'ị': 'i', 'ỉ': 'i', 'ĩ': 'i',
  'ò': 'o', 'ó': 'o', 'ọ': 'o', 'ỏ': 'o', 'õ': 'o', 'ô': 'o', 'ồ': 'o', 'ố': 'o', 'ộ': 'o', 'ổ': 'o', 'ỗ': 'o', 'ơ': 'o', 'ờ': 'o', 'ớ': 'o', 'ợ': 'o', 'ở': 'o', 'ỡ': 'o',
  'ù': 'u', 'ú': 'u', 'ụ': 'u', 'ủ': 'u', 'ũ': 'u', 'ư': 'u', 'ừ': 'u', 'ứ': 'u', 'ự': 'u', 'ử': 'u', 'ữ': 'u',
  'ỳ': 'y', 'ý': 'y', 'ỵ': 'y', 'ỷ': 'y', 'ỹ': 'y',
  'đ': 'd',
};

function foldChar(c) {
  return FOLD[c] || c;
}

function foldToken(t) {
  let out = '';
  for (const c of String(t || '').toLowerCase()) out += foldChar(c);
  return out;
}

function isCjk(cp) {
  return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0xF900 && cp <= 0xFAFF);
}

// Tách token giống src/text.rs: chữ/số liên tiếp; chữ Hán tách unigram + bigram.
function tokenize(s) {
  const out = [];
  let cur = '';
  let cjkRun = [];
  const flushCjk = () => {
    for (const c of cjkRun) out.push(c);
    for (let i = 0; i + 1 < cjkRun.length; i++) out.push(cjkRun[i] + cjkRun[i + 1]);
    cjkRun = [];
  };
  for (const c of String(s || '').toLowerCase()) {
    const cp = c.codePointAt(0);
    if (isCjk(cp)) {
      if (cur) { out.push(cur); cur = ''; }
      cjkRun.push(c);
    } else if (/[\p{L}\p{N}]/u.test(c)) {
      if (cjkRun.length) flushCjk();
      cur += c;
    } else {
      if (cjkRun.length) flushCjk();
      if (cur) { out.push(cur); cur = ''; }
    }
  }
  if (cjkRun.length) flushCjk();
  if (cur) out.push(cur);
  return out;
}

function isContentToken(tok) {
  const ft = foldToken(tok);
  if (STOPWORDS.has(ft)) return false;
  let hasCjk = false;
  for (const c of ft) if (isCjk(c.codePointAt(0))) hasCjk = true;
  if (hasCjk) return true;
  if ([...ft].length >= 2) return true;
  return /^[0-9]+$/.test(ft);
}

function contentFoldedTokens(text) {
  const out = [];
  for (const tok of tokenize(text)) {
    if (!isContentToken(tok)) continue;
    out.push(foldToken(tok));
  }
  return out;
}

function main() {
  const input = process.argv[2] || path.join(process.env.TEMP || '/tmp', 'bamboo_kb_dump.json');
  const entries = JSON.parse(fs.readFileSync(input, 'utf8'));
  const docs = [];
  const df = new Map();
  for (const e of entries) {
    const qt = [];
    const qSet = new Set();
    for (const q of e.q || []) {
      for (const t of contentFoldedTokens(q)) {
        if (!qSet.has(t)) { qSet.add(t); qt.push(t); }
      }
    }
    const at = [];
    const aSet = new Set();
    for (const t of contentFoldedTokens(e.a || '')) {
      if (!qSet.has(t) && !aSet.has(t)) { aSet.add(t); at.push(t); }
    }
    for (const t of qSet) df.set(t, (df.get(t) || 0) + 1);
    for (const t of aSet) df.set(t, (df.get(t) || 0) + 1);
    docs.push([
      e.id,
      e.l || 'vi',
      e.w ? 1 : 0,
      (e.q && e.q[0]) || '',
      e.a || '',
      qt.length ? ' ' + qt.join(' ') + ' ' : ' ',
      at.length ? ' ' + at.join(' ') + ' ' : ' ',
    ]);
  }
  const N = docs.length;
  const idf = {};
  for (const [t, d] of df) {
    const v = Math.log(1 + (N - d + 0.5) / (d + 0.5));
    idf[t] = Math.round(v * 100) / 100;
  }
  // Bảng tra khớp chính xác: câu hỏi (đã bỏ dấu, chuẩn hoá token) → chỉ số mục.
  // Giúp các câu toàn từ dừng ("bạn là ai", "bạn làm được gì") vẫn khớp được.
  const qmap = {};
  for (let i = 0; i < entries.length; i++) {
    for (const q of entries[i].q || []) {
      const norm = tokenize(foldToken(q)).join(' ');
      if (norm && qmap[norm] === undefined) qmap[norm] = i;
    }
  }
  const outPath = path.join(__dirname, '..', 'worker', 'kb-data.js');
  const content =
    '// AUTO-GENERATED bởi scripts/build-worker-kb.js — đừng sửa tay.\n' +
    '// Nguồn: cargo run --release -- --dump-kb kb.json && node scripts/build-worker-kb.js kb.json\n' +
    '// Mỗi doc: [id, lang, world(1/0), câu hỏi đầu, câu trả lời, " token câu hỏi ", " token chỉ có trong câu trả lời "]\n' +
    'export const KB_DOCS = ' + JSON.stringify(docs) + ';\n' +
    'export const KB_IDF = ' + JSON.stringify(idf) + ';\n' +
    'export const KB_QMAP = ' + JSON.stringify(qmap) + ';\n' +
    'export const KB_STATS = ' + JSON.stringify({ entries: N, vocab: df.size, questions: Object.keys(qmap).length }) + ';\n';
  fs.writeFileSync(outPath, content, 'utf8');
  console.log('Đã ghi', outPath);
  console.log('entries:', N, '| vocab:', df.size, '| exact questions:', Object.keys(qmap).length, '| bytes:', content.length);
}

main();
