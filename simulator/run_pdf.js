/* A small PDF writer for the page: text in Helvetica, lines and images, A4, no dependencies. Coordinates are points from the top left. */
function pdfDocument(info) {
  'use strict';
  const W = 595.28, H = 841.89, chunks = [], offsets = [0], pages = [], images = []; let size = 0, now = null;
  const ANSI = { '’': 0x92, '‘': 0x91, '“': 0x93, '”': 0x94, '–': 0x96, '—': 0x97, '…': 0x85, '•': 0x95 }, plain = s => String(s).replace(/h̄\(t\)/g, 'mean health').replace(/h̄/g, 'mean health').replace(/ ?Π/g, '').replace(/−/g, '-');
  const bytes = s => { const b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) { const c = s.charCodeAt(i); b[i] = ANSI[s[i]] || (c < 256 ? c : 63); } return b; };
  const put = v => { const b = typeof v === 'string' ? bytes(v) : v; chunks.push(b); size += b.length; };
  const string = s => '(' + plain(s).replace(/[\\()]/g, '\\$&').replace(/[\r\n]+/g, ' ') + ')', n = v => (Math.round(v * 100) / 100).toString(), rgb = c => [1, 3, 5].map(i => n(parseInt(c.slice(i, i + 2), 16) / 255)).join(' ');
  const pen = document.createElement('canvas').getContext('2d'), width = (s, size, bold) => { pen.font = `${bold ? 'bold ' : ''}100px Helvetica,Arial`; return pen.measureText(plain(s)).width * size / 100; };
  const doc = {
    W, H, width,
    page() { now = []; pages.push(now); return doc; },
    text(x, y, s, { size = 9, bold = false, color = '#1c2433', align = 'left' } = {}) { const w = align === 'left' ? 0 : width(s, size, bold); now.push(`BT /${bold ? 'B' : 'R'} ${size} Tf ${rgb(color)} rg ${n(x - (align === 'right' ? w : align === 'center' ? w / 2 : 0))} ${n(H - y)} Td ${string(s)} Tj ET`); },
    wrap(x, y, s, w, o = {}) { const size = o.size || 9; let line = ''; for (const q of plain(s).split(/\s+/)) { if (line && width(line + ' ' + q, size, o.bold) > w) { doc.text(x, y, line, o); y += size * 1.32; line = q; } else line = line ? line + ' ' + q : q; } if (line) { doc.text(x, y, line, o); y += size * 1.32; } return y; },
    line(p, { color = '#1c2433', w = .8, dash } = {}) { if (p.length < 2) return; now.push(`${rgb(color)} RG ${w} w 1 j ${dash ? '[' + dash + '] 0 d' : '[] 0 d'} ` + p.map(([x, y], i) => `${n(x)} ${n(H - y)} ${i ? 'l' : 'm'}`).join(' ') + ' S'); },
    box(x, y, w, h, color) { now.push(`${rgb(color)} rg ${n(x)} ${n(H - y - h)} ${n(w)} ${n(h)} re f`); },
    // jpeg: { w, h, data } from a canvas; gray: { w, h, data } one byte per pixel
    image(x, y, w, h, im, kind) { images.push({ ...im, kind }); now.push(`q ${n(w)} 0 0 ${n(h)} ${n(x)} ${n(H - y - h)} cm /I${images.length} Do Q`); },
    blob() {
      chunks.length = 0; offsets.length = 1; size = 0; const np = pages.length, ni = images.length, first = 5, im = first + 2 * np, obj = (i, head, data) => { offsets[i] = size; put(`${i} 0 obj\n${head}\n`); if (data) { put('stream\n'); put(data); put('\nendstream\n'); } put('endobj\n'); };
      put('%PDF-1.4\n%\u00e2\u00e3\u00cf\u00d3\n');
      obj(1, '<< /Type /Catalog /Pages 2 0 R >>'); obj(2, `<< /Type /Pages /Count ${np} /Kids [${pages.map((_, i) => `${first + 2 * i} 0 R`).join(' ')}] >>`);
      obj(3, '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>'); obj(4, '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>');
      const res = `<< /Font << /R 3 0 R /B 4 0 R >> /XObject << ${images.map((_, i) => `/I${i + 1} ${im + i} 0 R`).join(' ')} >> >>`;
      pages.forEach((p, i) => { const s = bytes(p.join('\n')); obj(first + 2 * i, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${W} ${H}] /Resources ${res} /Contents ${first + 2 * i + 1} 0 R >>`); obj(first + 2 * i + 1, `<< /Length ${s.length} >>`, s); });
      images.forEach((q, i) => obj(im + i, `<< /Type /XObject /Subtype /Image /Width ${q.w} /Height ${q.h} /BitsPerComponent 8 /ColorSpace /${q.kind === 'gray' ? 'DeviceGray' : 'DeviceRGB'}${q.kind === 'gray' ? '' : ' /Filter /DCTDecode'} /Length ${q.data.length} >>`, q.data));
      const last = im + ni; obj(last, `<< /Title ${string(info.title)} /Creator ${string(info.creator)} >>`); const at = size;
      put(`xref\n0 ${last + 1}\n0000000000 65535 f \n` + Array.from({ length: last }, (_, i) => String(offsets[i + 1]).padStart(10, '0') + ' 00000 n \n').join('') + `trailer\n<< /Size ${last + 1} /Root 1 0 R /Info ${last} 0 R >>\nstartxref\n${at}\n%%EOF\n`);
      return new Blob(chunks, { type: 'application/pdf' });
    }
  };
  return doc;
}
