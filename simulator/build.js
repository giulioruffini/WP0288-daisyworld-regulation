// Writes the simulator as one file that opens anywhere, with the model and the manual inside: node build.js OUT.html [MANUAL.pdf]
const fs = require('fs'), path = require('path'), at = f => path.join(__dirname, f), put = (page, tag, text) => { if (page.split(tag).length !== 2) throw new Error(tag + ' not found once'); return page.replace(tag, () => text); };
const pdf = fs.readFileSync(process.argv[3] || at('manual.pdf')); if (pdf.subarray(0, 5).toString() !== '%PDF-') throw new Error('the manual is not a PDF');
let page = put(fs.readFileSync(at('index.html'), 'utf8'), '<script src="daisyworld.js"></script>', '<script>\n' + fs.readFileSync(at('daisyworld.js'), 'utf8') + '</script>');
page = put(page, '<script src="run_pdf.js"></script>', '<script>\n' + fs.readFileSync(at('run_pdf.js'), 'utf8') + '</script>');
page = put(page, 'src="img/bcom-logo-white.png"', 'src="data:image/png;base64,' + fs.readFileSync(at('img/bcom-logo-white.png')).toString('base64') + '"');
page = put(page, '<!-- MANUAL -->', '<script type="text/plain" id="manual-pdf">' + pdf.toString('base64') + '</script>');
fs.writeFileSync(process.argv[2], page); console.log(process.argv[2], (page.length / 1024).toFixed(0) + ' kB');
