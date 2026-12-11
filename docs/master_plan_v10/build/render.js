const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const src = 'file://' + path.resolve(process.argv[2]); const out = process.argv[3];
  const foot = '<div style="font-size:7pt;width:100%;padding:0 14mm;color:#666;font-family:Inter,sans-serif;display:flex;justify-content:space-between">' +
    '<span>Quantization AI · NeurIPS Breakthrough Research Master Plan · V10.0-plan</span>' +
    '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>';
  const b = await chromium.launch(); const pg = await b.newPage();
  await pg.goto(src, { waitUntil: 'networkidle' });
  await pg.pdf({ path: out, format: 'A4', printBackground: true, displayHeaderFooter: true,
    headerTemplate: '<div></div>', footerTemplate: foot,
    margin: { top: '16mm', bottom: '16mm', left: '14mm', right: '14mm' } });
  await b.close(); console.log('rendered', out);
})();
