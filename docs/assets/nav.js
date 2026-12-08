/* 網站導覽（唯一來源）：上層選疾病，下層選該疾病的頁面。
   每頁只放 <header class="masthead" data-disease="covid" data-page="forecast"></header>，
   緊接著同步載入本檔；網址以本檔位置推得網站根目錄，本機與 GitHub Pages 都適用。
   English demo branch (DPH 2027): dengue removed, labels in English. */
(function () {
  const SITE = [
    {key: 'flu', name: 'Influenza-like illness', en: 'INFLUENZA-LIKE ILLNESS', path: 'flu/', pages: [
      ['forecast', 'Forecast', 'index.html', 'WEEKLY FORECAST'], ['backtest', 'Backtest', 'backtest.html', 'BACKTEST'],
      ['report', 'Report', 'report.html', 'EVALUATION REPORT'], ['method', 'Methods', 'method.html', 'METHOD']]},
    {key: 'covid', name: 'COVID-19', en: 'COVID-19', path: 'covid/', pages: [
      ['forecast', 'Forecast', 'index.html', 'WEEKLY FORECAST'], ['backtest', 'Backtest', 'backtest.html', 'BACKTEST'],
      ['report', 'Report', 'report.html', 'EVALUATION REPORT'], ['method', 'Methods', 'method.html', 'METHOD']]},
    {key: 'ev', name: 'Enterovirus', en: 'ENTEROVIRUS', path: 'ev/', pages: [
      ['forecast', 'Forecast', 'index.html', 'WEEKLY FORECAST'], ['backtest', 'Backtest', 'backtest.html', 'BACKTEST'],
      ['report', 'Report', 'report.html', 'EVALUATION REPORT'], ['method', 'Methods', 'method.html', 'METHOD']]},
  ];
  window.FT_SITE = SITE;
  const me = document.currentScript;
  const root = me ? me.src.replace(/assets\/nav\.js.*$/, '') : '/';
  const hdr = document.querySelector('header.masthead[data-page]');
  if (!hdr) return;
  const dkey = hdr.dataset.disease || '', pkey = hdr.dataset.page || '';
  const dz = SITE.find(d => d.key === dkey);
  const pg = dz && dz.pages.find(p => p[0] === pkey);
  const sub = dz ? `${dz.en} · ${pg ? pg[3] : ''}` : 'OVERVIEW';
  const tabs = [`<a href="${root}index.html"${dz ? '' : ' class="active" aria-current="page"'}>Overview</a>`]
    .concat(SITE.map(d => `<a href="${root}${d.path}"${d === dz ? ' class="active"' : ''}>${d.key === 'flu' ? 'ILI' : d.name}</a>`)).join('');
  hdr.innerHTML = `<div class="masthead-inner">
    <a class="masthead-left" href="${root}index.html"><div class="crest">FT</div><div class="masthead-title">Infectious Disease Forecasts for Taiwan · TimesFM 3.0<small>FORECAST-TELLER · ${sub}</small></div></a>
    <nav class="masthead-right" aria-label="Diseases">${tabs}</nav></div>`;
  if (dz) {
    const nav = document.createElement('nav');
    nav.className = 'subnav'; nav.setAttribute('aria-label', dz.name + ' pages');
    nav.innerHTML = `<div class="subnav-inner"><span class="subnav-title">${dz.name}</span>` +
      dz.pages.map(p => `<a href="${root}${dz.path}${p[2]}"${p === pg ? ' class="active" aria-current="page"' : ''}>${p[1]}</a>`).join('') + '</div>';
    hdr.after(nav);
  }
})();
