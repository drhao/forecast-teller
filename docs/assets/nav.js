/* 網站導覽（唯一來源）：上層選疾病，下層選該疾病的頁面。
   每頁只放 <header class="masthead" data-disease="covid" data-page="forecast"></header>，
   緊接著同步載入本檔；網址以本檔位置推得網站根目錄，本機與 GitHub Pages 都適用。
   英文版在 en/ 下、路徑與中文版相同，依 <html lang="en"> 切換文字與網址；右上角可切到同一頁的另一語言。 */
(function () {
  const EN = document.documentElement.lang === 'en', T = (zh, en) => EN ? en : zh;
  const SITE = [
    {key: 'flu', name: T('類流感', 'Influenza-like illness'), en: 'INFLUENZA-LIKE ILLNESS', path: 'flu/', pages: [
      ['forecast', T('預測', 'Forecast'), 'index.html', 'WEEKLY FORECAST'], ['backtest', T('回測', 'Backtest'), 'backtest.html', 'BACKTEST'],
      ['report', T('報告', 'Report'), 'report.html', 'EVALUATION REPORT'], ['method', T('方法', 'Methods'), 'method.html', 'METHOD']]},
    {key: 'covid', name: T('新冠', 'COVID-19'), en: 'COVID-19', path: 'covid/', pages: [
      ['forecast', T('預測', 'Forecast'), 'index.html', 'WEEKLY FORECAST'], ['backtest', T('回測', 'Backtest'), 'backtest.html', 'BACKTEST'],
      ['report', T('報告', 'Report'), 'report.html', 'EVALUATION REPORT'], ['method', T('方法', 'Methods'), 'method.html', 'METHOD']]},
    {key: 'ev', name: T('腸病毒', 'Enterovirus'), en: 'ENTEROVIRUS', path: 'ev/', pages: [
      ['forecast', T('預測', 'Forecast'), 'index.html', 'WEEKLY FORECAST'], ['backtest', T('回測', 'Backtest'), 'backtest.html', 'BACKTEST'],
      ['report', T('報告', 'Report'), 'report.html', 'EVALUATION REPORT'], ['method', T('方法', 'Methods'), 'method.html', 'METHOD']]},
    {key: 'dengue', name: T('登革熱', 'Dengue'), en: 'DENGUE', path: 'dengue/', pages: [
      ['alert', T('預警', 'Early warning'), 'index.html', 'DAILY EARLY WARNING'], ['report', T('驗證報告', 'Validation'), 'report.html', 'VALIDATION REPORT'],
      ['method', T('方法', 'Methods'), 'method.html', 'METHOD']]},
  ];
  window.FT_SITE = SITE;
  const me = document.currentScript;
  const base = me ? me.src.replace(/assets\/nav\.js.*$/, '') : '/';
  const root = base + (EN ? 'en/' : '');
  const hdr = document.querySelector('header.masthead[data-page]');
  if (!hdr) return;
  const dkey = hdr.dataset.disease || '', pkey = hdr.dataset.page || '';
  const dz = SITE.find(d => d.key === dkey);
  const pg = dz && dz.pages.find(p => p[0] === pkey);
  const sub = dz ? `${dz.en} · ${pg ? pg[3] : ''}` : 'OVERVIEW';
  const tabs = [`<a href="${root}index.html"${dz ? '' : ' class="active" aria-current="page"'}>${T('總覽', 'Overview')}</a>`]
    .concat(SITE.map(d => `<a href="${root}${d.path}"${d === dz ? ' class="active"' : ''}>${d.name}</a>`))
    .concat(`<a class="lang" href="${base}${EN ? '' : 'en/'}${dz ? dz.path + (pg ? pg[2] : '') : 'index.html'}" lang="${T('en', 'zh-Hant')}" hreflang="${T('en', 'zh-Hant')}">${T('English', '中文')}</a>`).join('');
  hdr.innerHTML = `<div class="masthead-inner">
    <a class="masthead-left" href="${root}index.html"><div class="crest">FT</div><div class="masthead-title">${T('台灣重點傳染病預測', 'Infectious Disease Forecasts for Taiwan')} · TimesFM 3.0<small>${EN && dz ? '' : 'FORECAST-TELLER · '}${sub}</small></div></a>
    <nav class="masthead-right" aria-label="${T('疾病', 'Diseases')}">${tabs}</nav></div>`;
  if (dz) {
    const nav = document.createElement('nav');
    nav.className = 'subnav'; nav.setAttribute('aria-label', dz.name + T('頁面', ' pages'));
    nav.innerHTML = `<div class="subnav-inner"><span class="subnav-title">${dz.name}</span>` +
      dz.pages.map(p => `<a href="${root}${dz.path}${p[2]}"${p === pg ? ' class="active" aria-current="page"' : ''}>${p[1]}</a>`).join('') + '</div>';
    hdr.after(nav);
  }
})();
