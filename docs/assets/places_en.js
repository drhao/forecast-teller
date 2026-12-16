/* 英文頁的地名：把 latest.json 的中文縣市、鄉鎮、村里換成英文（places_en.json 由 scripts/build_places_en.py 產生）。查不到時保留中文。 */
async function loadPlaces(base) {
  const P = await fetch(base + 'assets/places_en.json').then(r => r.ok ? r.json() : null).catch(() => null) || {counties: {}, towns: {}, villages: {}, villages_by_place: {}};
  const n = s => String(s || '').replace(/臺/g, '台');
  const county = c => P.counties[n(c)] || c;
  const township = x => P.towns[n(x.county) + '|' + n(x.town)] || x.town;
  const village = x => (P.villages_by_place[[n(x.county), n(x.town), n(x.village)].join('|')] || P.villages[n(x.village)] || x.village).replace(/ Vil\.$/, ' Village');
  return {county, township, village, town: x => township(x) + ', ' + county(x.county)};
}
