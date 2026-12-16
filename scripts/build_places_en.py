#!/usr/bin/env python
"""Build docs/assets/places_en.json: English names of Taiwan's counties, townships and villages for the English pages.

Village names are the official VILLENG field of the NLSC village boundary file (dengue_ewarn/data/village_shp/, not in
git); that file has no English township names, so those are listed below (Hanyu Pinyin as used by the local governments,
with established spellings such as Tamsui and Lukang). Re-run only when the boundary file changes.
Keys use 台, not 臺 (the pages normalise before looking a name up).
"""
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from forecast_teller.i18n import COUNTY_EN  # noqa: E402

OUT = ROOT / "docs" / "assets" / "places_en.json"
SHP_DIR = ROOT / "dengue_ewarn" / "data" / "village_shp"
TOWNS = {
    "南投縣": "中寮鄉 Zhongliao,仁愛鄉 Ren’ai,信義鄉 Xinyi,南投市 Nantou,名間鄉 Mingjian,國姓鄉 Guoxing,埔里鎮 Puli,水里鄉 Shuili,竹山鎮 Zhushan,草屯鎮 Caotun,集集鎮 Jiji,魚池鄉 Yuchi,鹿谷鄉 Lugu",
    "台中市": "中區 Central,北區 North,北屯區 Beitun,南區 South,南屯區 Nantun,后里區 Houli,和平區 Heping,外埔區 Waipu,大安區 Da’an,大甲區 Dajia,大肚區 Dadu,大里區 Dali,大雅區 Daya,太平區 Taiping,新社區 Xinshe,東勢區 Dongshi,東區 East,梧棲區 Wuqi,沙鹿區 Shalu,清水區 Qingshui,潭子區 Tanzi,烏日區 Wuri,石岡區 Shigang,神岡區 Shengang,西區 West,西屯區 Xitun,豐原區 Fengyuan,霧峰區 Wufeng,龍井區 Longjing",
    "台北市": "中山區 Zhongshan,中正區 Zhongzheng,信義區 Xinyi,內湖區 Neihu,北投區 Beitou,南港區 Nangang,士林區 Shilin,大同區 Datong,大安區 Da’an,文山區 Wenshan,松山區 Songshan,萬華區 Wanhua",
    "台南市": "七股區 Qigu,下營區 Xiaying,中西區 West Central,仁德區 Rende,佳里區 Jiali,六甲區 Liujia,北區 North,北門區 Beimen,南化區 Nanhua,南區 South,善化區 Shanhua,大內區 Danei,學甲區 Xuejia,安南區 Annan,安定區 Anding,安平區 Anping,官田區 Guantian,將軍區 Jiangjun,山上區 Shanshang,左鎮區 Zuozhen,後壁區 Houbi,新化區 Xinhua,新市區 Xinshi,新營區 Xinying,東區 East,東山區 Dongshan,柳營區 Liuying,楠西區 Nanxi,歸仁區 Guiren,永康區 Yongkang,玉井區 Yujing,白河區 Baihe,西港區 Xigang,關廟區 Guanmiao,鹽水區 Yanshui,麻豆區 Madou,龍崎區 Longqi",
    "台東縣": "卑南鄉 Beinan,大武鄉 Dawu,太麻里鄉 Taimali,延平鄉 Yanping,成功鎮 Chenggong,東河鄉 Donghe,池上鄉 Chishang,海端鄉 Haiduan,綠島鄉 Ludao,台東市 Taitung,蘭嶼鄉 Lanyu,達仁鄉 Daren,金峰鄉 Jinfeng,長濱鄉 Changbin,關山鎮 Guanshan,鹿野鄉 Luye",
    "嘉義市": "東區 East,西區 West",
    "嘉義縣": "中埔鄉 Zhongpu,六腳鄉 Liujiao,大埔鄉 Dapu,大林鎮 Dalin,太保市 Taibao,布袋鎮 Budai,新港鄉 Xingang,朴子市 Puzi,東石鄉 Dongshi,梅山鄉 Meishan,民雄鄉 Minxiong,水上鄉 Shuishang,溪口鄉 Xikou,番路鄉 Fanlu,竹崎鄉 Zhuqi,義竹鄉 Yizhu,阿里山鄉 Alishan,鹿草鄉 Lucao",
    "基隆市": "七堵區 Qidu,中山區 Zhongshan,中正區 Zhongzheng,仁愛區 Ren’ai,信義區 Xinyi,安樂區 Anle,暖暖區 Nuannuan",
    "宜蘭縣": "三星鄉 Sanxing,五結鄉 Wujie,冬山鄉 Dongshan,南澳鄉 Nan’ao,員山鄉 Yuanshan,壯圍鄉 Zhuangwei,大同鄉 Datong,宜蘭市 Yilan,礁溪鄉 Jiaoxi,羅東鎮 Luodong,蘇澳鎮 Su’ao,頭城鎮 Toucheng",
    "屏東縣": "三地門鄉 Sandimen,九如鄉 Jiuru,佳冬鄉 Jiadong,來義鄉 Laiyi,內埔鄉 Neipu,南州鄉 Nanzhou,屏東市 Pingtung,崁頂鄉 Kanding,恆春鎮 Hengchun,新園鄉 Xinyuan,新埤鄉 Xinpi,春日鄉 Chunri,東港鎮 Donggang,枋寮鄉 Fangliao,枋山鄉 Fangshan,林邊鄉 Linbian,泰武鄉 Taiwu,滿州鄉 Manzhou,潮州鎮 Chaozhou,牡丹鄉 Mudan,獅子鄉 Shizi,琉球鄉 Liuqiu,瑪家鄉 Majia,竹田鄉 Zhutian,萬丹鄉 Wandan,萬巒鄉 Wanluan,車城鄉 Checheng,里港鄉 Ligang,長治鄉 Changzhi,霧台鄉 Wutai,高樹鄉 Gaoshu,鹽埔鄉 Yanpu,麟洛鄉 Linluo",
    "彰化縣": "二林鎮 Erlin,二水鄉 Ershui,伸港鄉 Shengang,北斗鎮 Beidou,和美鎮 Hemei,員林市 Yuanlin,埔心鄉 Puxin,埔鹽鄉 Puyan,埤頭鄉 Pitou,大城鄉 Dacheng,大村鄉 Dacun,彰化市 Changhua,永靖鄉 Yongjing,溪州鄉 Xizhou,溪湖鎮 Xihu,田中鎮 Tianzhong,田尾鄉 Tianwei,社頭鄉 Shetou,福興鄉 Fuxing,秀水鄉 Xiushui,竹塘鄉 Zhutang,線西鄉 Xianxi,芬園鄉 Fenyuan,花壇鄉 Huatan,芳苑鄉 Fangyuan,鹿港鎮 Lukang",
    "新北市": "三峽區 Sanxia,三芝區 Sanzhi,三重區 Sanchong,中和區 Zhonghe,五股區 Wugu,八里區 Bali,土城區 Tucheng,坪林區 Pinglin,平溪區 Pingxi,新店區 Xindian,新莊區 Xinzhuang,板橋區 Banqiao,林口區 Linkou,樹林區 Shulin,永和區 Yonghe,汐止區 Xizhi,泰山區 Taishan,淡水區 Tamsui,深坑區 Shenkeng,烏來區 Wulai,瑞芳區 Ruifang,石碇區 Shiding,石門區 Shimen,萬里區 Wanli,蘆洲區 Luzhou,貢寮區 Gongliao,金山區 Jinshan,雙溪區 Shuangxi,鶯歌區 Yingge",
    "新竹市": "北區 North,東區 East,香山區 Xiangshan",
    "新竹縣": "五峰鄉 Wufeng,北埔鄉 Beipu,寶山鄉 Baoshan,尖石鄉 Jianshi,峨眉鄉 Emei,新埔鎮 Xinpu,新豐鄉 Xinfeng,橫山鄉 Hengshan,湖口鄉 Hukou,竹北市 Zhubei,竹東鎮 Zhudong,芎林鄉 Qionglin,關西鎮 Guanxi",
    "桃園市": "中壢區 Zhongli,八德區 Bade,大園區 Dayuan,大溪區 Daxi,平鎮區 Pingzhen,復興區 Fuxing,新屋區 Xinwu,桃園區 Taoyuan,楊梅區 Yangmei,蘆竹區 Luzhu,觀音區 Guanyin,龍潭區 Longtan,龜山區 Guishan",
    "澎湖縣": "七美鄉 Qimei,望安鄉 Wang’an,湖西鄉 Huxi,白沙鄉 Baisha,西嶼鄉 Xiyu,馬公市 Magong",
    "花蓮縣": "光復鄉 Guangfu,卓溪鄉 Zhuoxi,吉安鄉 Ji’an,壽豐鄉 Shoufeng,富里鄉 Fuli,新城鄉 Xincheng,玉里鎮 Yuli,瑞穗鄉 Ruisui,秀林鄉 Xiulin,花蓮市 Hualien,萬榮鄉 Wanrong,豐濱鄉 Fengbin,鳳林鎮 Fenglin",
    "苗栗縣": "三灣鄉 Sanwan,三義鄉 Sanyi,公館鄉 Gongguan,卓蘭鎮 Zhuolan,南庄鄉 Nanzhuang,大湖鄉 Dahu,後龍鎮 Houlong,泰安鄉 Tai’an,獅潭鄉 Shitan,竹南鎮 Zhunan,苑裡鎮 Yuanli,苗栗市 Miaoli,西湖鄉 Xihu,通霄鎮 Tongxiao,造橋鄉 Zaoqiao,銅鑼鄉 Tongluo,頭份市 Toufen,頭屋鄉 Touwu",
    "連江縣": "北竿鄉 Beigan,南竿鄉 Nangan,東引鄉 Dongyin,莒光鄉 Juguang",
    "金門縣": "烈嶼鄉 Lieyu,烏坵鄉 Wuqiu,金城鎮 Jincheng,金寧鄉 Jinning,金沙鎮 Jinsha,金湖鎮 Jinhu",
    "雲林縣": "二崙鄉 Erlun,元長鄉 Yuanchang,北港鎮 Beigang,口湖鄉 Kouhu,古坑鄉 Gukeng,四湖鄉 Sihu,土庫鎮 Tuku,大埤鄉 Dapi,崙背鄉 Lunbei,斗六市 Douliu,斗南鎮 Dounan,東勢鄉 Dongshi,林內鄉 Linnei,水林鄉 Shuilin,台西鄉 Taixi,莿桐鄉 Citong,虎尾鎮 Huwei,褒忠鄉 Baozhong,西螺鎮 Xiluo,麥寮鄉 Mailiao",
    "高雄市": "三民區 Sanmin,仁武區 Renwu,內門區 Neimen,六龜區 Liugui,前金區 Qianjin,前鎮區 Qianzhen,大寮區 Daliao,大樹區 Dashu,大社區 Dashe,小港區 Xiaogang,岡山區 Gangshan,左營區 Zuoying,彌陀區 Mituo,新興區 Xinxing,旗山區 Qishan,旗津區 Qijin,杉林區 Shanlin,林園區 Linyuan,桃源區 Taoyuan,梓官區 Ziguan,楠梓區 Nanzi,橋頭區 Qiaotou,永安區 Yong’an,湖內區 Hunei,燕巢區 Yanchao,田寮區 Tianliao,甲仙區 Jiaxian,美濃區 Meinong,苓雅區 Lingya,茂林區 Maolin,茄萣區 Qieding,路竹區 Luzhu,那瑪夏區 Namaxia,阿蓮區 Alian,鳥松區 Niaosong,鳳山區 Fengshan,鹽埕區 Yancheng,鼓山區 Gushan",
}
SUFFIX = {"區": "District", "鄉": "Township", "鎮": "Township", "市": "City"}
norm = lambda s: s.replace("臺", "台")


def read_dbf(path: Path, fields: tuple[str, ...]):
    """Minimal dBASE reader (UTF-8 text fields)."""
    with open(path, "rb") as f:
        h = f.read(32); n = struct.unpack("<I", h[4:8])[0]; hlen, rlen = struct.unpack("<HH", h[8:12])
        cols, off = {}, 1
        for _ in range((hlen - 33) // 32):
            b = f.read(32); cols[b[:11].split(b"\0")[0].decode()] = (off, b[16]); off += b[16]
        f.seek(hlen)
        for _ in range(n):
            r = f.read(rlen)
            yield tuple(r[cols[k][0]:cols[k][0] + cols[k][1]].decode("utf-8", "replace").strip() for k in fields)


def main():
    towns = {f"{c}|{zh}": f"{en} {SUFFIX[zh[-1]]}" for c, s in TOWNS.items() for zh, en in (x.split(" ", 1) for x in s.split(","))}
    by_name, full = {}, {}
    for c, t, v, en in read_dbf(next(SHP_DIR.glob("*.dbf")), ("COUNTYNAME", "TOWNNAME", "VILLNAME", "VILLENG")):
        c, t, v = norm(c), norm(t), norm(v)
        if not v or not en:
            continue
        if f"{c}|{t}" not in towns:
            raise SystemExit(f"no English name for {c}{t}")
        en = en.replace("'", "’")
        by_name.setdefault(v, {}).setdefault(en, 0); by_name[v][en] += 1; full[f"{c}|{t}|{v}"] = en
    common = {v: max(d, key=d.get) for v, d in by_name.items()}      # most frequent romanisation of the name …
    odd = {k: en for k, en in full.items() if common[k.split("|")[2]] != en}   # … and the villages that differ from it
    OUT.write_text(json.dumps({"counties": COUNTY_EN, "towns": towns, "villages": common, "villages_by_place": odd}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(towns)} townships, {len(full)} villages ({len(common)} names, {len(odd)} exceptions), {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
