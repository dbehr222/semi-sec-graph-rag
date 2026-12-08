"""Place-name normalization done in code: cities, states and constituent countries -> country.

The graph needs one node per country. Asking the model to do this in the prompt works most of the
time; this module makes it deterministic. It is applied after extraction (and after the result is
cached), only to GEOGRAPHY entities and to relationship targets whose target_type is GEOGRAPHY.

Rules, in order:
  1. a known country alias maps to its canonical country   (England, Scotland, U.S., Korea ...)
  2. a broad region passes through unchanged                (Asia, Europe, EMEA ...)
  3. a US state (name, or 2-letter code after a comma)     -> United States
  4. a known city                                            -> its country
  5. 'X, Y' strings are resolved from the last component back (Hsinchu, Taiwan / Boise, ID)
  6. anything unknown is returned unchanged (never guess)

Choices worth knowing: Hong Kong and Macau map to China (filings write 'China (including Hong Kong)');
Taiwan stays Taiwan; a bare 'Georgia' is treated as the US state; a bare 'San Jose' as California.
"""
from __future__ import annotations

import re

COUNTRIES = {c.lower(): c for c in [
    "United States", "United Kingdom", "China", "Taiwan", "South Korea", "Japan", "Singapore", "Malaysia", "Philippines",
    "Thailand", "Vietnam", "Indonesia", "India", "Israel", "Germany", "Netherlands", "France", "Italy", "Ireland",
    "Slovakia", "Czech Republic", "Austria", "Switzerland", "Sweden", "Norway", "Finland", "Denmark", "Spain",
    "Belgium", "Poland", "Romania", "Hungary", "Russia", "Ukraine", "Turkey", "Canada", "Mexico", "Brazil", "Argentina",
    "Costa Rica", "Chile", "Australia", "New Zealand", "United Arab Emirates", "Saudi Arabia", "Egypt", "South Africa",
    "Portugal", "Greece", "Luxembourg", "Bulgaria", "Croatia", "Serbia", "Malta", "Iceland", "Pakistan", "Bangladesh",
    "Sri Lanka", "Cambodia", "Laos", "Myanmar", "Kazakhstan", "Colombia", "Peru", "Puerto Rico", "Jordan",
]}

COUNTRY_ALIASES = {
    "usa": "United States", "u.s.": "United States", "u.s.a.": "United States", "us": "United States",
    "united states of america": "United States", "america": "United States", "the united states": "United States",
    "uk": "United Kingdom", "u.k.": "United Kingdom", "england": "United Kingdom", "scotland": "United Kingdom",
    "wales": "United Kingdom", "northern ireland": "United Kingdom", "great britain": "United Kingdom",
    "britain": "United Kingdom", "the united kingdom": "United Kingdom",
    "korea": "South Korea", "republic of korea": "South Korea", "korea, republic of": "South Korea", "rok": "South Korea",
    "prc": "China", "p.r.c.": "China", "mainland china": "China", "people's republic of china": "China",
    "hong kong": "China", "hong kong sar": "China", "macau": "China", "macao": "China",
    "republic of china": "Taiwan", "roc": "Taiwan",
    "the netherlands": "Netherlands", "holland": "Netherlands", "czechia": "Czech Republic", "uae": "United Arab Emirates",
    "russian federation": "Russia", "turkiye": "Turkey", "türkiye": "Turkey", "viet nam": "Vietnam",
}

REGIONS = {r.lower(): r for r in [
    "Asia", "Europe", "Asia Pacific", "EMEA", "Americas", "North America", "South America", "Latin America",
    "Middle East", "Africa", "APAC", "Southeast Asia", "East Asia", "Western Europe", "Eastern Europe",
]}
REGIONS.update({"asia-pacific": "Asia Pacific", "south asia pacific": "Asia Pacific", "the americas": "Americas"})

REGION_NAMES = {v.lower() for v in REGIONS.values()} | set(REGIONS)   # 'asia', 'europe', 'north america', 'emea' ...

US_STATES = {s.lower() for s in [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware", "Florida", "Georgia",
    "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland",
    "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
    "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
    "West Virginia", "Wisconsin", "Wyoming", "District of Columbia", "Washington, D.C.", "Washington DC"]}
US_STATE_CODES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK "
                     "OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split())

_CITIES_BY_COUNTRY = {
    "United States": "santa clara,san jose,sunnyvale,milpitas,fremont,san francisco,palo alto,mountain view,cupertino,austin,plano,dallas,"
                     "houston,boise,nampa,chandler,phoenix,tempe,hillsboro,portland,folsom,san diego,irvine,carlsbad,los angeles,boston,"
                     "burlington,tewksbury,san antonio,manassas,lehi,salt lake city,south portland,rochester,durham,raleigh,redmond,"
                     "seattle,atlanta,colorado springs,minneapolis,bloomington,malta new york,new york city,chicago,denver,newark,"
                     "essex junction,east fishkill,hopewell junction,fishkill,albany,syracuse,westborough,andover,marlborough,nashua,"
                     "lowell,san jose california,scottsdale,tucson,sacramento,oakland,pleasanton,livermore,santa barbara,goleta",
    "China": "shanghai,beijing,shenzhen,wuxi,chengdu,tianjin,suzhou,xiamen,wuhan,qingdao,guangzhou,yangzhou,nanjing,hangzhou,"
             "xi'an,xian,dalian,chongqing,zhuhai,dongguan,hefei,shenyang,jinan,changsha,ningbo,fuzhou,kunshan,shaoxing,hefei,dongguan",
    "Taiwan": "hsinchu,taipei,new taipei city,new taipei,tainan,taichung,kaohsiung,taoyuan,zhubei,hsinchu science park,zhongli,"
              "hsinchu city,chongli,miaoli,changhua,tao yuan",
    "South Korea": "seoul,hwaseong,icheon,cheongju,suwon,pyeongtaek,seongnam,seongnam-si,yongin,incheon,busan,gyeonggi,daejeon,giheung,"
                   "gumi,ansan,bucheon,anyang,pangyo",
    "Japan": "tokyo,osaka,hiroshima,higashihiroshima,yokohama,nagoya,kyoto,fukuoka,kumamoto,yokkaichi,sendai,kawasaki,kobe,"
             "atsugi,tsukuba,kitakyushu,nagano,niigata",
    "Malaysia": "penang,kuala lumpur,johor,johor bahru,kulim,melaka,malacca,ipoh,selangor,bayan lepas,batu kawan,petaling jaya,"
                "cyberjaya,shah alam,seremban",
    "Philippines": "manila,cebu,laguna,cavite,baguio,calamba,makati,cabuyao,batangas,clark,taguig",
    "Thailand": "bangkok,ayutthaya,chonburi,chiang mai,rayong,lamphun",
    "Vietnam": "hanoi,ho chi minh city,saigon,da nang,haiphong,hai phong,bac ninh",
    "Indonesia": "batam,jakarta,bandung,surabaya",
    "India": "bangalore,bengaluru,hyderabad,chennai,pune,noida,mumbai,new delhi,delhi,gurgaon,gurugram,ahmedabad,kolkata,"
             "ahmadabad,thiruvananthapuram,kochi,coimbatore",
    "Israel": "tel aviv,haifa,yokneam,jerusalem,kiryat gat,migdal haemek,herzliya,ra'anana,raanana,petah tikva,rehovot,"
              "netanya,kfar saba,caesarea,hod hasharon,rosh haayin",
    "Germany": "munich,dresden,frankfurt,hamburg,nuremberg,regensburg,berlin,stuttgart,neuhaus am rennweg,neubiberg,duisburg,"
               "aachen,cologne,dusseldorf,düsseldorf,erfurt,hanover,karlsruhe,freiburg,ulm,ingolstadt",
    "Netherlands": "eindhoven,nijmegen,amsterdam,veldhoven,rotterdam,den haag,the hague,delft,utrecht,enschede",
    "France": "paris,crolles,grenoble,rousset,sophia antipolis,toulouse,tours,lyon,marseille,nice,rennes,bordeaux,montpellier",
    "Italy": "milan,agrate brianza,agrate,catania,rome,turin,bologna,naples,genoa,padua,pavia",
    "United Kingdom": "london,oldham,greenock,newport,bristol,cambridge,edinburgh,manchester,belfast,glasgow,cardiff,reading,"
                      "swindon,oxford,bath,aberdeen,livingston,haverhill,warrington",
    "Ireland": "dublin,cork,leixlip,limerick,galway,shannon",
    "Slovakia": "bratislava,kosice,nitra,zilina",
    "Czech Republic": "prague,brno,roznov,rožnov,ostrava,pilsen",
    "Austria": "villach,graz,vienna,linz,salzburg,innsbruck,klagenfurt",
    "Switzerland": "zurich,geneva,lausanne,basel,bern,lugano,zug",
    "Sweden": "stockholm,gothenburg,malmo,uppsala,lund,kista",
    "Norway": "oslo,trondheim,bergen",
    "Finland": "helsinki,oulu,espoo,tampere,turku",
    "Denmark": "copenhagen,aarhus,odense",
    "Spain": "madrid,barcelona,valencia,seville,malaga",
    "Belgium": "brussels,leuven,antwerp,ghent",
    "Poland": "warsaw,krakow,gdansk,wroclaw,poznan",
    "Romania": "bucharest,iasi,cluj-napoca,cluj,timisoara",
    "Hungary": "budapest,debrecen,szeged",
    "Canada": "toronto,ottawa,vancouver,montreal,kanata,markham,waterloo,calgary,burnaby,mississauga,quebec city,edmonton",
    "Mexico": "guadalajara,tijuana,mexico city,monterrey,chihuahua,queretaro,juarez,ciudad juarez",
    "Brazil": "sao paulo,são paulo,campinas,rio de janeiro,manaus",
    "Australia": "sydney,melbourne,brisbane,perth,adelaide,canberra",
    "New Zealand": "auckland,wellington,christchurch",
    "United Arab Emirates": "dubai,abu dhabi",
    "Russia": "moscow,saint petersburg,st. petersburg,novosibirsk",
    "Turkey": "istanbul,ankara,izmir",
}
CITIES = {city.strip().lower(): country for country, cities in _CITIES_BY_COUNTRY.items() for city in cities.split(",") if city.strip()}
for _drop in ("malta new york", "san jose california"):   # helper spellings are not real keys
    CITIES.pop(_drop, None)
CITIES.update({"san jose": "United States", "malta, new york": "United States"})


def _key(s: str) -> str:
    s = re.sub(r"\([^)]*\)", " ", s)                         # 'China (including Hong Kong)' -> 'China'
    s = s.replace("’", "'").replace("–", "-")
    s = re.sub(r"^(the|in|across)\s+", "", s.strip(), flags=re.I)
    return re.sub(r"\s+", " ", s).strip().lower() if s.strip() else ""


def _lookup(key: str) -> str | None:
    for k in dict.fromkeys([key, key.rstrip("."), key.replace(".", "")]):   # 'u.k.' / 'u.k' / 'uk'
        if k in COUNTRY_ALIASES:
            return COUNTRY_ALIASES[k]
        if k in COUNTRIES:
            return COUNTRIES[k]
        if k in REGIONS:
            return REGIONS[k]
        if k in US_STATES:
            return "United States"
        if k in CITIES:
            return CITIES[k]
    return None


def normalize_place(name: str) -> str:
    """Country (or broad region) for a place name; the input unchanged when it can't be resolved."""
    if not name or not name.strip():
        return name
    key = _key(name)
    hit = _lookup(key)
    if hit:
        return hit
    parts = [p.strip() for p in re.split(r",|\band\b", re.sub(r"\([^)]*\)", " ", name)) if p.strip()]
    if len(parts) > 1:
        # 'City, State' / 'City, Country': trust the last component that resolves, working backwards
        for part in reversed(parts):
            if part.upper().strip(".") in US_STATE_CODES and len(part.strip(".")) == 2:
                return "United States"
            hit = _lookup(_key(part))
            if hit:
                return hit
    return name


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def normalize_dicts(entities: list[dict], relationships: list[dict],
                    drop_regions: bool = False) -> tuple[list[dict], list[dict], list[dict]]:
    """Normalize GEOGRAPHY entities and edge targets; merge entities and OPERATES_IN edges that collapse.

    Returns (entities, relationships, log). `log` lists every rename as {"from": ..., "to": ...}.
    Edges are merged only when source, rel_type, target and activity are all equal (the graph edge key);
    the higher-confidence edge, with its own evidence quote, is kept.
    With drop_regions=True (countries-only labeling rule), OPERATES_IN edges to a region such as Asia or
    North America, and the region's GEOGRAPHY entity, are removed and logged as {"dropped": name}.
    """
    log: list[dict] = []
    out_entities, seen = [], {}
    for e in entities:
        e = dict(e)
        if e.get("type") == "GEOGRAPHY":
            old = e["canonical_name"]
            new = normalize_place(old)
            if new != old:
                log.append({"from": old, "to": new})
                e["mentioned_as"] = list(dict.fromkeys([*(e.get("mentioned_as") or []), old]))
                e["canonical_name"] = new
            if drop_regions and _squash(e["canonical_name"]) in REGION_NAMES:
                log.append({"dropped": e["canonical_name"]})
                continue
            key = ("GEOGRAPHY", _squash(e["canonical_name"]))
            if key in seen:
                seen[key]["mentioned_as"] = list(dict.fromkeys([*(seen[key].get("mentioned_as") or []), *(e.get("mentioned_as") or [])]))
                continue
            seen[key] = e
        out_entities.append(e)

    out_rels, kept = [], {}
    for r in relationships:
        r = dict(r)
        if r.get("target_type") == "GEOGRAPHY":
            old = r["target"]
            new = normalize_place(old)
            if new != old:
                log.append({"from": old, "to": new})
                r["target"] = new
        if drop_regions and r.get("rel_type") == "OPERATES_IN" and r.get("target_type") == "GEOGRAPHY" \
                and _squash(r["target"]) in REGION_NAMES:
            log.append({"dropped": r["target"]})
            continue
        if r.get("rel_type") == "OPERATES_IN":
            key = (_squash(r["source"]), r["rel_type"], _squash(r["target"]), r.get("activity"))
            if key in kept:
                i = kept[key]
                if (r.get("confidence") or 0) > (out_rels[i].get("confidence") or 0):
                    out_rels[i] = r
                continue
            kept[key] = len(out_rels)
        out_rels.append(r)
    return out_entities, out_rels, log


def normalize_extraction(extraction, drop_regions: bool = False):
    """LLMExtraction -> (LLMExtraction with normalized geography, log). Falls back to the input on any error."""
    from extract.ontology import LLMExtraction

    dump = extraction.model_dump(mode="json")
    ents, rels, log = normalize_dicts(dump["entities"], dump["relationships"], drop_regions)
    try:
        return LLMExtraction.model_validate({"entities": ents, "relationships": rels}), log
    except Exception:  # never lose a result to a normalization problem
        return extraction, [{"error": "normalization skipped: result failed validation"}]
