"""
Contexto Urbano ao Vivo — São Paulo
Consulta clima em tempo real (Open-Meteo Forecast) e notícias/alertas recentes
de trânsito, alagamentos, Metrô/CPTM e eventos em São Paulo (RSS público).
"""

from datetime import datetime
from email.utils import parsedate_to_datetime
import html
import re
import xml.etree.ElementTree as ET
import requests

SP_LAT = -23.5505
SP_LON = -46.6333

WMO_MAP = {
    0: "☀️ Céu limpo",
    1: "🌤️ Predomínio de sol",
    2: "⛅ Parcialmente nublado",
    3: "☁️ Nublado",
    45: "🌫️ Neblina",
    48: "🌫️ Nevoeiro",
    51: "🌦️ Garoa leve",
    53: "🌦️ Garoa moderada",
    55: "🌦️ Garoa intensa",
    61: "🌧️ Chuva leve",
    63: "🌧️ Chuva moderada",
    65: "🌧️ Chuva forte",
    80: "🌦️ Pancadas isoladas",
    81: "🌧️ Pancadas moderadas",
    82: "⛈️ Pancadas fortes",
    95: "⛈️ Tempestade",
    96: "⛈️ Tempestade com granizo",
    99: "⛈️ Tempestade severa",
}

URBANO_INCLUDE = (
    "trânsito", "transito", "alagamento", "alagado", "enchente", "chuva", "temporal",
    "defesa civil", "metrô", "metro", "cptm", "trem", "viamobilidade", "sptrans",
    "estação", "estacao", "ônibus", "onibus", "marginal", "radial leste", "23 de maio",
    "avenida paulista", "cet", "bloqueio", "interdição", "interdicao", "congestionamento",
    "acidente", "semáforo", "semaforo", "queda de árvore", "queda de arvore",
    "energia", "enel", "apagão", "apagao", "paralisação", "paralisacao", "greve",
    "corrida", "maratona", "virada", "parada", "carnaval", "show", "estádio", "allianz", "morumbi",
)

NOISE_EXCLUDE = (
    "ministro", "fazenda", "febraban", "bolsa", "ibovespa", "dólar", "dolar",
    "selic", "inflação", "inflacao", "eleição", "eleicao", "senado", "câmara",
    "investimento", "lucro", "balanço", "balanco", "cripto", "bitcoin",
    "onde assistir", "escalações", "escalacoes", "palpite", "pré-jogo", "pre-jogo",
    "narração", "narracao", "rodada", "brasileirão", "brasileirao", "2027",
)

REGIOES_KEYWORDS = {
    "01º D.P. SE": ("sé", "centro", "praça da sé", "república", "republica", "vale do anhangabaú", "luz"),
    "02º D.P. BOM RETIRO": ("bom retiro", "luz", "tiradentes", "armênia"),
    "03º D.P. CAMPOS ELISEOS": ("campos elíseos", "campos eliseos", "santa efigênia", "cracolândia"),
    "04º D.P. CONSOLAÇÃO": ("consolação", "consolacao", "paulista", "augusta", "higienópolis"),
    "05º D.P. ACLIMACAO": ("aclimação", "aclimacao", "liberdade", "vergueiro"),
    "07º D.P. LAPA": ("lapa", "barra funda", "água branca"),
    "08º D.P. BRAS": ("brás", "bras", "25 de março", "pari"),
    "09º D.P. - CARANDIRU": ("carandiru", "santana", "tietê", "tiete", "zona norte"),
    "11º D.P. SANTO AMARO": ("santo amaro", "socorro", "marginal pinheiros", "zona sul"),
    "12º D.P. PARI": ("pari", "canindé", "marginal tietê", "marginal tiete"),
    "13º D.P. CASA VERDE": ("casa verde", "limão", "marginal tietê"),
    "14º D.P. PINHEIROS": ("pinheiros", "faria lima", "rebolças", "rebouças", "marginal pinheiros", "vila madalena"),
    "15º D.P. DR. LUC. H BEIGUELMAN": ("itaim", "itaim bibi", "jk", "berrini", "faria lima"),
    "16º D.P. VILA CLEMENTINO": ("vila clementino", "ibirapuera", "moema"),
    "17º D.P. DOUTOR ALDO GALIANO": ("ipiranga", "sacomã", "ricardo jafet"),
    "23º D.P. PERDIZES": ("perdizes", "pompeia", "pompéia", "allianz", "barra funda", "sumaré"),
    "30º D.P. TATUAPE": ("tatuapé", "tatuape", "radial leste", "zona leste", "itaquera"),
    "34º D.P. MORUMBI": ("morumbi", "vila sônia", "giovanni gronchi", "estádio"),
    "36º D.P. VILA MARIANA": ("vila mariana", "ana rosa", "paraíso", "paraiso", "23 de maio"),
    "37º D.P. CAMPO LIMPO": ("campo limpo", "giovanni gronchi", "estrada do campo limpo"),
    "47º D.P. CAPAO REDONDO": ("capão redondo", "capao redondo", "m'boi mirim"),
    "77º D.P. SANTA CECILIA": ("santa cecília", "santa cecilia", "minhocão", "marechal", "pacaembu"),
    "78º D.P. JARDINS": ("jardins", "paulista", "oscar freire", "trianon", "9 de julho"),
    "92º D.P. PQ. SANTO ANTONIO": ("santo antônio", "m'boi", "guarapiranga"),
    "96º D.P. MONÇÕES": ("monções", "berrini", "brooklin", "marginal pinheiros"),
}


def buscar_clima_ao_vivo() -> dict:
    """Consulta clima atual e probabilidade de chuva nas próximas horas em São Paulo."""
    fallback = {
        "ok": False,
        "temp_c": 23.0,
        "precip_mm": 0.0,
        "prob_chuva_3h": 15,
        "vento_kmh": 8.0,
        "eh_dia": True,
        "descricao": "⛅ Clima offline (estimado)",
        "chovendo_agora": False,
        "alerta_chuva": False,
        "horario": datetime.now().strftime("%H:%M"),
    }
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": SP_LAT,
                "longitude": SP_LON,
                "current": "temperature_2m,precipitation,rain,weather_code,wind_speed_10m,is_day",
                "hourly": "precipitation_probability",
                "forecast_days": 1,
                "timezone": "America/Sao_Paulo",
            },
            timeout=6,
        )
        r.raise_for_status()
        payload = r.json()
        cur = payload.get("current", {})
        probs = payload.get("hourly", {}).get("precipitation_probability", [])
        hora_atual = datetime.now().hour
        prox_probs = probs[hora_atual : min(len(probs), hora_atual + 3)] if probs else [0]

        precip = float(cur.get("precipitation", 0.0) or 0.0)
        prob_3h = int(max(prox_probs)) if prox_probs else 0
        code = int(cur.get("weather_code", 2) or 2)
        return {
            "ok": True,
            "temp_c": round(float(cur.get("temperature_2m", 22.0)), 1),
            "precip_mm": round(precip, 2),
            "prob_chuva_3h": prob_3h,
            "vento_kmh": round(float(cur.get("wind_speed_10m", 5.0)), 1),
            "eh_dia": bool(cur.get("is_day", 1)),
            "descricao": WMO_MAP.get(code, "⛅ Tempo variável"),
            "chovendo_agora": precip >= 0.2 or code >= 51,
            "alerta_chuva": precip >= 2.0 or prob_3h >= 65,
            "horario": str(cur.get("time", ""))[-5:] or datetime.now().strftime("%H:%M"),
        }
    except Exception:
        return fallback


def _categorizar_noticia(titulo_low: str) -> tuple[str, float]:
    if any(k in titulo_low for k in ("alagamento", "alagado", "enchente", "temporal", "chuva forte")):
        return "🌊 Alagamento / Chuva", 0.14
    if any(k in titulo_low for k in ("metrô", "metro", "cptm", "trem", "ônibus", "onibus", "paralisação", "greve")):
        return "🚇 Metrô / CPTM", 0.12
    if any(k in titulo_low for k in ("show", "jogo", "estádio", "allianz", "morumbi", "corrida", "maratona", "evento", "festival", "carnaval", "virada")):
        return "🎉 Evento / Fluxo", 0.15
    return "🚧 Trânsito / Via", 0.08


def _detectar_regioes(titulo_low: str) -> list[str]:
    encontradas = []
    for dp, kws in REGIOES_KEYWORDS.items():
        if any(re.search(rf"(?<![\w-]){re.escape(k)}(?![\w-])", titulo_low) for k in kws):
            encontradas.append(dp)
    return encontradas


def _formatar_data_rss(pub_str: str) -> str:
    if not pub_str:
        return "Recente"
    try:
        dt = parsedate_to_datetime(pub_str)
        return dt.strftime("%d/%m %H:%M")
    except Exception:
        return pub_str[:16]


def buscar_alertas_urbanos_sp(limite: int = 10) -> list[dict]:
    """Busca manchetes recentes (até 2 dias) de trânsito, alagamentos, transporte e eventos em SP."""
    queries = [
        '(CET OR "Marginal Pinheiros" OR "Marginal Tietê" OR "Radial Leste" OR alagamento OR enchente OR congestionamento) "São Paulo" when:2d',
        '(ViaMobilidade OR Metrô OR CPTM OR SPTrans OR paralisação OR enel OR "queda de árvore") "São Paulo" when:2d',
        '(chuva OR temporal OR "Defesa Civil" OR "Avenida Paulista" OR bloqueio OR interdição) "São Paulo" when:2d',
    ]
    itens = []
    vistos = set()

    for q in queries:
        try:
            r = requests.get(
                "https://news.google.com/rss/search",
                params={"q": q, "hl": "pt-BR", "gl": "BR", "ceid": "BR:pt-419"},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=7,
            )
            if not r.ok:
                continue
            root = ET.fromstring(r.content)
            for item in root.findall(".//item"):
                raw_title = html.unescape(item.findtext("title") or "").strip()
                if not raw_title:
                    continue
                if " - " in raw_title:
                    titulo, fonte = raw_title.rsplit(" - ", 1)
                else:
                    titulo, fonte = raw_title, "Notícias SP"

                low = titulo.lower()
                if any(bad in low for bad in NOISE_EXCLUDE):
                    continue
                if not any(good in low for good in URBANO_INCLUDE):
                    continue

                chave = re.sub(r"\W+", "", low)[:60]
                if chave in vistos:
                    continue
                vistos.add(chave)

                cat, impacto = _categorizar_noticia(low)
                regioes = _detectar_regioes(low)
                itens.append({
                    "titulo": titulo,
                    "fonte": fonte.strip(),
                    "categoria": cat,
                    "impacto_risco": impacto,
                    "regioes": regioes,
                    "publicado": _formatar_data_rss(item.findtext("pubDate") or ""),
                    "link": (item.findtext("link") or "").strip(),
                })
        except Exception:
            continue

    # Prioriza alertas com região específica identificada
    itens.sort(key=lambda x: (len(x["regioes"]) > 0, x["impacto_risco"]), reverse=True)
    return itens[:limite]
