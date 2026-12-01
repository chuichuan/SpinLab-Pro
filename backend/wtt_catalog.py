"""Curated and live-searchable WTT YouTube match catalog for SpinLab Pro v2."""

from __future__ import annotations

import json
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple


CURATED_WTT_MATCHES: List[Dict[str, Any]] = [
    {
        "id": "DHxcmcGrpn8",
        "title": "Wang Chuqin vs Lin Yun-Ju | MS Final | #WTTSingapore2026",
        "title_zh": "王楚欽 vs 林昀儒｜男單決賽｜WTT 新加坡大滿貫 2026",
        "player_a": "Wang Chuqin",
        "player_a_zh": "王楚欽",
        "player_b": "Lin Yun-Ju",
        "player_b_zh": "林昀儒",
        "tournament": "WTT Singapore Smash 2026",
        "round": "MS Final",
        "category": "MS",
        "format": "highlights",
        "taiwan_player": True,
        "duration": 366,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["新加坡大滿貫", "左手對決", "男單決賽"],
    },
    {
        "id": "_2SJv3bAIhM",
        "title": "Hugo Calderano vs Lin Yun-Ju | MS SF | #ChinaSmash 2026",
        "title_zh": "卡爾德拉諾 vs 林昀儒｜男單準決賽｜WTT 中國大滿貫 2026",
        "player_a": "Hugo Calderano",
        "player_a_zh": "卡爾德拉諾",
        "player_b": "Lin Yun-Ju",
        "player_b_zh": "林昀儒",
        "tournament": "WTT China Smash 2026",
        "round": "MS SF",
        "category": "MS",
        "format": "highlights",
        "taiwan_player": True,
        "duration": 1182,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["中國大滿貫", "四強戰", "反手擰拉"],
    },
    {
        "id": "Y3V9ZF7XUWc",
        "title": "FULL MATCH | Lin Yun-Ju vs Tomokazu Harimoto | MS SF",
        "title_zh": "林昀儒 vs 張本智和｜完整比賽｜WTT 男單準決賽",
        "player_a": "Lin Yun-Ju",
        "player_a_zh": "林昀儒",
        "player_b": "Tomokazu Harimoto",
        "player_b_zh": "張本智和",
        "tournament": "WTT Champions 2026",
        "round": "MS SF",
        "category": "MS",
        "format": "full",
        "taiwan_player": True,
        "duration": 2400,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["完整比賽", "台日對決", "近台快節奏"],
    },
    {
        "id": "91aG0Vsgvsw",
        "title": "Jang Woojin vs Lin Yun-Ju | MS Final | WTT Champions Doha 2026",
        "title_zh": "張禹珍 vs 林昀儒｜男單冠軍戰｜WTT 杜哈冠軍賽 2026",
        "player_a": "Jang Woojin",
        "player_a_zh": "張禹珍",
        "player_b": "Lin Yun-Ju",
        "player_b_zh": "林昀儒",
        "tournament": "WTT Champions Doha 2026",
        "round": "MS Final",
        "category": "MS",
        "format": "highlights",
        "taiwan_player": True,
        "duration": 620,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["杜哈冠軍賽", "林昀儒奪冠", "正反手銜接"],
    },
    {
        "id": "FMj1GrbSaSo",
        "title": "FULL MATCH | Lin Shidong vs Kao Cheng-Jui | MS R32",
        "title_zh": "林詩棟 vs 高承睿｜完整比賽｜WTT 男單 32 強",
        "player_a": "Lin Shidong",
        "player_a_zh": "林詩棟",
        "player_b": "Kao Cheng-Jui",
        "player_b_zh": "高承睿",
        "tournament": "WTT Champions",
        "round": "MS R32",
        "category": "MS",
        "format": "full",
        "taiwan_player": True,
        "duration": 1820,
        "channel": "World Table Tennis",
        "year": 2025,
        "tags": ["完整比賽", "台灣新星", "反手相持"],
    },
    {
        "id": "exT9y8TJvsQ",
        "title": "Kuo Guan-Hong vs Sora Matsushima | MS R16 | #ChinaSmash 2026",
        "title_zh": "郭冠宏 vs 松島輝空｜男單 16 強｜WTT 中國大滿貫 2026",
        "player_a": "Kuo Guan-Hong",
        "player_a_zh": "郭冠宏",
        "player_b": "Sora Matsushima",
        "player_b_zh": "松島輝空",
        "tournament": "WTT China Smash 2026",
        "round": "MS R16",
        "category": "MS",
        "format": "highlights",
        "taiwan_player": True,
        "duration": 540,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["中國大滿貫", "新生代左手對決", "台灣小將"],
    },
    {
        "id": "TaIArVDocEY",
        "title": "Felix Lebrun vs Tomokazu Harimoto | MS Final | #EuropeSmash 2026",
        "title_zh": "費利克斯・勒布倫 vs 張本智和｜男單決賽｜WTT 歐洲大滿貫 2026",
        "player_a": "Felix Lebrun",
        "player_a_zh": "F. 勒布倫",
        "player_b": "Tomokazu Harimoto",
        "player_b_zh": "張本智和",
        "tournament": "WTT Europe Smash 2026",
        "round": "MS Final",
        "category": "MS",
        "format": "highlights",
        "taiwan_player": False,
        "duration": 585,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["直拍橫打", "歐洲大滿貫", "超快節奏"],
    },
    {
        "id": "Oc6EUZ2aYQ4",
        "title": "FULL MATCH | Felix Lebrun vs Tomokazu Harimoto | MS Final | #EuropeSmash 2026",
        "title_zh": "費利克斯・勒布倫 vs 張本智和｜完整決賽｜WTT 歐洲大滿貫 2026",
        "player_a": "Felix Lebrun",
        "player_a_zh": "F. 勒布倫",
        "player_b": "Tomokazu Harimoto",
        "player_b_zh": "張本智和",
        "tournament": "WTT Europe Smash 2026",
        "round": "MS Final",
        "category": "MS",
        "format": "full",
        "taiwan_player": False,
        "duration": 2651,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["完整比賽", "直拍橫打", "七局大戰"],
    },
    {
        "id": "C6S6NmEqdAU",
        "title": "Felix Lebrun vs Hugo Calderano | MS QF | #ChinaSmash 2026",
        "title_zh": "費利克斯・勒布倫 vs 卡爾德拉諾｜男單八強｜WTT 中國大滿貫 2026",
        "player_a": "Felix Lebrun",
        "player_a_zh": "F. 勒布倫",
        "player_b": "Hugo Calderano",
        "player_b_zh": "卡爾德拉諾",
        "tournament": "WTT China Smash 2026",
        "round": "MS QF",
        "category": "MS",
        "format": "highlights",
        "taiwan_player": False,
        "duration": 640,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["中遠台爆衝", "中國大滿貫", "經典對決"],
    },
    {
        "id": "HKqOZk0J4mM",
        "title": "FULL MATCH | Truls Moregard vs Wen Ruibo | MS R16 | #ChinaSmash 2026",
        "title_zh": "莫雷加德 vs 溫瑞博｜完整比賽｜WTT 中國大滿貫 2026",
        "player_a": "Truls Moregard",
        "player_a_zh": "莫雷加德",
        "player_b": "Wen Ruibo",
        "player_b_zh": "溫瑞博",
        "tournament": "WTT China Smash 2026",
        "round": "MS R16",
        "category": "MS",
        "format": "full",
        "taiwan_player": False,
        "duration": 2150,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["六角拍", "變化球路", "完整比賽"],
    },
    {
        "id": "Rn8we_eB2pM",
        "title": "FULL MATCH | Lin Shidong vs An Jaehyun | MS R16 | #WTTMontpellier 2026",
        "title_zh": "林詩棟 vs 安宰賢｜完整比賽｜WTT 蒙佩利爾冠軍賽 2026",
        "player_a": "Lin Shidong",
        "player_a_zh": "林詩棟",
        "player_b": "An Jaehyun",
        "player_b_zh": "安宰賢",
        "tournament": "WTT Champions Montpellier 2026",
        "round": "MS R16",
        "category": "MS",
        "format": "full",
        "taiwan_player": False,
        "duration": 1950,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["26板超級相持", "完整比賽", "中韓對決"],
    },
    {
        "id": "fLskuxQBTOg",
        "title": "FULL MATCH | FAN Zhendong vs MA Long | MS Final | #SingaporeSmash 2023",
        "title_zh": "樊振東 vs 馬龍｜完整經典決賽｜WTT 新加坡大滿貫",
        "player_a": "Fan Zhendong",
        "player_a_zh": "樊振東",
        "player_b": "Ma Long",
        "player_b_zh": "馬龍",
        "tournament": "WTT Singapore Smash",
        "round": "MS Final",
        "category": "MS",
        "format": "full",
        "taiwan_player": False,
        "duration": 3180,
        "channel": "World Table Tennis",
        "year": 2023,
        "tags": ["龍胖大戰", "教科書級三段", "完整比賽"],
    },
    {
        "id": "vYsJLPTEIaI",
        "title": "FULL MATCH | Sun Yingsha vs Wang Manyu | WS Final | #WTTSingapore2026",
        "title_zh": "孫穎莎 vs 王曼昱｜女單決賽完整版｜WTT 新加坡大滿貫 2026",
        "player_a": "Sun Yingsha",
        "player_a_zh": "孫穎莎",
        "player_b": "Wang Manyu",
        "player_b_zh": "王曼昱",
        "tournament": "WTT Singapore Smash 2026",
        "round": "WS Final",
        "category": "WS",
        "format": "full",
        "taiwan_player": False,
        "duration": 3300,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["女單巔峰", "新加坡大滿貫", "完整比賽"],
    },
    {
        "id": "ocuM0tGooog",
        "title": "Wang Manyu vs Miwa Harimoto | WS SF | #ChinaSmash 2026",
        "title_zh": "王曼昱 vs 張本美和｜女單準決賽｜WTT 中國大滿貫 2026",
        "player_a": "Wang Manyu",
        "player_a_zh": "王曼昱",
        "player_b": "Miwa Harimoto",
        "player_b_zh": "張本美和",
        "tournament": "WTT China Smash 2026",
        "round": "WS SF",
        "category": "WS",
        "format": "highlights",
        "taiwan_player": False,
        "duration": 680,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["中日焦點戰", "反手相持", "中國大滿貫"],
    },
    {
        "id": "PCJq94AFsK8",
        "title": "Miwa Harimoto vs Chen Yi | WS Final | #WTTMacao 2026",
        "title_zh": "張本美和 vs 陳熠｜女單決賽｜WTT 澳門冠軍賽 2026",
        "player_a": "Miwa Harimoto",
        "player_a_zh": "張本美和",
        "player_b": "Chen Yi",
        "player_b_zh": "陳熠",
        "tournament": "WTT Champions Macao 2026",
        "round": "WS Final",
        "category": "WS",
        "format": "highlights",
        "taiwan_player": False,
        "duration": 610,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["澳門冠軍賽", "女單決賽", "近台快攻"],
    },
    {
        "id": "8tgINEorSfI",
        "title": "Chen Xingtong vs Miwa Harimoto | WS QF | #WTTFrankfurt 2026",
        "title_zh": "陳幸同 vs 張本美和｜女單八強｜WTT 法蘭克福冠軍賽 2026",
        "player_a": "Chen Xingtong",
        "player_a_zh": "陳幸同",
        "player_b": "Miwa Harimoto",
        "player_b_zh": "張本美和",
        "tournament": "WTT Champions Frankfurt 2026",
        "round": "WS QF",
        "category": "WS",
        "format": "highlights",
        "taiwan_player": False,
        "duration": 590,
        "channel": "World Table Tennis",
        "year": 2026,
        "tags": ["法蘭克福", "相持大戰", "旋轉變化"],
    },
]


def enrich_match_item(item: Dict[str, Any]) -> Dict[str, Any]:
    vid = item["id"]
    out = dict(item)
    out["url"] = f"https://www.youtube.com/watch?v={vid}"
    out["thumbnail"] = f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
    return out


def get_curated_matches(
    category: str = "all",
    format_filter: str = "all",
    taiwan_only: bool = False,
    query: str = "",
) -> List[Dict[str, Any]]:
    q = query.strip().lower()
    results = []
    for m in CURATED_WTT_MATCHES:
        if category != "all" and m["category"] != category:
            continue
        if format_filter != "all" and m["format"] != format_filter:
            continue
        if taiwan_only and not m.get("taiwan_player"):
            continue
        if q:
            hay = " ".join(
                [
                    m["title"],
                    m["title_zh"],
                    m["player_a"],
                    m["player_a_zh"],
                    m["player_b"],
                    m["player_b_zh"],
                    m["tournament"],
                    " ".join(m.get("tags", [])),
                ]
            ).lower()
            if q not in hay:
                continue
        results.append(enrich_match_item(m))
    return results


def parse_players_from_title(title: str) -> Tuple[str, str, str, str]:
    """Extract (player_a, player_b, tournament, round_label) from WTT / table tennis titles."""
    cleaned = re.sub(r"^(FULL\s*MATCH|HIGHLIGHTS|EXTENDED\s*HIGHLIGHTS)\s*[\|\-:]\s*", "", title, flags=re.I)
    cleaned = re.sub(r"^【[^】]+】\s*", "", cleaned)

    parts = [p.strip() for p in re.split(r"[\|｜]", cleaned) if p.strip()]
    match_part = parts[0] if parts else cleaned
    round_label = ""
    tournament = "WTT Table Tennis"

    for p in parts[1:]:
        if re.search(r"\b(Final|SF|QF|R16|R32|R64|MS|WS|MD|WD|XD|決賽|準決賽|八強|16強|32強)\b", p, re.I):
            round_label = (round_label + " " + p).strip()
        elif re.search(r"(WTT|Smash|Champions|Contender|Finals|Worlds|Cup|大滿貫|冠軍賽|挑戰賽)", p, re.I):
            tournament = p.lstrip("#").strip()

    vs_match = re.split(r"\s+(?:vs\.?|v\.?)\s+", match_part, maxsplit=1, flags=re.I)
    if len(vs_match) == 2:
        pa = re.sub(r"\([A-Z]{3}\)", "", vs_match[0]).strip(" -–—:")
        pb = re.sub(r"\([A-Z]{3}\)", "", vs_match[1]).strip(" -–—:")
        pa = pa[:32] if pa else "Player A"
        pb = pb[:32] if pb else "Player B"
        return pa, pb, tournament, round_label or "Match"

    return "Player A", "Player B", tournament, round_label or "Match"


def find_curated_by_id(video_id: str) -> Optional[Dict[str, Any]]:
    for m in CURATED_WTT_MATCHES:
        if m["id"] == video_id:
            return enrich_match_item(m)
    return None


def search_wtt_youtube(query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Search YouTube live via Python yt_dlp API (works inside frozen Windows EXE)."""
    import yt_dlp

    q = query.strip()
    if not q:
        return get_curated_matches()
    search_term = q if any(k in q.lower() for k in ["wtt", "table tennis", "桌球", "乒乓"]) else f"{q} WTT table tennis"
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"ytsearch{min(max(limit, 3), 15)}:{search_term}", download=False)
    entries = (info or {}).get("entries") or []

    items: List[Dict[str, Any]] = []
    for d in entries:
        if not isinstance(d, dict):
            continue
        vid = d.get("id")
        title = d.get("title") or "Untitled WTT Match"
        if not vid:
            continue
        pa, pb, tourn, rnd = parse_players_from_title(title)
        dur = int(d.get("duration") or 0)
        is_full = "full match" in title.lower() or dur >= 1200
        cat = "WS" if re.search(r"\bWS\b|women|女單", title, re.I) else "MS"
        items.append(
            {
                "id": vid,
                "title": title,
                "title_zh": title,
                "player_a": pa,
                "player_a_zh": pa,
                "player_b": pb,
                "player_b_zh": pb,
                "tournament": tourn,
                "round": rnd,
                "category": cat,
                "format": "full" if is_full else "highlights",
                "taiwan_player": any(
                    tw in title.lower()
                    for tw in ["lin yun", "kao cheng", "kuo guan", "cheng i-ching", "林昀儒", "高承睿", "郭冠宏", "鄭怡靜"]
                ),
                "duration": dur,
                "channel": d.get("channel") or d.get("uploader") or "YouTube",
                "url": f"https://www.youtube.com/watch?v={vid}",
                "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                "tags": [d.get("channel") or "YouTube", "即時搜尋"],
            }
        )
    return items
