# web_search.py
"""Live DuckDuckGo search and parallel page extraction for Marceline."""

from concurrent.futures import ThreadPoolExecutor
import re
from typing import Dict, List, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from lxml import etree, html as lxml_html
import requests

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
REQUEST_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _unwrap_ddg_url(raw_url: str) -> str:
    if not raw_url:
        return ""
    if raw_url.startswith("//"):
        raw_url = "https:" + raw_url
    parsed = urlparse(raw_url)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        uddg = parse_qs(parsed.query).get("uddg")
        if uddg:
            return unquote(uddg[0])
    return raw_url


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _parse_ddg_html(html_text: str, max_results: int) -> List[Dict[str, str]]:
    doc = lxml_html.fromstring(html_text)
    results: List[Dict[str, str]] = []
    containers = doc.xpath("//div[contains(@class, 'result') and not(contains(@class, 'result--ad'))]")
    for node in containers:
        links = node.xpath(".//a[contains(@class, 'result__a')]")
        if not links:
            continue
        link_el = links[0]
        title = _clean_ws(link_el.text_content())
        url = _unwrap_ddg_url(link_el.get("href", ""))
        if not title or not url.startswith("http"):
            continue
        snip_els = node.xpath(".//*[contains(@class, 'result__snippet')]")
        snippet = _clean_ws(snip_els[0].text_content()) if snip_els else ""
        domain = urlparse(url).netloc.removeprefix("www.")
        results.append({
            "title": title,
            "url": url,
            "domain": domain,
            "snippet": snippet,
        })
        if len(results) >= max_results:
            break
    return results


def _parse_ddg_lite(html_text: str, max_results: int) -> List[Dict[str, str]]:
    doc = lxml_html.fromstring(html_text)
    results: List[Dict[str, str]] = []
    links = doc.xpath("//a[contains(@class, 'result-link')]")
    for link_el in links:
        title = _clean_ws(link_el.text_content())
        url = _unwrap_ddg_url(link_el.get("href", ""))
        if not title or not url.startswith("http"):
            continue
        snippet = ""
        row = link_el.xpath("./ancestor::tr[1]/following-sibling::tr[1]//td[contains(@class, 'result-snippet')]")
        if row:
            snippet = _clean_ws(row[0].text_content())
        domain = urlparse(url).netloc.removeprefix("www.")
        results.append({
            "title": title,
            "url": url,
            "domain": domain,
            "snippet": snippet,
        })
        if len(results) >= max_results:
            break
    return results


def _search_wikipedia_fallback(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    resp = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "opensearch", "search": query, "limit": max_results, "format": "json"},
        headers={"User-Agent": "Marceline/1.0"},
        timeout=6,
    )
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list) or len(payload) < 4:
        return []
    titles, descriptions, urls = payload[1], payload[2], payload[3]
    results: List[Dict[str, str]] = []
    for title, desc, url in zip(titles, descriptions, urls):
        if not url:
            continue
        results.append({
            "title": str(title),
            "url": str(url),
            "domain": "en.wikipedia.org",
            "snippet": str(desc or ""),
        })
    return results


def search_duckduckgo(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Query DuckDuckGo HTML/Lite with a Wikipedia OpenSearch fallback."""
    clean_query = query.strip()
    if not clean_query:
        return []

    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": clean_query, "kl": "us-en"},
            headers=REQUEST_HEADERS,
            timeout=8,
        )
        if resp.ok and resp.text:
            parsed = _parse_ddg_html(resp.text, max_results)
            if parsed:
                return parsed
    except Exception:
        pass

    try:
        resp = requests.post(
            "https://lite.duckduckgo.com/lite/",
            data={"q": clean_query, "kl": "us-en"},
            headers=REQUEST_HEADERS,
            timeout=8,
        )
        if resp.ok and resp.text:
            parsed = _parse_ddg_lite(resp.text, max_results)
            if parsed:
                return parsed
    except Exception:
        pass

    try:
        return _search_wikipedia_fallback(clean_query, max_results=min(max_results, 3))
    except Exception:
        return []


def fetch_page_text(url: str, max_chars: int = 2200) -> str:
    """Fetch and extract readable body text from an HTML page."""
    try:
        resp = requests.get(url, headers=REQUEST_HEADERS, timeout=6)
        resp.raise_for_status()
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" not in ctype and "application/xhtml" not in ctype:
            return ""
        doc = lxml_html.fromstring(resp.content)
        etree.strip_elements(
            doc,
            "script", "style", "nav", "footer", "header",
            "noscript", "svg", "aside", "form",
            with_tail=False,
        )
        blocks = [
            _clean_ws(el.text_content())
            for el in doc.xpath("//article//p | //main//p | //p | //h1 | //h2 | //h3 | //li")
        ]
        # Preserve order while deduplicating repeated nav/teaser fragments
        seen = set()
        unique_blocks: List[str] = []
        for blk in blocks:
            if len(blk) < 30 or blk in seen:
                continue
            seen.add(blk)
            unique_blocks.append(blk)
        text = "\n".join(unique_blocks)
        if not text:
            text = _clean_ws(doc.text_content())
        return text[:max_chars].strip()
    except Exception:
        return ""


def run_web_search(query: str, mode: str = "web") -> Tuple[str, List[Dict[str, str]]]:
    """Run 'web' (snippets) or 'deep' (parallel page extraction) search."""
    try:
        if mode == "deep":
            results = search_duckduckgo(query, max_results=4)
            if not results:
                return "", []
            with ThreadPoolExecutor(max_workers=4) as pool:
                pages = list(pool.map(lambda r: fetch_page_text(r["url"], max_chars=2000), results))

            formatted: List[str] = []
            for item, page_text in zip(results, pages):
                item["extracted"] = "yes" if page_text else "no"
                body = (
                    f"[web: {item['domain']} - {item['title']}]\n"
                    f"URL: {item['url']}\n"
                    f"Summary: {item['snippet']}"
                )
                if page_text:
                    body += f"\nExtracted Page Content:\n{page_text}"
                formatted.append(body)
            return "\n\n---\n\n".join(formatted), results

        results = search_duckduckgo(query, max_results=5)
        if not results:
            return "", []
        formatted = [
            f"[web: {item['domain']} - {item['title']}]\nURL: {item['url']}\nSnippet: {item['snippet']}"
            for item in results
        ]
        return "\n\n---\n\n".join(formatted), results
    except Exception as exc:
        return "", [{"error": f"{type(exc).__name__}: {exc}"[:200]}]
