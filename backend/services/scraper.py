import io
import re
import json
import httpx
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from PIL import Image
from typing import Optional, List, Tuple, Dict


class GarmentScraperService:
    @staticmethod
    async def fetch_image_from_url(url: str) -> Optional[bytes]:
        results, _ = await GarmentScraperService.fetch_front_and_back_candidates(url, max_images=1)
        return results[0]["bytes"] if results else None

    @staticmethod
    async def fetch_front_and_back_candidates(
        url: str, max_images: int = 3
    ) -> Tuple[List[Dict], Optional[str]]:
        """
        Fetches up to `max_images` distinct, validated product images from an e-commerce URL.
        Returns (results_list, error_reason_if_empty).
        """
        url = url.strip()
        if not url:
            return [], "Empty URL provided."
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        page_headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/png,image/jpeg,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Upgrade-Insecure-Requests": "1",
        }
        # NOTE: Do NOT advertise image/avif because Pillow without pillow-avif-plugin cannot decode AVIF
        img_headers = {
            "User-Agent": page_headers["User-Agent"],
            "Accept": "image/webp,image/png,image/jpeg,image/*;q=0.8,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.9",
        }

        async with httpx.AsyncClient(follow_redirects=True, timeout=14.0, verify=False) as client:
            clean_url = url.split("?")[0].lower()
            if clean_url.endswith((".png", ".jpg", ".jpeg", ".webp")):
                img_bytes = await GarmentScraperService._download_image(client, url, img_headers)
                if img_bytes:
                    return [
                        {"bytes": img_bytes, "url": url, "hint": GarmentScraperService._classify_hint(url, "")}
                    ], None

            try:
                resp = await client.get(url, headers=page_headers)
            except Exception as e:
                print(f"[SCRAPER] Request failed for {url}: {e}")
                return [], f"Network error reaching URL: {type(e).__name__}"

            if resp.status_code in (401, 403, 429, 503):
                print(f"[SCRAPER] Blocked with HTTP {resp.status_code} for {url}")
                return [], (
                    f"Website blocked automated extraction (HTTP {resp.status_code}). "
                    "Please right-click -> Copy Image Address or save & drop the image below."
                )

            if resp.status_code != 200:
                print(f"[SCRAPER] HTTP {resp.status_code} for {url}")
                return [], f"Website returned HTTP {resp.status_code}."

            content_type = resp.headers.get("content-type", "").lower()
            if "image" in content_type or GarmentScraperService._looks_like_image_bytes(resp.content):
                valid = GarmentScraperService._validate_image_bytes(resp.content)
                if valid:
                    return [{"bytes": valid, "url": str(resp.url), "hint": "unknown"}], None
                return [], "Image URL returned an unsupported or too-small image format."

            soup = BeautifulSoup(resp.text, "html.parser")
            raw_candidates: List[Tuple[str, str]] = []

            # Strategy 1: JSON-LD Structured Data (@graph, Product, ImageObject)
            for u in GarmentScraperService._extract_json_ld_images(soup):
                raw_candidates.append((u, ""))

            # Strategy 2: Amazon dynamic/hiRes & explicit high-res product zoom attributes
            raw_candidates.extend(GarmentScraperService._extract_highres_zoom_images(soup, resp.text))

            # Strategy 3: OpenGraph, Twitter, itemprop & preload product hero images
            for prop in ["og:image:secure_url", "og:image", "twitter:image:src", "twitter:image"]:
                tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
                if tag and tag.get("content"):
                    raw_candidates.append((tag["content"], ""))
            for tag in soup.find_all("meta", attrs={"itemprop": "image"}):
                if tag.get("content"):
                    raw_candidates.append((tag["content"], ""))
            for link_tag in soup.find_all("link", attrs={"rel": "preload", "as": "image"}):
                if link_tag.get("href"):
                    raw_candidates.append((link_tag["href"], ""))

            # Strategy 4: Responsive <picture><source> & <img srcset>
            for source_tag in soup.find_all("source", attrs={"srcset": True}):
                best_src = GarmentScraperService._pick_best_srcset(source_tag.get("srcset", ""))
                if best_src and not GarmentScraperService._is_noise_url(best_src):
                    raw_candidates.append((best_src, ""))
            for img_tag in soup.find_all("img", attrs={"srcset": True}):
                best_src = GarmentScraperService._pick_best_srcset(img_tag.get("srcset", ""))
                if best_src and not GarmentScraperService._is_noise_url(best_src):
                    raw_candidates.append((best_src, img_tag.get("alt", "")))

            # Strategy 5: Hydration JSON URLs in <script>
            for u in GarmentScraperService._extract_script_gallery_urls(resp.text):
                raw_candidates.append((u, ""))

            # Strategy 6: Fallback data-src & <img> tags
            for img_tag in soup.find_all("img"):
                for attr in ("data-src", "src"):
                    src = img_tag.get(attr)
                    if src and not src.startswith("data:") and not GarmentScraperService._is_noise_url(src):
                        raw_candidates.append((src, img_tag.get("alt", "")))

            results: List[Dict] = []
            seen_urls = set()
            seen_hashes = set()
            attempts = 0
            max_attempts = 12

            for raw_url, alt_text in raw_candidates:
                if len(results) >= max_images or attempts >= max_attempts:
                    break
                if len(results) >= 1 and attempts >= 7:
                    # Stop early once we have the primary image and checked several gallery entries
                    break

                resolved = urljoin(str(resp.url), raw_url.strip())
                enhanced = GarmentScraperService._enhance_cdn_url(resolved)

                downloaded = None
                chosen_url = resolved
                for cand_url in (enhanced, resolved):
                    if cand_url in seen_urls or GarmentScraperService._is_noise_url(cand_url):
                        continue
                    seen_urls.add(cand_url)
                    attempts += 1
                    img_bytes = await GarmentScraperService._download_image(
                        client, cand_url, img_headers, referer=str(resp.url)
                    )
                    if img_bytes:
                        downloaded = img_bytes
                        chosen_url = cand_url
                        break
                    if attempts >= max_attempts:
                        break

                if downloaded:
                    digest = hash(downloaded[:4096])
                    if digest in seen_hashes:
                        continue
                    seen_hashes.add(digest)
                    hint = GarmentScraperService._classify_hint(chosen_url, alt_text)
                    results.append({"bytes": downloaded, "url": chosen_url, "hint": hint})

            if len(results) > 1 and results[0]["hint"] == "back":
                front_idx = next((i for i, r in enumerate(results) if r["hint"] == "front"), None)
                if front_idx is not None:
                    results[0], results[front_idx] = results[front_idx], results[0]

            if not results:
                return [], (
                    "No product image found on that page (site may require JavaScript rendering). "
                    "Try copying the direct image URL or dropping the saved image below."
                )

            return results, None

    @staticmethod
    def _looks_like_image_bytes(data: bytes) -> bool:
        if len(data) < 12:
            return False
        # JPEG, PNG, GIF, WEBP magic bytes
        return (
            data.startswith(b"\xff\xd8\xff")
            or data.startswith(b"\x89PNG\r\n\x1a\n")
            or data.startswith(b"GIF8")
            or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
        )

    @staticmethod
    def _classify_hint(img_url: str, alt_text: str) -> str:
        text = f"{img_url} {alt_text}".lower()
        if re.search(r"(?:^|[/_\-\s])(back|rear|reverse|backview|back_view|back-view)(?:[/_\-\.\s]|$)", text):
            return "back"
        if re.search(r"(?:^|[/_\-\s])(front|main|primary|frontview|front_view)(?:[/_\-\.\s]|$)", text):
            return "front"
        return "unknown"

    @staticmethod
    def _is_noise_url(u: str) -> bool:
        low = u.lower()
        if low.startswith("data:") or ".svg" in low.split("?")[0]:
            return True
        skip_words = [
            "logo", "icon", "badge", "tracker", "pixel", "sprite",
            "favicon", "placeholder", "spinner", "loader", "avatar",
            "flag", "payment", "visa", "mastercard", "play-store", "app-store",
            "transparent-pixel", "grey-pixel"
        ]
        return any(w in low for w in skip_words)

    @staticmethod
    def _pick_best_srcset(srcset: str) -> Optional[str]:
        best_url = None
        best_width = -1
        for entry in srcset.split(","):
            tokens = entry.strip().split()
            if not tokens:
                continue
            cand_url = tokens[0]
            width = 0
            if len(tokens) > 1:
                m = re.match(r"(\d+)[wx]", tokens[1].lower())
                if m:
                    width = int(m.group(1))
            if width >= best_width:
                best_width = width
                best_url = cand_url
        return best_url

    @staticmethod
    def _extract_json_ld_images(soup: BeautifulSoup) -> List[str]:
        found_urls: List[str] = []

        def collect_from_obj(obj):
            if isinstance(obj, list):
                for item in obj:
                    collect_from_obj(item)
                return
            if not isinstance(obj, dict):
                return
            if "@graph" in obj:
                collect_from_obj(obj["@graph"])
            if "mainEntity" in obj:
                collect_from_obj(obj["mainEntity"])
            obj_type = obj.get("@type", "")
            types = obj_type if isinstance(obj_type, list) else [obj_type]
            if any(t in ("Product", "IndividualProduct", "ProductGroup") for t in types):
                images = obj.get("image")
                if isinstance(images, str):
                    found_urls.append(images)
                elif isinstance(images, dict) and isinstance(images.get("url"), str):
                    found_urls.append(images["url"])
                elif isinstance(images, list):
                    for im in images:
                        if isinstance(im, str):
                            found_urls.append(im)
                        elif isinstance(im, dict) and isinstance(im.get("url"), str):
                            found_urls.append(im["url"])

        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or "{}")
                collect_from_obj(data)
            except Exception:
                continue
        return found_urls

    @staticmethod
    def _extract_highres_zoom_images(soup: BeautifulSoup, html_text: str) -> List[Tuple[str, str]]:
        found: List[Tuple[str, str]] = []

        for img_el in soup.find_all("img", attrs={"data-a-dynamic-image": True}):
            try:
                dyn = json.loads(img_el["data-a-dynamic-image"])
                if isinstance(dyn, dict) and dyn:
                    sorted_urls = sorted(
                        dyn.items(),
                        key=lambda kv: (kv[1][0] * kv[1][1]) if isinstance(kv[1], list) and len(kv[1]) >= 2 else 0,
                        reverse=True,
                    )
                    for u, _ in sorted_urls[:4]:
                        found.append((u, img_el.get("alt", "")))
            except Exception:
                continue

        for m in re.findall(r'"hiRes"\s*:\s*"(https?://[^"]+)"', html_text):
            found.append((m.replace("\\u002F", "/").replace("\\/", "/"), ""))

        zoom_attrs = [
            "data-old-hires",
            "data-zoom-image",
            "data-high-res-src",
            "data-large-img-url",
            "data-orig-file",
            "data-zoom",
        ]
        for attr in zoom_attrs:
            for img_elem in soup.find_all(lambda el, a=attr: el.name == "img" and el.has_attr(a)):
                val = img_elem.get(attr)
                if val and not GarmentScraperService._is_noise_url(val):
                    found.append((val, img_elem.get("alt", "")))

        return found

    @staticmethod
    def _extract_script_gallery_urls(html_text: str) -> List[str]:
        found: List[str] = []
        for m in re.findall(
            r'"(?:imageUrl|fullImage|largeImage|mainImage)"\s*:\s*"(https?://[^"]+\.(?:jpg|jpeg|png|webp)[^"]*)"',
            html_text,
            re.IGNORECASE,
        ):
            clean = m.replace("\\u002F", "/").replace("\\/", "/")
            if not GarmentScraperService._is_noise_url(clean):
                found.append(clean)
                if len(found) >= 8:
                    break
        return found

    @staticmethod
    def _enhance_cdn_url(url: str) -> str:
        """Transforms thumbnail CDN URLs to full-resolution master images."""
        if not url:
            return url
        url = re.sub(r"\._AC_[A-Z0-9_,]+_\.", ".", url)
        url = re.sub(r"\._S[A-Z][0-9]+_\.", ".", url)
        url = url.replace("{width}", "1200")
        url = re.sub(
            r"_(\d{2,3}x\d{0,3}|pico|icon|thumb|small|compact|medium|large)\.(jpg|jpeg|png|webp)",
            r".\2",
            url,
            flags=re.IGNORECASE,
        )
        url = re.sub(r"/w_\d+,[^/]+/", "/w_1080,q_90/", url)
        return url

    @staticmethod
    def _validate_image_bytes(raw_bytes: bytes) -> Optional[bytes]:
        if not raw_bytes or len(raw_bytes) < 1024:
            return None
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.load()
                w, h = im.size
                if w < 100 or h < 100:
                    return None
                aspect = w / h if h > 0 else 1.0
                if aspect > 4.5 or aspect < 0.14:
                    return None
                buf = io.BytesIO()
                out_fmt = "PNG" if im.mode in ("RGBA", "LA", "P") else "JPEG"
                if out_fmt == "JPEG":
                    im.convert("RGB").save(buf, format="JPEG", quality=95)
                else:
                    im.convert("RGBA").save(buf, format="PNG")
                return buf.getvalue()
        except Exception:
            return None

    @staticmethod
    async def _download_image(
        client: httpx.AsyncClient,
        img_url: str,
        img_headers: dict,
        referer: Optional[str] = None,
    ) -> Optional[bytes]:
        try:
            req_headers = dict(img_headers)
            if referer:
                req_headers["Referer"] = referer
            resp = await client.get(img_url, headers=req_headers, timeout=8.0)
            if resp.status_code == 200:
                return GarmentScraperService._validate_image_bytes(resp.content)
        except Exception:
            return None
        return None


scraper_service = GarmentScraperService()
