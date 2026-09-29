import re
import json
import httpx
from bs4 import BeautifulSoup
from typing import Optional


class GarmentScraperService:
    @staticmethod
    async def fetch_image_from_url(url: str) -> Optional[bytes]:
        url = url.strip()
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        # Quick check: is the URL directly an image file extension?
        clean_url = url.split("?")[0].lower()
        if clean_url.endswith((".png", ".jpg", ".jpeg", ".webp", ".avif")):
            img_bytes = await GarmentScraperService._download_image(url, headers)
            if img_bytes:
                return img_bytes

        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0, verify=False) as client:
            try:
                resp = await client.get(url, headers=headers)
            except Exception as e:
                print(f"Scraper request failed for {url}: {e}")
                return None

            if resp.status_code != 200:
                return None

            content_type = resp.headers.get("content-type", "").lower()

            # If the response itself is an image
            if "image" in content_type:
                return resp.content

            # Parse HTML content
            soup = BeautifulSoup(resp.text, "html.parser")

            # Strategy 1: JSON-LD Structured Data (Schema.org Product)
            json_ld_images = GarmentScraperService._extract_json_ld_images(soup)
            for candidate in json_ld_images:
                img_bytes = await GarmentScraperService._download_image(candidate, headers, referer=url)
                if img_bytes:
                    return img_bytes

            # Strategy 2: High-Resolution OpenGraph & Twitter Meta Tags
            for prop in ["og:image:secure_url", "og:image", "twitter:image:src", "twitter:image"]:
                tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
                if tag and tag.get("content"):
                    candidate = GarmentScraperService._enhance_cdn_url(tag["content"])
                    img_bytes = await GarmentScraperService._download_image(candidate, headers, referer=url)
                    if img_bytes:
                        return img_bytes

            # Strategy 3: E-Commerce Zoom / High-Res Image Attributes
            high_res_attrs = [
                "data-old-hires",
                "data-zoom-image",
                "data-high-res-src",
                "data-large-img-url",
                "data-orig-file",
                "data-zoom",
            ]
            for attr in high_res_attrs:
                img_elem = soup.find(lambda el: el.name == "img" and el.has_attr(attr))
                if img_elem and img_elem.get(attr):
                    candidate = GarmentScraperService._enhance_cdn_url(img_elem[attr])
                    img_bytes = await GarmentScraperService._download_image(candidate, headers, referer=url)
                    if img_bytes:
                        return img_bytes

            # Strategy 4: Srcset extraction (highest resolution candidate)
            srcset_imgs = soup.find_all("img", attrs={"srcset": True})
            for img_tag in srcset_imgs:
                srcset = img_tag.get("srcset", "")
                parts = [p.strip().split(" ")[0] for p in srcset.split(",") if p.strip()]
                if parts:
                    candidate = GarmentScraperService._enhance_cdn_url(parts[-1])
                    img_bytes = await GarmentScraperService._download_image(candidate, headers, referer=url)
                    if img_bytes:
                        return img_bytes

            # Strategy 5: Primary <img> tag fallback
            for img_tag in soup.find_all("img"):
                src = img_tag.get("src")
                if src and not src.startswith("data:") and not any(skip in src.lower() for skip in ["logo", "icon", "badge", "tracker"]):
                    if not src.startswith("http"):
                        src = url.rstrip("/") + "/" + src.lstrip("/")
                    candidate = GarmentScraperService._enhance_cdn_url(src)
                    img_bytes = await GarmentScraperService._download_image(candidate, headers, referer=url)
                    if img_bytes:
                        return img_bytes

        return None

    @staticmethod
    def _extract_json_ld_images(soup: BeautifulSoup) -> list:
        found_urls = []
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or "{}")
                items = data if isinstance(data, list) else [data]
                for item in items:
                    if isinstance(item, dict) and item.get("@type") in ["Product", "IndividualProduct"]:
                        images = item.get("image")
                        if isinstance(images, list):
                            found_urls.extend([img for img in images if isinstance(img, str)])
                        elif isinstance(images, str):
                            found_urls.append(images)
            except Exception:
                continue
        return found_urls

    @staticmethod
    def _enhance_cdn_url(url: str) -> str:
        """Transforms thumbnail CDN URLs to full-resolution master images."""
        if not url:
            return url
        # Amazon thumbnail expansion: replace ._AC_SR...,..._.jpg with master image
        url = re.sub(r"\._AC_[A-Z0-9_,]+_\.", ".", url)
        url = re.sub(r"\._S[A-Z][0-9]+_\.", ".", url)
        return url

    @staticmethod
    async def _download_image(img_url: str, base_headers: dict, referer: Optional[str] = None) -> Optional[bytes]:
        try:
            req_headers = dict(base_headers)
            if referer:
                req_headers["Referer"] = referer
            async with httpx.AsyncClient(follow_redirects=True, timeout=12.0, verify=False) as client:
                resp = await client.get(img_url, headers=req_headers)
                if resp.status_code == 200 and len(resp.content) > 1024:
                    return resp.content
        except Exception:
            return None
        return None


scraper_service = GarmentScraperService()

