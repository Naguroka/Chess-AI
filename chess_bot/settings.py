from __future__ import annotations

import configparser
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from .grid import GridDefinition, normalize_points


class Settings:
    """Load and persist application settings in an INI file."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or Path("settings.ini")
        self.config = configparser.ConfigParser()
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            self.config.read(self.path)
        else:
            self.config["board"] = {}
            self.config["site"] = {}
            self.config["bot"] = {"color": "white"}
            self.save()

    def save(self) -> None:
        with self.path.open("w", encoding="utf-8") as fh:
            self.config.write(fh)

    # Board grid -----------------------------------------------------

    def get_grid(self) -> Optional[GridDefinition]:
        if not self.config.has_section("board"):
            return None
        top_left = self.config.get("board", "top_left", fallback="")
        bottom_right = self.config.get("board", "bottom_right", fallback="")
        if not top_left or not bottom_right:
            return None
        try:
            tl = tuple(int(part.strip()) for part in top_left.split(","))
            br = tuple(int(part.strip()) for part in bottom_right.split(","))
            if len(tl) != 2 or len(br) != 2:
                return None
            return normalize_points(tl, br)
        except ValueError:
            return None

    def set_grid(self, grid: GridDefinition) -> None:
        self.config.setdefault("board", {})
        self.config.set("board", "top_left", f"{grid.top_left[0]}, {grid.top_left[1]}")
        self.config.set("board", "bottom_right", f"{grid.bottom_right[0]}, {grid.bottom_right[1]}")
        self.save()

    # Site configuration ---------------------------------------------

    def _normalize_domain(self, url_or_domain: str) -> Optional[str]:
        if not url_or_domain:
            return None
        parsed = urlparse(url_or_domain if "//" in url_or_domain else f"https://{url_or_domain}")
        domain = parsed.netloc or parsed.path
        if not domain:
            return None
        return domain.lower().strip("/")

    def get_site_domain(self) -> Optional[str]:
        if not self.config.has_section("site"):
            return None
        domain = self.config.get("site", "domain", fallback="")
        return self._normalize_domain(domain)

    def set_site_domain(self, url: str) -> None:
        self.config.setdefault("site", {})
        domain = self._normalize_domain(url)
        if domain:
            self.config.set("site", "domain", domain)
        else:
            self.config.remove_option("site", "domain")
        self.save()

    def get_site_base_url(self) -> Optional[str]:
        domain = self.get_site_domain()
        if not domain:
            return None
        scheme = self.config.get("site", "scheme", fallback="https")
        return f"{scheme}://{domain}/"

    def set_site_scheme(self, scheme: str) -> None:
        self.config.setdefault("site", {})
        if scheme:
            self.config.set("site", "scheme", scheme)
        else:
            self.config.remove_option("site", "scheme")
        self.save()

    # Bot settings ---------------------------------------------------

    def get_bot_color(self) -> str:
        return self.config.get("bot", "color", fallback="white").lower()

    def set_bot_color(self, color: str) -> None:
        self.config.setdefault("bot", {})
        self.config.set("bot", "color", color.lower())
        self.save()
