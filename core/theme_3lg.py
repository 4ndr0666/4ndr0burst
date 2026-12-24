"""Canonical 3lectric6lass v1.2 design tokens and prompt_toolkit style adapter.

Single source of truth for terminal rendering aligned with 3lectric6lass_Spec_v1.2:
- One continuous dark metal plate (#0D1419 root, #111A20 panel, #080D11 recess).
- #15FFFF cyan emitter strictly for active/selected/focused grooves and live model output.
- Inactive controls stay cold charcoal (#202B31 / #26343B) with legible neutral text.
- Non-color cues (┃ active filament, ▸ focus cursor, [OK]/[WARN]/[ERR]) paired with color.
"""

from __future__ import annotations

from typing import Final

SPEC_VERSION: Final[str] = "1.2"
BRAND_GLYPH: Final[str] = "Ψ"
WORDMARK: Final[str] = "4NDR0BURST"

# Appendix A.1 Quick Palette (3lectric6lass v1.2 canonical hex values)
TOKENS: Final[dict[str, str]] = {
    "metal950": "#080D11",        # Deep recess / stdout console floor
    "metal900": "#0D1419",        # Root plate / main application surface
    "metal850": "#111A20",        # Panel interiors / secondary surface planes
    "metal800": "#172229",        # Slightly lifted metal grain / highlight regions
    "metal700": "#26343B",        # Unlit cut edges / inactive borders / separators
    "metal500": "#52616A",        # Subdued hardware / low-priority dividers
    "metal300": "#9AA7AC",        # Rare edge glints / high-priority neutral text
    "metal100": "#D6E0E3",        # Primary neutral text / critical data
    "textPrimary": "#C7D1D5",     # Default readable text on dark substrate
    "textSecondary": "#8D9AA0",   # Metadata, labels, timestamps, helper copy
    "textDisabled": "#56636A",    # Unavailable / disabled content
    "inactiveGroove": "#202B31",  # Cold recess floor; zero cyan emission
    "accentEmitter": "#15FFFF",   # Active/selected/focused recessed emitter ONLY
    "accentEmitterHighlight": "#8FFFFF",  # Specular filament glint
    "accentEmitterShadow": "#00666B",     # Dark teal inner-wall bounce
    "danger": "#E32655",          # Destructive / error indicator
    "warning": "#C58B43",         # Caution / amber indicator
    "success": "#78B99A",         # Confirmed / live indicator
}


def build_prompt_toolkit_style_dict() -> dict[str, str]:
    """Return a prompt_toolkit Style mapping strictly derived from TOKENS."""
    t = TOKENS
    return {
        # Root & panels
        "": f"bg:{t['metal900']} {t['textPrimary']}",
        "root": f"bg:{t['metal900']} {t['textPrimary']}",
        "panel": f"bg:{t['metal850']} {t['textPrimary']}",
        "recess": f"bg:{t['metal950']} {t['textPrimary']}",
        "groove": f"bg:{t['inactiveGroove']} {t['textSecondary']}",
        "frame.border": f"bg:{t['metal900']} {t['metal700']}",
        "frame.border.active": f"bg:{t['metal900']} {t['accentEmitterShadow']}",
        "frame.label": f"bg:{t['metal900']} {t['metal300']} bold",
        "frame.label.active": f"bg:{t['metal900']} {t['accentEmitter']} bold",
        # Header rail
        "header": f"bg:{t['metal950']} {t['textPrimary']}",
        "header.glyph": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "header.wordmark": f"bg:{t['metal950']} {t['metal100']} bold",
        "header.meta": f"bg:{t['metal950']} {t['textSecondary']}",
        "header.stage": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "header.ok": f"bg:{t['metal950']} {t['success']} bold",
        "header.warn": f"bg:{t['metal950']} {t['warning']} bold",
        "header.err": f"bg:{t['metal950']} {t['danger']} bold",
        # Left tab rail (one-active-item rule: single cyan filament on selected tab)
        "tab.inactive": f"bg:{t['metal850']} {t['textSecondary']}",
        "tab.active": f"bg:{t['metal800']} {t['metal100']} bold",
        "tab.filament": f"bg:{t['metal800']} {t['accentEmitter']} bold",
        "tab.cold-edge": f"bg:{t['metal850']} {t['metal700']}",
        # Model & parameter rows
        "item.inactive": f"bg:{t['metal850']} {t['textPrimary']}",
        "item.selected": f"bg:{t['metal800']} {t['metal100']} bold",
        "item.cursor": f"bg:{t['metal800']} {t['accentEmitter']} bold",
        "param.key": f"bg:{t['metal850']} {t['textSecondary']}",
        "param.val": f"bg:{t['metal850']} {t['metal100']}",
        "param.val.active": f"bg:{t['metal800']} {t['accentEmitter']} bold",
        "param.disabled": f"bg:{t['metal850']} {t['textDisabled']}",
        # Inspector, badges, command preview
        "badge.cold": f"bg:{t['inactiveGroove']} {t['textSecondary']}",
        "badge.ok": f"bg:{t['inactiveGroove']} {t['success']} bold",
        "badge.warn": f"bg:{t['inactiveGroove']} {t['warning']} bold",
        "badge.err": f"bg:{t['inactiveGroove']} {t['danger']} bold",
        "badge.active": f"bg:{t['inactiveGroove']} {t['accentEmitter']} bold",
        "cmd.preview": f"bg:{t['metal950']} {t['metal300']}",
        # Recessed console output (cyan differentiates model output from dim Modal logs)
        "console": f"bg:{t['metal950']} {t['textPrimary']}",
        "console.model": f"bg:{t['metal950']} {t['accentEmitter']}",
        "console.stream": f"bg:{t['metal950']} {t['metal100']}",
        "console.ok": f"bg:{t['metal950']} {t['success']} bold",
        "console.warn": f"bg:{t['metal950']} {t['warning']}",
        "console.err": f"bg:{t['metal950']} {t['danger']} bold",
        "console.dim": f"bg:{t['metal950']} {t['textDisabled']}",
        "selected": f"bg:{t['accentEmitterShadow']} {t['metal100']} bold",
        # Footer / keybind bar
        "footer": f"bg:{t['metal950']} {t['textSecondary']}",
        "footer.key": f"bg:{t['inactiveGroove']} {t['metal100']} bold",
        "footer.key.primary": f"bg:{t['inactiveGroove']} {t['accentEmitter']} bold",
        "footer.key.danger": f"bg:{t['inactiveGroove']} {t['danger']} bold",
        # Dialog / inline prompt input
        "dialog": f"bg:{t['metal850']} {t['textPrimary']}",
        "dialog.body": f"bg:{t['metal850']} {t['textPrimary']}",
        "dialog.shadow": f"bg:{t['metal950']}",
        "input.field": f"bg:{t['metal950']} {t['metal100']}",
        # Path autocomplete dropdown menu (3lectric6lass v1.2)
        "completion-menu": f"bg:{t['metal950']} {t['textPrimary']}",
        "completion-menu.completion": f"bg:{t['metal950']} {t['textPrimary']}",
        "completion-menu.completion.current": f"bg:{t['metal800']} {t['accentEmitter']} bold",
        "completion-menu.meta.completion": f"bg:{t['metal950']} {t['textSecondary']}",
        "completion-menu.meta.completion.current": f"bg:{t['metal800']} {t['metal100']}",
        "scrollbar.background": f"bg:{t['metal950']}",
        "scrollbar.button": f"bg:{t['metal700']}",
    }
