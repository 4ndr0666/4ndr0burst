"""Canonical 3lectric6lass v1.2 design tokens and flat-etched prompt_toolkit style adapter.

Single source of truth for terminal rendering aligned with 3lectric6lass_Spec_v1.2:
- One continuous dark metal plate (#0D1419 root, #111A20 panel, #080D11 deep recessed groove).
- Flat-etched, debossed text, badges, and footer keys flush with the metal (no raised boxes).
- Inactive items remain cold, de-illuminated charcoal-gray (#56636A / #8D9AA0).
- #15FFFF cyan emitter strictly inside the single active carved groove and live model stream.
"""

from __future__ import annotations

from typing import Final

SPEC_VERSION: Final[str] = "1.2"
BRAND_GLYPH: Final[str] = "Ψ"
WORDMARK: Final[str] = "4NDR0BURST"

# Appendix A.1 Quick Palette (3lectric6lass v1.2 canonical hex values)
TOKENS: Final[dict[str, str]] = {
    "metal950": "#080D11",        # Deep recess / carved groove floor / console well
    "metal900": "#0D1419",        # Root plate / main application surface
    "metal850": "#111A20",        # Panel interiors / secondary flush surface
    "metal800": "#172229",        # Subtle specular bevel highlight
    "metal700": "#26343B",        # Unlit cut edges / thin chamfered hairline borders
    "metal500": "#52616A",        # Subdued hardware / low-priority dividers
    "metal300": "#9AA7AC",        # Etched neutral headings / key metadata
    "metal100": "#D6E0E3",        # High-contrast neutral data
    "textPrimary": "#C7D1D5",     # Default readable text on dark substrate
    "textSecondary": "#8D9AA0",   # Cold charcoal metadata, inactive labels, helper copy
    "textDisabled": "#56636A",    # De-illuminated charcoal-gray inactive elements
    "inactiveGroove": "#202B31",  # Cold recessed groove / subtle chamfer edge
    "accentEmitter": "#15FFFF",   # Active/selected/focused recessed emitter ONLY
    "accentEmitterHighlight": "#8FFFFF",  # Specular filament glint
    "accentEmitterShadow": "#00666B",     # Dark teal inner-wall bounce
    "danger": "#E32655",          # Destructive / error indicator
    "warning": "#C58B43",         # Caution / amber indicator
    "success": "#78B99A",         # Confirmed / live indicator
}


def build_fzf_color_arg(*, include_marker: bool = False) -> str:
    """Build an fzf --color=... flag strictly derived from canonical TOKENS."""
    t = TOKENS
    parts = [
        f"bg:{t['metal950']}",
        f"bg+:{t['metal800']}",
        f"fg:{t['textPrimary']}",
        f"fg+:{t['accentEmitter']}",
        f"hl:{t['accentEmitter']}",
        f"hl+:{t['accentEmitterHighlight']}",
        f"pointer:{t['accentEmitter']}",
    ]
    if include_marker:
        parts.append(f"marker:{t['success']}")
    parts.extend(
        [
            f"border:{t['metal700']}",
            f"prompt:{t['accentEmitter']}",
            f"header:{t['textSecondary']}",
            f"info:{t['success']}",
        ]
    )
    return "--color=" + ",".join(parts)


def build_prompt_toolkit_style_dict() -> dict[str, str]:
    """Return a flat-etched, debossed prompt_toolkit Style mapping strictly derived from TOKENS."""
    t = TOKENS
    return {
        # Root & flush metal panels
        "": f"bg:{t['metal900']} {t['textPrimary']}",
        "panel": f"bg:{t['metal850']} {t['textSecondary']}",
        # Thin chamfered hairline borders (cold inactiveGroove unfocused; dark teal inner-wall bounce when focused)
        "frame.border": f"bg:{t['metal900']} {t['inactiveGroove']}",
        "frame.border.active": f"bg:{t['metal900']} {t['accentEmitterShadow']}",
        "frame.label": f"bg:{t['metal900']} {t['textDisabled']}",
        "frame.label.active": f"bg:{t['metal900']} {t['metal100']} bold",
        # Header rail (flat-etched on recessed metal950 channel)
        "header": f"bg:{t['metal950']} {t['textSecondary']}",
        "header.glyph": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "header.wordmark": f"bg:{t['metal950']} {t['textPrimary']} bold",
        "header.meta": f"bg:{t['metal950']} {t['textDisabled']}",
        "header.stage": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "header.ok": f"bg:{t['metal950']} {t['success']}",
        "header.warn": f"bg:{t['metal950']} {t['warning']}",
        "header.err": f"bg:{t['metal950']} {t['danger']} bold",
        # Left tab rail (cold charcoal inactive; recessed metal950 groove on active)
        "tab.inactive": f"bg:{t['metal900']} {t['textDisabled']}",
        "tab.active": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "tab.filament": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "tab.cold-edge": f"bg:{t['metal900']} {t['metal700']}",
        "sidebar.header": f"bg:{t['metal900']} {t['textSecondary']} bold",
        # Model & parameter rows (flat charcoal inactive; deep carved metal950 groove + #15FFFF on active ONLY)
        "item.inactive": f"bg:{t['metal900']} {t['textDisabled']}",
        "item.selected": f"bg:{t['metal950']} {t['metal100']} bold",
        "item.cursor": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "param.key": f"bg:{t['metal900']} {t['textDisabled']}",
        "param.val": f"bg:{t['metal900']} {t['textSecondary']}",
        "param.val.active": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "param.hint.active": f"bg:{t['metal900']} {t['accentEmitter']}",
        "nav.header.active": f"bg:{t['metal900']} {t['accentEmitter']} bold",
        "trace.rail": f"bg:{t['metal900']} {t['accentEmitterShadow']}",
        "trace.leader": f"bg:{t['metal950']} {t['accentEmitterShadow']}",
        "preset.desc.rail": f"bg:{t['metal900']} {t['accentEmitterShadow']}",
        "preset.desc": f"bg:{t['metal900']} {t['metal300']} italic",
        "param.desc": f"bg:{t['metal900']} {t['metal300']} italic",
        # Flat-etched, debossed badges, keycaps & command preview (zero raised pill backgrounds)
        "keycap": f"bg:{t['metal950']} {t['metal300']} bold",
        "badge.cold": f"bg:{t['metal900']} {t['textDisabled']}",
        "badge.edge": f"bg:{t['metal900']} {t['metal700']}",
        "badge.ok": f"bg:{t['metal900']} {t['success']}",
        "badge.warm": f"bg:{t['metal950']} {t['success']} bold",
        "badge.warn": f"bg:{t['metal900']} {t['warning']}",
        "badge.err": f"bg:{t['metal900']} {t['danger']} bold",
        "badge.active": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "cmd.preview": f"bg:{t['metal900']} {t['textSecondary']}",
        # Recessed console output (#15FFFF strictly for live model output; neutral text for generic stream)
        "console": f"bg:{t['metal950']} {t['textPrimary']}",
        "console.model": f"bg:{t['metal950']} {t['accentEmitter']}",
        "console.gutter": f"bg:{t['metal950']} {t['accentEmitterShadow']}",
        "console.stream": f"bg:{t['metal950']} {t['metal100']}",
        "console.ok": f"bg:{t['metal950']} {t['success']}",
        "console.warn": f"bg:{t['metal950']} {t['warning']}",
        "console.err": f"bg:{t['metal950']} {t['danger']} bold",
        "console.dim": f"bg:{t['metal950']} {t['textDisabled']}",
        "selected": f"bg:{t['accentEmitterShadow']} {t['metal100']} bold",
        # Flat-etched footer / keybind bar (debossed flush on metal950, zero raised boxes)
        "footer": f"bg:{t['metal950']} {t['textDisabled']}",
        "footer.sep": f"bg:{t['metal950']} {t['metal700']}",
        "footer.key": f"bg:{t['metal950']} {t['metal300']} bold",
        "footer.key.primary": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "footer.key.run": f"bg:{t['metal950']} {t['success']} bold",
        "footer.key.danger": f"bg:{t['metal950']} {t['danger']} bold",
        # Dialog / inline prompt input
        "dialog": f"bg:{t['metal900']} {t['textPrimary']}",
        "input.field": f"bg:{t['metal950']} {t['metal100']}",
        # Path autocomplete dropdown menu (3lectric6lass v1.2)
        "completion-menu": f"bg:{t['metal950']} {t['textSecondary']}",
        "completion-menu.completion": f"bg:{t['metal950']} {t['textSecondary']}",
        "completion-menu.completion.current": f"bg:{t['metal950']} {t['accentEmitter']} bold",
        "completion-menu.meta.completion": f"bg:{t['metal950']} {t['textDisabled']}",
        "completion-menu.meta.completion.current": f"bg:{t['metal950']} {t['metal100']}",
        "scrollbar.background": f"bg:{t['metal950']}",
        "scrollbar.button": f"bg:{t['metal700']}",
    }
