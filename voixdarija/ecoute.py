"""Page HTML locale pour écouter les clips, les suspects en premier."""
from __future__ import annotations

import html
import os

from .script import PhraseScript

STYLE = """
body{font-family:-apple-system,system-ui,sans-serif;margin:2rem auto;max-width:1100px;
     padding:0 1rem;color:#1f2328;background:#fff}
h1{font-size:1.4rem;margin-bottom:.25rem}
p.resume{color:#57606a;margin-top:0}
table{border-collapse:collapse;width:100%}
th,td{border-bottom:1px solid #d0d7de;padding:.45rem .5rem;text-align:left;vertical-align:middle}
th{font-size:.8rem;color:#57606a;text-transform:uppercase;letter-spacing:.03em}
tr.suspect{background:#fff8c5}
td.ar{direction:rtl;font-size:1.15rem;font-family:"Geeza Pro","Noto Naskh Arabic",serif}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.alerte{display:inline-block;background:#9a6700;color:#fff;border-radius:1em;
        padding:0 .55em;font-size:.75rem;margin:.1rem}
audio{height:2rem;width:220px}
code{font-size:.85rem}
@media (prefers-color-scheme:dark){
  body{background:#0d1117;color:#e6edf3}
  th,td{border-color:#30363d} p.resume,th{color:#8d96a0}
  tr.suspect{background:#3b2e00}}
"""


def nombre(valeur) -> str:
    """Valeur à deux décimales ; « — » si absente (clips importés, non découpés)."""
    return "—" if valeur is None else f"{valeur:.2f}"


def page_ecoute(nom: str, phrases: list[PhraseScript], decoupage: dict,
                dossier_page: str, dossier_clips: str) -> str:
    textes = {p.id: p for p in phrases}
    lignes = sorted(decoupage["phrases"], key=lambda p: (not p["alertes"], p["id"]))
    suspects = sum(1 for p in lignes if p["alertes"])
    corps = []
    for p in lignes:
        phrase = textes.get(p["id"])
        src = os.path.relpath(os.path.join(dossier_clips, "wav", f"{p['id']}.wav"), dossier_page)
        badges = "".join(f'<span class="alerte">{html.escape(a)}</span>' for a in p["alertes"])
        corps.append(
            f'<tr class="{"suspect" if p["alertes"] else ""}">'
            f'<td><code>{html.escape(p["id"])}</code><br>{badges}</td>'
            f'<td><audio controls preload="none" src="{html.escape(src)}"></audio></td>'
            f'<td class="ar">{html.escape(phrase.texte_arabe if phrase else "")}</td>'
            f'<td>{html.escape(phrase.arabizi if phrase else "")}</td>'
            f'<td class="num">{nombre(p.get("ratio"))}</td>'
            f'<td class="num">{nombre(p.get("marge_avant_s"))} / {nombre(p.get("marge_apres_s"))} s</td>'
            "</tr>")
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<title>Écoute — {html.escape(nom)}</title><style>{STYLE}</style></head>
<body>
<h1>Écoute des clips — {html.escape(nom)}</h1>
<p class="resume">{len(lignes)} clips, {suspects} à écouter en priorité (surlignés).
Vérifier pour chacun : le texte correspond-il mot pour mot à ce qui est dit ?
La phrase est-elle entière, sans début ni fin coupés ?
<br>Débit : ratio parole mesurée / attendue, suspect hors [0,70 ; 1,35].
Marges : silence gardé avant / après la parole.</p>
<table><thead><tr><th>Phrase</th><th>Écouter</th><th>Texte</th><th>Arabizi</th>
<th>Débit</th><th>Marges</th></tr></thead>
<tbody>
{chr(10).join(corps)}
</tbody></table>
</body></html>
"""
