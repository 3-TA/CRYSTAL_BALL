"""Precision-first headline evidence policy, independent of statistical scores.

This deliberately abstains on ambiguous events. It is not fact verification.
"""
import re

VERSION = 'strict-v3'
EVENT_THRESHOLD = 0.50
EVENT_MARGIN = 0.15


def rx(s): return re.compile(s, re.I)

DIRECT = rx(r'\b(?:nvidia|nvda|jensen huang)\b')
INDIRECT = rx(r'\b(?:microsoft|alphabet|google|amazon|aws|meta|tsmc|sk hynix|micron|samsung|amd|broadcom|oracle|coreweave|huawei)\b')
INFRA = rx(r'\b(?:ai chips?|ai accelerators?|ai infrastructure|data[ -]?cent(?:er|re)s?|gpu[s]?|hbm|advanced packaging|blackwell|hopper|rubin|h100|h200|b200|gb200|gb300)\b')
UNCERTAIN = rx(r'\b(?:rumou?r\w*|leak\w*|alleg\w*|reportedly|prospective|potential(?:ly)?|may|might|could|would|expected|expects?|predict\w*|speculat\w*|consider\w*|weigh\w*|in talks|eyes|set to|plans? to (?:announce|unveil|launch|release)|to (?:announce|unveil|launch|release)|what (?:to expect|if)|preview|forecast for|ahead of|report of|according to (?:sources|people))\b')
COMMENTARY = rx(r'\?|\b(?:why|explained|explainer|what (?:it|this) means|what to know|what happened|how to|tutorial|review|benchmark\w*|comparison|versus|buy the dip|price target|stock pick|top stocks|best stocks|last year|years? ago|recap|roundup|look back|if you invested|analyst\w* (?:say|predict|raise|cut)|opinion)\b')
REACTION = rx(r'\b(?:stocks?|shares?|nvda|market cap)\b.{0,55}\b(?:jump\w*|surge\w*|soar\w*|rise\w*|rose|fall\w*|fell|drop\w*|plung\w*|slump\w*|tumble\w*|rall\w*|gain\w*|loses?|lost|slide\w*|sink\w*|sank|down|up|crash\w*|hit\w*|climb\w*|slip\w*|dip\w*)\b')
# Each rule requires concrete action and a relevant subject. Generic partnership,
# unquantified startup investment and conference announcements are not enough.
RULES = [
 ('earnings_report','earnings',rx(r'\b(?:announc\w*|report\w*|post\w*|release\w*|deliver\w*)\b.{0,85}\b(?:financial results|quarterly (?:results|earnings|revenue|profit)|(?:q[1-4]|first|second|third|fourth) (?:quarter )?(?:results|earnings|revenue|profit)|earnings results)\b|\b(?:beats?|misses?|tops?|exceeds?)\b.{0,35}\b(?:earnings|revenue|estimates|expectations)\b')),
 ('guidance_change','guidance',rx(r'\b(?:rais\w*|cut\w*|lower\w*|slash\w*|boost\w*)\b.{0,35}\b(?:guidance|sales outlook|revenue outlook|profit outlook)\b')),
 ('export_control','policy',rx(r'\b(?:impos\w*|tighten\w*|expand\w*|lift\w*|ease\w*|restrict\w*|ban\w*|block\w*|approv\w*|grant\w*|revok\w*|require\w*)\b.{0,85}\b(?:export\w*|chip sales|chip shipments?|licen[cs]\w*|sanctions?)\b|\b(?:export controls?|export restrictions?|chip export ban)\b.{0,40}\b(?:impos\w*|tighten\w*|lift\w*|expand\w*|ease\w*)\b')),
 ('material_product_launch','product',rx(r'\b(?:unveil\w*|launch\w*|introduc\w*|releas\w*|announc\w*|begin\w* shipping|start\w* shipping)\b.{0,65}\b(?:blackwell|hopper|rubin|h100|h200|b200|gb200|gb300|data[ -]?cent(?:er|re) (?:gpu|chip)|ai (?:chip|accelerator)|dgx)\b')),
 ('supply_change','supply',rx(r'\b(?:halt\w*|suspend\w*|resume\w*|delay\w*|cut\w*|ramp\w*|expand\w*|begin\w*|start\w*)\b.{0,45}\b(?:production|shipments?|shipping|manufacturing|foundry capacity|hbm capacity)\b|\b(?:blackwell|hopper|rubin|h100|h200|b200|gb200|gb300)\b.{0,50}\b(?:enter\w* (?:full |mass )?production|begin\w* shipping)\b')),
 ('acquisition','corporate_action',rx(r'\b(?:agrees? to (?:buy|acquire)|to acquire|acquires?|acquired|completes? acquisition|merges? with)\b')),
 ('material_deal','demand',rx(r'\b(?:sign\w*|win\w*|award\w*|secur\w*|expand\w*|announc\w*|cancel\w*|place\w*)\b.{0,75}\b(?:contract|deal|order|purchase agreement|supply agreement)\b')),
 ('capex_decision','demand',rx(r'\b(?:rais\w*|cut\w*|boost\w*|increas\w*|reduc\w*|doubl\w*|commit\w*|announc\w*)\b.{0,70}\b(?:capex|capital expenditure|data[ -]?cent(?:er|re) spending|ai infrastructure spending)\b')),
 ('leadership_change','leadership',rx(r'\b(?:ceo|cfo|chief executive|chief financial officer|jensen huang)\b.{0,30}\b(?:resign\w*|steps? down|oust\w*|retire\w*|depart\w*)\b|\b(?:appoint\w*|name\w*|oust\w*|fir(?:es|ed))\b.{0,40}\b(?:ceo|cfo|chief executive|chief financial officer)\b')),
 ('regulatory_action','governance',rx(r'\b(?:sec|antitrust|regulator\w*|justice department|ftc|european commission)\b.{0,65}\b(?:fines?|fined|charges?|charged|files? lawsuit|opens? (?:an? )?investigation|launches? (?:an? )?probe|sues?)\b|\b(?:fined|charged|sued)\b.{0,50}\b(?:sec|ftc|antitrust|regulator\w*|justice department)\b')),
]
CONSUMER = rx(r'\b(?:gaming|geforce|dlss|rtx [12345]\d{3}|game ready|driver update|gdc|ray tracing|benchmark|conference|webinar|workshop|demo)\b')
SIZE = rx(r'\b(?:billion|bn|million (?:chips|gpus|accelerators)|\d[\d,.]*\s*(?:mw|gw)|multi[- ]billion)\b')


def event_evidence(title):
    if UNCERTAIN.search(title) or COMMENTARY.search(title):
        return None, 'speculative_or_discussion'
    direct = bool(DIRECT.search(title))
    infra = bool(INFRA.search(title))
    indirect = bool(INDIRECT.search(title) and infra)
    if not (direct or indirect):
        return None, 'no_clear_nvda_link'
    for kind, topic, pattern in RULES:
        if not pattern.search(title): continue
        if not direct and topic not in {'policy','supply','demand'}: continue
        if topic in {'product','supply','demand'} and not infra: continue
        if topic == 'product' and CONSUMER.search(title): continue
        if kind == 'material_deal' and not (SIZE.search(title) or (INDIRECT.search(title) and infra)): continue
        if kind == 'capex_decision' and not infra: continue
        if kind == 'acquisition' and not (SIZE.search(title) or infra): continue
        if REACTION.search(title) and not rx(r'\b(?:after|following|as|on)\b').search(title) and not (kind=='earnings_report' and rx(r'^\s*nvidia\s+(?:announces?|reports?|posts?)\b').search(title)): continue
        return (kind, topic), 'concrete_headline_evidence'
    return None, 'no_specific_material_action'

# Narrow evidence-only rescue for event families that the tiny training set cannot
# learn. A source name is not proof of authenticity; outputs remain candidates.
OFFICIAL = {'nvidia newsroom','nvidia investor relations','nvidia blog','nvidia'}
OFFICIAL_ACTION = rx(r'^\s*nvidia(?:\s+\(nvda\))?\s+(?:announces?|unveils?|launches?|introduces?|reports?|releases?|begins? shipping|starts? shipping)\b')
CHIP = rx(r'\b(?:blackwell|hopper|rubin|h100|h200|b200|gb200|gb300|dgx|data[ -]?cent(?:er|re) (?:gpu|chip))\b')
AUTHORITY = rx(r'^\s*(?:the\s+)?(?:u\.?s\.? (?:government|commerce department)|u\.?s\.?|united states|china|chinese (?:government|regulators?)|biden administration|trump administration|commerce department)\s+(?:officially\s+)?(?:imposes?|tightens?|expands?|lifts?|eases?|restricts?|bans?|blocks?|approves?|grants?|revokes?|requires?|approved|blocked|banned|restricted|lifted)\b')
DENIAL = rx(r'\b(?:no|not|denies|denied|rules out|unlikely|doesn.t|won.t|without|accused|smuggl\w*|probe|investigat\w*|to announce|to unveil|to launch)\b|(?:[-–:]\s*report\s*$)')


def strong_evidence(title,publisher,evidence):
    if not evidence or DENIAL.search(title): return False
    kind,topic=evidence
    if publisher.strip().casefold() in OFFICIAL and OFFICIAL_ACTION.search(title):
        if kind=='earnings_report': return True
        if kind in {'material_product_launch','supply_change'} and CHIP.search(title) and not CONSUMER.search(title): return True
    return kind=='export_control' and bool(AUTHORITY.search(title) and DIRECT.search(title) and (INFRA.search(title) or rx(r'\bchips?\b').search(title)))
