"""Exact extracted rules from the frozen local implementation; no API or cache dependency."""
import re
import numpy as np
from types import SimpleNamespace
_WORD = re.compile(r"\b[A-Za-z]+(?:['’][A-Za-z]+)?\b")

_EMOTICON = re.compile(r"(?::|;|=|8)[-^']?[)(DPp/]|[\U0001F300-\U0001FAFF☀-➿]")

_LAUGH = re.compile(r"\b(?:lol+|lmao|rofl|(?:ha){2,}|(?:he){2,})\b", re.I)

COUNTRIES = ['austria','england','france','germany','italy','russia','turkey']

PROVINCES = 'albania ankara apulia armenia belgium berlin bohemia brest budapest bulgaria burgundy clyde constantinople denmark edinburgh finland galicia gascony greece holland kiel liverpool livonia london marseilles moscow munich naples norway picardy piedmont portugal prussia rome ruhr rumania serbia sevastopol silesia skagerrak smyrna spain stpetersburg sweden syria trieste tunis tuscany tyrolia ukraine venice vienna wales warsaw yorkshire'.split()

PROVINCES += ['adriatic sea','aegean sea','baltic sea','barents sea','black sea','eastern mediterranean',
 'english channel','gulf of bothnia','gulf of lyon','helgoland bight','ionian sea','irish sea',
 'mid-atlantic ocean','north sea','north atlantic ocean','norwegian sea','tyrrhenian sea','western mediterranean']

MASK = re.compile(r'\b(?:'+ '|'.join(sorted(set(COUNTRIES+PROVINCES+['army','armies','fleet','fleets']),key=len,reverse=True))+r')\b',re.I)

def mask_content(text):
    def substitute(m):
        term = m.group().lower()
        replacement = 'country' if term in COUNTRIES else 'unit' if term in ('army','armies','fleet','fleets') else 'place'
        return replacement.upper() if m.group().isupper() else replacement.capitalize() if m.group()[0].isupper() else replacement
    return MASK.sub(substitute,text)

def clean_own_text(text):
    # Only explicit reply-quote lines are removed. Inline attribution remains a flag.
    return '\n'.join(line for line in text.replace('’',"'").splitlines() if not line.lstrip().startswith('>'))
style=SimpleNamespace(COUNTRIES=COUNTRIES,PROVINCES=PROVINCES,_WORD=_WORD,
                     _EMOTICON=_EMOTICON,_LAUGH=_LAUGH,clean_own_text=clean_own_text)
QUOTE = re.compile(r'“[^”\n]+”|"[^"\n]+"')

OTHER_REPORT = re.compile(r'\b(?:he|she|they|you|england|france|germany|italy|russia|turkey|austria)\b[^.!?\n]{0,55}\b(?:said|says|say|wrote|writes|asked|asks|replied|go|goes|mean|means)\s*[:,]?\s*$',re.I)

LIST = re.compile(r'^\s*(?:\d+[.)]|[-*•])\s+')

def own_view(text):
    """Remove explicit other quotations only; unresolved quotation scope abstains.

    Scare quotes (single words) are kept and flagged rather than blindly deleted.
    This heuristic cannot identify every indirect report or endorsement.
    """
    own = style.clean_own_text(text)
    excluded=[]; ambiguous=[]
    for match in QUOTE.finditer(own):
        prefix=own[max(0,match.start()-90):match.start()]
        if OTHER_REPORT.search(prefix):excluded.append((match.start(),match.end(),match.group()))
        elif len(style._WORD.findall(match.group())) > 1:ambiguous.append(match.group())
    for a,b,_ in reversed(excluded):own=own[:a]+' '*(b-a)+own[b:]
    return own, {'other_quotations':[q for _,_,q in excluded], 'unresolved_quotations':ambiguous,
                 'block_quote_removed':any(line.lstrip().startswith('>') for line in text.splitlines())}

def split_units_v3(text):
    # Preserve the old splitter; remove list prefixes before segmentation, and
    # join an indented or evident lowercase wrap. Other newline fragments stay.
    chunks=[]; buffer=''; ambiguity=False; previous_list=False
    def flush():
        nonlocal buffer
        if buffer.strip():chunks.append(buffer.strip())
        buffer=''
    for raw in text.splitlines():
        if not raw.strip():flush();previous_list=False;continue
        marker=LIST.match(raw); line=raw[marker.end():] if marker else raw.strip()
        if marker:
            flush();buffer=line;previous_list=True;continue
        wrap=(bool(buffer) and not re.search(r'[.!?…][\)\]\"”]*$',buffer.rstrip()) and
              (raw[:1].isspace() or (len(style._WORD.findall(buffer))>=8 and line[:1].islower()) or
               (previous_list and re.match(r'^(?:with|and|or)\b',line,re.I))))
        if wrap:buffer+=' '+line
        else:flush();buffer=line;previous_list=False
    flush()
    units=[]
    for chunk in chunks:
        protected=re.sub(r'\b(?:[A-Za-z]\.){2,}',lambda m:m.group().replace('.','∯'),chunk)
        protected=re.sub(r'\b(?:Mr|Mrs|Dr|Prof)\.',lambda m:m.group().replace('.','∯'),protected)
        protected=re.sub(r'(?<=\d)\.(?=\d)','∯',protected)
        units += [m.group().strip().replace('∯','.') for m in re.finditer(r'.+?(?:[.!?…]+(?=\s|$|[A-Z])|$)',protected) if style._WORD.search(m.group())]
    # An incomplete introduction into a tactical list has multiple plausible
    # grammatical analyses. Keep a provisional count, but no valid length score.
    ambiguity=bool(re.search(r'\b(?:either|see|about)\s*\n',text,re.I) and re.search(r'^\s*\d+[.)]\s',text,re.M))
    return units, ambiguity
revision=SimpleNamespace(own_view=own_view,split_units_v3=split_units_v3)
LEXICA={
 'first_person_singular': 'i me my mine myself',
 'first_person_plural': 'we us our ours ourselves',
 'second_person': 'you your yours yourself yourselves',
 'other_pronoun_forms': 'he him his himself she her hers herself it its itself they them their theirs themselves this that these those someone somebody anyone anybody everyone everybody something anything everything nothing nobody',
 'article_forms': 'a an the',
 'preposition_forms': 'of to in on at by for from with without under over between through into onto against among around across before after within outside behind beside near beyond despite until',
 'conjunction_forms': 'and or but nor',
 'auxiliary_word_forms': 'am is are was were be being been have has had do does did will would shall should can could may might must <aux>',
 'quantifier_forms': 'all any both each either enough every few fewer fewest little less least many more most much several some',
 'negation_forms': 'not no never neither nor nothing nobody none without',
}
SURFACE=[
 ('exclamation_message','含感叹号消息率','message',2),
 ('emphatic_punctuation_message','重复或混合!?标点消息率','message',2),
 ('ellipsis_message','含省略号消息率','message',2),
 ('terminal_period_message','单句点结尾消息率','message',2),
 ('question_message','含问号消息率','message',2),
 ('lowercase_starts','可判断句段的小写开头率','eligible_sentence_start',3),
 ('lowercase_i','第一人称I位置的小写选择率','I_positions',3),
 ('contraction_choice','明确可缩约位置的缩约选择率','unambiguous_contraction_positions',3),
 ('laughter_message','含笑声形式消息率','message',2),
 ('emoticon_message','含表情形式消息率','message',2)]
ZH=['第一人称单数形式','第一人称复数形式','第二人称形式','其他代词形式',
    '冠词形式','介词候选词形','并列连词形式','助动词候选词形','数量词形式','显式否定形式']
PRONOUNS='i you he she it we they'.split()
CONTRACTED={}
for pronoun in PRONOUNS:
    for suffix,aux in [('ll','will')]:CONTRACTED[f"{pronoun}'{suffix}"]=[pronoun,aux]
for pronoun in ['i','you','we','they']:CONTRACTED[f"{pronoun}'ve"]=[pronoun,'have']
for pronoun in ['you','we','they']:CONTRACTED[f"{pronoun}'re"]=[pronoun,'are']
CONTRACTED["i'm"]=['i','am']
for full,contracted in [('is',"isn't"),('are',"aren't"),('was',"wasn't"),('were',"weren't"),
 ('have',"haven't"),('has',"hasn't"),('had',"hadn't"),('do',"don't"),('does',"doesn't"),
 ('did',"didn't"),('will',"won't"),('would',"wouldn't"),('shall',"shan't"),
 ('should',"shouldn't"),('can',"can't"),('could',"couldn't"),('must',"mustn't")]:
    CONTRACTED[contracted]=[full,'not']
EXPANDED={tuple(v) for v in CONTRACTED.values()}
PROPER=set(style.COUNTRIES+style.PROVINCES)
EMPHATIC=re.compile(r'[!?]{2,}')
CONTENT_PAIRS=[
 ('We can wait.','We can advance.'),
 ('I will open the window.','I will close the drawer.'),
 ('We could review the folder.','We could inspect the package.'),
 ('The driver might open the window.','The courier might close the drawer.'),
 ('Our army can inspect the tunnel.','Our fleet can repair the engine.'),
 ('They have many detailed plans.','They have many broken tools.'),
 ('You should inspect the room.','You should repair the roof.'),
 ('We will not open the door.','We will not close the shop.')]


def save(path,value):write_json(path,evaluator.clean_json(value))


def definitions():
    records=[]
    for (key,words),label in zip(LEXICA.items(),ZH):
        records.append(dict(id=key,name=label,unit='expanded_analysis_word',minimum_opportunities=10,
            lexicon=words.split(),interpretation='Literal closed word-form count; not a private mental state or gold POS label'))
    for key,label,unit,minimum in SURFACE:
        records.append(dict(id=key,name=label,unit=unit,minimum_opportunities=minimum))
    return records


def tokens_and_choices(own):
    tokens=[];contracted=[];expanded=[];excluded=[]
    # An emoticon's D/P is not an analysis word. Keep offsets in author text.
    token_view=list(own)
    for match in style._EMOTICON.finditer(own):
        token_view[match.start():match.end()]=' '*(match.end()-match.start())
    token_view=''.join(token_view)
    raw=list(style._WORD.finditer(token_view))
    for match in raw:
        word=match.group().replace('’',"'").lower()
        pieces=CONTRACTED.get(word)
        if pieces is not None:contracted.append(match.group())
        elif word=='cannot':pieces=['can','not'];expanded.append(match.group())
        elif re.fullmatch(r"(?:i|you|he|she|it|we|they)'[sd]",word):
            # The auxiliary FORM category is known, but which full contraction
            # alternative was selected is not; exclude it from that choice task.
            pieces=[word.split("'")[0],'<aux>'];excluded.append(match.group())
        elif word=="let's":pieces=['let','us'];excluded.append(match.group())
        elif word=="ain't":pieces=['<aux>','not'];excluded.append(match.group())
        else:pieces=[word]
        tokens.extend(dict(value=p,text=match.group(),start=match.start(),end=match.end()) for p in pieces)
    i=0
    while i+1<len(raw):
        a,b=raw[i],raw[i+1]
        pair=(a.group().lower(),b.group().lower())
        between=own[a.end():b.start()]
        if pair in EXPANDED and between.isspace():
            expanded.append(own[a.start():b.end()]);i+=2
        else:i+=1
    return tokens,contracted,expanded,excluded


def extract(text):
    own,flags=revision.own_view(text)
    tokens,contracted,expanded,excluded=tokens_and_choices(own)
    counts=[];opportunities=[];evidence={}
    for key,words in LEXICA.items():
        lexicon=set(words.split());hits=[t for t in tokens if t['value'] in lexicon]
        counts.append(len(hits));opportunities.append(len(tokens))
        evidence[key]=hits[:12]
    units,ambiguous=revision.split_units_v3(own)
    starters=[]
    for sentence in units:
        match=style._WORD.search(sentence)
        if match and match.group().lower().replace("'s",'') not in PROPER:
            starters.append(match.group())
    i_tokens=re.findall(r'\b[Ii]\b',own)
    nonempty=bool(own.strip())
    punctuation=bool(re.search(r'\.\s*[\)\]\"”]*\s*$',own)) and not bool(re.search(r'(?:\.\.\.|…)\s*[\)\]\"”]*\s*$',own))
    additions=[
        (int('!' in own),int(nonempty),['!'] if '!' in own else []),
        (int(bool(EMPHATIC.search(own))),int(nonempty),EMPHATIC.findall(own)),
        (int('...' in own or '…' in own),int(nonempty),re.findall(r'\.{3,}|…+',own)),
        (int(punctuation),int(nonempty),['terminal .'] if punctuation else []),
        (int('?' in own),int(nonempty),['?'] if '?' in own else []),
        (sum(t[0].islower() for t in starters),len(starters),[t for t in starters if t[0].islower()]),
        (sum(t=='i' for t in i_tokens),len(i_tokens),[t for t in i_tokens if t=='i']),
        (len(contracted),len(contracted)+len(expanded),contracted),
        (int(bool(style._LAUGH.search(own))),int(nonempty),style._LAUGH.findall(own)),
        (int(bool(style._EMOTICON.search(own))),int(nonempty),style._EMOTICON.findall(own))]
    for (key,_,_,_),(c,n,hits) in zip(SURFACE,additions):
        counts.append(c);opportunities.append(n);evidence[key]=hits[:12]
    counts=np.array(counts,float);opportunities=np.array(opportunities,float)
    valid=np.full(20,nonempty and not bool(flags['unresolved_quotations']))
    if ambiguous:valid[15]=False
    assert np.all((counts>=0)&(counts<=opportunities))
    values=np.divide(counts,opportunities,out=np.full(20,np.nan),where=opportunities>0)
    values[~valid]=np.nan
    return dict(values=values,counts=counts,opportunities=opportunities,count_valid=valid,
        evidence=evidence,own_text=own,flags=dict(flags,ambiguous_units=ambiguous,
            excluded_ambiguous_contractions=excluded),
        auxiliary=dict(raw_word_count=len(style._WORD.findall(own)),sentence_units=len(units)))
