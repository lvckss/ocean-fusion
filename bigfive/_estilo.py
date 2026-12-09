"""Features de estilo por usuario: proporción de palabras de cada categoría léxica + estadísticas de escritura."""
import re
import numpy as np

W = lambda *a: r"\b(" + "|".join(a) + r")\b"

# --- Bloque 1: categorías básicas (pronombres, emociones, palabrotas, temas...) ---
LEX1 = {
    'i': r"\b(i|me|my|mine|myself|i'm|i've|i'd|i'll)\b", 'we': r"\b(we|us|our|ours|ourselves)\b",
    'you': r"\b(you|your|yours|you're)\b", 'neg': r"\b(not|no|never|don't|can't|won't|isn't|didn't|nothing)\b",
    'posemo': r"\b(love|happy|great|good|nice|awesome|glad|fun|enjoy|thanks|thank|lol|haha|beautiful|amazing)\b",
    'negemo': r"\b(hate|sad|angry|bad|awful|terrible|depressed|depression|anxiety|anxious|lonely|hurt|cry|afraid|scared|worry|stress|stressed|upset|annoyed)\b",
    'swear': r"\b(fuck|fucking|shit|damn|bitch|ass|crap|hell|wtf)\w*",
    'social': r"\b(friend|friends|family|people|party|girlfriend|boyfriend|wife|husband|mom|dad|together|talk)\b",
    'tent': r"\b(maybe|perhaps|probably|guess|think|seems|might|possibly)\b",
    'cert': r"\b(always|never|definitely|certainly|absolutely|sure|clearly)\b",
    'work': r"\b(work|job|school|study|class|exam|project|deadline|plan|organized|schedule)\b",
    'game': r"\b(game|games|gaming|play|played|xbox|ps4|steam|league)\b",
    'art': r"\b(art|music|book|books|poetry|philosophy|idea|ideas|creative|science|theory)\b",
    'mbti': r"\b(intj|intp|infj|infp|entj|entp|enfj|enfp|istj|isfj|estj|esfj|istp|isfp|estp|esfp|introvert|extrovert)\b",
}

# --- Bloque 2: más categorías (salud mental, emociones concretas, temas, MBTI por letra...) ---
LEX2 = {
    'mb_I': W(r'i[ns][tf][jp]', r'introvert\w*'), 'mb_E': W(r'e[ns][tf][jp]', r'extrovert\w*', r'extravert\w*'),
    'mb_N': W(r'[ie]n[tf][jp]'), 'mb_S': W(r'[ie]s[tf][jp]'), 'mb_F': W(r'[ie][ns]f[jp]'), 'mb_T': W(r'[ie][ns]t[jp]'),
    'mb_J': W(r'[ie][ns][tf]j'), 'mb_P': W(r'[ie][ns][tf]p'),
    'mh': W('anxiety', 'anxious', r'depress\w*', 'therapy', 'therapist', 'meds', 'medication', 'panic', r'suicid\w*', 'ptsd', 'adhd', 'bipolar', 'ocd', 'mental'),
    'lonely': W('lonely', 'alone', 'loneliness', 'isolated'), 'tired': W('tired', 'exhausted', 'sleep', 'insomnia'),
    'anger': W('angry', 'anger', 'mad', 'furious', 'rage', 'pissed', 'hate', 'hated'), 'sad': W('sad', 'cry', 'crying', 'cried', 'tears', 'grief'),
    'fear': W('afraid', 'scared', 'fear', 'terrified', 'nervous', 'worried', 'worry'), 'joy': W('happy', 'joy', 'excited', 'glad', 'yay', 'fun'),
    'love': W('love', 'loved', 'loving', 'lovely', '<3'), 'thank': W('thanks', 'thank', 'appreciate', 'grateful'), 'sorry': W('sorry', r'apolog\w*'),
    'polite': W('please', 'kindly'), 'agree': W('agree', 'true', 'exactly', 'yes', 'yeah', 'yep'),
    'disagree': W('wrong', 'disagree', 'nope', 'bullshit', 'stupid', r'idiot\w*', 'dumb'),
    'family': W('mom', 'dad', 'mother', 'father', 'sister', 'brother', 'parents', 'family', 'kids', 'son', 'daughter'),
    'romance': W('girlfriend', 'boyfriend', 'gf', 'bf', 'wife', 'husband', 'dating', 'date', 'relationship', 'crush', 'sex'),
    'party': W('party', 'drunk', 'beer', 'alcohol', 'drinking', 'club', 'weed', 'drugs', 'festival'),
    'friends': W('friend', 'friends', 'buddy', 'hang', 'hanging'),
    'religion': W('god', 'jesus', 'church', 'bible', 'pray', 'religion', 'faith', 'christian', 'atheist'),
    'politics': W('trump', 'government', 'political', 'politics', 'vote', r'democrat\w*', r'republican\w*', 'liberal', 'conservative'),
    'science': W('science', 'research', 'theory', 'evidence', 'data', 'physics', 'math', 'study'),
    'arts': W('art', 'music', 'song', 'band', 'poem', 'poetry', 'write', 'writing', 'novel', r'paint\w*', r'draw\w*'),
    'phil': W('philosophy', 'meaning', 'existence', r'conscious\w*', 'universe', 'reality', r'moral\w*'),
    'games': W('game', 'games', 'gaming', 'play', 'played', 'xbox', 'ps4', 'steam', 'level', 'character'),
    'sport': W('gym', 'workout', 'run', 'running', r'lift\w*', 'football', 'soccer', 'basketball', 'team'),
    'school': W('school', 'college', 'university', 'class', 'exam', 'homework', 'teacher', r'grade\w*'),
    'work': W('work', 'job', 'boss', 'office', 'career', 'salary', r'coworker\w*'),
    'money': W('money', 'pay', 'paid', 'buy', 'bought', 'price', 'cost', 'cheap'),
    'plan': W('plan', 'planning', 'schedule', r'organiz\w*', 'goal', 'goals', 'routine', 'list', 'deadline'),
    'lazy': W('lazy', r'procrastinat\w*', 'later', 'whatever', 'bored', 'boring'),
    'i': W('i', 'me', 'my', 'mine', 'myself'), 'we': W('we', 'us', 'our', 'ours'), 'you': W('you', 'your', 'yours'),
    'they': W('they', 'them', 'their'), 'shehe': W('she', 'he', 'her', 'him', 'his'),
    'neg': W("not", "no", "never", "don't", "can't", "won't", "nothing", "nobody"),
    'tent': W('maybe', 'perhaps', 'probably', 'guess', 'seems', 'might', 'possibly', 'idk'),
    'cert': W('always', 'never', 'definitely', 'certainly', 'absolutely', 'clearly', 'obviously'),
    'think': W('think', 'thought', 'believe', 'feel', 'feeling', 'feelings'), 'lol': W('lol', 'lmao', r'haha\w*', 'hehe', 'rofl', 'xd'),
    'swear': W(r'fuck\w*', r'shit\w*', 'damn', r'bitch\w*', 'ass', 'crap', 'wtf', 'dick'),
    'past': W('was', 'were', 'had', 'did'), 'future': W('will', 'gonna', "i'll", 'going'),
    'body': W('body', 'fat', 'weight', 'eat', 'eating', 'food', 'diet'), 'health': W('sick', 'pain', 'doctor', 'hospital', 'ill'),
}
R1 = {k: re.compile(v) for k, v in LEX1.items()}
R2 = {k: re.compile(v) for k, v in LEX2.items()}


def features(doc, n_posts_orig):
    """doc = todos los posts del usuario unidos con ' \\n '. Devuelve un dict de features."""
    d = doc[:5_000_000]
    n = max(len(d), 1)
    low = d.lower()
    toks = low.split()
    w = max(len(toks), 1)
    posts = d.split(' \n ')
    L = np.array([len(p) for p in posts])
    f = {}
    # proporción de palabras de cada categoría
    for k, r in R1.items():
        f['a_' + k] = len(r.findall(low)) / w
    for k, r in R2.items():
        f['b_' + k] = len(r.findall(low)) / w
    # estadísticas de escritura
    f.update(
        excl=d.count('!') / n, q=d.count('?') / n, caps=sum(c.isupper() for c in d) / n,
        url=low.count('http') / len(posts), wlen=sum(len(x) for x in toks) / w,
        emo=len(re.findall(r"[:;]-?[)(dp]", low)) / w, ttr=len(set(toks[:20000])) / max(min(w, 20000), 1),
        ell=d.count('...') / n, comma=d.count(',') / n, digit=sum(c.isdigit() for c in d) / n,
        lowi=len(re.findall(r"\bi\b", d)) / w, allcaps=len(re.findall(r"\b[A-Z]{3,}\b", d)) / w,
        quote=d.count('&gt;') / len(posts), pl_mean=np.log1p(L.mean()), pl_med=np.log1p(np.median(L)),
        pl_short=(L < 30).mean(), pl_long=(L > 500).mean(), loglen=np.log1p(len(d)),
        logcnt=np.log1p(n_posts_orig),
    )
    return f
